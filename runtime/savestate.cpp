// Savestates (savestate.h): the file, the guest memory, and the order the parts are saved and put back in.
//
// A file is "3DSSTATE", a format number, then sections until "END ": each a tag, its version, whether it is
// compressed, its size and its bytes. The loader reads every section first and refuses a state whose sections it does
// not know how to read (a newer build's), or that another game (or another version of it) made, before it touches
// anything.
#include "savestate.h"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <thread>
#include <tuple>

#if defined(__APPLE__)
#include <compression.h>
#endif

#include "gpu/gpu.h"
#include "kernel.h"
#include "loader.h"
#include "services/services.h"
#include "swkbd.h"

namespace savestate {

namespace {

constexpr char kMagic[8] = {'3', 'D', 'S', 'S', 'T', 'A', 'T', 'E'};
constexpr u32 kFormat = 1;
constexpr u32 kPage = 0x1000;

// the sections' versions this build writes (and the newest it reads)
constexpr u32 kHead = 1, kMem = 1, kObjs = 1, kSvct = 1, kKern = 1, kSvcs = 1, kGpu = 1, kPart = 1;

struct Part {
    std::string tag;
    void (*save)(Writer &);
    void (*load)(Reader &);
};
std::vector<Part> &parts() {
    static std::vector<Part> p;
    return p;
}
std::vector<void (*)(Ranges &)> &memory_fns() {
    static std::vector<void (*)(Ranges &)> f;
    return f;
}

std::atomic<int> want_save{-1}, want_load{-1};
std::mutex write_m;          // held while a state file is written (a load waits for it)
std::atomic<int> writing{0};  // files being written
std::mutex late_m;
std::string late;  // a message from the writing thread (a failure), for the next poll
int tries;
int last = 1;

// ---- the game the state is for: its title and its code (an update changes the code: a state of the old one
// would run the new code on the old memory)
u64 code_hash() {
    static u64 h = [] {
        u64 x = 0xcbf29ce484222325ull;
        FILE *f = fopen((g_game.dir + "/code.bin").c_str(), "rb");
        if (!f) {  // (no file: the code as loaded)
            const u8 *p = gptr(g_game.text_addr);
            for (u32 i = 0; i < g_game.text_size; i++) x = (x ^ p[i]) * 0x100000001b3ull;
            return x;
        }
        std::vector<u8> b(1 << 16);
        size_t n;
        while ((n = fread(b.data(), 1, b.size(), f)) > 0)
            for (size_t i = 0; i < n; i++) x = (x ^ b[i]) * 0x100000001b3ull;
        fclose(f);
        return x;
    }();
    return h;
}

// ---- compression (Apple: LZ4 from libcompression; elsewhere none)
std::vector<u8> compress(const std::vector<u8> &in, bool *packed) {
    *packed = false;
#if defined(__APPLE__)
    if (in.size() > 4096) {
        std::vector<u8> out(in.size() + in.size() / 16 + 4096);
        const size_t n = compression_encode_buffer(out.data(), out.size(), in.data(), in.size(), nullptr, COMPRESSION_LZ4);
        if (n && n < in.size()) {
            out.resize(n);
            *packed = true;
            return out;
        }
    }
#endif
    return in;
}

bool decompress(const u8 *in, size_t n, size_t raw, std::vector<u8> &out) {
#if defined(__APPLE__)
    out.resize(raw);
    return compression_decode_buffer(out.data(), raw, in, n, nullptr, COMPRESSION_LZ4) == raw;
#else
    (void)in, (void)n, (void)raw, (void)out;
    return false;
#endif
}

struct Section {
    u32 version = 0;
    std::vector<u8> data;
};

void put_section(std::vector<u8> &file, const char *tag, u32 version, const std::vector<u8> &data) {
    bool packed;
    std::vector<u8> d = compress(data, &packed);
    Writer w;
    w.raw(tag, 4);
    w.pod(version);
    w.pod((u8)packed);
    w.pod((u64)data.size());
    w.pod((u64)d.size());
    file.insert(file.end(), w.buf.begin(), w.buf.end());
    file.insert(file.end(), d.begin(), d.end());
}

std::string slot_path(int slot) { return folder() + "/slot" + std::to_string(slot) + ".state"; }

// ---- guest memory: the ranges in use, each as its pages that are not all zero
Ranges memory_ranges() {
    Ranges r;
    kernel::state_memory(r);
    r.push_back({mem::HLE_BASE, mem::hle_top() - mem::HLE_BASE});
    for (auto fn : memory_fns()) fn(r);
    // whole pages, merged where they touch or overlap
    for (auto &[a, n] : r) {
        const u64 end = ((u64)a + n + kPage - 1) & ~(u64)(kPage - 1);
        a &= ~(kPage - 1);
        n = (u32)std::min<u64>(end - a, 0xFFFFF000u);
    }
    std::sort(r.begin(), r.end());
    Ranges m;
    for (auto &[a, n] : r) {
        if (!n) continue;
        if (!m.empty() && (u64)m.back().first + m.back().second >= a) {
            const u64 end = std::max<u64>((u64)m.back().first + m.back().second, (u64)a + n);
            m.back().second = (u32)(end - m.back().first);
        } else {
            m.push_back({a, n});
        }
    }
    return m;
}

void save_memory(Writer &w) {
    const Ranges rs = memory_ranges();
    w.pod(mem::hle_top());
    w.pod((u32)rs.size());
    static const u8 zero[kPage] = {};
    for (auto &[a, n] : rs) {
        w.pod(a);
        w.pod(n);
        const u32 pages = n / kPage;
        std::vector<u8> used((pages + 7) / 8);
        for (u32 i = 0; i < pages; i++)
            if (memcmp(gptr(a + i * kPage), zero, kPage)) used[i / 8] |= 1 << (i % 8);
        w.raw(used.data(), used.size());
        for (u32 i = 0; i < pages; i++)
            if (used[i / 8] >> (i % 8) & 1) w.raw(gptr(a + i * kPage), kPage);
    }
}

bool load_memory(Reader &r) {
    const u32 top = r.get<u32>();
    if (top < mem::HLE_BASE || top > mem::HLE_BASE + mem::HLE_SIZE) return false;
    mem::set_hle_top(top);
    for (u32 k = r.get<u32>(); k-- && r.ok();) {
        const u32 a = r.get<u32>(), n = r.get<u32>();
        if (a % kPage || n % kPage || (u64)a + n > 0x100000000ull) return false;
        const u32 pages = n / kPage;
        const u8 *used = r.take((pages + 7) / 8);
        if (!used) return false;
        for (u32 i = 0; i < pages; i++) {
            if (used[i / 8] >> (i % 8) & 1) {
                const u8 *p = r.take(kPage);
                if (!p) return false;
                memcpy(gptr(a + i * kPage), p, kPage);
            } else {
                memset(gptr(a + i * kPage), 0, kPage);
            }
        }
    }
    return r.ok();
}

// ---- reading a file into its sections
bool read_file(const std::string &path, std::map<std::string, Section> &out, std::string &why) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        why = "empty";
        return false;
    }
    std::vector<u8> b;
    fseek(f, 0, SEEK_END);
    b.resize((size_t)std::max<long>(0, ftell(f)));
    fseek(f, 0, SEEK_SET);
    const bool got = fread(b.data(), 1, b.size(), f) == b.size();
    fclose(f);
    Reader r(b);
    char magic[8];
    r.raw(magic, 8);
    const u32 format = r.get<u32>();
    if (!got || !r.ok() || memcmp(magic, kMagic, 8)) {
        why = "not a savestate";
        return false;
    }
    if (format > kFormat) {
        why = "made by a newer version of this app";
        return false;
    }
    for (;;) {
        char tag[5] = {};
        r.raw(tag, 4);
        if (!r.ok()) break;
        if (!strcmp(tag, "END ")) return true;
        Section s;
        r.pod(s.version);
        const bool packed = r.get<u8>();
        const u64 raw = r.get<u64>(), size = r.get<u64>();
        const u8 *d = r.take((size_t)size);
        if (!d) break;
        if (packed) {
            if (!decompress(d, (size_t)size, (size_t)raw, s.data)) {
                why = "damaged";
                return false;
            }
        } else {
            s.data.assign(d, d + size);
        }
        out[tag] = std::move(s);
    }
    why = "cut short";
    return false;
}

// ---- save
std::string do_save(int slot) {
    using namespace kernel;
    const auto t0 = std::chrono::steady_clock::now();
    // the GPU first: its render targets' contents land in guest memory
    Writer gpu_w;
    gpu::save_state_to(gpu_w.buf);
    Writer head, memw, objs, svct, kern, svcs;
    head.pod(g_game.program_id);
    head.pod(code_hash());
    head.pod((s64)time(nullptr));
    head.pod(g_frame);
    head.str(g_game.name);
    save_memory(memw);
    state_begin_save();
    state_save_services(svcs);
    state_save_kernel(kern);
    std::vector<std::pair<std::string, std::vector<u8>>> part_bufs;
    for (auto &p : parts()) {
        Writer w;
        p.save(w);
        part_bufs.push_back({p.tag, std::move(w.buf)});
    }
    const bool ok = state_save_objects(objs) && state_save_service_table(svct);
    state_end();
    if (!ok) return "Could not save the state (see log.txt)";
    const auto t1 = std::chrono::steady_clock::now();

    // compressing and writing the file happen on their own thread: the game goes on meanwhile
    struct Job {
        int slot;
        std::vector<std::tuple<std::string, u32, std::vector<u8>>> secs;
        size_t mem_raw;
        double paused_ms;
    };
    auto job = std::make_shared<Job>();
    job->slot = slot;
    job->mem_raw = memw.buf.size();
    job->paused_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    job->secs.emplace_back("HEAD", kHead, std::move(head.buf));
    job->secs.emplace_back("MEMR", kMem, std::move(memw.buf));
    job->secs.emplace_back("OBJS", kObjs, std::move(objs.buf));
    job->secs.emplace_back("SVCT", kSvct, std::move(svct.buf));
    job->secs.emplace_back("KERN", kKern, std::move(kern.buf));
    job->secs.emplace_back("SVCS", kSvcs, std::move(svcs.buf));
    job->secs.emplace_back("GPU0", kGpu, std::move(gpu_w.buf));
    for (auto &[tag, b] : part_bufs) job->secs.emplace_back(tag, kPart, std::move(b));
    writing++;
    std::thread([job] {
        std::lock_guard<std::mutex> g(write_m);
        const auto t2 = std::chrono::steady_clock::now();
        std::vector<u8> file(kMagic, kMagic + 8);
        file.insert(file.end(), (const u8 *)&kFormat, (const u8 *)&kFormat + 4);
        for (auto &[tag, v, b] : job->secs) put_section(file, tag.c_str(), v, b);
        file.insert(file.end(), {'E', 'N', 'D', ' '});
        std::error_code ec;
        std::filesystem::create_directories(folder(), ec);
        const std::string path = slot_path(job->slot), tmp = path + ".tmp";
        FILE *f = fopen(tmp.c_str(), "wb");
        const bool written = f && fwrite(file.data(), 1, file.size(), f) == file.size();
        if (f && fclose(f)) f = nullptr;
        if (!written || !f || rename(tmp.c_str(), path.c_str())) {
            remove(tmp.c_str());
            LOG("[state] could not write %s\n", path.c_str());
            std::lock_guard<std::mutex> m(late_m);
            late = "Could not write state " + std::to_string(job->slot);
        } else {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
            LOG("[state] saved slot %d: %zu KB (memory %zu KB raw), %.1f ms paused + %.1f ms writing (in the background)\n",
                job->slot, file.size() >> 10, job->mem_raw >> 10, job->paused_ms, ms);
        }
        writing--;
    }).detach();
    return "Saved state " + std::to_string(slot);
}

// ---- load
std::string do_load(int slot) {
    using namespace kernel;
    std::map<std::string, Section> sec;
    std::string why;
    {
        std::lock_guard<std::mutex> g(write_m);  // (a save of it may still be being written)
        if (!read_file(slot_path(slot), sec, why)) return "State " + std::to_string(slot) + ": " + why;
    }
    for (const char *t : {"HEAD", "MEMR", "OBJS", "SVCT", "KERN", "SVCS", "GPU0"})
        if (!sec.count(t)) return "State " + std::to_string(slot) + " is incomplete";
    const std::map<std::string, u32> newest = {{"HEAD", kHead}, {"MEMR", kMem}, {"OBJS", kObjs}, {"SVCT", kSvct},
                                               {"KERN", kKern}, {"SVCS", kSvcs}, {"GPU0", kGpu}};
    for (auto &[tag, s] : sec) {
        auto it = newest.find(tag);
        if (s.version > (it != newest.end() ? it->second : kPart))
            return "State " + std::to_string(slot) + " was made by a newer version of this app";
    }
    Reader head(sec["HEAD"].data);
    const u64 pid = head.get<u64>(), hash = head.get<u64>();
    if (pid != g_game.program_id) return "State " + std::to_string(slot) + " is for another game";
    if (hash != code_hash()) return "State " + std::to_string(slot) + " is for another version of the game";

    // what can be checked before anything changes
    Reader objs(sec["OBJS"].data), svct(sec["SVCT"].data);
    if (!state_load_shells(objs) || !state_load_service_table(svct)) {
        state_end();
        return "State " + std::to_string(slot) + " could not be read (see log.txt)";
    }
    const auto t0 = std::chrono::steady_clock::now();
    // from here on the running game is replaced: a failure cannot go back
    state_stop_threads();
    Reader memr(sec["MEMR"].data), kern(sec["KERN"].data), svcs(sec["SVCS"].data);
    const char *failed = nullptr;
    if (!load_memory(memr)) failed = "memory";
    else if (!state_load_fields(objs)) failed = "kernel objects";
    else if (!state_load_kernel(kern)) failed = "kernel";
    else if (!state_load_services(svcs)) failed = "services";
    if (failed) FATAL("[state] slot %d: its %s could not be put back; the game cannot go on\n", slot, failed);
    for (auto &p : parts()) {
        auto it = sec.find(p.tag);
        Reader r = it != sec.end() ? Reader(it->second.data) : Reader();
        p.load(r);
    }
    const Section &g = sec["GPU0"];
    if (!gpu::load_state_from(g.data.data(), g.data.size())) LOG("[state] the GPU state did not fit this build: left as it was\n");
    gpu::memory_replaced();
    state_load_finish();
    const auto t1 = std::chrono::steady_clock::now();
    LOG("[state] loaded slot %d in %.1f ms\n", slot, std::chrono::duration<double, std::milli>(t1 - t0).count());
    return "Loaded state " + std::to_string(slot);
}

}  // namespace

void register_part(const char *tag, void (*save)(Writer &), void (*load)(Reader &)) {
    parts().push_back({tag, save, load});
}

void register_memory(void (*fn)(Ranges &out)) { memory_fns().push_back(fn); }

std::string folder() { return kernel::save_root() + "/states"; }

SlotInfo slot_info(int slot) {
    SlotInfo i;
    struct stat st;
    if (stat(slot_path(slot).c_str(), &st) == 0) {
        i.exists = true;
        i.when = st.st_mtime;
        i.bytes = (u64)st.st_size;
    }
    return i;
}

void request_save(int slot) {
    want_load = -1;
    want_save = slot;
    tries = 0;
}

void request_load(int slot) {
    want_save = -1;
    want_load = slot;
    tries = 0;
}

void finish_writes() {
    while (writing > 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

bool busy() {
    if (want_save >= 0 || want_load >= 0) return true;
    std::lock_guard<std::mutex> m(late_m);
    return !late.empty();
}
int last_slot() { return last; }
void set_last_slot(int slot) { last = slot; }

std::string poll() {
    const int s = want_save, l = want_load;
    if (s < 0 && l < 0) {
        std::lock_guard<std::mutex> m(late_m);
        std::string r;
        r.swap(late);
        return r;
    }
    if (swkbd::pending(nullptr)) {
        want_save = want_load = -1;
        return "Close the game's keyboard first";
    }
    // Guest threads stop as they enter their next SVC (kernel::state_hold) and the GPU finishes what it was given:
    // usually within a millisecond or two. Else this frame goes on, and the next one tries again.
    kernel::Lock lk(kernel::kmutex);
    kernel::state_hold(true);
    std::string why;
    bool quiet = false;
    for (int i = 0; i < 40 && !(quiet = kernel::gsp_gx_idle() && kernel::state_quiet(&why)); i++) {
        lk.unlock();
        std::this_thread::sleep_for(std::chrono::microseconds(250));
        lk.lock();
    }
    if (!quiet) {
        if (++tries < 120) return "";  // (the threads stay held meanwhile)
        LOG("[state] gave up waiting for the game to be still: %s\n", why.empty() ? "GPU work pending" : why.c_str());
        want_save = want_load = -1;
        kernel::state_hold(false);
        lk.unlock();
        kernel::dump_threads();
        return "The game is busy: try again";
    }
    want_save = want_load = -1;
    last = s >= 0 ? s : l;
    const std::string m = s >= 0 ? do_save(s) : do_load(l);
    kernel::state_hold(false);
    return m;
}

}  // namespace savestate
