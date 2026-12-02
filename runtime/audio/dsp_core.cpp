// DSP firmware HLE: pipes, power state changes and the per-frame processing (audio:: interface).
#include <algorithm>
#include <mutex>

#include "../audio_iface.h"
#include "dsp_hle.h"
#include "host.h"

namespace audio::hle {

namespace {

enum class Power { Off, On, Sleeping };

struct Dsp {
    std::mutex lock;  // guards everything below (pipe calls come from game threads, tick from a timer)
    Power power = Power::Off;
    std::vector<u8> pipes[kNumPipes];
    std::array<Source, kNumSources> sources;
    Mixer mixer;
    // state saved across sleep
    std::vector<u8> backup_ram;
    std::array<Source, kNumSources> backup_sources;
    Mixer backup_mixer;
    u64 frames = 0;
    bool have_counter = false;  // a frame was processed since the DSP started: last_counter is its frame counter
    u16 last_counter = 0;
};

Dsp &dsp() {
    static Dsp *d = new Dsp;  // never destroyed: the timer thread may still tick at exit
    return *d;
}

u8 *dsp_ram() { return g_mem + mem::DSP_BASE; }
SharedMemory &region(int i) { return *(SharedMemory *)(dsp_ram() + (i ? kRegion1 : kRegion0)); }

u16 frame_counter(int i) {
    u16 v;
    memcpy(&v, (const u8 *)&region(i) + offsetof(SharedMemory, frame_counter), 2);
    return v;
}

// The application submits the region whose frame counter is newer (with wraparound).
int read_region_index() {
    const u16 c0 = frame_counter(0), c1 = frame_counter(1);
    if (c0 == 0xFFFF && c1 != 0xFFFE) return 1;
    if (c1 == 0xFFFF && c0 != 0xFFFE) return 0;
    return c0 > c1 ? 0 : 1;
}

void push_u16(std::vector<u8> &p, u16 v) {
    p.push_back((u8)v);
    p.push_back((u8)(v >> 8));
}

void write_struct_addresses(Dsp &d) {
    static constexpr u16 addrs[] = {
        dsp_word_addr(offsetof(SharedMemory, frame_counter)),
        dsp_word_addr(offsetof(SharedMemory, source_config)),
        dsp_word_addr(offsetof(SharedMemory, source_status)),
        dsp_word_addr(offsetof(SharedMemory, adpcm_coeffs)),
        dsp_word_addr(offsetof(SharedMemory, dsp_config)),
        dsp_word_addr(offsetof(SharedMemory, dsp_status)),
        dsp_word_addr(offsetof(SharedMemory, final_samples)),
        dsp_word_addr(offsetof(SharedMemory, intermediate)),
        dsp_word_addr(offsetof(SharedMemory, compressor)),
        dsp_word_addr(offsetof(SharedMemory, dsp_debug)),
        dsp_word_addr(offsetof(SharedMemory, unknown10)),
        dsp_word_addr(offsetof(SharedMemory, unknown11)),
        dsp_word_addr(offsetof(SharedMemory, unknown12)),
        dsp_word_addr(offsetof(SharedMemory, unknown13)),
        dsp_word_addr(offsetof(SharedMemory, unknown14)),
    };
    static_assert(sizeof(addrs) / sizeof(addrs[0]) == 15);
    auto &p = d.pipes[2];
    push_u16(p, 15);
    for (u16 a : addrs) push_u16(p, a);
}

void reset_pipes(Dsp &d) {
    for (auto &p : d.pipes) p.clear();
}

void initialize(Dsp &d) {
    memset(dsp_ram(), 0, kDspRamSize);
    d.mixer.reset();
    for (auto &s : d.sources) s.reset();
    reset_pipes(d);
    d.have_counter = false;
}

void sleep(Dsp &d) {
    d.backup_ram.assign(dsp_ram(), dsp_ram() + kDspRamSize);
    d.backup_sources = d.sources;
    d.backup_mixer = d.mixer;
}

void wakeup(Dsp &d) {
    if (d.backup_ram.size() == kDspRamSize) memcpy(dsp_ram(), d.backup_ram.data(), kDspRamSize);
    d.backup_ram.clear();
    d.sources = d.backup_sources;
    d.mixer = d.backup_mixer;
    for (auto &s : d.backup_sources) s.reset();
    d.backup_mixer.reset();
    reset_pipes(d);
    d.have_counter = false;
}

StereoFrame generate_frame(Dsp &d) {
    const int ri = read_region_index();
    SharedMemory &rd = region(ri);
    SharedMemory &wr = region(ri ^ 1);
    // No new frame since the last one: the application, late, has not handled the last interrupt, nor read
    // the status written then (this frame's replaces it)
    const u16 counter = frame_counter(ri);
    const bool status_unread = d.have_counter && counter == d.last_counter;
    d.have_counter = true;
    d.last_counter = counter;

    std::array<QuadFrame, 3> mixes{};
    for (int i = 0; i < kNumSources; i++) {
        s16 coeffs[16];
        memcpy(coeffs, rd.adpcm_coeffs[i], sizeof(coeffs));
        SourceStatus s = d.sources[i].tick(rd.source_config[i], coeffs, status_unread);
        memcpy(&wr.source_status[i], &s, sizeof(s));
        for (int m = 0; m < 3; m++) d.sources[i].mix_into(mixes[m], m);
    }

    d.mixer.tick(rd.dsp_config, rd.intermediate, wr.intermediate, mixes);
    DspStatusBlock status{};
    memcpy(&wr.dsp_status, &status, sizeof(status));

    StereoFrame out = d.mixer.output();
    memcpy(wr.final_samples, out.data(), sizeof(wr.final_samples));
    d.frames++;
    return out;
}

}  // namespace

// ---- savestates: every field, by name (a host layout is never written)
void Source::save(savestate::Writer &w) const {
    w.pod((u8)st.enabled);
    w.pod(st.sync_count);
    w.pod(st.gain);
    w.pod(st.gain_ramp_start);
    w.pod(st.gain_ramp);
    w.vec(st.queue);
    w.pod(st.channels);
    w.pod(st.format);
    w.pod((u8)st.have_buffer);
    w.pod(st.pos);
    w.pod(st.cur_paddr);
    w.pod(st.cur_length);
    w.pod(st.cur_channels);
    w.pod(st.cur_format);
    w.pod((u8)st.cur_looping);
    w.vec(st.decoded);
    w.pod(st.adpcm_decoded);
    w.pod((u8)st.buffer_update);
    w.pod((u8)st.reported_update);
    w.pod(st.last_buffer_id);
    w.pod(st.current_buffer_id);
    w.pod(st.adpcm_coeffs);
    w.pod(st.adpcm);
    w.pod(st.rate);
    w.pod(st.interp);
    w.pod(st.interp_state);
    w.pod(st.filters);
    w.pod(frame);
}

void Source::load(savestate::Reader &r) {
    st = {};
    st.enabled = r.get<u8>();
    r.pod(st.sync_count);
    r.pod(st.gain);
    r.pod(st.gain_ramp_start);
    r.pod(st.gain_ramp);
    r.vec(st.queue);
    r.pod(st.channels);
    r.pod(st.format);
    st.have_buffer = r.get<u8>();
    r.pod(st.pos);
    r.pod(st.cur_paddr);
    r.pod(st.cur_length);
    r.pod(st.cur_channels);
    r.pod(st.cur_format);
    st.cur_looping = r.get<u8>();
    r.vec(st.decoded);
    r.pod(st.adpcm_decoded);
    st.buffer_update = r.get<u8>();
    st.reported_update = r.get<u8>();
    r.pod(st.last_buffer_id);
    r.pod(st.current_buffer_id);
    r.pod(st.adpcm_coeffs);
    r.pod(st.adpcm);
    r.pod(st.rate);
    r.pod(st.interp);
    r.pod(st.interp_state);
    r.pod(st.filters);
    r.pod(frame);
}

void Mixer::save(savestate::Writer &w) const {
    w.pod(st.volume);
    w.pod(st.aux_enable);
    w.pod(st.mix);
    for (const Delay &d : st.delay) {
        w.pod((u8)d.enabled);
        w.pod(d.g);
        w.pod(d.a);
        w.pod(d.b);
        for (auto &l : d.line) w.vec(l);
        w.pod(d.last);
        w.pod((u64)d.pos);
    }
    w.pod(st.output_format);
    w.pod(frame);
}

void Mixer::load(savestate::Reader &r) {
    st = {};
    r.pod(st.volume);
    r.pod(st.aux_enable);
    r.pod(st.mix);
    for (Delay &d : st.delay) {
        d.enabled = r.get<u8>();
        r.pod(d.g);
        r.pod(d.a);
        r.pod(d.b);
        for (auto &l : d.line) r.vec(l);
        r.pod(d.last);
        d.pos = (size_t)r.get<u64>();
    }
    r.pod(st.output_format);
    r.pod(frame);
}

namespace {
void state_save(savestate::Writer &w) {
    Dsp &d = dsp();
    std::lock_guard lk(d.lock);
    w.pod((u8)d.power);
    for (auto &p : d.pipes) w.vec(p);
    for (auto &s : d.sources) s.save(w);
    d.mixer.save(w);
    w.vec(d.backup_ram);
    for (auto &s : d.backup_sources) s.save(w);
    d.backup_mixer.save(w);
    w.pod(d.frames);
    w.pod((u8)d.have_counter);
    w.pod(d.last_counter);
}

void state_load(savestate::Reader &r) {
    Dsp &d = dsp();
    std::lock_guard lk(d.lock);
    if (r.at_end()) {  // (a state without it: the DSP as at power-on)
        d.power = Power::Off;
        return;
    }
    d.power = (Power)r.get<u8>();
    for (auto &p : d.pipes) r.vec(p);
    for (auto &s : d.sources) s.load(r);
    d.mixer.load(r);
    r.vec(d.backup_ram);
    for (auto &s : d.backup_sources) s.load(r);
    d.backup_mixer.load(r);
    r.pod(d.frames);
    d.have_counter = r.get<u8>();
    r.pod(d.last_counter);
}
}  // namespace

}  // namespace audio::hle

namespace audio {
using namespace hle;

bool pipe_write(u32 pipe, const u8 *data, u32 size) {
    Dsp &d = dsp();
    std::lock_guard lk(d.lock);
    if (pipe == kBinaryPipe) {
        std::vector<u8> answer;
        if (!aac_request(data, size, answer)) {
            return false;
        }
        d.pipes[kBinaryPipe].insert(d.pipes[kBinaryPipe].end(), answer.begin(), answer.end());
        return true;
    }
    if (pipe != kAudioPipe) {
        LOG("dsp: write of %u bytes to unsupported pipe %u ignored\n", size, pipe);
        return false;
    }
    if (size != 4) {
        LOG("dsp: unexpected audio pipe write of %u bytes\n", size);
        return false;
    }
    switch (data[0]) {
    case 0:  // initialize
        VLOG("dsp: initialize\n");
        initialize(d);
        write_struct_addresses(d);
        d.power = Power::On;
        break;
    case 1:  // shutdown
        VLOG("dsp: shutdown\n");
        d.power = Power::Off;
        break;
    case 2:  // wakeup
        VLOG("dsp: wakeup\n");
        wakeup(d);
        write_struct_addresses(d);
        d.power = Power::On;
        break;
    case 3:  // sleep
        VLOG("dsp: sleep\n");
        sleep(d);
        write_struct_addresses(d);
        d.power = Power::Sleeping;
        break;
    default:
        LOG("dsp: unknown state change %u\n", data[0]);
        d.power = Power::Off;
        break;
    }
    return true;
}

std::vector<u8> pipe_read(u32 pipe, u32 size) {
    Dsp &d = dsp();
    std::lock_guard lk(d.lock);
    if (pipe >= kNumPipes) return {};
    auto &p = d.pipes[pipe];
    size = std::min<u32>({size, (u32)p.size(), 0xFFFFu});
    std::vector<u8> out(p.begin(), p.begin() + size);
    p.erase(p.begin(), p.begin() + size);
    return out;
}

u32 pipe_readable(u32 pipe) {
    Dsp &d = dsp();
    std::lock_guard lk(d.lock);
    return pipe < kNumPipes ? (u32)d.pipes[pipe].size() : 0;
}

u16 recv_data(u32 /*reg*/) {
    Dsp &d = dsp();
    std::lock_guard lk(d.lock);
    return d.power == Power::On ? 0 : 1;
}

void register_state() { savestate::register_part("DSPA", hle::state_save, hle::state_load); }

bool tick() {
    Dsp &d = dsp();
    StereoFrame out;
    {
        std::lock_guard lk(d.lock);
        if (d.power != Power::On) return false;
        out = generate_frame(d);
    }
    host_output(out.data(), out.size());
    return true;
}

}  // namespace audio
