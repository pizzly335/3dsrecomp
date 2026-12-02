// Logging, guest memory reservation, and the address -> recompiled function dispatcher.
#include <sys/mman.h>
#include <unistd.h>

#include <dlfcn.h>
#include "platform.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>

#include "kernel.h"
#include "loader.h"
#include "rt.h"

u8 *g_mem;
int g_verbose;
static std::mutex log_mutex;
static FILE *log_file;
void (*g_fatal_hook)(const char *msg);
void watch_report();

u64 g_frame;

void rt_log_open(const std::string &path) {
    std::lock_guard<std::mutex> lk(log_mutex);
    rename(path.c_str(), (path + ".prev").c_str());
    log_file = fopen(path.c_str(), "w");
}

void rt_log(const char *fmt, ...) {
    std::lock_guard<std::mutex> lk(log_mutex);
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    fprintf(stderr, "%6llu %s", (unsigned long long)g_frame, msg);
    fflush(stderr);
    if (log_file) {
        fprintf(log_file, "%6llu %s", (unsigned long long)g_frame, msg);
        fflush(log_file);
    }
}

#ifdef RECOMP_PGO_GENERATE
extern "C" int __llvm_profile_write_file(void);
#endif
void rt_exit(int code) {
#ifdef RECOMP_PGO_GENERATE
    __llvm_profile_write_file();  // (_exit skips the exit handler that writes it)
#endif
    _exit(code);
}

void rt_fatal(const char *fmt, ...) {
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    {
        std::lock_guard<std::mutex> lk(log_mutex);
        fprintf(stderr, "FATAL: %s", msg);
        fflush(stderr);
        if (log_file) {
            fprintf(log_file, "%6llu FATAL: %s", (unsigned long long)g_frame, msg);
            fflush(log_file);
        }
    }
    watch_report();  // (RECOMP_WATCH) who touched the watched page before the failure
    if (g_fatal_hook) g_fatal_hook(msg);
    _exit(1);
}

std::string read_cstr(u32 a, size_t max) {
    std::string s;
    for (size_t i = 0; i < max; i++) {
        char ch = (char)g_mem[a + i];
        if (!ch) break;
        s += ch;
    }
    return s;
}

namespace mem {
static u32 hle_next = HLE_BASE;

void init() {
    // 4 GiB for the guest address space plus a guard so unaligned accesses at the top stay mapped
    size_t size = (1ull << 32) + 0x10000;
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED)
        FATAL(TARGET_OS_IOS ? "cannot reserve guest memory (an iPhone or iPad needs the app signed with the Extended "
                              "Virtual Addressing capability)\n"
                            : "cannot reserve guest memory\n");
    g_mem = (u8 *)p;
}

u32 paddr_to_vaddr(u32 pa) {
    if (pa >= FCRAM_PADDR && pa < FCRAM_PADDR + LINEAR_SIZE) return pa - FCRAM_PADDR + LINEAR_BASE;
    if (pa >= VRAM_PADDR && pa < VRAM_PADDR + VRAM_SIZE) return pa - VRAM_PADDR + VRAM_BASE;
    if (pa >= DSP_PADDR && pa < DSP_PADDR + DSP_SIZE) return pa - DSP_PADDR + DSP_BASE;
    return 0;
}

u8 *paddr_ptr(u32 pa) {
    u32 va = paddr_to_vaddr(pa);
    return va ? g_mem + va : nullptr;
}

u32 vaddr_to_paddr(u32 va) {
    if (va >= LINEAR_BASE && va < LINEAR_BASE + LINEAR_SIZE) return va - LINEAR_BASE + FCRAM_PADDR;
    if (va >= VRAM_BASE && va < VRAM_BASE + VRAM_SIZE) return va - VRAM_BASE + VRAM_PADDR;
    if (va >= DSP_BASE && va < DSP_BASE + DSP_SIZE) return va - DSP_BASE + DSP_PADDR;
    return 0;
}

u32 hle_alloc(u32 size, u32 align) {
    u32 a = (hle_next + align - 1) & ~(align - 1);
    hle_next = a + ((size + 0xFFF) & ~0xFFFu);
    if (hle_next > HLE_BASE + HLE_SIZE) FATAL("HLE memory exhausted\n");
    memset(g_mem + a, 0, size);
    return a;
}

u32 hle_top() { return hle_next; }
void set_hle_top(u32 top) { hle_next = top; }
}  // namespace mem

// ---------------------------------------------------------------- dispatch
#ifdef RECOMP_MODULES  // several games in one app: the chosen game's module gives its table (set_game_code)
static const GuestEntry *guest_entries;
static u32 guest_entry_count;
void set_game_code(const GuestEntry *entries, u32 count) {
    guest_entries = entries;
    guest_entry_count = count;
}
#else
extern "C" const GuestEntry guest_entries[];
extern "C" const u32 guest_entry_count;
#endif

const GuestEntry *dispatch_lookup(u32 addr) {
    u32 lo = 0, hi = guest_entry_count;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (guest_entries[mid].addr < addr) lo = mid + 1;
        else hi = mid;
    }
    if (lo < guest_entry_count && guest_entries[lo].addr == addr) return &guest_entries[lo];
    return nullptr;
}

u32 function_start(u32 addr) {  // (entries are sorted; a function's own start has entry 0)
    u32 lo = 0, hi = guest_entry_count;
    while (lo < hi) {
        u32 mid = (lo + hi) / 2;
        if (guest_entries[mid].addr <= addr) lo = mid + 1;
        else hi = mid;
    }
    while (lo > 0 && guest_entries[lo - 1].entry != 0) lo--;
    return lo > 0 ? guest_entries[lo - 1].addr & ~1u : 0;
}

// The entries of the addresses last dispatched to, by address (one table for all threads: a slot is one pointer,
// and an entry says which address it is for). Hooked addresses are never in it, so rt_dispatch's fast path need not
// look at the hooks.
constexpr u32 kDispatchCacheSize = 1 << 16;
static std::atomic<const GuestEntry *> dcache[kDispatchCacheSize];
static std::atomic<const GuestEntry *> &dcache_slot(u32 addr) { return dcache[(addr >> 1) & (kDispatchCacheSize - 1)]; }

static const GuestEntry *lazy_lookup(u32 addr);
static bool hooked(u32 addr);

static const GuestEntry *lookup_cached(u32 addr) {
    auto &slot = dcache_slot(addr);
    const GuestEntry *e = slot.load(std::memory_order_relaxed);
    if (e && e->addr == addr) return e;
    static u32 pretend_missing = getenv("RECOMP_TEST_LAZY") ? (u32)strtoul(getenv("RECOMP_TEST_LAZY"), nullptr, 16) : 0;
    e = addr == pretend_missing ? nullptr : dispatch_lookup(addr);
    if (!e && !(addr & 1) && addr != pretend_missing) e = dispatch_lookup(addr | 1);  // a Thumb target reached without bit 0
    if (!e) e = lazy_lookup(addr);
    if (e) {
        slot = e;
        if (hooked(addr)) slot = nullptr;  // (after the store: a hook added meanwhile clears the slot itself, see there)
    }
    return e;
}

// ---- lazy recompilation: code the static analysis missed is recompiled into a dylib on first use
static std::mutex lazy_m;
static std::map<u32, GuestEntry> lazy_map;

static const GuestEntry *lazy_lookup(u32 addr) {
    std::lock_guard<std::mutex> lk(lazy_m);
    auto it = lazy_map.find(addr);
    return it == lazy_map.end() ? nullptr : &it->second;
}

static bool lazy_compile(u32 addr) {
#if defined(RECOMP_SOURCE_DIR) && !TARGET_OS_IOS && !defined(RECOMP_MODULES)  // (iOS has no compiler to run)
    std::string root = RECOMP_SOURCE_DIR;
    std::string game = RECOMP_GAME;
    char gamedir[4096];
    if (!realpath(g_game.dir.c_str(), gamedir)) return false;
    char base[256];
    snprintf(base, sizeof base, "%s/build/lazy/lazy_%08x", root.c_str(), addr);
    char hexaddr[16];
    snprintf(hexaddr, sizeof hexaddr, "%x", addr);
    std::string cmd = "mkdir -p '" + root + "/build/lazy' && cd '" + root + "' && $( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 ) -m tools.recomp.gen '" +
                      gamedir + "' generated/" + game + " --lazy " + hexaddr + " --lazy-out " + base +
                      ".c > /dev/null && clang -O1 -w -ffp-contract=off -fno-strict-aliasing -shared -fPIC " +
                      (TARGET_OS_OSX ? "-undefined dynamic_lookup " : "") + "-Iruntime -Igenerated/" + game + " " + base +
                      ".c -o " + base + platform::module_suffix();
    LOG("[lazy] recompiling missing code at %08x\n", addr);
    if (system(cmd.c_str()) != 0) return false;
    void *h = dlopen((std::string(base) + platform::module_suffix()).c_str(), RTLD_NOW);
    if (!h) {
        LOG("[lazy] dlopen: %s\n", dlerror());
        return false;
    }
    auto ents = (const GuestEntry *)dlsym(h, "guest_lazy_entries");
    auto count = (const u32 *)dlsym(h, "guest_lazy_count");
    if (!ents || !count) return false;
    std::lock_guard<std::mutex> lk(lazy_m);
    for (u32 i = 0; i < *count; i++) lazy_map[ents[i].addr] = ents[i];
    return true;
#else
    (void)addr;
    return false;
#endif
}

static const GuestEntry *dispatch_miss(CPU *c) {
    u32 addr = c->pc;
    if (auto e = lazy_lookup(addr)) return e;
    FILE *f = fopen((g_save_base + "/missing_functions.txt").c_str(), "a");
    if (f) {
        fprintf(f, "0x%08x\n", addr);
        fclose(f);
    }
    LOG("[lazy] no code at %08x (lr=%08x)\n", addr, c->r[14]);
    if (addr < mem::CODE_BASE)  // a null (or near-null) function pointer: nothing to recompile
        FATAL("jump to %08x (lr=%08x sp=%08x r0=%08x r1=%08x r2=%08x r3=%08x r4=%08x)\n", addr, c->r[14], c->r[13],
              c->r[0], c->r[1], c->r[2], c->r[3], c->r[4]);
    if (lazy_compile(addr) || ((addr & 1) && lazy_compile(addr & ~1u))) {
        if (auto e = lazy_lookup(addr)) return e;
    }
    FATAL("no recompiled code at 0x%08x (lr=%08x sp=%08x r0=%08x); added to %s/missing_functions.txt\n", addr,
          c->r[14], c->r[13], c->r[0], g_save_base.c_str());
}

static int trace_left = -1;
static void trace(CPU *c, const char *why) {
    if (trace_left < 0) {
        const char *t = getenv("RECOMP_TRACE");
        trace_left = t ? atoi(t) : 0;
    }
    if (trace_left > 0) {
        trace_left--;
        LOG("[trace] %s %08x r0=%08x r1=%08x r4=%08x r5=%08x sp=%08x lr=%08x\n", why, c->pc, c->r[0], c->r[1], c->r[4],
            c->r[5], c->r[13], c->r[14]);
    }
}

constexpr int kHooks = 4;
static struct {
    u32 addr;
    void (*fn)(CPU *);
} hooks[kHooks];
static std::atomic<int> hook_count;
constexpr u32 CALL_RETURN = 0xFFFF0004u;  // where rt_guest_call's function returns to

static bool hooked(u32 addr) {
    for (int i = 0, n = hook_count; i < n; i++)
        if (hooks[i].addr == addr) return true;
    return false;
}

void rt_add_dispatch_hook(u32 addr, void (*hook)(CPU *c)) {
    const int n = hook_count;
    if (n == kHooks) FATAL("more than %d dispatch hooks\n", kHooks);
    hooks[n] = {addr, hook};
    hook_count = n + 1;  // (published once the entry is in)
    dcache_slot(addr) = nullptr;  // dispatches to it take the slow path from now on
    rt_dispatch_gen++;            // and so do the indirect calls and jumps that kept it in their caches
}

static thread_local int host_call_depth;
int rt_host_call_depth() { return host_call_depth; }

u32 rt_guest_call(CPU *c, u32 fn, u32 a0, u32 a1, u32 a2, u32 a3) {
    struct Depth {
        Depth() { host_call_depth++; }
        ~Depth() { host_call_depth--; }
    } depth;
    const CPU saved = *c;
    c->r[0] = a0, c->r[1] = a1, c->r[2] = a2, c->r[3] = a3;
    c->r[14] = CALL_RETURN;
    c->pc = fn;
    while (c->pc != CALL_RETURN) {
        const GuestEntry *e = lookup_cached(c->pc);
        if (!e) e = dispatch_miss(c);
        e->fn(c, e->entry);
    }
    const u32 r = c->r[0];
    *c = saved;
    return r;
}

// everything but a cached target without tracing (rt_dispatch's fast path)
__attribute__((noinline, cold)) static void dispatch_slow(CPU *c) {
    trace(c, "dispatch");
    const u32 pc = c->pc;
    for (int i = 0, n = hook_count; i < n; i++) {
        if (pc != hooks[i].addr) continue;
        hooks[i].fn(c);
        if (c->pc != pc) return;  // (the hook made the call return: pc is lr, where the caller goes on)
    }
    if (__builtin_expect(c->pc == CALL_RETURN, 0)) return;  // (an indirect return from rt_guest_call's function)
    const GuestEntry *e = lookup_cached(c->pc);
    if (__builtin_expect(!e, 0)) {
        if (c->pc == EXIT_MAGIC) return;
        e = dispatch_miss(c);
    }
    e->fn(c, e->entry);
}

// Indirect branches and returns of the recompiled code: the target's function from the cache, entered with a tail
// call (no frame of its own: CALL_RETURN, EXIT_MAGIC and hooked addresses are never cached, so they take the slow
// path)
extern "C" void rt_dispatch(CPU *c, u32) {
    const u32 pc = c->pc;
    const GuestEntry *e = dcache_slot(pc).load(std::memory_order_relaxed);
    if (__builtin_expect(e && e->addr == pc && trace_left == 0, 1)) {
#if defined(__clang__)
        [[clang::musttail]]
#endif
        return e->fn(c, e->entry);
    }
    dispatch_slow(c);
}

// An indirect call or jump of the recompiled code whose own cache (cpu.h: GuestIC, rt_ic) did not hold its target:
// the target from the dispatch cache, then kept in the site's cache, unless it has to take rt_dispatch's slow path
// each time (hooked, tracing, the special addresses)
extern "C" {
GuestIC *rt_ic;
u32 rt_dispatch_gen = 1;
}
extern "C" void rt_dispatch_ic(CPU *c, u32) {
    const u32 pc = c->pc;
    if (trace_left == 0 && pc != CALL_RETURN && pc != EXIT_MAGIC && !hooked(pc)) {
        if (const GuestEntry *e = lookup_cached(pc)) {
            GuestIC *ic = rt_ic;
            ic->fn = e->fn;
            ic->entry = e->entry;
            ic->addr = pc;
            ic->gen = rt_dispatch_gen;
#if defined(__clang__)
            [[clang::musttail]]
#endif
            return e->fn(c, e->entry);
        }
    }
#if defined(__clang__)
    [[clang::musttail]]
#endif
    return rt_dispatch(c, 0);
}

void run_guest(CPU *c) {
    while (c->pc != EXIT_MAGIC) {
        trace(c, "top");
        const GuestEntry *e = lookup_cached(c->pc);
        if (!e) e = dispatch_miss(c);
        e->fn(c, e->entry);
    }
}

extern "C" void rt_undefined(CPU *c, u32 addr, u32 word) {
    FATAL("undefined instruction %08x at %08x (lr=%08x)\n", word, addr, c->r[14]);
}
