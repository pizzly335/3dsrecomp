// Kernel objects, scheduler and SVCs.
#include "kernel.h"

#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <set>

#include "loader.h"
#include "platform.h"
#include "savestate.h"
#include "service.h"

namespace kernel {

std::mutex kmutex;
static std::map<Handle, ObjPtr> handles;
static Handle next_handle = 0x00010001;
static std::vector<std::shared_ptr<Thread>> threads;
static Thread *running = nullptr;
static u64 ready_counter = 1;
static u32 next_thread_id = 1;
static std::set<u32> tls_used;
static u64 boot_ns;
static std::shared_ptr<Process> self_process = std::make_shared<Process>();
static std::shared_ptr<ResLimit> self_reslimit = std::make_shared<ResLimit>();
u32 heap_size, linear_used;

// The application memory a process uses (its resource limit's commit): the program's pages and main stack, then
// what it allocated. Games size their heap from what is left of the 64 MiB (Picross 3D: Round 2 takes all of it,
// and needs every page the program does not use).
static u32 pages(u32 size) { return (size + 0xFFF) & ~0xFFFu; }
// a kernel object's name for the logs: its kind and the guest code that made it (the creating call's return address)
static std::string made_at(const char *kind, const CPU *c) {
    char name[32];
    snprintf(name, sizeof name, "%s@%08x", kind, c->r[14]);
    return name;
}
static u32 memory_used() {
    return pages(g_game.text_size) + pages(g_game.ro_size) + pages(g_game.data_size + g_game.bss_size) +
           pages(g_game.stack_size) + heap_size + linear_used;
}
static thread_local Thread *tls_thread;
static void flush_deferred();

// ---------------------------------------------------------------- handles
Handle add_handle(ObjPtr o) {
    Handle h = next_handle++;
    handles[h] = std::move(o);
    return h;
}

ObjPtr get_object(Handle h) {
    if (h == CURRENT_THREAD) {
        Thread *t = current_thread();
        return t ? t->shared_from_this() : nullptr;
    }
    if (h == CURRENT_PROCESS) return self_process;
    auto it = handles.find(h);
    return it == handles.end() ? nullptr : it->second;
}

bool close_handle(Handle h) { return handles.erase(h) > 0; }

Thread *current_thread() { return tls_thread; }

std::shared_ptr<Event> make_event(ResetType rt, const char *name) {
    auto e = std::make_shared<Event>();
    e->reset = rt;
    e->name = name;
    return e;
}

// ---------------------------------------------------------------- time
u64 real_ns() {
    return (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The guest clock (timers, timeouts, the system tick): real time scaled by the game speed, so at any speed the
// game sees as much time pass per VBlank as on the 3DS
static std::mutex clock_m;
static u64 clock_vbase, clock_rbase;  // guest and real time at the last speed change
static u32 clock_pct = 100;

bool deterministic() {
    static const bool on = getenv("RECOMP_DETERMINISTIC") && atoi(getenv("RECOMP_DETERMINISTIC")) != 0;
    return on;
}
constexpr u64 kDetStartNs = 1000000000;  // (the virtual clock's start: a second after power-on)
static std::atomic<u64> vclock{kDetStartNs};

u64 now_ns() {
    if (deterministic()) return vclock.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(clock_m);
    const u64 r = real_ns();
    if (!clock_rbase) clock_vbase = clock_rbase = r;
    return clock_vbase + (r - clock_rbase) * clock_pct / 100;
}

static u64 to_real(u64 guest_ns) {
    std::lock_guard<std::mutex> lk(clock_m);
    return guest_ns * 100 / clock_pct;
}


u64 system_tick() {
    u64 ns = now_ns() - boot_ns;
    // 268111856 Hz
    return (u64)((__uint128_t)ns * 268111856u / 1000000000u);
}

// timeouts run on a host thread
struct TimeoutQueue {
    std::multimap<u64, std::function<void()>> q;
    std::condition_variable cv;
    std::thread th;
};
static TimeoutQueue tq;

void set_clock_speed(u32 pct) {
    if (deterministic()) return;  // (virtual time does not follow the host's)
    const u64 v = now_ns();
    {
        std::lock_guard<std::mutex> lk(clock_m);
        if (pct == clock_pct || !pct) return;
        clock_vbase = v;
        clock_rbase = real_ns();
        clock_pct = pct;
    }
    tq.cv.notify_one();  // pending timeouts now fall due at another real time
}

void add_timeout(u64 deadline, std::function<void()> fn) {
    // (the thread waits for the earliest deadline: a later one changes nothing for it)
    const bool earliest = tq.q.empty() || deadline < tq.q.begin()->first;
    tq.q.emplace(deadline, std::move(fn));
    if (earliest) tq.cv.notify_one();
}

static void timeout_thread() {
    platform::set_thread_name("timeouts");
    Lock lk(kmutex);
    for (;;) {
        if (tq.q.empty()) {
            tq.cv.wait(lk);
            continue;
        }
        u64 t = tq.q.begin()->first;
        u64 n = now_ns();
        if (t > n) {
            tq.cv.wait_for(lk, std::chrono::nanoseconds(to_real(t - n)));
            continue;
        }
        auto fn = std::move(tq.q.begin()->second);
        tq.q.erase(tq.q.begin());
        fn();
        schedule_async();
    }
}

// ---------------------------------------------------------------- deterministic mode
// The events of virtual time: the timeouts (tq.q) and the host's periodic work. They run with the kernel lock held
// and no guest code executing: from the running thread at a backward branch (rt_preempt, every
// kDetBranchesPerStep), or from a thread that blocks with no other ready (the clock jumps to the next event).
constexpr u64 kDetNsPerBranch = 2;       // virtual time a backward branch of guest code takes
// and an SVC (a 3DS kernel call takes about that long): a thread polling the clock with SVCs between backward
// branches sees it go on (Star Fox 64 3D's fiber scheduler waits for a time with GetSystemTick and a mutex)
constexpr u64 kDetNsPerSvc = 1000;
constexpr u32 kDetBranchesPerStep = 1024;
struct DetPeriodic {
    u64 next, period;
    void (*fn)();
};
static DetPeriodic det_periodic[3];
static bool det_in_event;  // (lock held) an event runs: schedule_async leaves the choice of a thread to the caller

void det_set_hooks(const DetHooks &h) {
    // VBlank 59.83 Hz, input 234 Hz, audio frames of 160 samples at 32728 Hz
    det_periodic[0] = {kDetStartNs + 16715000, 16715000, h.vblank};
    det_periodic[1] = {kDetStartNs + 1000000000ull / 234, 1000000000ull / 234, h.hid};
    det_periodic[2] = {kDetStartNs + 1000000000ull * 160 / 32728, 1000000000ull * 160 / 32728, h.dsp};
}

// (lock held) runs the earliest event if it is due by `limit`; false if none is
static bool det_run_next(u64 limit, Lock &lk) {
    u64 t = tq.q.empty() ? UINT64_MAX : tq.q.begin()->first;
    int which = tq.q.empty() ? -1 : 3;
    for (int i = 0; i < 3; i++)
        if (det_periodic[i].fn && det_periodic[i].next < t) t = det_periodic[i].next, which = i;
    if (which < 0 || t > limit) return false;
    if (t > vclock) vclock = t;
    det_in_event = true;
    if (which == 3) {
        auto fn = std::move(tq.q.begin()->second);
        tq.q.erase(tq.q.begin());
        fn();
    } else {
        DetPeriodic &p = det_periodic[which];
        p.next += p.period;
        lk.unlock();  // (the hooks take the lock themselves; no guest code runs meanwhile)
        p.fn();
        lk.lock();
    }
    det_in_event = false;
    return true;
}

// ---------------------------------------------------------------- scheduling
static std::atomic<bool> hold_on;  // (savestates: state_hold)

static Thread *best_ready() {
    Thread *best = nullptr;
    for (auto &t : threads) {
        if (t->status != TStatus::Ready || (t->held && hold_on)) continue;
        if (!best || t->priority < best->priority ||
            (t->priority == best->priority && t->ready_seq < best->ready_seq))
            best = t.get();
    }
    return best;
}

// RECOMP_SCHEDLOG=all (or a thread id): a timeline of the scheduler in the log ([sched] lines): threads made and
// ended, each wait (on what, called from where) and each wake-up, with the frame number every log line has
static int schedlog_thread() {
    static const int v = [] {
        const char *e = getenv("RECOMP_SCHEDLOG");
        return !e ? -1 : strcmp(e, "all") == 0 || !*e ? 0 : atoi(e);
    }();
    return v;
}
static bool schedlog(const Thread *t) {
    const int v = schedlog_thread();
    return v == 0 || (v > 0 && t && t->id == (u32)v);
}

static void make_ready(Thread *t, bool front = false) {
    if (schedlog(t) && t->status != TStatus::Ready && t->status != TStatus::Running) {
        static const char *was[] = {"ready", "running", "a wait", "a sleep", "an arbiter", "dormant", "dead"};
        LOG("[sched] thread %u wakes from %s\n", t->id, was[(int)t->status]);
    }
    t->status = TStatus::Ready;
    t->ready_seq = front ? 0 : ready_counter++;
}

// Gives the CPU to the best ready thread and, if that is not `cur`, waits until `cur` runs again.
static void switch_from(Thread *cur, Lock &lk) {
    flush_deferred();
    Thread *next = best_ready();
    if (deterministic() && !next) {
        // every thread waits: virtual time jumps to the next event until one is ready
        running = nullptr;
        while (!(next = best_ready()) && det_run_next(UINT64_MAX, lk)) flush_deferred();
    }
    running = next;
    if (next) {
        next->status = TStatus::Running;
        if (next != cur) next->cv.notify_one();
    }
    if (next == cur) return;
    cur->cv.wait(lk, [&] { return running == cur || cur->doomed; });
    if (cur->doomed) {  // (a savestate was loaded: this thread's place went to a new one)
        lk.unlock();
        pthread_exit(nullptr);
    }
}

void resume_thread(Thread *t) {
    if (t->status == TStatus::Dead || t->status == TStatus::Ready || t->status == TStatus::Running) return;
    for (auto &o : t->wait_objs) o->remove_waiter(t);
    t->wait_objs.clear();
    t->wait_gen++;
    t->deadline = 0;
    make_ready(t);
}

// Host-side updates of guest shared memory that guest code modifies with read-modify-write sequences (e.g. the
// GSP interrupt queue) must not interleave with guest code. Only the `running` thread executes guest code, and
// while the kernel lock is held it can only be doing so outside an SVC: such updates are deferred until it
// enters its next SVC (or blocks).
static std::vector<std::function<void()>> deferred_work;

void run_when_quiescent(std::function<void()> fn) {
    if (!running) fn();
    else {
        deferred_work.push_back(std::move(fn));
        rt_preempt_flag = 1;  // (a guest loop may be polling what fn updates)
    }
}

static void flush_deferred() {
    while (!deferred_work.empty()) {
        auto d = std::move(deferred_work);
        deferred_work.clear();
        for (auto &f : d) f();
    }
}

void schedule_async() {
    if (det_in_event) return;  // (the event's caller picks the thread to run)
    if (running) {
        // the running thread keeps the CPU until its next SVC unless it is told to give way
        Thread *best = best_ready();
        if (best && best->priority < running->priority) rt_preempt_flag = 1;
        return;
    }
    flush_deferred();
    Thread *next = best_ready();
    if (!next) return;
    running = next;
    next->status = TStatus::Running;
    next->cv.notify_one();
}

void reschedule(Lock &lk) {
    Thread *cur = current_thread();
    Thread *best = best_ready();
    if (!best || best->priority >= cur->priority) return;
    make_ready(cur, true);
    switch_from(cur, lk);
}

void block_current(Lock &lk) {
    Thread *cur = current_thread();
    switch_from(cur, lk);
}

static void yield_current(Lock &lk) {
    Thread *cur = current_thread();
    make_ready(cur);
    switch_from(cur, lk);
}

// (lock held) the waiting thread t (its status set) wakes at deadline if it still waits then: a sleep ends, a wait
// times out (RES_TIMEOUT). Kept in the thread too, so a savestate can arm it again.
static void arm_wait_timeout(Thread *t, u64 deadline) {
    t->deadline = deadline;
    const u64 gen = t->wait_gen;
    const TStatus st = t->status;
    add_timeout(deadline, [t, gen, st] {
        if (t->wait_gen != gen || t->status != st) return;
        t->deadline = 0;
        if (st != TStatus::WaitSleep) {
            t->wait_result = RES_TIMEOUT;
            t->wait_index = -1;
        }
        resume_thread(t);
    });
}

void sleep_current(u64 ns, Lock &lk) {
    Thread *t = current_thread();
    if (schedlog(t)) LOG("[sched] thread %u sleeps %llu us (lr %08x)\n", t->id, (unsigned long long)(ns / 1000), t->cpu.r[14]);
    t->status = TStatus::WaitSleep;
    arm_wait_timeout(t, now_ns() + ns);
    block_current(lk);
}

void sleep_after_reply(u64 ns, Lock &lk) {
    Thread *t = current_thread();
    const Park p = t->park;
    t->park = rt_host_call_depth() ? Park::None : Park::Svc;  // (the reply is written: only the SVC's return is left)
    sleep_current(ns, lk);
    t->park = p;
}

// ---------------------------------------------------------------- wait objects
void WaitObject::add_waiter(Thread *t) {
    if (std::find(waiters.begin(), waiters.end(), t) == waiters.end()) waiters.push_back(t);
}

void WaitObject::remove_waiter(Thread *t) { waiters.erase(std::remove(waiters.begin(), waiters.end(), t), waiters.end()); }

void WaitObject::wakeup_waiters() {
    for (;;) {
        Thread *cand = nullptr;
        for (Thread *t : waiters) {
            if (t->status != TStatus::WaitSync) continue;
            bool ok;
            if (t->wait_all) {
                ok = true;
                for (auto &o : t->wait_objs)
                    if (o->should_wait(t)) ok = false;
            } else {
                ok = !should_wait(t);
            }
            if (ok && (!cand || t->priority < cand->priority)) cand = t;
        }
        if (!cand) break;
        if (cand->wait_all) {
            for (auto &o : cand->wait_objs) o->acquire(cand);
            cand->wait_index = 0;
        } else {
            acquire(cand);
            for (size_t i = 0; i < cand->wait_objs.size(); i++)
                if (cand->wait_objs[i].get() == this) cand->wait_index = (s32)i;
        }
        cand->wait_result = RES_OK;
        resume_thread(cand);
    }
    after_wakeups();
}

void Event::signal() {
    signaled = true;
    wakeup_waiters();
}

void Mutex::acquire(Thread *t) {
    owner = t;
    lock_count++;
}

u32 Mutex::release(Thread *t) {
    if (owner != t) return 0xD8E0041F;  // not owner
    if (--lock_count == 0) {
        owner = nullptr;
        wakeup_waiters();
    }
    return RES_OK;
}

static void timer_arm(std::shared_ptr<Timer> tm, u64 at) {
    u64 gen = tm->generation;
    tm->next_fire = at;
    add_timeout(at, [tm, gen] {
        if (tm->generation != gen) return;
        tm->next_fire = 0;
        tm->fire();
        if (tm->interval > 0) timer_arm(tm, now_ns() + (u64)tm->interval);
    });
}

static void timer_schedule(std::shared_ptr<Timer> tm, s64 delay) { timer_arm(tm, now_ns() + (u64)std::max<s64>(delay, 0)); }

void Timer::fire() {
    signaled = true;
    wakeup_waiters();
}

// ---------------------------------------------------------------- threads
static u32 alloc_tls() {
    for (u32 i = 0;; i++)
        if (!tls_used.count(i)) {
            tls_used.insert(i);
            u32 a = mem::TLS_BASE + i * mem::TLS_SLOT;
            memset(gptr(a), 0, mem::TLS_SLOT);
            return a;
        }
}

static void thread_exit_locked(Thread *t, Lock &lk);
static void start_host_thread(Thread *t);

static void *thread_main(void *arg) {
    Thread *t = (Thread *)arg;
    tls_thread = t;
    char name[16];
    snprintf(name, sizeof name, "guest-%08x", t->entry);
    platform::set_thread_name(name);
    int redo = -1;
    {
        Lock lk(kmutex);
        t->cv.wait(lk, [&] { return running == t || t->doomed; });
        if (t->doomed) {
            lk.unlock();
            pthread_exit(nullptr);
        }
        // a thread a savestate put back: the end of the SVC it waited in (its results), as when the wait ended
        CPU *c = &t->cpu;
        switch (t->park) {
        case Park::WaitSync: c->r[0] = t->wait_result; break;
        case Park::WaitSyncN:
            c->r[0] = t->wait_result;
            c->r[1] = (u32)t->wait_index;
            break;
        case Park::Arb: c->r[0] = t->wait_result == RES_TIMEOUT ? RES_TIMEOUT : RES_OK; break;
        case Park::ArbSignal: c->r[0] = RES_OK; break;
        default: break;
        }
        if (t->park == Park::Redo) redo = (int)t->redo_svc;
        t->park = Park::None;
    }
    if (redo >= 0) rt_svc(&t->cpu, (u32)redo);  // (held as it entered that SVC: it makes it now)
    run_guest(&t->cpu);
    Lock lk(kmutex);
    thread_exit_locked(t, lk);
    return nullptr;
}

// the host thread that runs a guest thread (from its CPU struct, once it is chosen to run)
static void start_host_thread(Thread *t) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64 << 20);
    pthread_t pt;
    if (pthread_create(&pt, &attr, thread_main, t)) FATAL("pthread_create failed\n");
    t->host_id = platform::thread_handle(pt);
    pthread_detach(pt);
}

std::shared_ptr<Thread> create_thread(u32 entry, u32 arg, u32 stack_top, s32 prio, bool start) {
    auto t = std::make_shared<Thread>();
    t->id = next_thread_id++;
    t->priority = prio;
    t->entry = entry;
    t->tls = alloc_tls();
    t->cpu.r[0] = arg;
    t->cpu.r[13] = stack_top & ~7u;
    t->cpu.r[14] = EXIT_MAGIC;
    t->cpu.pc = entry;
    t->cpu.tls = t->tls;
    t->cpu.fpscr = 0x03C00000;  // RunFast: default NaN, flush to zero (what the SDK sets)
    t->cpu.thread = t.get();
    threads.push_back(t);
    start_host_thread(t.get());
    if (schedlog_thread() >= 0) LOG("[sched] thread %u made: entry %08x, priority %d\n", t->id, entry, prio);
    if (start) make_ready(t.get());
    return t;
}

static void thread_exit_locked(Thread *t, Lock &lk) {
    if (schedlog_thread() >= 0) LOG("[sched] thread %u ends\n", t->id);
    t->status = TStatus::Dead;
    tls_used.erase((t->tls - mem::TLS_BASE) / mem::TLS_SLOT);
    t->wakeup_waiters();
    // release mutexes it holds
    for (auto &kv : handles)
        if (auto m = std::dynamic_pointer_cast<Mutex>(kv.second))
            if (m->owner == t) {
                m->lock_count = 1;
                m->release(t);
            }
    Thread *next = best_ready();
    if (deterministic() && !next) {  // (as in switch_from: virtual time goes on until a thread is ready)
        running = nullptr;
        while (!(next = best_ready()) && det_run_next(UINT64_MAX, lk)) flush_deferred();
    }
    running = next;
    if (next) {
        next->status = TStatus::Running;
        next->cv.notify_one();
    }
    lk.unlock();
    pthread_exit(nullptr);
}

// ---------------------------------------------------------------- memory bookkeeping
struct Region {
    u32 base, size, perm, state;
};
static std::map<u32, Region> regions;  // by base

static void add_region(u32 base, u32 size, u32 perm, u32 state) { regions[base] = {base, size, perm, state}; }

static void remove_region(u32 base, u32 size) {
    // (only exact or splitting removal at region granularity)
    for (auto it = regions.begin(); it != regions.end();) {
        Region r = it->second;
        u32 rend = r.base + r.size, end = base + size;
        if (rend <= base || r.base >= end) {
            ++it;
            continue;
        }
        it = regions.erase(it);
        if (r.base < base) regions[r.base] = {r.base, base - r.base, r.perm, r.state};
        if (rend > end) regions[end] = {end, rend - end, r.perm, r.state};
    }
}

static const Region *find_region(u32 a) {
    auto it = regions.upper_bound(a);
    if (it == regions.begin()) return nullptr;
    --it;
    if (a < it->second.base + it->second.size) return &it->second;
    return nullptr;
}

bool guest_busy() {
    Lock lk(kmutex);
    return running != nullptr;
}

bool guest_readable(u32 a, u32 size) {
    if (a >= g_game.text_addr && a + size <= g_game.data_addr + g_game.data_size + g_game.bss_size) return true;
    Lock lk(kmutex);
    const Region *r = find_region(a);
    return r && (r->perm & 1) && a + size <= r->base + r->size;
}

// linear heap allocator: first fit over free ranges
static std::map<u32, u32> linear_free;  // base -> size

static u32 linear_alloc(u32 size) {
    for (auto it = linear_free.begin(); it != linear_free.end(); ++it) {
        if (it->second >= size) {
            u32 a = it->first, s = it->second;
            linear_free.erase(it);
            if (s > size) linear_free[a + size] = s - size;
            linear_used += size;
            return a;
        }
    }
    return 0;
}

u32 alloc_linear(u32 size) { return linear_alloc((size + 0xFFF) & ~0xFFFu); }

static void linear_free_range(u32 a, u32 size) {
    linear_free[a] = size;
    linear_used -= size;
    // merge neighbours
    auto it = linear_free.find(a);
    if (it != linear_free.begin()) {
        auto p = std::prev(it);
        if (p->first + p->second == it->first) {
            p->second += it->second;
            linear_free.erase(it);
            it = p;
        }
    }
    auto n = std::next(it);
    if (n != linear_free.end() && it->first + it->second == n->first) {
        it->second += n->second;
        linear_free.erase(n);
    }
}

// ---------------------------------------------------------------- SVCs
static void wait_on(Thread *t, std::vector<std::shared_ptr<WaitObject>> objs, bool all, s64 timeout, Lock &lk,
                    CPU *c, bool out_index) {
    if (schedlog(t)) {
        std::string what;
        for (auto &o : objs) what += (what.empty() ? "" : all ? " and " : " or ") + (o->name.empty() ? std::string("?") : o->name);
        LOG("[sched] thread %u waits on %s%s (lr %08x)\n", t->id, what.c_str(),
            timeout >= 0 ? (" for " + std::to_string(timeout / 1000) + " us").c_str() : "", c ? c->r[14] : 0);
    }
    t->wait_objs = std::move(objs);
    t->wait_all = all;
    t->status = TStatus::WaitSync;
    t->wait_result = RES_TIMEOUT;
    t->wait_index = -1;
    if (t->park != Park::None) t->park = out_index ? Park::WaitSyncN : Park::WaitSync;
    for (auto &o : t->wait_objs) o->add_waiter(t);
    if (timeout >= 0) arm_wait_timeout(t, now_ns() + (u64)timeout);
    block_current(lk);
    c->r[0] = t->wait_result;
    if (out_index) c->r[1] = (u32)t->wait_index;
}

static u32 svc_control_memory(CPU *c) {
    u32 op = c->r[0], addr0 = c->r[1], addr1 = c->r[2], size = c->r[3], perm = c->r[4];
    u32 kind = op & 0xFF;
    bool linear = op & 0x10000;
    size = (size + 0xFFF) & ~0xFFFu;
    VLOG("[svc] ControlMemory op=%x addr0=%08x addr1=%08x size=%x perm=%x\n", op, addr0, addr1, size, perm);
    switch (kind) {
    case 3: {  // COMMIT
        u32 a;
        if (linear) {
            a = linear_alloc(size);
            if (!a) return RES_OUT_OF_MEMORY;
        } else {
            a = addr0;
            if (a < mem::HEAP_BASE || a + size > mem::STACK_TOP - 0x04000000) {
                LOG("[svc] ControlMemory: bad heap address %08x\n", a);
                return RES_INVALID_ADDRESS;
            }
            heap_size += size;
        }
        memset(gptr(a), 0, size);
        add_region(a, size, perm, 5);
        c->r[1] = a;
        return RES_OK;
    }
    case 1: {  // FREE
        if (addr0 >= mem::LINEAR_BASE && addr0 < mem::LINEAR_BASE + mem::LINEAR_SIZE) linear_free_range(addr0, size);
        else heap_size -= std::min(heap_size, size);
        remove_region(addr0, size);
        c->r[1] = addr0;
        return RES_OK;
    }
    case 4: {  // MAP addr1 -> addr0 (alias)
        LOG("[svc] ControlMemory MAP %08x -> %08x size %x (copying, no alias)\n", addr1, addr0, size);
        memmove(gptr(addr0), gptr(addr1), size);
        add_region(addr0, size, perm, 6);
        c->r[1] = addr0;
        return RES_OK;
    }
    case 5:
        remove_region(addr0, size);
        return RES_OK;
    case 6:
        return RES_OK;
    }
    LOG("[svc] ControlMemory: unknown op %x\n", op);
    return RES_INVALID_COMBINATION;
}

static u32 svc_query_memory(CPU *c) {
    u32 a = c->r[2];
    const Region *r = find_region(a);
    if (r) {
        c->r[1] = r->base;
        c->r[2] = r->size;
        c->r[3] = r->perm;
        c->r[4] = r->state;
    } else {
        // free gap: up to the next region
        auto it = regions.upper_bound(a);
        u32 base = a & ~0xFFFu;
        u32 end = it == regions.end() ? 0x40000000u : it->first;
        c->r[1] = base;
        c->r[2] = end - base;
        c->r[3] = 0;
        c->r[4] = 0;
    }
    c->r[5] = 0;
    return RES_OK;
}

static u32 svc_arbitrate(CPU *c, Lock &lk) {
    Handle h = c->r[0];
    u32 addr = c->r[1], type = c->r[2];
    s32 value = (s32)c->r[3];
    s64 ns = (s64)((u64)c->r[4] | ((u64)c->r[5] << 32));
    auto arb = get<Arbiter>(h);
    if (!arb) return RES_INVALID_HANDLE;
    Thread *t = current_thread();
    switch (type) {
    case 0: {  // signal
        std::vector<Thread *> ws;
        for (auto &th : threads)
            if (th->status == TStatus::WaitArb && th->arb == arb.get() && th->arb_addr == addr) ws.push_back(th.get());
        std::sort(ws.begin(), ws.end(), [](Thread *a, Thread *b) {
            return a->priority != b->priority ? a->priority < b->priority : a->ready_seq < b->ready_seq;
        });
        s32 n = value < 0 ? (s32)ws.size() : std::min<s32>(value, (s32)ws.size());
        if (g_verbose >= 3) LOG("[arb] signal %08x value %d: %zu waiting, waking %d (lr %08x)\n", addr, value, ws.size(), n, c->r[14]);
        for (s32 i = 0; i < n; i++) {
            ws[i]->wait_result = RES_OK;
            resume_thread(ws[i]);
        }
        if (t->park != Park::None) t->park = Park::ArbSignal;  // (its result is set after this)
        reschedule(lk);
        return RES_OK;
    }
    case 1:
    case 2:
    case 3:
    case 4: {
        s32 mv = (s32)r32(addr);
        if (g_verbose >= 3) LOG("[arb] thread %u type %u addr %08x mem %d value %d (lr %08x)\n", t->id, type, addr, mv, value, c->r[14]);
        if (!(mv < value)) return RES_OK;
        if (type == 2 || type == 4) w32(addr, (u32)(mv - 1));
        if (schedlog(t)) LOG("[sched] thread %u waits at address %08x (value %d < %d, lr %08x)\n", t->id, addr, mv, value, c->r[14]);
        t->status = TStatus::WaitArb;
        t->arb = arb.get();
        t->arb_addr = addr;
        t->wait_result = RES_OK;
        if (t->park != Park::None) t->park = Park::Arb;
        if (type >= 3 && ns >= 0) {
            t->wait_result = RES_TIMEOUT;
            arm_wait_timeout(t, now_ns() + (u64)ns);
        }
        block_current(lk);
        return t->wait_result == RES_TIMEOUT ? RES_TIMEOUT : RES_OK;
    }
    }
    return 0xD8E093ED;
}

static std::shared_ptr<WaitObject> waitable(Handle h) {
    return std::dynamic_pointer_cast<WaitObject>(get_object(h));
}

static void svc_locked(CPU *c, u32 imm, Lock &lk) {
    Thread *t = current_thread();
    switch (imm) {
    case 0x01: c->r[0] = svc_control_memory(c); break;
    case 0x02: c->r[0] = svc_query_memory(c); break;
    case 0x03:
        LOG("[svc] ExitProcess\n");
        rt_exit(0);
    case 0x08: {  // CreateThread(prio=r0, entry=r1, arg=r2, stack=r3, core=r4)
        s32 prio = (s32)c->r[0];
        auto nt = create_thread(c->r[1], c->r[2], c->r[3], prio, true);
        VLOG("[svc] CreateThread entry=%08x arg=%08x stack=%08x prio=%d core=%d -> id %u\n", c->r[1], c->r[2],
             c->r[3], prio, (s32)c->r[4], nt->id);
        c->r[1] = add_handle(nt);
        c->r[0] = RES_OK;
        reschedule(lk);
        break;
    }
    case 0x09:
        VLOG("[svc] ExitThread %u\n", t->id);
        thread_exit_locked(t, lk);
        break;
    case 0x0A: {  // SleepThread
        s64 ns = (s64)((u64)c->r[0] | ((u64)c->r[1] << 32));
        if (ns <= 0) yield_current(lk);
        else sleep_current((u64)ns, lk);
        break;
    }
    case 0x0B: {
        auto th = get<Thread>(c->r[1]);
        if (!th) { c->r[0] = RES_INVALID_HANDLE; break; }
        c->r[1] = (u32)th->priority;
        c->r[0] = RES_OK;
        break;
    }
    case 0x0C: {
        auto th = get<Thread>(c->r[0]);
        if (!th) { c->r[0] = RES_INVALID_HANDLE; break; }
        th->priority = (s32)c->r[1];
        c->r[0] = RES_OK;
        reschedule(lk);
        break;
    }
    case 0x13: {  // CreateMutex(initial=r1)
        auto m = std::make_shared<Mutex>();
        m->name = made_at("mutex", c);
        if (c->r[1]) m->acquire(t);
        c->r[1] = add_handle(m);
        c->r[0] = RES_OK;
        break;
    }
    case 0x14: {
        auto m = get<Mutex>(c->r[0]);
        if (!m) { c->r[0] = RES_INVALID_HANDLE; break; }
        c->r[0] = m->release(t);
        reschedule(lk);
        break;
    }
    case 0x15: {  // CreateSemaphore(initial=r1, max=r2)
        auto s = std::make_shared<Semaphore>();
        s->name = made_at("sema", c);
        s->count = (s32)c->r[1];
        s->max = (s32)c->r[2];
        c->r[1] = add_handle(s);
        c->r[0] = RES_OK;
        break;
    }
    case 0x16: {  // ReleaseSemaphore(handle=r1, count=r2) -> r1 old count
        auto s = get<Semaphore>(c->r[1]);
        if (!s) { c->r[0] = RES_INVALID_HANDLE; break; }
        s32 old = s->count;
        if (s->count + (s32)c->r[2] > s->max) { c->r[0] = 0xD8E007FD; break; }
        s->count += (s32)c->r[2];
        s->wakeup_waiters();
        c->r[1] = (u32)old;
        c->r[0] = RES_OK;
        reschedule(lk);
        break;
    }
    case 0x17: {  // CreateEvent(reset=r1)
        auto e = make_event((ResetType)c->r[1], "guest");
        e->name = made_at("event", c);
        c->r[1] = add_handle(e);
        c->r[0] = RES_OK;
        break;
    }
    case 0x18: {
        auto e = get<Event>(c->r[0]);
        if (!e) {
            LOG("[svc] SignalEvent: bad handle %08x (lr=%08x)\n", c->r[0], c->r[14]);
            c->r[0] = RES_INVALID_HANDLE;
            break;
        }
        e->signal();
        c->r[0] = RES_OK;
        reschedule(lk);
        break;
    }
    case 0x19: {
        auto e = get<Event>(c->r[0]);
        if (!e) { c->r[0] = RES_INVALID_HANDLE; break; }
        e->clear();
        c->r[0] = RES_OK;
        break;
    }
    case 0x1A: {  // CreateTimer(reset=r1)
        auto tm = std::make_shared<Timer>();
        tm->name = made_at("timer", c);
        tm->reset = (ResetType)c->r[1];
        c->r[1] = add_handle(tm);
        c->r[0] = RES_OK;
        break;
    }
    case 0x1B: {  // SetTimer(handle=r0, interval lo=r1, initial=r2:r3, interval hi=r4)
        auto tm = get<Timer>(c->r[0]);
        if (!tm) { c->r[0] = RES_INVALID_HANDLE; break; }
        tm->initial = (s64)((u64)c->r[2] | ((u64)c->r[3] << 32));
        tm->interval = (s64)((u64)c->r[1] | ((u64)c->r[4] << 32));
        tm->generation++;
        timer_schedule(tm, tm->initial);
        c->r[0] = RES_OK;
        break;
    }
    case 0x1C: {  // CancelTimer
        auto tm = get<Timer>(c->r[0]);
        if (tm) tm->generation++, tm->next_fire = 0;
        c->r[0] = tm ? RES_OK : RES_INVALID_HANDLE;
        break;
    }
    case 0x1D: {  // ClearTimer
        auto tm = get<Timer>(c->r[0]);
        if (tm) tm->signaled = false;
        c->r[0] = tm ? RES_OK : RES_INVALID_HANDLE;
        break;
    }
    case 0x1E: {  // CreateMemoryBlock(other_perm=r0, addr=r1, size=r2, my_perm=r3)
        auto sm = std::make_shared<SharedMem>();
        sm->backing = c->r[1];
        sm->size = c->r[2];
        sm->my_perm = c->r[3];
        sm->other_perm = c->r[0];
        if (!sm->backing) {
            sm->backing = linear_alloc((sm->size + 0xFFF) & ~0xFFFu);
            memset(gptr(sm->backing), 0, sm->size);
        }
        c->r[1] = add_handle(sm);
        c->r[0] = RES_OK;
        break;
    }
    case 0x1F: {  // MapMemoryBlock(handle, addr, perm, other)
        auto sm = get<SharedMem>(c->r[0]);
        if (!sm) { c->r[0] = RES_INVALID_HANDLE; break; }
        u32 addr = c->r[1];
        VLOG("[svc] MapMemoryBlock %s at %08x (backing %08x size %x)\n", sm->name.c_str(), addr, sm->backing, sm->size);
        if (addr && sm->backing && addr != sm->backing) {
            // No aliasing: the block moves to where the game maps it.
            memmove(gptr(addr), gptr(sm->backing), sm->size);
            sm->backing = addr;
            if (sm->on_move) sm->on_move(addr);
        } else if (addr) {
            sm->backing = addr;
        }
        add_region(sm->backing, (sm->size + 0xFFF) & ~0xFFFu, c->r[2], 6);
        c->r[0] = RES_OK;
        break;
    }
    case 0x20:
        c->r[0] = RES_OK;
        break;
    case 0x21: {
        c->r[1] = add_handle(std::make_shared<Arbiter>());
        c->r[0] = RES_OK;
        break;
    }
    case 0x22: c->r[0] = svc_arbitrate(c, lk); break;
    case 0x23:
        c->r[0] = close_handle(c->r[0]) ? RES_OK : RES_INVALID_HANDLE;
        break;
    case 0x24: {  // WaitSynchronization1(handle=r0, ns=r2:r3)
        auto o = waitable(c->r[0]);
        s64 ns = (s64)((u64)c->r[2] | ((u64)c->r[3] << 32));
        if (!o) { c->r[0] = RES_INVALID_HANDLE; break; }
        if (!o->should_wait(t)) {
            o->acquire(t);
            o->after_wakeups();
            c->r[0] = RES_OK;
            break;
        }
        if (ns == 0) { c->r[0] = RES_TIMEOUT; break; }
        if (ns > 100000000) VLOG("[svc] thread %u waits on %s for %lld ms (lr %08x)\n", t->id, o->name.c_str(), (long long)(ns / 1000000), c->r[14]);
        wait_on(t, {o}, false, ns, lk, c, false);
        break;
    }
    case 0x25: {  // WaitSynchronizationN(ns lo=r0, handles=r1, count=r2, all=r3, ns hi=r4) -> r1 index
        s64 ns = (s64)((u64)c->r[0] | ((u64)c->r[4] << 32));
        u32 hp = c->r[1];
        s32 n = (s32)c->r[2];
        bool all = c->r[3] != 0;
        std::vector<std::shared_ptr<WaitObject>> objs;
        for (s32 i = 0; i < n; i++) {
            auto o = waitable(r32(hp + 4 * i));
            if (!o) {
                c->r[0] = RES_INVALID_HANDLE;
                return;
            }
            objs.push_back(o);
        }
        if (all) {
            bool ready = true;
            for (auto &o : objs)
                if (o->should_wait(t)) ready = false;
            if (ready) {
                for (auto &o : objs) o->acquire(t);
                c->r[0] = RES_OK;
                c->r[1] = 0;
                break;
            }
        } else {
            bool done = false;
            for (s32 i = 0; i < n; i++)
                if (!objs[i]->should_wait(t)) {
                    objs[i]->acquire(t);
                    objs[i]->after_wakeups();
                    c->r[0] = RES_OK;
                    c->r[1] = (u32)i;
                    done = true;
                    break;
                }
            if (done) break;
        }
        if (ns == 0 || n == 0) {
            c->r[0] = RES_TIMEOUT;
            if (n == 0 && ns != 0) {
                // waits for nothing: just sleep
                t->status = TStatus::WaitSleep;
                arm_wait_timeout(t, now_ns() + (u64)std::max<s64>(ns, 0));
                block_current(lk);
            }
            break;
        }
        if (ns > 100000000) VLOG("[svc] thread %u waits on %d objects (%s) for %lld ms (lr %08x)\n", t->id, n, objs[0]->name.c_str(), (long long)(ns / 1000000), c->r[14]);
        wait_on(t, std::move(objs), all, ns, lk, c, true);
        break;
    }
    case 0x27: {  // DuplicateHandle(r1)
        auto o = get_object(c->r[1]);
        if (!o) { c->r[0] = RES_INVALID_HANDLE; break; }
        c->r[1] = add_handle(o);
        c->r[0] = RES_OK;
        break;
    }
    case 0x28: {
        u64 tk = system_tick();
        c->r[0] = (u32)tk;
        c->r[1] = (u32)(tk >> 32);
        break;
    }
    case 0x29:  // GetHandleInfo
        c->r[1] = 0;
        c->r[2] = 0;
        c->r[0] = RES_OK;
        break;
    case 0x2A: {  // GetSystemInfo(type=r1, param=r2) -> r1:r2
        u32 type = c->r[1], param = c->r[2];
        u64 v = 0;
        if (type == 0) {  // memory usage by region
            if (param == 1) v = 0x04000000;            // application
            else if (param == 2) v = 0x00A00000;       // system
            else if (param == 3) v = 0x00200000;       // base
            else v = 0x04000000 + 0x00A00000 + 0x00200000;
        } else if (type == 2) {
            v = 0;
        } else if (type == 26) {
            v = 5;  // number of processes created by the kernel at boot
        }
        c->r[1] = (u32)v;
        c->r[2] = (u32)(v >> 32);
        c->r[0] = RES_OK;
        break;
    }
    case 0x2B: {  // GetProcessInfo(handle=r1, type=r2)
        u32 type = c->r[2];
        u64 v = 0;
        if (type == 0 || type == 2) v = memory_used();
        else if (type == 20) v = mem::FCRAM_PADDR - mem::LINEAR_BASE;  // linear address offset
        c->r[1] = (u32)v;
        c->r[2] = (u32)(v >> 32);
        c->r[0] = RES_OK;
        break;
    }
    case 0x2D: {  // ConnectToPort(name=r1)
        std::string name = read_cstr(c->r[1], 12);
        auto svc = find_port(name);
        if (!svc) {
            LOG("[svc] ConnectToPort(%s): no such port\n", name.c_str());
            c->r[0] = RES_NOT_FOUND;
            break;
        }
        c->r[1] = add_handle(make_session(svc, name));
        c->r[0] = RES_OK;
        break;
    }
    case 0x32: {  // SendSyncRequest(handle=r0)
        auto s = get<Session>(c->r[0]);
        if (!s) {
            LOG("[svc] SendSyncRequest: bad handle %08x\n", c->r[0]);
            c->r[0] = RES_INVALID_HANDLE;
            break;
        }
        c->r[0] = service_request(s, t, lk);
        reschedule(lk);
        break;
    }
    case 0x35:  // GetProcessId
        c->r[1] = 0x28;
        c->r[0] = RES_OK;
        break;
    case 0x37: {  // GetThreadId(r1)
        auto th = get<Thread>(c->r[1]);
        c->r[1] = th ? th->id : 0;
        c->r[0] = th ? RES_OK : RES_INVALID_HANDLE;
        break;
    }
    case 0x38:  // GetResourceLimit
        c->r[1] = add_handle(self_reslimit);
        c->r[0] = RES_OK;
        break;
    case 0x39:
    case 0x3A: {  // GetResourceLimit{Limit,Current}Values(values=r0, handle=r1, names=r2, count=r3)
        u32 vals = c->r[0], names = c->r[2], n = c->r[3];
        for (u32 i = 0; i < n; i++) {
            u32 name = r32(names + 4 * i);
            u64 v = 0;
            bool limit = imm == 0x39;
            switch (name) {
            case 0: v = 0x18; break;                                // priority
            case 1: v = limit ? 0x04000000 : memory_used(); break;  // commit
            case 2:  // threads (those that have not exited)
                v = limit ? 32 : std::count_if(threads.begin(), threads.end(), [](const auto &th) { return th->status != TStatus::Dead; });
                break;
            case 3: v = limit ? 32 : 8; break;
            case 4: v = limit ? 32 : 8; break;
            case 5: v = limit ? 32 : 8; break;
            case 6: v = limit ? 8 : 2; break;
            case 7: v = limit ? 16 : 4; break;
            case 8: v = limit ? 2 : 0; break;
            case 9: v = limit ? 32 : 2; break;
            case 10: v = limit ? 1000 : 0; break;
            }
            w64(vals + 8 * i, v);
        }
        c->r[0] = RES_OK;
        break;
    }
    case 0x3C: {  // Break: the game's panic (failed assertion, pure virtual call...)
        for (int i = 0; i < 16; i += 4)
            LOG("[svc] r%d-r%d: %08x %08x %08x %08x\n", i, i + 3, c->r[i], c->r[i + 1], c->r[i + 2], c->r[i + 3]);
        for (u32 a = c->r[13]; a < c->r[13] + 0x80; a += 16)
            LOG("[svc] stack %08x: %08x %08x %08x %08x\n", a, r32(a), r32(a + 4), r32(a + 8), r32(a + 12));
        FATAL("[svc] Break(%u) from thread %u, lr=%08x\n", c->r[0], t->id, c->r[14]);
    }
    case 0x3D: {
        std::string s((const char *)gptr(c->r[0]), (size_t)(s32)c->r[1]);
        LOG("[guest] %s\n", s.c_str());
        c->r[0] = RES_OK;
        break;
    }
    case 0x52:
    case 0x53:
    case 0x54:
        c->r[0] = RES_OK;
        break;
    default:
        LOG("[svc] unimplemented SVC 0x%02x (lr=%08x)\n", imm, c->r[14]);
        c->r[0] = 0xF8C007F4;
        break;
    }
}

void svc_dispatch(CPU *c, u32 imm) {
    static const int svclog = getenv("RECOMP_SVCLOG") ? atoi(getenv("RECOMP_SVCLOG")) : -1;
    if (imm == 0x28 && !rt_preempt_flag && svclog < 0 && !hold_on.load(std::memory_order_relaxed)) {
        // GetSystemTick without the kernel lock (the clock has its own; deferred work, which every other SVC runs,
        // raises rt_preempt_flag and takes the slow path). Games poll it in loops (Star Fox 64 3D's fiber scheduler
        // while its fibers wait: ~80000 calls a second): a thread asking more than a million times a second is only
        // spinning on the clock, so it gives its host core away for 30 us every 64 calls (on a 3DS that core is the
        // game's; here it is someone else's).
        const u64 tk = system_tick();
        c->r[0] = (u32)tk;
        c->r[1] = (u32)(tk >> 32);
        thread_local u64 window_start;
        thread_local u32 window_calls;
        if (++window_calls == 64) {
            const u64 now = real_ns();
            if (now - window_start < 64000) usleep(30);
            window_start = real_ns();
            window_calls = 0;
        }
        return;
    }
    Lock lk(kmutex);
    if (deterministic()) {
        vclock += kDetNsPerSvc;
        while (det_run_next(vclock, lk)) {}
    }
    flush_deferred();
    if (svclog >= 0 && (svclog == 0 || current_thread()->id == (u32)svclog))
        LOG("[svc %u] %02x lr=%08x r0=%08x r1=%08x r2=%08x r3=%08x\n", current_thread()->id, imm, c->r[14], c->r[0],
            c->r[1], c->r[2], c->r[3]);
    // (savestates) while it waits in here the thread can be restarted after the SVC, unless guest code runs for a
    // host hook: the hook's host frames would be lost
    Thread *t = current_thread();
    t->park = rt_host_call_depth() ? Park::None : Park::Svc;
    while (hold_on && t->park == Park::Svc) {  // (a savestate waits for guest code to stop: here, before the SVC)
        t->park = Park::Redo;
        t->redo_svc = imm;
        t->held = true;
        make_ready(t);
        switch_from(t, lk);
        t->held = false;
        t->park = Park::Svc;
    }
    svc_locked(c, imm, lk);
    t->park = Park::None;
}

// The guest functions (f_<address>) on a thread's host stack, innermost first: a thread that spins without SVCs
// shows only a stale pc otherwise, and a waiting one shows where it waits from.
static std::string guest_backtrace(Thread *t) {
    if (!t->host_id || platform::is_current_thread(t->host_id)) return "";
    uint64_t pcs[64];
    const int n = platform::sample_thread_pcs(t->host_id, pcs, 64);
    std::string out;
    const void *last = nullptr;
    for (int i = 0; i < n; i++) {
        Dl_info di;
        if (!dladdr((void *)(pcs[i] & 0x0000FFFFFFFFFFFFull), &di) || !di.dli_sname) continue;
        if (strncmp(di.dli_sname, "f_", 2) || di.dli_saddr == last) continue;
        last = di.dli_saddr;
        out += out.empty() ? " in " : " < ";
        out += di.dli_sname + 2;
    }
    return out;
}

// Debugging (RECOMP_MEMDUMP): the data/bss segment and every mapped region, one file each
// (<prefix>_<address>.bin), for diffing snapshots taken at different moments
void dump_memory(const char *prefix) {
    Lock lk(kmutex);
    auto put = [&](u32 base, u32 size) {
        char name[256];
        snprintf(name, sizeof name, "%s_%08x.bin", prefix, base);
        if (FILE *f = fopen(name, "wb")) {
            fwrite(gptr(base), 1, size, f);
            fclose(f);
        }
    };
    put(g_game.data_addr, g_game.data_size + g_game.bss_size);
    for (auto &[base, r] : regions)
        if (r.perm & 1) put(base, r.size);
}

void dump_threads() {
    Lock lk(kmutex);
    static const char *st[] = {"ready", "running", "wait-sync", "sleep", "wait-arb", "dormant", "dead"};
    for (auto &t : threads) {
        std::string w;
        for (auto &o : t->wait_objs) w += " " + (o->name.empty() ? std::string("?") : o->name);
        if (t->status != TStatus::Dead && t->status != TStatus::Dormant) w += guest_backtrace(t.get());
        LOG("[thread %u] prio %d %s pc=%08x lr=%08x sp=%08x arb=%08x%s\n", t->id, t->priority, st[(int)t->status],
            t->cpu.pc, t->cpu.r[14], t->cpu.r[13], t->arb_addr, w.c_str());
    }
    LOG("[threads] running %d, %zu deferred\n", running ? (int)running->id : -1, deferred_work.size());
}

// ---------------------------------------------------------------- boot
void start(const BootInfo &bi) {
    boot_ns = now_ns();
    linear_free[mem::LINEAR_BASE] = mem::LINEAR_SIZE - 0x00200000;  // (a little kept for the system)
    if (!deterministic()) {  // (deterministic mode: timeouts are events of virtual time)
        tq.th = std::thread(timeout_thread);
        tq.th.detach();
    }
    u32 stack_top = mem::STACK_TOP;
    add_region(stack_top - bi.stack_size, bi.stack_size, 3, 7);
    Lock lk(kmutex);
    if (deterministic()) rt_preempt_flag = 1;  // (every backward branch counts guest time: rt_preempt)
    auto t = create_thread(bi.entry, 0, stack_top, bi.priority, true);
    t->name = "main";
    schedule_async();
}

// ---------------------------------------------------------------- savestates (savestate.h)
// Objects are numbered in the order they are first referenced (1, 2, ...; 0: none). While a state is written the
// numbers are kept here; while one is read, the objects made for them.
static std::map<const Object *, u32> st_ids;
static std::vector<ObjPtr> st_list;  // (saving: by number - 1; loading: the objects made, by number - 1)
static std::vector<std::shared_ptr<Thread>> graveyard;  // threads replaced by a load (their host threads end)

void relocate_shared_font(u32 addr);  // (misc.cpp: the one SharedMem::on_move there is)

bool state_quiet(std::string *why) {
    if (running) {
        if (why) *why = "guest code is running";
        return false;
    }
    if (!deferred_work.empty()) {
        if (why) *why = "deferred work is pending";
        return false;
    }
    for (auto &t : threads) {
        if (t->status == TStatus::Dead) continue;
        if (t->park == Park::None) {
            if (why) *why = "thread " + std::to_string(t->id) + " waits where it cannot be restarted";
            return false;
        }
        if ((t->status == TStatus::Ready && !t->held) || t->status == TStatus::Running) {
            if (why) *why = "thread " + std::to_string(t->id) + " is ready to run";
            return false;
        }
    }
    return true;
}

void state_hold(bool on) {
    hold_on = on;
    if (on) {
        rt_preempt_flag = 1;  // (threads that loop without SVCs stop at a loop head: rt_preempt)
        return;
    }
    for (auto &t : threads) t->held = false;
    schedule_async();
}

void state_memory(std::vector<std::pair<u32, u32>> &out) {
    out.push_back({g_game.text_addr, g_game.data_addr + g_game.data_size + g_game.bss_size - g_game.text_addr});
    for (auto &[base, r] : regions) out.push_back({base, r.size});
    // the linear heap's allocated parts (HLE allocations there have no region)
    u32 a = mem::LINEAR_BASE;
    for (auto &[fb, fs] : linear_free) {
        if (fb > a) out.push_back({a, fb - a});
        a = fb + fs;
    }
    if (a < mem::LINEAR_BASE + mem::LINEAR_SIZE) out.push_back({a, mem::LINEAR_BASE + mem::LINEAR_SIZE - a});
    out.push_back({mem::VRAM_BASE, mem::VRAM_SIZE});
    out.push_back({mem::DSP_BASE, mem::DSP_SIZE});
    out.push_back({mem::CONFIG_MEM, mem::TLS_BASE + 32 * mem::TLS_SLOT - mem::CONFIG_MEM});  // (+ the shared page)
}

void state_begin_save() {
    st_ids.clear();
    st_list.clear();
}

void state_end() {
    st_ids.clear();
    st_list.clear();
}

}  // namespace kernel

void savestate::Writer::obj(const kernel::Object *o) {
    using namespace kernel;
    if (!o) {
        pod((u32)0);
        return;
    }
    auto it = st_ids.find(o);
    if (it == st_ids.end()) {
        st_list.push_back(const_cast<Object *>(o)->shared_from_this());
        it = st_ids.emplace(o, (u32)st_list.size()).first;
    }
    pod(it->second);
}

std::shared_ptr<kernel::Object> savestate::Reader::obj() {
    using namespace kernel;
    const u32 id = get<u32>();
    if (!id) return nullptr;
    if (id > st_list.size() || !st_list[id - 1]) {
        fail();
        return nullptr;
    }
    return st_list[id - 1];
}

namespace kernel {

static void put_cpu(savestate::Writer &w, const CPU &c) {
    for (u32 v : c.r) w.pod(v);
    for (u32 v : {c.nf, c.zf, c.cf, c.vf, c.qf, c.ge, c.fpscr, c.pc, c.tls}) w.pod(v);
    for (float v : c.s) w.pod(v);
}

static void get_cpu(savestate::Reader &r, CPU &c) {
    for (u32 &v : c.r) r.pod(v);
    for (u32 *v : {&c.nf, &c.zf, &c.cf, &c.vf, &c.qf, &c.ge, &c.fpscr, &c.pc, &c.tls}) r.pod(*v);
    for (float &v : c.s) r.pod(v);
}

// an object's fields (each object's own record: fields added later go at its end, and older states lack them)
static bool put_object(savestate::Writer &w, Object *o) {
    w.str(o->name);
    if (auto wo = dynamic_cast<WaitObject *>(o)) {
        w.pod((u32)wo->waiters.size());
        for (Thread *t : wo->waiters) w.obj(t);
    }
    switch (o->type()) {
    case Type::Event: {
        auto e = (Event *)o;
        w.pod((u32)e->reset);
        w.pod((u8)e->signaled);
        break;
    }
    case Type::Mutex: {
        auto m = (Mutex *)o;
        w.obj(m->owner);
        w.pod(m->lock_count);
        break;
    }
    case Type::Semaphore: {
        auto s = (Semaphore *)o;
        w.pod(s->count);
        w.pod(s->max);
        break;
    }
    case Type::Timer: {
        auto t = (Timer *)o;
        w.pod((u32)t->reset);
        w.pod((u8)t->signaled);
        w.pod(t->initial);
        w.pod(t->interval);
        w.pod(t->generation);
        w.pod(t->next_fire);
        break;
    }
    case Type::Thread: {
        auto t = (Thread *)o;
        w.pod(t->id);
        w.pod(t->priority);
        w.pod((u32)t->status);
        put_cpu(w, t->cpu);
        w.pod(t->tls);
        w.pod(t->entry);
        w.pod(t->ready_seq);
        w.pod((u32)t->wait_objs.size());
        for (auto &wo : t->wait_objs) w.obj(wo);
        w.pod((u8)t->wait_all);
        w.pod(t->wait_result);
        w.pod(t->wait_index);
        w.pod(t->wait_gen);
        w.pod(t->arb_addr);
        w.obj(t->arb);
        w.pod((u8)t->park);
        w.pod(t->deadline);
        w.pod(t->redo_svc);
        break;
    }
    case Type::SharedMem: {
        auto s = (SharedMem *)o;
        w.pod(s->backing);
        w.pod(s->size);
        w.pod(s->my_perm);
        w.pod(s->other_perm);
        u8 mv = 0;
        if (s->on_move == relocate_shared_font) mv = 1;
        else if (s->on_move) return false;  // (a callback this code does not know)
        w.pod(mv);
        break;
    }
    case Type::Session: w.svc(((Session *)o)->service); break;
    case Type::Arbiter:
    case Type::Process:
    case Type::ResLimit: break;
    default: return false;
    }
    return true;
}

bool state_save_objects(savestate::Writer &w) {
    // (writing one may reference more: the list grows as it goes)
    std::vector<std::pair<u8, std::vector<u8>>> recs;
    for (size_t i = 0; i < st_list.size(); i++) {
        savestate::Writer f;
        if (!put_object(f, st_list[i].get())) {
            LOG("[state] cannot save a kernel object of kind %d (%s)\n", (int)st_list[i]->type(), st_list[i]->name.c_str());
            return false;
        }
        recs.push_back({(u8)st_list[i]->type(), std::move(f.buf)});
    }
    w.pod((u32)recs.size());
    for (auto &[ty, b] : recs) {
        w.pod(ty);
        w.blob(b);
    }
    return true;
}

static std::vector<std::vector<u8>> st_recs;  // (loading) each object's record, read by state_load_fields

bool state_load_shells(savestate::Reader &r) {
    st_list.clear();
    st_recs.clear();
    const u32 n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) {
        const Type ty = (Type)r.get<u8>();
        st_recs.push_back(r.blob());
        ObjPtr o;
        switch (ty) {
        case Type::Event: o = std::make_shared<Event>(); break;
        case Type::Mutex: o = std::make_shared<Mutex>(); break;
        case Type::Semaphore: o = std::make_shared<Semaphore>(); break;
        case Type::Timer: o = std::make_shared<Timer>(); break;
        case Type::Thread: o = std::make_shared<Thread>(); break;
        case Type::Arbiter: o = std::make_shared<Arbiter>(); break;
        case Type::SharedMem: o = std::make_shared<SharedMem>(); break;
        case Type::Session: o = std::make_shared<Session>(); break;
        case Type::Process: o = self_process; break;
        case Type::ResLimit: o = self_reslimit; break;
        default:
            LOG("[state] unknown kernel object kind %d\n", (int)ty);
            return false;
        }
        st_list.push_back(o);
    }
    return r.ok();
}

bool state_load_fields(savestate::Reader &) {
    for (size_t i = 0; i < st_list.size(); i++) {
        Object *o = st_list[i].get();
        savestate::Reader r(st_recs[i]);
        o->name = r.str();
        if (auto wo = dynamic_cast<WaitObject *>(o)) {
            wo->waiters.clear();
            const u32 n = r.get<u32>();
            for (u32 k = 0; k < n && r.ok(); k++)
                if (auto t = r.obj_as<Thread>()) wo->waiters.push_back(t.get());
        }
        switch (o->type()) {
        case Type::Event: {
            auto e = (Event *)o;
            e->reset = (ResetType)r.get<u32>();
            e->signaled = r.get<u8>();
            break;
        }
        case Type::Mutex: {
            auto m = (Mutex *)o;
            m->owner = r.obj_as<Thread>().get();
            r.pod(m->lock_count);
            break;
        }
        case Type::Semaphore: {
            auto s = (Semaphore *)o;
            r.pod(s->count);
            r.pod(s->max);
            break;
        }
        case Type::Timer: {
            auto t = (Timer *)o;
            t->reset = (ResetType)r.get<u32>();
            t->signaled = r.get<u8>();
            r.pod(t->initial);
            r.pod(t->interval);
            r.pod(t->generation);
            r.pod(t->next_fire);
            break;
        }
        case Type::Thread: {
            auto t = (Thread *)o;
            r.pod(t->id);
            r.pod(t->priority);
            t->status = (TStatus)r.get<u32>();
            get_cpu(r, t->cpu);
            t->cpu.thread = t;
            r.pod(t->tls);
            r.pod(t->entry);
            r.pod(t->ready_seq);
            t->wait_objs.clear();
            const u32 n = r.get<u32>();
            for (u32 k = 0; k < n && r.ok(); k++) {
                auto wo = r.obj_as<WaitObject>();
                if (!wo) return false;
                t->wait_objs.push_back(wo);
            }
            t->wait_all = r.get<u8>();
            r.pod(t->wait_result);
            r.pod(t->wait_index);
            r.pod(t->wait_gen);
            r.pod(t->arb_addr);
            t->arb = r.obj().get();
            t->park = (Park)r.get<u8>();
            r.pod(t->deadline);
            r.pod(t->redo_svc);
            break;
        }
        case Type::SharedMem: {
            auto s = (SharedMem *)o;
            r.pod(s->backing);
            r.pod(s->size);
            r.pod(s->my_perm);
            r.pod(s->other_perm);
            s->on_move = r.get<u8>() == 1 ? relocate_shared_font : nullptr;
            break;
        }
        case Type::Session: {
            auto s = (Session *)o;
            s->service = r.svc();
            if (!s->service) {
                LOG("[state] a session without its service\n");
                return false;
            }
            break;
        }
        default: break;
        }
        if (!r.ok()) {
            LOG("[state] kernel object %zu (%s) is cut short\n", i + 1, o->name.c_str());
            return false;
        }
    }
    st_recs.clear();
    return true;
}

void state_save_kernel(savestate::Writer &w) {
    w.pod(now_ns());
    w.pod(boot_ns);
    w.pod(next_handle);
    w.pod((u32)handles.size());
    for (auto &[h, o] : handles) {
        w.pod(h);
        w.obj(o);
    }
    w.pod((u32)threads.size());
    for (auto &t : threads) w.obj(t);
    w.pod(ready_counter);
    w.pod(next_thread_id);
    w.pod((u32)tls_used.size());
    for (u32 i : tls_used) w.pod(i);
    w.pod(heap_size);
    w.pod(linear_used);
    w.pod((u32)regions.size());
    for (auto &[b, rg] : regions) w.pod(rg);
    w.pod((u32)linear_free.size());
    for (auto &[b, s] : linear_free) {
        w.pod(b);
        w.pod(s);
    }
    w.obj(self_process);
    w.obj(self_reslimit);
}

void state_stop_threads() {
    for (auto &t : threads) {
        if (t->status == TStatus::Dead) continue;
        t->doomed = true;  // (it waits for the kernel lock, held here: it ends once it has it)
        t->cv.notify_all();
        graveyard.push_back(t);
    }
}

bool state_load_kernel(savestate::Reader &r) {
    const u64 now = r.get<u64>();
    r.pod(boot_ns);
    r.pod(next_handle);
    handles.clear();
    u32 n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) {
        const Handle h = r.get<Handle>();
        handles[h] = r.obj();
    }
    threads.clear();
    n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) {
        auto t = r.obj_as<Thread>();
        if (!t) return false;
        threads.push_back(t);
    }
    r.pod(ready_counter);
    r.pod(next_thread_id);
    tls_used.clear();
    n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) tls_used.insert(r.get<u32>());
    r.pod(heap_size);
    r.pod(linear_used);
    regions.clear();
    n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) {
        const Region rg = r.get<Region>();
        regions[rg.base] = rg;
    }
    linear_free.clear();
    n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) {
        const u32 b = r.get<u32>();
        linear_free[b] = r.get<u32>();
    }
    r.obj();  // (the process and its resource limit: the shells were these already)
    r.obj();
    if (!r.ok()) return false;
    // the guest clock goes on from the state's moment
    if (deterministic()) {
        vclock = now;
        for (auto &p : det_periodic)  // (the host's periodic work goes on from the state's moment)
            if (p.fn) p.next = now + p.period;
    } else {
        std::lock_guard<std::mutex> lk(clock_m);
        clock_vbase = now;
        clock_rbase = real_ns();
    }
    // timeouts: the old ones were for the replaced objects; the state's waits and timers arm theirs again
    tq.q.clear();
    deferred_work.clear();
    running = nullptr;
    for (auto &o : st_list) {
        if (auto t = std::dynamic_pointer_cast<Thread>(o)) {
            if (t->deadline && (t->status == TStatus::WaitSync || t->status == TStatus::WaitSleep ||
                                t->status == TStatus::WaitArb))
                arm_wait_timeout(t.get(), t->deadline);
        } else if (auto tm = std::dynamic_pointer_cast<Timer>(o)) {
            if (tm->next_fire) timer_arm(tm, tm->next_fire);
        }
    }
    tq.cv.notify_one();
    return true;
}

void state_load_finish() {
    for (auto &t : threads)
        if (t->status != TStatus::Dead) start_host_thread(t.get());
    st_list.clear();
    schedule_async();
}

}  // namespace kernel

extern "C" void rt_svc(CPU *c, u32 imm) { kernel::svc_dispatch(c, imm); }

volatile u32 rt_preempt_flag;

extern "C" void rt_preempt(CPU *) {
    using namespace kernel;
    if (deterministic()) {
        // (rt_preempt_flag stays set: every backward branch comes here and counts as guest time)
        static u32 left = kDetBranchesPerStep;  // (only the running thread executes guest code)
        if (--left) return;
        left = kDetBranchesPerStep;
        Lock lk(kmutex);
        vclock += kDetNsPerBranch * kDetBranchesPerStep;
        while (det_run_next(vclock, lk)) {}
        flush_deferred();
        reschedule(lk);
        return;
    }
    Lock lk(kmutex);
    rt_preempt_flag = hold_on ? 1 : 0;  // (savestates: every loop comes here until the threads are held)
    flush_deferred();
    Thread *t = current_thread();
    if (hold_on && t && !rt_host_call_depth()) {
        // a savestate waits for guest code to stop: a thread looping without SVCs stops at its loop's head, which
        // it starts from again (its locals are in its CPU struct, c->pc is the head)
        t->park = Park::Svc;
        t->held = true;
        make_ready(t);
        switch_from(t, lk);
        t->held = false;
        t->park = Park::None;
        return;
    }
    reschedule(lk);
}
