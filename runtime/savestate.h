// Savestates: the whole emulated console at one moment (guest memory, the kernel's threads and objects, the HLE
// services, the GPU, the DSP), written to a file and put back later, apart from the game's own saves (they are not
// touched: a state loaded after the game saved finds the newer save files, as on an emulator).
//
// A state is taken when no guest code runs: every guest thread waits in an SVC (or has not started). Its registers
// are then all in its CPU struct, and the recompiled code can enter the instruction after any SVC (tools/recomp/
// gen.py makes those resume entries), so a thread is put back as its CPU struct and guest memory alone: a new host
// thread finishes the SVC (its results, as the wait ended) and runs on from there. Nothing in a state is a host
// pointer or a host layout: objects are numbered, services named, memory is guest addresses. Each part is a
// section with its own version, so a newer build loads states of an older one (and refuses a section it cannot
// read rather than guessing).
#pragma once
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "rt.h"

namespace kernel {
struct Object;
struct Service;
}  // namespace kernel

namespace savestate {

class Writer {
public:
    std::vector<u8> buf;
    void raw(const void *p, size_t n) {
        const u8 *b = (const u8 *)p;
        buf.insert(buf.end(), b, b + n);
    }
    template <class T>
    void pod(const T &v) {
        static_assert(std::is_trivially_copyable_v<T>, "pod: plain data only");
        raw(&v, sizeof v);
    }
    void str(const std::string &s) {
        pod((u32)s.size());
        raw(s.data(), s.size());
    }
    template <class T>
    void vec(const std::vector<T> &v) {
        static_assert(std::is_trivially_copyable_v<T>, "vec: plain data only");
        pod((u32)v.size());
        if (!v.empty()) raw(v.data(), v.size() * sizeof(T));
    }
    void blob(const std::vector<u8> &b) { vec(b); }
    // a kernel object (or none), by its number in the state (kernel.cpp)
    void obj(const kernel::Object *o);
    void obj(const std::shared_ptr<kernel::Object> &o) { obj(o.get()); }
    template <class T>
    void obj(const std::shared_ptr<T> &o) { obj((const kernel::Object *)o.get()); }
    // a service (or none), by name or by its own record (service.cpp)
    void svc(const std::shared_ptr<kernel::Service> &s);
};

class Reader {
public:
    Reader() = default;
    Reader(const u8 *p, size_t n) : p_(p), end_(p + n) {}
    explicit Reader(const std::vector<u8> &b) : Reader(b.data(), b.size()) {}
    bool ok() const { return ok_; }
    bool at_end() const { return p_ >= end_; }
    size_t left() const { return ok_ ? (size_t)(end_ - p_) : 0; }
    void fail() { ok_ = false; p_ = end_; }
    void raw(void *d, size_t n) {
        if (!ok_ || (size_t)(end_ - p_) < n) {
            fail();
            memset(d, 0, n);
            return;
        }
        memcpy(d, p_, n);
        p_ += n;
    }
    const u8 *take(size_t n) {  // n bytes in place (null if there are fewer)
        if (!ok_ || (size_t)(end_ - p_) < n) {
            fail();
            return nullptr;
        }
        const u8 *r = p_;
        p_ += n;
        return r;
    }
    template <class T>
    void pod(T &v) {
        static_assert(std::is_trivially_copyable_v<T>, "pod: plain data only");
        raw(&v, sizeof v);
    }
    template <class T>
    T get() {
        T v{};
        pod(v);
        return v;
    }
    std::string str() {
        const u32 n = get<u32>();
        const u8 *s = take(n);
        return s ? std::string((const char *)s, n) : std::string();
    }
    template <class T>
    void vec(std::vector<T> &v) {
        static_assert(std::is_trivially_copyable_v<T>, "vec: plain data only");
        const u32 n = get<u32>();
        if (!ok_ || (size_t)(end_ - p_) / sizeof(T) < n) {
            fail();
            v.clear();
            return;
        }
        v.resize(n);
        if (n) raw(v.data(), n * sizeof(T));
    }
    std::vector<u8> blob() {
        std::vector<u8> b;
        vec(b);
        return b;
    }
    std::shared_ptr<kernel::Object> obj();
    template <class T>
    std::shared_ptr<T> obj_as() {
        return std::dynamic_pointer_cast<T>(obj());
    }
    std::shared_ptr<kernel::Service> svc();

private:
    const u8 *p_ = nullptr, *end_ = nullptr;
    bool ok_ = true;
};

// ---- the states (frontend, menu)
constexpr int kSlots = 10;  // slots 1-9 and 0 (keys 1-9, 0)
struct SlotInfo {
    bool exists = false;
    time_t when = 0;
    u64 bytes = 0;
};
SlotInfo slot_info(int slot);
// Asks for a save / load of a slot: done by poll() as soon as every guest thread waits (usually the next frame).
void request_save(int slot);
void request_load(int slot);
bool busy();  // a request waits
// The main loop calls this every frame, before the VBlank: does a request that can be done now. Returns a message
// for the player when one finished (or failed), else "".
std::string poll();
void finish_writes();  // (before the app quits or restarts) waits for state files still being written
int last_slot();  // the slot last saved or loaded (F5 / F8 use it)
void set_last_slot(int slot);
std::string folder();  // <save root>/states

// ---- the parts' hooks (savestate.cpp calls them with the kernel lock held and no guest code running)
// A part of the state kept by host code outside the kernel and services (stacks.cpp's extra items, ...): its section
// is written at each save and given back at each load (a state without it: load gets an empty reader).
void register_part(const char *tag, void (*save)(Writer &), void (*load)(Reader &));
// Guest memory a part needs kept besides what the kernel maps (ldr:ro's code slots): fn adds (address, size) pairs
using Ranges = std::vector<std::pair<u32, u32>>;
void register_memory(void (*fn)(Ranges &out));

}  // namespace savestate
