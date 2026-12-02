// Service registry, IPC helpers and srv: (the service manager).
#include "service.h"

#include <set>

namespace kernel {

static std::map<std::string, std::shared_ptr<Service>> services;
static std::map<std::string, std::shared_ptr<Service>> ports;

int IPC::handles(int pos, std::initializer_list<ObjPtr> objs, bool move) {
    set(pos++, (((u32)objs.size() - 1) << 26) | (move ? 0x10 : 0));
    for (auto &o : objs) set(pos++, o ? add_handle(o) : 0);
    return pos;
}

u32 IPC::static_buffer(int index, u32 *size) const {
    u32 d = r32(t->tls + 0x180 + 8 * index);
    if (size) *size = d >> 14;
    return r32(t->tls + 0x180 + 8 * index + 4);
}

void IPC::static_desc(int pos, int index, u32 size) {
    set(pos, (size << 14) | ((u32)index << 10) | 2);
    set(pos + 1, static_buffer(index));
}

void Service::unimplemented(IPC &ipc, bool succeed) {
    static std::set<std::pair<std::string, u32>> seen;
    if (seen.insert({name, ipc.word(0)}).second)
        LOG("[%s] unimplemented command 0x%08x (%s)\n", name.c_str(), ipc.word(0), succeed ? "returning success" : "failing");
    if (succeed) {
        ipc.ok(1);
    } else {
        ipc.result(0xD900182F);
    }
}

void register_service(std::shared_ptr<Service> s) { services[s->name] = s; }

std::shared_ptr<Service> find_service(const std::string &name) {
    auto it = services.find(name);
    return it == services.end() ? nullptr : it->second;
}

std::shared_ptr<Service> find_port(const std::string &name) {
    auto it = ports.find(name);
    return it == ports.end() ? nullptr : it->second;
}

std::shared_ptr<Session> make_session(std::shared_ptr<Service> s, const std::string &name) {
    auto ses = std::make_shared<Session>();
    ses->service = std::move(s);
    ses->name = name;
    return ses;
}

u32 service_request(std::shared_ptr<Session> s, Thread *t, Lock &lk) {
    IPC ipc(t, t->tls + 0x80, &lk);
    if (g_verbose >= 2) LOG("[ipc] %s cmd %08x\n", s->service->name.c_str(), ipc.word(0));
    u32 cmd = ipc.word(0);
    const Park p = t->park;
    t->park = Park::None;  // (a handler that waits does so before its reply, unless it says otherwise: sleep_after_reply)
    s->service->handle(ipc);
    t->park = p;
    if (g_verbose && (ipc.word(1) & 0x80000000))
        LOG("[ipc] %s cmd %08x -> error %08x\n", s->service->name.c_str(), cmd, ipc.word(1));
    return RES_OK;
}

// ---------------------------------------------------------------- srv:
struct Srv : Service {
    std::shared_ptr<Semaphore> notif = std::make_shared<Semaphore>();
    std::vector<u32> pending;
    Srv() : Service("srv:") { notif->max = 64; }
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0001:  // RegisterClient
            ipc.ok();
            break;
        case 0x0002:  // EnableNotification
            ipc.ok(1, 2);
            ipc.handles(2, {notif});
            break;
        case 0x0005: {  // GetServiceHandle(name[8], len, flags)
            char nm[9] = {};
            memcpy(nm, gptr(ipc.buf + 4), 8);
            u32 len = std::min<u32>(ipc[3], 8);
            std::string name(nm, len);
            auto svc = find_service(name);
            if (!svc) {
                LOG("[srv] GetServiceHandle(%s): not implemented, giving a stub\n", name.c_str());
                svc = make_stub(name);
            }
            VLOG("[srv] GetServiceHandle(%s)\n", name.c_str());
            ipc.ok(1, 2);
            ipc.handles(2, {make_session(svc, name)}, true);
            break;
        }
        case 0x0009:  // Subscribe
        case 0x000A:  // Unsubscribe
            ipc.ok();
            break;
        case 0x000B:  // ReceiveNotification
            ipc.ok(2);
            ipc.set(2, pending.empty() ? 0 : pending.front());
            if (!pending.empty()) pending.erase(pending.begin());
            break;
        case 0x000C:  // PublishToSubscriber
            ipc.ok();
            break;
        default:
            unimplemented(ipc);
        }
    }
    std::shared_ptr<Service> make_stub(const std::string &name);
    void save_state(savestate::Writer &w) override {
        w.obj(notif);
        w.vec(pending);
    }
    void load_state(savestate::Reader &r) override {
        if (auto n = r.obj_as<Semaphore>()) notif = n;
        r.vec(pending);
    }
};

struct StubService : Service {
    explicit StubService(std::string n) : Service(std::move(n)) {}
    void handle(IPC &ipc) override { unimplemented(ipc); }
};

std::shared_ptr<Service> Srv::make_stub(const std::string &name) {
    auto s = std::make_shared<StubService>(name);
    register_service(s);
    return s;
}

struct ErrF : Service {
    ErrF() : Service("err:f") {}
    void handle(IPC &ipc) override {
        if (ipc.cmd() == 1) {  // ThrowFatalError
            u32 type = ipc[1] & 0xFF;
            u32 code = ipc[2];
            u32 pc = ipc[3];
            FATAL("[err:f] fatal error type %u result %08x pc %08x lr %08x\n", type, code, pc, ipc[0x14 / 4]);
        }
        ipc.ok();
    }
};

void register_all_services();

// ---------------------------------------------------------------- savestates
// The services a state references (sessions' services), numbered as objects are: registered ones by name, ports by
// name, the others (open files, directories) by their own record.
static std::map<const Service *, u32> st_svc_ids;
static std::vector<std::shared_ptr<Service>> st_svcs;
static std::map<std::string, std::shared_ptr<Service> (*)(savestate::Reader &)> instance_kinds;

void register_instance_kind(const char *kind, std::shared_ptr<Service> (*make)(savestate::Reader &)) {
    instance_kinds[kind] = make;
}

void state_save_services(savestate::Writer &w) {
    st_svc_ids.clear();
    st_svcs.clear();
    auto put = [&](const std::string &name, Service &s) {
        savestate::Writer b;
        s.save_state(b);
        w.str(name);
        w.blob(b.buf);
    };
    w.pod((u32)(services.size() + ports.size()));
    for (auto &[n, s] : ports) put("port:" + n, *s);
    for (auto &[n, s] : services) put(n, *s);
}

bool state_save_service_table(savestate::Writer &w) {
    w.pod((u32)st_svcs.size());
    for (size_t i = 0; i < st_svcs.size(); i++) {  // (a record does not reference more services)
        Service *s = st_svcs[i].get();
        auto it = services.find(s->name);
        if (it != services.end() && it->second.get() == s) {
            w.pod((u8)1);
            w.str(s->name);
            continue;
        }
        bool port = false;
        for (auto &[n, p] : ports)
            if (p.get() == s) {
                w.pod((u8)2);
                w.str(n);
                port = true;
                break;
            }
        if (port) continue;
        if (!s->instance_kind()) {
            LOG("[state] cannot save a session of %s\n", s->name.c_str());
            return false;
        }
        savestate::Writer b;
        s->save_instance(b);
        w.pod((u8)3);
        w.str(s->instance_kind());
        w.str(s->name);
        w.blob(b.buf);
    }
    st_svc_ids.clear();
    st_svcs.clear();
    return true;
}

bool state_load_service_table(savestate::Reader &r) {
    st_svcs.clear();
    const u32 n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) {
        const u8 kind = r.get<u8>();
        std::shared_ptr<Service> s;
        if (kind == 1) {
            const std::string name = r.str();
            s = find_service(name);
            if (!s) s = std::static_pointer_cast<Srv>(ports["srv:"])->make_stub(name);  // (a stub made at run time)
        } else if (kind == 2) {
            s = find_port(r.str());
        } else if (kind == 3) {
            const std::string k = r.str(), name = r.str();
            const std::vector<u8> b = r.blob();
            auto it = instance_kinds.find(k);
            if (it != instance_kinds.end()) {
                savestate::Reader br(b);
                s = it->second(br);
                if (s) s->name = name;
            }
            if (!s) LOG("[state] cannot make a session of kind %s again\n", k.c_str());
        }
        if (!s) return false;
        st_svcs.push_back(s);
    }
    return r.ok();
}

bool state_load_services(savestate::Reader &r) {
    const u32 n = r.get<u32>();
    for (u32 i = 0; i < n && r.ok(); i++) {
        const std::string name = r.str();
        const std::vector<u8> b = r.blob();
        std::shared_ptr<Service> s = name.rfind("port:", 0) == 0 ? find_port(name.substr(5)) : find_service(name);
        if (!s) continue;  // (a stub the state's run made: no state)
        savestate::Reader br(b);
        s->load_state(br);
        if (!br.ok()) {
            LOG("[state] the state of %s is cut short\n", name.c_str());
            return false;
        }
    }
    st_svcs.clear();
    return r.ok();
}

}  // namespace kernel

void savestate::Writer::svc(const std::shared_ptr<kernel::Service> &s) {
    using namespace kernel;
    if (!s) {
        pod((u32)0);
        return;
    }
    auto it = st_svc_ids.find(s.get());
    if (it == st_svc_ids.end()) {
        st_svcs.push_back(s);
        it = st_svc_ids.emplace(s.get(), (u32)st_svcs.size()).first;
    }
    pod(it->second);
}

std::shared_ptr<kernel::Service> savestate::Reader::svc() {
    using namespace kernel;
    const u32 id = get<u32>();
    if (!id) return nullptr;
    if (id > st_svcs.size()) {
        fail();
        return nullptr;
    }
    return st_svcs[id - 1];
}

namespace kernel {

void init_services() {
    ports["srv:"] = std::make_shared<Srv>();
    ports["err:f"] = std::make_shared<ErrF>();
    register_all_services();
}

}  // namespace kernel
