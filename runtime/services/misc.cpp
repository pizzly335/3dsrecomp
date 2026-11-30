// Small services: ptm, ndm, ac, frd, boss, cecd, news, ir, mic, cam, y2r, ldr:ro, soc, ssl, http, ...
#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

#include "../loader.h"
#include "../service.h"
#include "services.h"

namespace kernel {

struct Ptm : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0005:  // GetAdapterState
        case 0x0006:  // GetShellState (open)
        case 0x0008:  // GetBatteryChargeState
            ipc.ok(2);
            ipc.set(2, 1);
            break;
        case 0x0007:  // GetBatteryLevel
            ipc.ok(2);
            ipc.set(2, 5);
            break;
        case 0x0009:  // GetPedometerState
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        case 0x000B: {  // GetStepHistory(hours, start time u64, mapped buffer)
            u32 n = ipc[1];
            memset(gptr(ipc[5]), 0, n * 2);
            ipc.ok(1, 2);
            ipc.set(2, ((n * 2) << 4) | 0xC);
            ipc.set(3, ipc[5]);
            break;
        }
        case 0x000C:  // GetTotalStepCount
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        case 0x0818:  // ptm:sysm ConfigureNew3DSCPU (libctru osSetSpeedupEnable): an old 3DS ignores it
            ipc.ok();
            break;
        case 0x0001:
        case 0x0002:
        case 0x0003:
        case 0x0004:
        default:
            unimplemented(ipc);
        }
    }
};

struct Ac : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0001: {  // CreateDefaultConfig -> static buffer 0x200
            u32 dst = ipc.static_buffer(0);
            memset(gptr(dst), 0, 0x200);
            ipc.ok(1, 2);
            ipc.static_desc(2, 0, 0x200);
            break;
        }
        case 0x0004:  // ConnectAsync
            ipc.ok();
            if (auto ev = get<Event>(ipc[5])) ev->signal();
            break;
        case 0x0005:  // GetConnectResult
            ipc.result(0xE0A09D2E);  // not connected
            break;
        case 0x000D:  // GetStatus
        case 0x000F:  // GetWifiStatus
        case 0x003E:  // IsConnected
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        case 0x000E:  // GetLastErrorCode
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        default:
            unimplemented(ipc);
        }
    }
};

// frd:u / frd:a: friends, never logged in (no friends, no presence); the player's profile and Mii are the console's
// (the standard Mii, as Mii Maker and the Mii selector have it). Command numbers and replies as on a 3DS (Azahar's
// frd module).
struct Frd : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0001:  // HasLoggedIn
        case 0x0002:  // IsOnline
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        case 0x0003:  // Login(event): never completes (offline)
        case 0x0004:  // Logout
        case 0x001D:  // UpdateGameModeDescription
        case 0x001E:  // UpdateGameMode
        case 0x0020:  // AttachToEventNotification
        case 0x0021:  // SetNotificationMask
        case 0x0023:  // GetLastResponseResult
        case 0x0032:  // SetClientSdkVersion
            ipc.ok();
            break;
        case 0x0005:  // GetMyFriendKey -> principal id, padding, local friend code
            ipc.ok(5);
            ipc.set(2, 0);
            ipc.set(3, 0);
            ipc.set64(4, 0);
            break;
        case 0x0006:  // GetMyPreference -> public mode, show game name, show played game
            ipc.ok(4);
            ipc.set(2, 0);
            ipc.set(3, 0);
            ipc.set(4, 0);
            break;
        case 0x0007: {  // GetMyProfile -> region, country, area, language, platform (8 bytes)
            ipc.ok(3);
            ipc.set(2, config_region() | config_country() << 8 | 1 << 16 | 1u << 24);  // region, country, area, language
            ipc.set(3, 2);                                                               // platform: 3DS
            break;
        }
        case 0x0008: {  // GetMyPresence -> static buffer 0 (0x12C bytes)
            u32 dst = ipc.static_buffer(0);
            memset(gptr(dst), 0, 0x12C);
            ipc.ok(1, 2);
            ipc.static_desc(2, 0, 0x12C);
            break;
        }
        case 0x0009: {  // GetMyScreenName -> 11 UTF-16 characters, then a word
            ipc.ok(7);
            for (int i = 2; i < 8; i++) ipc.set(i, 0);
            const std::vector<u8> mii = standard_mii();
            for (int i = 0; i < 10; i++) w16(ipc.buf + 8 + 2 * i, (u16)(mii[0x1A + 2 * i] | mii[0x1B + 2 * i] << 8));
            break;
        }
        case 0x000A: {  // GetMyMii -> the checksummed Mii data (0x60 bytes)
            ipc.ok(0x19);
            std::vector<u8> m = standard_mii();
            m.resize(0x60, 0);
            const u16 crc = crc16_xmodem(m.data(), 0x5E);
            m[0x5E] = (u8)(crc >> 8);
            m[0x5F] = (u8)crc;
            memcpy(gptr(ipc.buf + 8), m.data(), 0x60);
            break;
        }
        case 0x000C:  // GetMyPlayingGame -> title id, version, padding
        case 0x000D:  // GetMyFavoriteGame
            ipc.ok(5);
            for (int i = 2; i < 6; i++) ipc.set(i, 0);
            break;
        case 0x000F:  // GetMyComment -> 17 UTF-16 characters, then a word
            ipc.ok(10);
            for (int i = 2; i < 11; i++) ipc.set(i, 0);
            break;
        case 0x0011:  // GetFriendKeyList(unknown, count) -> count, static buffer
            ipc.ok(2, 2);
            ipc.set(2, 0);
            ipc.static_desc(3, 0, 0);
            break;
        default:
            unimplemented(ipc);
        }
    }
};

struct Ndm : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x000D:  // GetCurrentState
        case 0x000E:  // QueryStatus
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        default:
            ipc.ok();
        }
    }
};

// cecd:u (StreetPass): message boxes kept in memory for the session. Games look for their box at start and create it
// when it is missing (OpenAndRead fails, OpenAndWrite + SetData make it), so files written can be read back; nothing
// is ever exchanged.
struct Cecd : Service {
    using Service::Service;
    std::shared_ptr<Event> info = make_event(ONESHOT, "cecd info");
    std::shared_ptr<Event> state = make_event(ONESHOT, "cecd state");
    std::map<std::pair<u32, u32>, std::vector<u8>> files;  // (program id, path type) -> contents
    std::pair<u32, u32> cur{0, 0};                           // the file Open chose (one session in practice)
    static constexpr u32 NOT_FOUND = 0xC8A11BFA;
    void reply_buffer(IPC &ipc, int pos, u32 size, u32 addr, u32 perm) {
        ipc.set(pos, (size << 4) | perm);
        ipc.set(pos + 1, addr);
    }
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x000F:  // GetCecInfoEventHandle
            ipc.ok(1, 2);
            ipc.handles(2, {info});
            break;
        case 0x0010:  // GetChangeStateEventHandle
            ipc.ok(1, 2);
            ipc.handles(2, {state});
            break;
        case 0x000E:  // GetCecStateAbbreviated
            ipc.ok(2);
            ipc.set(2, 1);  // idle
            break;
        case 0x0001: {  // Open(program id, path type, open mode, pid) -> file size
            cur = {ipc[1], ipc[2]};
            auto it = files.find(cur);
            if (it == files.end() && (ipc[3] & 8)) it = files.emplace(cur, std::vector<u8>{}).first;  // create
            if (it == files.end()) {
                ipc.result(NOT_FOUND, 2);
                ipc.set(2, 0);
            } else {
                ipc.ok(2);
                ipc.set(2, (u32)it->second.size());
            }
            break;
        }
        case 0x0002: {  // Read(size, buffer) -> read size
            auto it = files.find(cur);
            u32 n = it == files.end() ? 0 : std::min<u32>(ipc[1], (u32)it->second.size());
            if (n) memcpy(gptr(ipc[3]), it->second.data(), n);
            ipc.result(it == files.end() ? NOT_FOUND : 0, 2, 2);
            ipc.set(2, n);
            reply_buffer(ipc, 3, ipc[1], ipc[3], 0xC);
            break;
        }
        case 0x0005: {  // Write(size, buffer)
            const u8 *p = (const u8 *)gptr(ipc[3]);
            files[cur].assign(p, p + ipc[1]);
            ipc.ok(1, 2);
            reply_buffer(ipc, 2, ipc[1], ipc[3], 0xA);
            break;
        }
        case 0x0008:  // Delete(program id, path type, is outbox, message id size, pid, message id)
            files.erase({ipc[1], ipc[2]});
            ipc.ok(1, 2);
            reply_buffer(ipc, 2, ipc[4], ipc[7], 0xA);
            break;
        case 0x0009:  // SetData(program id, size, option, buffer)
            ipc.ok(1, 2);
            reply_buffer(ipc, 2, ipc[2], ipc[5], 0xA);
            break;
        case 0x000A:  // ReadData(dest size, info type, param size, param buffer, dest buffer)
            memset(gptr(ipc[7]), 0, ipc[1]);
            ipc.ok(1, 4);
            reply_buffer(ipc, 2, ipc[3], ipc[5], 0xA);
            reply_buffer(ipc, 4, ipc[1], ipc[7], 0xC);
            break;
        case 0x000B:  // Start
        case 0x000C:  // Stop
            ipc.ok();
            break;
        case 0x0011: {  // OpenAndWrite(size, program id, path type, open mode, pid, buffer)
            const u8 *p = (const u8 *)gptr(ipc[8]);
            files[{ipc[2], ipc[3]}].assign(p, p + ipc[1]);
            ipc.ok(1, 2);
            reply_buffer(ipc, 2, ipc[1], ipc[8], 0xA);
            break;
        }
        case 0x0012: {  // OpenAndRead(size, program id, path type, open mode, pid, buffer) -> read size
            auto it = files.find({ipc[2], ipc[3]});
            u32 n = it == files.end() ? 0 : std::min<u32>(ipc[1], (u32)it->second.size());
            if (n) memcpy(gptr(ipc[8]), it->second.data(), n);
            ipc.result(it == files.end() ? NOT_FOUND : 0, 2, 2);
            ipc.set(2, n);
            reply_buffer(ipc, 3, ipc[1], ipc[8], 0xC);
            break;
        }
        default:
            unimplemented(ipc);
        }
    }
};

// boss:U (SpotPass): tasks are accepted and never run, and there is no downloaded data (Azahar's replies)
struct Boss : Service {
    using Service::Service;
    static constexpr u32 NS_DATA_NOT_FOUND = 0xC8A0F840;
    void buffer_back(IPC &ipc, int pos, int size_word, int desc_word) {
        ipc.set(pos, (ipc[size_word] << 4) | (ipc[desc_word] & 0xF));
        ipc.set(pos + 1, ipc[desc_word + 1]);
    }
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0001:  // InitializeSession
        case 0x0002:  // SetStorageInfo
        case 0x0003:  // UnregisterStorage
        case 0x0008:  // RegisterNewArrivalEvent(event)
        case 0x0009:  // SetOptoutFlag
        case 0x0015:  // SendPropertyHandle
        case 0x0026:  // DeleteNsData
        case 0x002B:  // SetNsDataNewFlag
            ipc.ok();
            break;
        case 0x0004:  // GetStorageInfo
        case 0x0007:  // GetNewArrivalFlag
        case 0x000A:  // GetOptoutFlag
        case 0x002C:  // GetNsDataNewFlag
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        case 0x000B:  // RegisterTask(size, u8, u8, buffer)
        case 0x0018:  // UpdateTaskCount(size, u32, buffer)
        case 0x0025:  // GetTaskInfo(size, u8, buffer)
            ipc.ok(1, 2);
            buffer_back(ipc, 2, 1, 4);
            break;
        case 0x000C:  // UnregisterTask(size, u8, buffer)
            ipc.ok(1, 2);
            buffer_back(ipc, 2, 1, 3);
            break;
        case 0x001C:  // StartTask(size, buffer)
        case 0x001E:  // CancelTask(size, buffer)
            ipc.ok(1, 2);
            buffer_back(ipc, 2, 1, 2);
            break;
        case 0x000E:  // GetTaskIdList: no tasks
            ipc.ok();
            break;
        case 0x0010: {  // GetNsDataIdList(filter, max entries, word index, start id, buffer) -> entries, last index
            ipc.ok(3, 2);
            ipc.set(2, 0);
            ipc.set(3, 0);
            ipc.set(4, (ipc[2] * 4) << 4 | (ipc[5] & 0xF));
            ipc.set(5, ipc[6]);
            break;
        }
        case 0x0014:  // SendProperty(id, size, buffer)
            ipc.ok(1, 2);
            buffer_back(ipc, 2, 2, 3);
            break;
        case 0x0016: {  // ReceiveProperty(id, size, buffer) -> size: zeros
            const u32 n = ipc[2];
            memset(gptr(ipc[4]), 0, n);
            ipc.ok(2, 2);
            ipc.set(2, n);
            buffer_back(ipc, 3, 2, 3);
            break;
        }
        case 0x001B:  // GetTaskServiceStatus(size, buffer) -> status
            ipc.ok(2, 2);
            ipc.set(2, 0);
            buffer_back(ipc, 3, 1, 2);
            break;
        case 0x0023:  // GetTaskStatus(size, u8, u8, buffer) -> status
            ipc.ok(2, 2);
            ipc.set(2, 0);
            buffer_back(ipc, 3, 1, 4);
            break;
        case 0x0027:  // GetNsDataHeaderInfo(id, type, size, buffer): no such data
            ipc.result(NS_DATA_NOT_FOUND, 1, 2);
            buffer_back(ipc, 2, 3, 4);
            break;
        case 0x0028:  // ReadNsData(id, offset u64, size, buffer): no such data
            ipc.result(NS_DATA_NOT_FOUND, 3, 2);
            ipc.set(2, 0);
            ipc.set(3, 0);
            buffer_back(ipc, 4, 4, 5);
            break;
        case 0x002D:  // GetNsDataLastUpdate(id)
            ipc.result(NS_DATA_NOT_FOUND);
            break;
        case 0x0030:  // GetStorageEntryInfo -> u32, u16
            ipc.ok(3);
            ipc.set(2, 0);
            ipc.set(3, 0);
            break;
        default:
            unimplemented(ipc);
        }
    }
};

struct Mic : Service {
    using Service::Service;
    std::shared_ptr<Event> buf_full = make_event(ONESHOT, "mic");
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0007:  // GetBufferFullEvent
            ipc.ok(1, 2);
            ipc.handles(2, {buf_full});
            break;
        case 0x0004:  // IsSampling
        case 0x000B:  // GetPower
        case 0x0010:  // GetClamp
        case 0x0012:  // GetAllowShellClosed
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        default:
            ipc.ok();
        }
    }
};

// ir:USER with a Circle Pad Pro always attached (as a New 3DS emulates one for older games): the second circle pad
// (the host's right stick), ZL and ZR. The game talks to it through packets in a shared memory block: a header,
// then the receive buffer (its info, then a ring of packet infos and data); what it sends arrives with SendIrNop.
// Requests: 1 ConfigureHIDPolling (period in ms), 2 ReadCalibrationData (offset, size); the replies are 0x11
// (calibration data) and 0x10 (the pad's state, every period).
namespace {
enum : u32 {
    IR_HDR_STATUS = 0x08, IR_HDR_ROLE = 0x0A, IR_HDR_CONNECTED = 0x0C, IR_HDR_NETWORK_ID = 0x0D,
    IR_HDR_INITIALIZED = 0x0E,
    IR_RECV_INFO = 0x10,  // begin index, end index, packet count, unknown
    IR_RECV_RING = 0x20,  // packet infos (offset, size), then the data
};
enum : u8 { CPP_DEVICE_ID = 1, CPP_REQ_POLLING = 1, CPP_REQ_CALIBRATION = 2, CPP_RSP_PAD = 0x10, CPP_RSP_CALIBRATION = 0x11 };
constexpr u8 IR_PACKET_MAGIC = 0xA5;
constexpr u32 IR_STATUS_CONNECTED = 2, IR_ROLE_CONNECTED = 2;  // (values a New 3DS shows)
constexpr int CSTICK_CENTER = 0x800, CSTICK_RADIUS = 0x7FF;    // 12-bit axes
constexpr u8 CPP_BATTERY_FULL = 0x1F;
// A Circle Pad Pro's calibration block (centres and scales of the second circle pad)
const u8 cpp_calibration[0x40] = {
    0x00, 0x00, 0x08, 0x80, 0x85, 0xEB, 0x11, 0x3F, 0x85, 0xEB, 0x11, 0x3F, 0xFF, 0xFF, 0xFF, 0xF5,
    0xFF, 0x00, 0x08, 0x80, 0x85, 0xEB, 0x11, 0x3F, 0x85, 0xEB, 0x11, 0x3F, 0xFF, 0xFF, 0xFF, 0x65,
    0xFF, 0x00, 0x08, 0x80, 0x85, 0xEB, 0x11, 0x3F, 0x85, 0xEB, 0x11, 0x3F, 0xFF, 0xFF, 0xFF, 0x65,
    0xFF, 0x00, 0x08, 0x80, 0x85, 0xEB, 0x11, 0x3F, 0x85, 0xEB, 0x11, 0x3F, 0xFF, 0xFF, 0xFF, 0x65,
};

struct IrState {
    std::shared_ptr<Event> conn = make_event(ONESHOT, "ir conn");
    std::shared_ptr<Event> recv = make_event(ONESHOT, "ir recv");
    std::shared_ptr<Event> send = make_event(ONESHOT, "ir send");
    std::shared_ptr<SharedMem> shm;
    u32 packets = 0, ring_size = 0;  // receive buffer: packet slots, bytes (infos and data)
    bool connected = false;
    u32 period_ms = 0;  // the pad's polling period (0: not asked yet)
    u64 next_poll = 0;  // (system ticks)
    // receive buffer state
    u32 begin = 0, end = 0, count = 0;
};
IrState ir;

u32 ir_data_size() { return ir.ring_size - 8 * ir.packets; }
void ir_store_info() {
    const u32 b = ir.shm->backing + IR_RECV_INFO;
    w32(b, ir.begin);
    w32(b + 4, ir.end);
    w32(b + 8, ir.count);
}
u8 crc8(const std::vector<u8> &d) {
    u8 c = 0;
    for (u8 v : d) {
        c ^= v;
        for (int i = 0; i < 8; i++) {
            c = (c & 0x80) ? (u8)((c << 1) ^ 0x07) : (u8)(c << 1);
        }
    }
    return c;
}
// One packet from the device into the receive buffer: magic, network id, size (1 byte, or 2 with bit 6 set), the
// payload and a CRC-8 of all that
void ir_put(const std::vector<u8> &payload) {
    if (!ir.shm || !ir.packets) {
        return;
    }
    std::vector<u8> p = {IR_PACKET_MAGIC, r8(ir.shm->backing + IR_HDR_NETWORK_ID)};
    if (payload.size() < 0x40) {
        p.push_back((u8)payload.size());
    } else {
        p.push_back((u8)(0x40 | payload.size() >> 8));
        p.push_back((u8)payload.size());
    }
    p.insert(p.end(), payload.begin(), payload.end());
    p.push_back(crc8(p));
    const u32 infos = ir.shm->backing + IR_RECV_RING, data = infos + 8 * ir.packets, max = ir_data_size();
    if (ir.count == ir.packets) {
        return;  // full: the game has not released what it read
    }
    u32 off = 0;
    if (ir.count) {
        const u32 last = (ir.end + ir.packets - 1) % ir.packets;
        off = (r32(infos + 8 * last) + r32(infos + 8 * last + 4)) % max;
        const u32 free = (r32(infos + 8 * ir.begin) + max - off) % max;
        if (p.size() > free) {
            return;
        }
    } else if (p.size() > max) {
        return;
    }
    w32(infos + 8 * ir.end, off);
    w32(infos + 8 * ir.end + 4, (u32)p.size());
    for (size_t i = 0; i < p.size(); i++) {
        w8(data + (off + i) % max, p[i]);
    }
    ir.end = (ir.end + 1) % ir.packets;
    ir.count++;
    ir_store_info();
    ir.recv->signal();
}
void ir_disconnect() {
    ir.connected = false;
    ir.period_ms = 0;
    if (ir.shm) {
        w8(ir.shm->backing + IR_HDR_STATUS, 0);
        w8(ir.shm->backing + IR_HDR_ROLE, 0);
        w8(ir.shm->backing + IR_HDR_CONNECTED, 0);
    }
    ir.conn->signal();
}
// A request the game sent to the Circle Pad Pro
void cpp_request(const u8 *d, u32 n) {
    if (n == 3 && d[0] == CPP_REQ_POLLING) {
        ir.period_ms = d[1];
        ir.next_poll = 0;
    } else if (n == 6 && d[0] == CPP_REQ_CALIBRATION) {
        const u32 off = (d[2] | d[3] << 8) & ~15u, size = (d[4] | d[5] << 8) & ~15u;
        if (off + size > sizeof cpp_calibration) {
            LOG("[ir] calibration data read out of range (%u+%u)\n", off, size);
            return;
        }
        std::vector<u8> r = {CPP_RSP_CALIBRATION, d[2], d[3], d[4], d[5]};
        r.insert(r.end(), cpp_calibration + off, cpp_calibration + off + size);
        ir_put(r);
    } else {
        LOG("[ir] unknown Circle Pad Pro request %02x (%u bytes)\n", n ? d[0] : 0, n);
    }
}
}  // namespace

void ir_poll(u32 buttons, s16 sx, s16 sy) {
    if (!ir.connected || !ir.period_ms) {
        return;
    }
    const u64 now = system_tick();
    if (now < ir.next_poll) {
        return;
    }
    constexpr u64 TICKS_PER_MS = 268111856 / 1000;
    ir.next_poll = now + ir.period_ms * TICKS_PER_MS;
    constexpr u32 ZL = 1 << 14, ZR = 1 << 15;
    // the second circle pad: x in bits 8-19, y in 20-31 (sx, sy in -0x7FF..0x7FF)
    const u32 w = CPP_RSP_PAD | (u32)(CSTICK_CENTER + std::clamp<int>(sx, -CSTICK_RADIUS, CSTICK_RADIUS)) << 8 |
                  (u32)(CSTICK_CENTER + std::clamp<int>(sy, -CSTICK_RADIUS, CSTICK_RADIUS)) << 20;
    // battery level, then ZL, ZR and the Circle Pad Pro's R not held (active low)
    const u8 btn = CPP_BATTERY_FULL | (buttons & ZL ? 0 : 1 << 5) | (buttons & ZR ? 0 : 1 << 6) | 1 << 7;
    ir_put({(u8)w, (u8)(w >> 8), (u8)(w >> 16), (u8)(w >> 24), btn, 0});
}

struct Ir : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0002:  // FinalizeIrNop
            ir_disconnect();
            ir.shm.reset();
            ir.packets = 0;
            ipc.ok();
            break;
        case 0x0006:  // RequireConnection(device id)
            if (ir.shm && (u8)ipc[1] == CPP_DEVICE_ID) {
                w8(ir.shm->backing + IR_HDR_STATUS, IR_STATUS_CONNECTED);
                w8(ir.shm->backing + IR_HDR_ROLE, IR_ROLE_CONNECTED);
                w8(ir.shm->backing + IR_HDR_CONNECTED, 1);
                static bool told;
                if (!told) {
                    LOG("[ir] Circle Pad Pro connected\n");
                    told = true;
                }
                ir.connected = true;
                ir.conn->signal();
            }
            ipc.ok();
            break;
        case 0x0009:  // Disconnect
            ir_disconnect();
            ipc.ok();
            break;
        case 0x000A:  // GetReceiveEvent
            ipc.ok(1, 2);
            ipc.handles(2, {ir.recv});
            break;
        case 0x000B:  // GetSendEvent
            ipc.ok(1, 2);
            ipc.handles(2, {ir.send});
            break;
        case 0x000C:  // GetConnectionStatusEvent
            ipc.ok(1, 2);
            ipc.handles(2, {ir.conn});
            break;
        case 0x000D:  // SendIrNop(size, static buffer)
            if (!ir.connected) {
                ipc.result(0xC8A10414);  // not connected
                break;
            }
            cpp_request(gptr(ipc[3]), ipc[1]);
            ir.send->signal();
            ipc.ok();
            break;
        case 0x0018:  // InitializeIrNopShared(shared size, recv size, recv packets, send size, send packets, baud, shm)
            if (auto m = get<SharedMem>(ipc[8])) {
                ir.shm = m;
                ir.ring_size = ipc[2];
                ir.packets = ipc[3];
                ir.begin = ir.end = ir.count = 0;
                memset(gptr(m->backing), 0, IR_RECV_RING);
                w8(m->backing + IR_HDR_INITIALIZED, 1);
            }
            ipc.ok();
            break;
        case 0x0019:  // ReleaseReceivedData(count)
            if (ir.shm && ipc[1] <= ir.count) {
                ir.count -= ipc[1];
                ir.begin = (ir.begin + ipc[1]) % ir.packets;
                ir_store_info();
            }
            ipc.ok();
            break;
        default:
            ipc.ok();
        }
    }
};

struct Generic : Service {
    using Service::Service;
    void handle(IPC &ipc) override { unimplemented(ipc); }
};

// nwm::UDS (local wireless play): it starts, scans and binds, and never finds anyone. As a stub, its "success" replies
// left the request's own words where the game reads the event handles they return (New Super Mario Bros. 2's
// local play menu then stopped with a fatal error on an invalid handle).
struct Uds : Service {
    using Service::Service;
    static constexpr u32 kNotConnected = 3;            // ConnectionStatus::status
    static constexpr u32 kNotFound = 0xC90113FA;        // UDS: not found (wrong argument)
    static constexpr u32 kNodeInfoWords = 10;           // NodeInfo: 0x28 bytes
    static constexpr u32 kConnectionStatusWords = 12;   // ConnectionStatus: 0x30 bytes
    static constexpr u32 kBeaconReplyHeader = 12;       // BeaconDataReplyHeader: max size, total size, entries
    static constexpr u64 kScanNs = 300000000;           // a beacon scan takes about this long on a 3DS
    std::shared_ptr<Event> status_event = make_event(ONESHOT, "uds connection status");
    u32 node[kNodeInfoWords] = {};  // this console's NodeInfo, as the game gave it
    bool initialized = false;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0001:    // InitializeDeprecated(shared memory size, NodeInfo, shared memory)
        case 0x001B:    // InitializeWithVersion(shared memory size, NodeInfo, version, shared memory)
            for (u32 i = 0; i < kNodeInfoWords; i++) node[i] = ipc[2 + i];
            initialized = true;
            ipc.ok(1, 2);
            ipc.handles(2, {status_event});
            break;
        case 0x0003:  // Shutdown
            initialized = false;
            ipc.ok();
            break;
        case 0x000B:  // GetConnectionStatus: not connected, nobody around
            ipc.ok(1 + kConnectionStatusWords);
            ipc.set(2, kNotConnected);
            for (u32 i = 1; i < kConnectionStatusWords; i++) ipc.set(2 + i, 0);
            break;
        case 0x000D: {  // GetNodeInformation(network node id): only this console's
            const u16 id = (u16)ipc[1], own = (u16)(node[8] & 0xFFFF);  // (NodeInfo.network_node_id at 0x20)
            if (!initialized || id != own) {
                ipc.result(kNotFound);
                break;
            }
            ipc.ok(1 + kNodeInfoWords);
            for (u32 i = 0; i < kNodeInfoWords; i++) ipc.set(2 + i, node[i]);
            break;
        }
        case 0x000F: {  // RecvBeaconBroadcastData(size, scan input, ..., event, output buffer): no beacons
            const u32 size = ipc[1], out = ipc[20];
            if (size >= kBeaconReplyHeader) {
                w32(out, size);
                w32(out + 4, kBeaconReplyHeader);
                w32(out + 8, 0);
            }
            ipc.ok(1, 2);
            ipc.set(2, (size << 4) | 0xC);
            ipc.set(3, out);
            sleep_current(kScanNs, *ipc.lk);
            break;
        }
        case 0x0012:  // Bind(id, receive limit, data channel, network node id): an event nothing signals
            ipc.ok(1, 2);
            ipc.handles(2, {make_event(ONESHOT, "uds bind")});
            break;
        case 0x001A:  // GetChannel: none (not connected)
            ipc.ok(2);
            ipc.set(2, 0);
            break;
        default:
            unimplemented(ipc);
        }
    }
};

// nim:aoc (add-on content downloads): initialised, nothing to download
struct NimAoc : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        if (ipc.cmd() == 0x0021) ipc.ok();  // Initialize
        else unimplemented(ipc);
    }
};

// ssl:C: works offline for initialization and RNG (ported from zakuro misc.rs)
struct SslC : Service {
    using Service::Service;
    u64 rng_state = 0x853C49E6748FEA9Bull;
    void handle(IPC &ipc) override {
        switch (ipc.cmd()) {
        case 0x0001:  // Initialize
            ipc.ok();
            break;
        case 0x0011: {  // GenerateRandomData(size, mapped buffer)
            u32 size = std::min<u32>(ipc[1], 0x100000);
            u32 desc = ipc[2], dst = ipc[3];
            u8 *p = gptr(dst);
            for (u32 i = 0; i < size; i++) {
                rng_state += 0x9E3779B97F4A7C15ull;
                u64 z = rng_state;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                z ^= z >> 31;
                p[i] = (u8)(z >> ((i & 7) * 8));
            }
            ipc.ok(1, 2);
            ipc.set(2, desc);
            ipc.set(3, dst);
            break;
        }
        default:
            unimplemented(ipc);
        }
    }
};

// Offline session services whose Initialize(0x0001) succeeds on console even without Wi-Fi
struct OfflineInit : Service {
    using Service::Service;
    void handle(IPC &ipc) override {
        if (ipc.cmd() == 0x0001) ipc.ok();
        else unimplemented(ipc);
    }
};

// am:app: DLC and patch enumeration (ported from fearkov/zakuro misc.rs). Reads <gamedir>/dlc/manifest.json
// produced by tools/extract_dlc.py if present; otherwise returns TITLE_NOT_FOUND (0xD8A083FA) cleanly.
struct DlcContent { u32 id; u16 index, flags; u64 size; bool present; };
struct DlcManifest {
    bool loaded = false, exists = false;
    u64 title_id = 0;
    u16 version = 0;
    std::vector<DlcContent> contents;
};
static const DlcManifest &get_dlc() {
    static DlcManifest m;
    if (m.loaded) return m;
    m.loaded = true;
    FILE *f = fopen((g_game.dir + "/dlc/manifest.json").c_str(), "rb");
    if (!f) return m;
    std::string js;
    char buf[4096];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) js.append(buf, n);
    fclose(f);
    auto find_str = [&](const std::string &s, const char *k) -> std::string {
        size_t p = s.find(std::string("\"") + k + "\"");
        if (p == std::string::npos) return "";
        p = s.find('"', s.find(':', p) + 1);
        if (p == std::string::npos) return "";
        size_t e = s.find('"', p + 1);
        return e == std::string::npos ? "" : s.substr(p + 1, e - p - 1);
    };
    auto find_num = [&](const std::string &s, const char *k) -> u64 {
        size_t p = s.find(std::string("\"") + k + "\"");
        if (p == std::string::npos) return 0;
        p = s.find(':', p);
        if (p == std::string::npos) return 0;
        while (++p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n')) {}
        if (p < s.size() && s[p] == 't') return 1;
        return strtoull(s.c_str() + p, nullptr, 10);
    };
    std::string tid_s = find_str(js, "title_id");
    if (tid_s.empty()) return m;
    m.title_id = strtoull(tid_s.c_str(), nullptr, 16);
    m.version = (u16)find_num(js, "version");
    size_t arr = js.find("\"contents\"");
    if (arr != std::string::npos) {
        size_t pos = js.find('[', arr);
        while (pos != std::string::npos) {
            size_t ob = js.find('{', pos);
            size_t cb = ob == std::string::npos ? std::string::npos : js.find('}', ob);
            if (cb == std::string::npos) break;
            std::string item = js.substr(ob, cb - ob + 1);
            DlcContent c{};
            c.id = (u32)find_num(item, "id");
            c.index = (u16)find_num(item, "index");
            c.flags = (u16)find_num(item, "flags");
            c.size = find_num(item, "size");
            c.present = find_num(item, "present") != 0;
            m.contents.push_back(c);
            pos = cb + 1;
        }
    }
    m.exists = true;
    LOG("[am:app] mounted DLC %016llx v%u (%zu contents)\n", (unsigned long long)m.title_id, m.version, m.contents.size());
    return m;
}

struct AmApp : Service {
    using Service::Service;
    static constexpr u32 TITLE_NOT_FOUND = 0xD8A083FA;
    static constexpr u32 CONTENT_INFO_SIZE = 0x18;
    static void write_content_info(u32 at, const DlcContent &c) {
        u32 ownership = 0x02 | (c.present ? 0x01 : 0);  // OWNED | DOWNLOADED
        w32(at + 0, (u32)c.index | ((u32)c.flags << 16));
        w32(at + 4, c.id);
        w32(at + 8, (u32)c.size);
        w32(at + 12, (u32)(c.size >> 32));
        w32(at + 16, ownership);
        w32(at + 20, 0);
    }
    void handle(IPC &ipc) override {
        const auto &dlc = get_dlc();
        switch (ipc.cmd()) {
        case 0x1001: {  // GetDLCContentInfoCount(media, title_id u64)
            u64 tid = (u64)ipc[2] | ((u64)ipc[3] << 32);
            if (!dlc.exists || dlc.title_id != tid) { ipc.result(TITLE_NOT_FOUND); break; }
            ipc.ok(2);
            ipc.set(2, (u32)dlc.contents.size());
            break;
        }
        case 0x1002: {  // FindDLCContentInfos(media, title_id u64, count, indices_desc, indices, out_desc, out)
            u64 tid = (u64)ipc[2] | ((u64)ipc[3] << 32);
            u32 count = ipc[4], idx_desc = ipc[5], indices = ipc[6], out_desc = ipc[7], out = ipc[8];
            if (!dlc.exists || dlc.title_id != tid) { ipc.result(TITLE_NOT_FOUND); break; }
            memset(gptr(out), 0, count * CONTENT_INFO_SIZE);
            for (u32 i = 0; i < count; i++) {
                u16 idx = r16(indices + i * 2);
                for (const auto &c : dlc.contents) {
                    if (c.index == idx) { write_content_info(out + i * CONTENT_INFO_SIZE, c); break; }
                }
            }
            ipc.ok(1, 4);
            ipc.set(2, idx_desc); ipc.set(3, indices);
            ipc.set(4, out_desc); ipc.set(5, out);
            break;
        }
        case 0x1003: {  // ListDLCContentInfos(count, media, title_id u64, first, out_desc, out)
            u32 count = ipc[1], first = ipc[5], out_desc = ipc[6], out = ipc[7];
            u64 tid = (u64)ipc[3] | ((u64)ipc[4] << 32);
            if (!dlc.exists || dlc.title_id != tid) { ipc.result(TITLE_NOT_FOUND); break; }
            u32 written = 0;
            for (size_t i = first; i < dlc.contents.size() && written < count; i++, written++)
                write_content_info(out + written * CONTENT_INFO_SIZE, dlc.contents[i]);
            ipc.ok(2, 2);
            ipc.set(2, written);
            ipc.set(3, out_desc); ipc.set(4, out);
            break;
        }
        case 0x1005:    // GetDLCTitleInfos(media, count, ids_desc, ids, out_desc, out)
        case 0x100D: {  // GetPatchTitleInfos
            u32 count = ipc[2], ids_desc = ipc[3], ids = ipc[4], out_desc = ipc[5], out = ipc[6];
            bool missing = false;
            for (u32 i = 0; i < count; i++) {
                u64 tid = (u64)r32(ids + i * 8) | ((u64)r32(ids + i * 8 + 4) << 32);
                if (ipc.cmd() == 0x1005 && dlc.exists && dlc.title_id == tid) {
                    u32 at = out + i * 0x18;
                    w32(at + 0, (u32)tid); w32(at + 4, (u32)(tid >> 32));
                    w32(at + 8, 0); w32(at + 12, 0);
                    w32(at + 16, dlc.version); w32(at + 20, 0x40);
                } else {
                    missing = true;
                }
            }
            if (missing) ipc.result(TITLE_NOT_FOUND);
            else {
                ipc.ok(1, 4);
                ipc.set(2, ids_desc); ipc.set(3, ids);
                ipc.set(4, out_desc); ipc.set(5, out);
            }
            break;
        }
        case 0x1007: {  // ListDataTitleTicketInfos(count, title_id u64, first, out_desc, out)
            u32 count = ipc[1], first = ipc[4], out_desc = ipc[5], out = ipc[6];
            u64 tid = (u64)ipc[2] | ((u64)ipc[3] << 32);
            if (dlc.exists && dlc.title_id == tid && first == 0 && count > 0) {
                w32(out + 0, (u32)tid); w32(out + 4, (u32)(tid >> 32));
                w32(out + 8, 0); w32(out + 12, 0);
                w32(out + 16, dlc.version); w32(out + 20, 0);
                ipc.ok(2, 2);
                ipc.set(2, 1);
                ipc.set(3, out_desc); ipc.set(4, out);
            } else {
                ipc.ok(2, 2);
                ipc.set(2, 0);
                ipc.set(3, out_desc); ipc.set(4, out);
            }
            break;
        }
        case 0x1006:  // GetNumDataTitleTickets
        case 0x1009:  // IsDataTitleInUse
            ipc.result(TITLE_NOT_FOUND);
            break;
        default:
            unimplemented(ipc);
        }
    }
};

void register_misc() {
    register_service(std::make_shared<Ptm>("ptm:u"));
    register_service(std::make_shared<Ptm>("ptm:sysm"));
    register_service(std::make_shared<Ac>("ac:u"));
    register_service(std::make_shared<Ac>("ac:i"));
    register_service(std::make_shared<Frd>("frd:u"));
    register_service(std::make_shared<Frd>("frd:a"));
    register_service(std::make_shared<Ndm>("ndm:u"));
    register_service(std::make_shared<Cecd>("cecd:u"));
    register_service(std::make_shared<Boss>("boss:U"));
    register_service(std::make_shared<Mic>("mic:u"));
    register_service(std::make_shared<Ir>("ir:USER"));
    register_service(std::make_shared<Ir>("ir:u"));
    register_y2r();
    register_service(std::make_shared<NimAoc>("nim:aoc"));
    register_service(std::make_shared<Uds>("nwm::UDS"));
    register_service(std::make_shared<SslC>("ssl:C"));
    register_service(std::make_shared<AmApp>("am:app"));
    register_service(std::make_shared<OfflineInit>("http:C"));
    register_service(std::make_shared<OfflineInit>("act:u"));
    for (const char *n : {"news:u", "cam:u", "soc:U", "dlp:FKCL", "dlp:SRVR",
                          "pxi:dev", "qtm:u", "csnd:SND"})
        register_service(std::make_shared<Generic>(n));
}

void register_all_services() {
    register_apt();
    register_fs();
    register_cfg();
    register_gsp();
    register_hid();
    register_dsp();
    register_misc();
    register_ro();
}

// ---- shared system font (APT GetSharedFont): the BCFNT from system archive 0004009B00014002, LZ11-decompressed
// after a 0x80-byte header (status 2 = loaded, region, size), with its section pointers relocated to the
// address where the game sees the block. The block is in the linear heap: the GPU samples the glyph sheets.
static std::vector<u8> lz11(const std::vector<u8> &d) {
    if (d.size() < 4 || d[0] != 0x11) return {};
    size_t size = d[1] | d[2] << 8 | d[3] << 16, p = 4;
    if (!size && d.size() >= 8) size = d[4] | d[5] << 8 | d[6] << 16 | (size_t)d[7] << 24, p = 8;
    std::vector<u8> out;
    out.reserve(size);
    while (out.size() < size && p < d.size()) {
        u8 flags = d[p++];
        for (int b = 0; b < 8 && out.size() < size && p < d.size(); b++) {
            if (!(flags & (0x80 >> b))) {
                out.push_back(d[p++]);
                continue;
            }
            size_t len, disp;
            u8 x = d[p];
            if (x >> 4 == 0) {
                len = ((x & 15) << 4 | d[p + 1] >> 4) + 0x11;
                disp = ((d[p + 1] & 15) << 8 | d[p + 2]) + 1;
                p += 3;
            } else if (x >> 4 == 1) {
                len = ((x & 15) << 12 | d[p + 1] << 4 | d[p + 2] >> 4) + 0x111;
                disp = ((d[p + 2] & 15) << 8 | d[p + 3]) + 1;
                p += 4;
            } else {
                len = (x >> 4) + 1;
                disp = ((x & 15) << 8 | d[p + 1]) + 1;
                p += 2;
            }
            if (disp > out.size()) return {};
            for (size_t i = 0; i < len && out.size() < size; i++) out.push_back(out[out.size() - disp]);
        }
    }
    return out;
}

// Rebases the section pointers of the font at addr + 0x80 so that they point inside the block at addr, and marks
// it resolved ("CFNU", as the system's copy is: the font library would otherwise add its address again).
static void relocate_shared_font(u32 addr) {
    u32 cfnt = addr + 0x80;
    if (memcmp(gptr(cfnt), "CFNT", 4) && memcmp(gptr(cfnt), "CFNU", 4)) return;
    memcpy(gptr(cfnt), "CFNU", 4);
    u32 nblocks = r32(cfnt + 0x10), first = cfnt + r16(cfnt + 6);
    u32 cmap = 0, cmap_ptr = 0, at = first;
    for (u32 i = 0; i < nblocks; i++, at += r32(at + 4)) {
        if (!cmap && !memcmp(gptr(at), "CMAP", 4)) cmap = at;
        if (!memcmp(gptr(at), "FINF", 4)) cmap_ptr = r32(at + 24);
    }
    if (!cmap || !cmap_ptr) return;
    u32 delta = (cmap + 8) - cmap_ptr;  // where the pointers assume the font is vs where it is
    if (!delta) return;
    at = first;
    for (u32 i = 0; i < nblocks; i++, at += r32(at + 4)) {
        auto fix = [&](u32 a) { if (r32(a)) w32(a, r32(a) + delta); };
        if (!memcmp(gptr(at), "FINF", 4)) { fix(at + 16); fix(at + 20); fix(at + 24); }
        else if (!memcmp(gptr(at), "TGLP", 4)) fix(at + 28);
        else if (!memcmp(gptr(at), "CWDH", 4)) fix(at + 12);
        else if (!memcmp(gptr(at), "CMAP", 4)) fix(at + 16);
    }
}

std::shared_ptr<SharedMem> load_shared_font() {
    std::vector<u8> font = lz11(system_archive_file(0x0004009B00014002ull, "/cbf_std.bcfnt.lz"));
    const u32 size = 0x332000;
    if (font.empty() || font.size() > size - 0x80) {
        LOG("[apt] shared font: system archive 0004009b00014002 missing or unreadable (%zu bytes)\n", font.size());
        return nullptr;
    }
    auto sm = std::make_shared<SharedMem>();
    sm->name = "shared font";
    sm->size = size;
    sm->backing = alloc_linear(size);
    if (!sm->backing) {
        LOG("[apt] shared font: no linear memory left\n");
        return nullptr;
    }
    memset(gptr(sm->backing), 0, size);
    memcpy(gptr(sm->backing + 0x80), font.data(), font.size());
    w32(sm->backing, 2);  // loaded
    w32(sm->backing + 4, 1);
    w32(sm->backing + 8, (u32)font.size());
    relocate_shared_font(sm->backing);
    sm->on_move = relocate_shared_font;
    LOG("[apt] shared font: %zu bytes at %08x\n", font.size(), sm->backing);
    return sm;
}

}  // namespace kernel
