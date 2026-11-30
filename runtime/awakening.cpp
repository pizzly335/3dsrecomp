#include "awakening.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "loader.h"
#include "rt.h"
#include "settings.h"

// Anti-ghosting (the community cheat "001c8404 E3A01002" for Kakusei): the routine at 0x1c8300 passes 4 as the
// second argument of f_0013ade0; 2 turns off the game's frame-blend afterimage. Read by the generated C at
// 0x1c8404 (generated/awakening/code_0001c.c, patched after tools/regen.sh). RECOMP_ANTIGHOST=1 turns it on.
extern "C" int g_awk_antighost = 0;
extern "C" int g_gpu_post_1x;  // (gpu/hw.cpp)

namespace awakening {
namespace {

constexpr u64 kKakuseiJpTid = 0x0004000000072000ULL;
// Perspective projection matrix builder f_00345054(Camera *r0, Mtx44 *r1, u32 r2)
constexpr u32 kProjBuilderAddr = 0x00345054;
// BattleProc::Tick virtual slot 4 (vtable 0x48a1f4)
constexpr u32 kBattleTickAddr = 0x00129258;
// Global BattleManager* singleton in .bss
constexpr u32 kBattleMgrPtr = 0x004CE95C;

std::atomic<u64> last_battle_frame{0};

void proj_builder_hook(CPU *c) {
    const u32 cam = c->r[0], out_mtx = c->r[1], a2 = c->r[2], a3 = c->r[3];
    const u32 ret = rt_guest_call(c, kProjBuilderAddr, cam, out_mtx, a2, a3);
    if (g_settings.widescreen && cam >= 0x00100000 && out_mtx >= 0x00100000) {
        const u32 params = r32(cam + 0x1C);
        const u8 proj_type = r8(cam + 0x08);
        if (params >= 0x00100000 && proj_type != 4) {
            float aspect = 0.0f;
            memcpy(&aspect, gptr(params + 0x0C), sizeof(float));
            // Top-screen cameras use 5:3 (1.6667f); bottom-screen cameras use 4:3 (1.3333f).
            // Widening 5:3 by 16/15 produces true unstretched 16:9 (1.7778f) 3D FOV.
            if (aspect >= 1.58f && aspect <= 1.75f) {
                float m00 = 0.0f;
                memcpy(&m00, gptr(out_mtx + 0x00), sizeof(float));
                m00 *= (15.0f / 16.0f);
                memcpy(gptr(out_mtx + 0x00), &m00, sizeof(float));
            }
        }
    }
    c->r[0] = ret;
    c->pc = c->r[14];
}

void battle_tick_hook(CPU *c) {
    const u32 self = c->r[0], a1 = c->r[1], a2 = c->r[2], a3 = c->r[3];
    if (r32(kBattleMgrPtr) != 0) {
        last_battle_frame.store(g_frame, std::memory_order_relaxed);
    }
    const u32 ret = rt_guest_call(c, kBattleTickAddr, self, a1, a2, a3);
    c->r[0] = ret;
    c->pc = c->r[14];
}

}  // namespace

bool active() {
    return g_game.program_id == kKakuseiJpTid;
}

void init() {
    if (!active()) return;
    apply_battle_glow();
    if (const char *e = getenv("RECOMP_ANTIGHOST")) g_awk_antighost = atoi(e) != 0;
    rt_add_dispatch_hook(kProjBuilderAddr, proj_builder_hook);
    rt_add_dispatch_hook(kBattleTickAddr, battle_tick_hook);
    LOG("[awakening] registered 16:9 projection hook (0x%08x) and battle speed hook (0x%08x)\n",
        kProjBuilderAddr, kBattleTickAddr);
}

bool in_battle() {
    if (!active()) return false;
    const u64 last = last_battle_frame.load(std::memory_order_relaxed);
    return last > 0 && g_frame >= last && (g_frame - last) <= 4 && r32(kBattleMgrPtr) != 0;
}

void apply_battle_glow() {
    if (!active()) return;
    g_gpu_post_1x = g_settings.battle_glow == 1;
    g_awk_antighost = g_settings.battle_glow == 2;
}

int effective_speed() {
    if (in_battle() && g_settings.battle_speed != 100) {
        return std::clamp(g_settings.speed * g_settings.battle_speed / 100, 25, 800);
    }
    return g_settings.speed;
}

}  // namespace awakening
