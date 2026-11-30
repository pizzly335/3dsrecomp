// Fire Emblem: Awakening (Kakusei JP Rev 1, 0004000000072000) runtime enhancements,
// inspired by Zelkin1/fe-awakening-recomp: 16:9 3D camera projection and dynamic battle speed.
#pragma once

namespace awakening {
bool active();
void init();
bool in_battle();
int effective_speed();
// applies g_settings.battle_glow: 0 sharp glow (scaled frame copy), 1 soft (1x, as on the 3DS), 2 off (anti-ghost patch)
void apply_battle_glow();
}  // namespace awakening
