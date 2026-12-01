// The hardware GPU backends (pica.h's HwBackend): which one runs, and the frontend's calls that go to it. Metal
// (metal.mm, Apple) and Vulkan (vulkan.cpp, RECOMP_VULKAN) register themselves by defining metal_backend() and
// vulkan_backend(); the weak definitions below stand in for the ones not built. Without a backend the software
// renderer draws everything.
#include <algorithm>
#include <cstring>
#ifdef __APPLE__
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

#include "gpu/pica.h"

// Post-processing frame copies at 1x, as before the scaled path (GPU_POST_1X=1 at launch; set at run time by a
// game's settings, e.g. Fire Emblem Awakening's "Battle glow: Soft").
extern "C" int g_gpu_post_1x = 0;
// Ambient occlusion on 3D scenes (settings "ambient_occlusion", Esc menu; GPU_AO=0/1 overrides). Metal only.
extern "C" int g_gpu_ao = 0;
// Model smoothing on lit 3D draws (settings "model_smoothing", Esc menu; GPU_SMOOTH=0/1 overrides). Metal only.
extern "C" int g_gpu_smooth = 0;

namespace gpu {

const HwBackend *g_hw = nullptr;

__attribute__((weak)) const HwBackend *metal_backend() { return nullptr; }
__attribute__((weak)) const HwBackend *vulkan_backend() { return nullptr; }

namespace {
// settings given before a backend started, applied when one does
int pending_filter = -1;
int pending_hd = -1;
bool clear_after_top = false, key_black_bottom = false;

// GPU_BACKEND=metal|vulkan names one; otherwise the first built (Metal, then Vulkan)
bool wanted(const HwBackend *b) {
    const char *be = getenv("GPU_BACKEND");
    return b && (!be || !*be || strcmp(be, b->name) == 0);
}
}  // namespace

bool hw_init() {
    static bool tried = false;
    if (tried) return g_hw != nullptr;
    tried = true;
    const char *be = getenv("GPU_BACKEND");
    if (be && strcmp(be, "sw") == 0) return false;
    for (const HwBackend *b : {metal_backend(), vulkan_backend()}) {
        if (!wanted(b) || !b->init()) continue;
        g_hw = b;
        if (pending_filter >= 0) b->set_texture_filter(pending_filter);
        if (pending_hd >= 0 && b->set_hd_textures) b->set_hd_textures(pending_hd != 0);
        if (clear_after_top) b->set_clear_after_top_transfer(true);
        if (key_black_bottom) b->set_key_black_bottom(true);
        return true;
    }
    if (be && *be) LOG("gpu: no %s backend here, using the software renderer\n", be);
    return false;
}

bool get_display_image_for(u32 fb_paddr, u32 stride, u32 lines, const u32 **rgba, int *w, int *h) {
    return g_hw && g_hw->get_display_image_for(fb_paddr, stride, lines, rgba, w, h);
}
u64 use_display_image(u32 fb_paddr, u32 stride, u32 lines, u64 have, const std::function<void(const ScreenImage &)> &fn) {
    return g_hw ? g_hw->use_display_image(fb_paddr, stride, lines, have, fn) : 0;
}
namespace {
std::vector<std::string> present_exts;
}
void set_present_extensions(const std::vector<std::string> &exts) { present_exts = exts; }
const std::vector<std::string> &present_extensions() { return present_exts; }
bool present_device(PresentDevice *pd) { return g_hw && g_hw->present_device && g_hw->present_device(pd); }
u64 present_image_create(int w, int h) { return g_hw && g_hw->present_image_create ? g_hw->present_image_create(w, h) : 0; }
void present_image_destroy(u64 image) {
    if (g_hw && g_hw->present_image_destroy && image) g_hw->present_image_destroy(image);
}
void present_images_done() {
    if (g_hw && g_hw->present_images_done) g_hw->present_images_done();
}
void present_hold(bool on) {
    if (g_hw && g_hw->present_hold) g_hw->present_hold(on);
}
bool get_display_image(int screen, const u32 **rgba, int *w, int *h) {
    return g_hw && g_hw->get_display_image(screen, rgba, w, h);
}
void set_scale(int s) {
    if (g_hw) g_hw->set_scale(s);
}
int scale() { return g_hw ? g_hw->scale() : 0; }
bool scale_is_auto() { return g_hw && g_hw->scale_is_auto(); }
float busy() { return g_hw ? g_hw->busy() : 0; }
void set_texture_filter(int mode) {
    if (g_hw) g_hw->set_texture_filter(mode);
    else pending_filter = mode;
}
int texture_filter_count() { return g_hw ? g_hw->texture_filter_count() : 1; }
const char *texture_filter_name(int mode) { return g_hw ? g_hw->texture_filter_name(mode) : "Off"; }
void set_hd_textures(bool on) {
    if (g_hw && g_hw->set_hd_textures) g_hw->set_hd_textures(on);
    else pending_hd = on ? 1 : 0;
}
std::atomic<long long> g_hd_cache_budget{-1};
int hd_cache_auto_mb() {
    static const int mb = [] {
        long long ram = 0;
#ifdef __APPLE__
        size_t n = sizeof ram;
        if (sysctlbyname("hw.memsize", &ram, &n, nullptr, 0) != 0) ram = 0;
#else
        ram = (long long)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE);
#endif
        return (int)std::min<long long>(ram / 8 >> 20, 4096);
    }();
    return mb;
}
void set_hd_cache_mb(int mb) {
    static const char *env = getenv("GPU_HD_CACHE_MB");
    if (env) mb = atoi(env);
    g_hd_cache_budget = mb < 0 ? 0 : (long long)(mb ? mb : hd_cache_auto_mb()) << 20;
}
void set_clear_after_top_transfer(bool on) {
    clear_after_top = on;
    if (g_hw) g_hw->set_clear_after_top_transfer(on);
}
void set_key_black_bottom(bool on) {
    key_black_bottom = on;
    if (g_hw) g_hw->set_key_black_bottom(on);
}

// build step (no backend started): the backend GPU_BACKEND names, else the first built that precompiles shaders
int emit_shaders(int argc, char **argv) {
    for (const HwBackend *b : {metal_backend(), vulkan_backend()})
        if (wanted(b) && b->emit_shaders) return b->emit_shaders(argc, argv);
    LOG("--emit-shaders: no GPU backend here precompiles shaders\n");
    return 1;
}

}  // namespace gpu
