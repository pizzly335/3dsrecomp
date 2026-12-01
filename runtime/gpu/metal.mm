// Metal backend: rasterization and the whole fragment pipeline (textures, fragment lighting, TEV,
// fog, alpha / stencil / depth tests, blending, logic ops) run on the GPU at an internal resolution
// scale (changeable while running), optionally multisampled. Vertex programs run as compute kernels;
// clipping, culling and snapping in the shared vertex shader. Guest memory stays authoritative: render targets are synchronised with it
// (hash-checked, once per command list) before drawing, and written back (downsampled to 1x, PICA tiled format)
// lazily, when a GPU operation reads them. Texture copies and tiled-to-tiled transfers of render targets, and
// draws sampling the results, stay on the GPU. A command list's passes share one command buffer.
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <compression.h>
#include <mach-o/dyld.h>
#include <dlfcn.h>
#include <execinfo.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <thread>
#include <cstdarg>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "gpu/fsgen.h"
#include "gpu/hwshared.h"
#include "gpu/vsblob.h"
#include "gpu/pica.h"
#include "gpu/texfilter.h"
#include "loader.h"

// GPU_PTRACE="from,to": log every flush (render target), draw (blend, depth, sampled textures), texture copy and
// display transfer between those VBlanks -- to map a game's post-processing chain.
extern u64 g_frame;
static bool ptrace_on() {
    static long lo = -1, hi = -1;
    static bool init = false;
    if (!init) {
        init = true;
        if (const char *e = getenv("GPU_PTRACE")) sscanf(e, "%ld,%ld", &lo, &hi);
    }
    return lo >= 0 && (long)g_frame >= lo && (long)g_frame <= hi;
}


// GPU_WB_LOG=1: log each write-back of a GPU target to guest memory (a GPU->CPU read), with who asked for it
static void wb_log(const char *kind, u32 addr, u32 w, u32 h) {
    static const bool on = getenv("GPU_WB_LOG") != nullptr;
    if (!on) return;
    void *fr[8];
    const int n = backtrace(fr, 8);
    char chain[512] = "";
    for (int i = 2; i < n; i++) {
        Dl_info di;
        const char *nm = dladdr(fr[i], &di) && di.dli_sname ? di.dli_sname : "?";
        if (strlen(chain) + strlen(nm) + 4 < sizeof chain) strcat(strcat(chain, i > 2 ? " < " : ""), nm);
    }
    LOG("wb %llu %s %08x %ux%u: %s\n", (unsigned long long)g_frame, kind, addr, w, h, chain);
}

// Draw numbering within a VBlank, and from the last large texture copy of the frame (a post-processing chain
// usually starts with one): GPU_SKIP_DRAW="i,j,..." skips those draws each frame; "pK" counts from that copy.
static u64 fd_frame = ~0ull;
static int fd_count = 0, fd_post = 1 << 30;
static int frame_draw_base(size_t n) {
    if (g_frame != fd_frame) fd_frame = g_frame, fd_count = 0, fd_post = 1 << 30;
    const int b = fd_count;
    fd_count += (int)n;
    return b;
}
static void frame_draw_mark_copy() {
    if (g_frame != fd_frame) fd_frame = g_frame, fd_count = 0;
    fd_post = fd_count;
}
static bool skip_draw_idx(int i) {
    static std::vector<std::pair<bool, int>> v = [] {
        std::vector<std::pair<bool, int>> r;
        if (const char *e = getenv("GPU_SKIP_DRAW"))
            for (const char *p = e; *p;) {
                const bool post = *p == 'p';
                char *end;
                r.push_back({post, (int)strtol(p + post, &end, 10)});
                p = *end ? end + 1 : end;
            }
        return r;
    }();
    for (auto [post, x] : v)
        if (post ? i - fd_post == x : i == x) return true;
    return false;
}

extern std::string g_save_base;

namespace gpu {

// the backend's hooks (pica.h's HwBackend; the table is at the end of this file)
bool metal_init();
void metal_flush(const RTConfig &rt, const MBatch &b);
const void *metal_vs_kernel(const ShaderProgram *p, u32 entry, const ShaderSetup &s);
void metal_guest_read(u32 paddr, u32 size);
void metal_guest_written(u32 paddr, u32 size, bool definite = true);
void metal_guest_prewrite(u32 paddr, u32 size);
void metal_writeback_all();
void metal_poll();
bool metal_texture_copy(u32 in_paddr, u32 out_paddr, u32 size, u32 in_width, u32 in_gap, u32 out_width, u32 out_gap);
bool metal_gpu_transfer(u32 in_paddr, u32 out_paddr, u32 in_dims, u32 out_dims, u32 flags);
bool metal_surface_for(u32 addr, u32 w, u32 h, u32 fmt);
void metal_end_list();
bool metal_defer_transfer(u32 in_paddr, u32 out_paddr, u32 in_dims, u32 out_dims, u32 flags, u32 out_size);
void metal_display_transfer(u32 in_paddr, u32 out_paddr, u32 in_dims, u32 out_dims, u32 flags);
bool metal_gpu_made(u32 paddr, u32 size);
void metal_note_gpu_output(u32 paddr, u32 size);
void metal_set_texture_filter(int mode);
u64 metal_present_image_create(int w, int h);
void metal_present_images_done();
void metal_present_image_destroy(u64 image);

namespace {

// shaders compiled at run time without fast math, as the precompiled ones (MTLMathModeSafe; before macOS 15 and
// iOS 18, which iPhones and iPads may still run, the older switch)
MTLCompileOptions *safe_math_options() {
    MTLCompileOptions *opt = [MTLCompileOptions new];
    if (@available(macOS 15.0, iOS 18.0, *)) {
        opt.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    return opt;
}

// ---------------------------------------------------------------- shader sources
// the vertex shader shared by all pipelines: vertices in the OutVertex layout (shaded by a compute
// kernel or the CPU), PICA clipping (z planes, w > 0, user plane) as clip distances, x/y clipped by
// Metal, snapping to the PICA's 1/16 pixel grid, quaternions flipped toward the triangle's first vertex
const char *kVertexMSL =
#include "vertex.metal.inc"
    ;

// helpers for the compute kernels translated from vertex programs (shader_msl() in shader.cpp)
const char *kVsCommonMSL =
#include "vs_common.metal.inc"
    ;


const char *kKernelsMSL =
#include "kernels.metal.inc"
    ;
const char *kSmoothMSL =
#include "smooth.metal.inc"
    ;


// ---------------------------------------------------------------- device state
id<MTLDevice> dev;
id<MTLCommandQueue> queue;
id<MTLComputePipelineState> k_rot, k_xfer, k_snap, k_enc, k_dec, k_dec_depth, k_enc_depth, k_tconv;
u32 S = 1;                     // internal resolution scale
u32 MS = 1;                    // MSAA samples per pixel of the scaled render targets (GPU_MSAA)
// colour render targets (and the pipelines drawing into them, the GPU snapshots of them): half float, so blending
// and the post-processing chain keep more than 8 bits (no banding in glows and gradients); the display conversion
// dithers down to 8 bits (k_rot). GPU_COLOR8=1: 8-bit targets as before.
MTLPixelFormat kColorPF = MTLPixelFormatRGBA16Float;
// The multisampled targets live in tile memory only (memoryless): each pass resolves them into the single-sample
// targets and the next one restores its samples from those, instead of loading and storing every sample through
// memory between passes (most of the GPU's time at high scales). Earlier passes' edges stay antialiased (resolved);
// only depth loses its subsamples between passes.
bool ms_memoryless = false;
u32 aniso = 1;                 // max anisotropy of linearly filtered textures (GPU_ANISO)
bool scale_fixed = false;      // GPU_SCALE given (else the frontend sizes it to the window)
constexpr u32 kDefaultMSAA = 4, kDefaultAniso = 16;
std::atomic<u32> want_scale{0};  // scale change requested by set_scale(), applied by the GX thread
id<MTLRenderPipelineState> p_rcolor, p_rdepth;  // restore a multisampled target from its resolved copy
id<MTLComputePipelineState> k_ao, k_ao_blur;
id<MTLComputePipelineState> k_mg_down, k_mg_blur;  // magic glow
id<MTLComputePipelineState> k_shadow_blur;          // soft shadows
id<MTLComputePipelineState> k_bloom_curve;          // modern bloom
id<MTLRenderPipelineState> p_mg_comp;
id<MTLComputePipelineState> k_sm_acc, k_sm_proj, k_sm_borrow, k_sm_refine;  // model smoothing (shaders/smooth.metal)
id<MTLRenderPipelineState> p_ao_mul;  // multiplies a target's colour by the AO
id<MTLDepthStencilState> dss_off, dss_rdepth;
bool active = false;
bool tried = false;

// Time the GPU spends on our command buffers: the frontend's automatic resolution backs off when the GPU is
// saturated (gpu::busy), and RECOMP_STATS logs it every 2 s from metal_poll.
bool log_timing = false;
std::atomic<float> busy_frac{0};
constexpr float kEagerCommitBusy = 0.4f;  // (metal_end_list)
std::atomic<u64> vs_dispatches{0}, vs_verts{0}, vs_passes{0}, flushes{0};  // vertex kernel work, for the stats line
std::atomic<u64> cbs_made{0};                                                // command buffers, for the stats line
std::mutex busy_mtx;
double gpu_busy = 0, busy_end = 0;  // union of the command buffers' GPU execution intervals
id<MTLCommandBuffer> new_cb_raw() {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    cbs_made.fetch_add(1, std::memory_order_relaxed);
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
        std::lock_guard<std::mutex> lk(busy_mtx);
        const double b = std::max(c.GPUStartTime, busy_end);
        if (c.GPUEndTime > b) gpu_busy += c.GPUEndTime - b;
        busy_end = std::max(busy_end, c.GPUEndTime);
    }];
    return cb;
}

id<MTLBuffer> make_buffer(size_t n) {
    return [dev newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared];
}

// The passes of a command list (and the work that prepares them) share one command buffer, committed at the end of
// the list (metal_end_list) or as soon as other GPU work is made (new_cb), which must run after them. What the CPU
// writes for them (vertices, indices, uniforms, uploads) is carved out of large shared chunks (arena), which go back
// to chunk_free when the command buffer completes.
id<MTLCommandBuffer> cur_cb;
std::vector<id<MTLBuffer>> cur_chunks;
size_t chunk_off = 0;
size_t chunk_last = SIZE_MAX;  // offset of the last slice taken from the current chunk (the only one arena_trim may shrink)
std::mutex chunk_mtx;
std::vector<id<MTLBuffer>> chunk_free;
constexpr size_t kChunkBytes = 4u << 20, kMaxFreeChunks = 16;

// The open command buffer: a command list's passes, then what follows them (a transfer, a write-back) go into it in
// order; commit_list_cb sends it.
id<MTLCommandBuffer> list_cb() {
    if (!cur_cb) cur_cb = new_cb_raw();
    return cur_cb;
}
void commit_list_cb() {
    if (!cur_cb) return;
    std::vector<id<MTLBuffer>> chunks;
    chunks.swap(cur_chunks);
    chunk_off = 0;
    [cur_cb addCompletedHandler:^(id<MTLCommandBuffer>) {
        std::lock_guard<std::mutex> lk(chunk_mtx);
        for (id<MTLBuffer> b : chunks)
            if (chunk_free.size() < kMaxFreeChunks) chunk_free.push_back(b);
    }];
    [cur_cb commit];
    cur_cb = nil;
}

struct Slice {
    id<MTLBuffer> buf;
    size_t off;
    u8 *p;
};
// n bytes for the current list's command buffer (256-byte aligned)
Slice arena(size_t n) {
    n = (std::max<size_t>(n, 16) + 255) & ~(size_t)255;
    list_cb();
    if (cur_chunks.empty() || chunk_off + n > cur_chunks.back().length) {
        id<MTLBuffer> b = nil;
        {
            std::lock_guard<std::mutex> lk(chunk_mtx);
            for (size_t i = 0; i < chunk_free.size(); i++)
                if (chunk_free[i].length >= n) {
                    b = chunk_free[i];
                    chunk_free.erase(chunk_free.begin() + i);
                    break;
                }
        }
        if (!b) b = make_buffer(std::max(kChunkBytes, n));
        cur_chunks.push_back(b);
        chunk_off = 0;
    }
    Slice s{cur_chunks.back(), chunk_off, (u8 *)cur_chunks.back().contents + chunk_off};
    chunk_last = chunk_off;
    chunk_off += n;
    return s;
}
// gives back the end of the last slice taken (only `used` bytes of it were needed); a slice with others taken after
// it keeps its size (they lie beyond its end)
void arena_trim(const Slice &s, size_t used) {
    if (!cur_chunks.empty() && s.buf == cur_chunks.back() && s.off == chunk_last)
        chunk_off = std::min(chunk_off, s.off + ((used + 255) & ~(size_t)255));
}

// Shared buffers for data written by the CPU while earlier command buffers may still be in
// flight: taken from a pool and returned when the command buffer using them completes.
std::mutex pool_mtx;
std::vector<id<MTLBuffer>> pool_free;
id<MTLBuffer> pool_get(size_t n, id<MTLCommandBuffer> cb) {
    id<MTLBuffer> b = nil;
    {
        std::lock_guard<std::mutex> lk(pool_mtx);
        for (size_t i = 0; i < pool_free.size(); i++)
            if (pool_free[i].length >= n) {
                b = pool_free[i];
                pool_free.erase(pool_free.begin() + i);
                break;
            }
    }
    if (!b) b = make_buffer(n + n / 4 + 4096);
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (pool_free.size() < 32) pool_free.push_back(b);
    }];
    return b;
}
void ensure_buffer(id<MTLBuffer> __strong &b, size_t n) {
    if (!b || b.length < n) b = make_buffer(n + n / 2 + 4096);
}

// ---------------------------------------------------------------- render targets
struct GRT : TargetState {  // (the bookkeeping in hwshared.h)
    id<MTLTexture> tex;
    id<MTLTexture> stencil_view;  // tex's stencil as a texture (MSAA restore)
    id<MTLTexture> ms;       // with MSAA: the multisampled target, resolved into tex at the end of each pass
    u64 ao_dep = 0;          // ambient occlusion still to apply (ao_apply): the serial of the depth target of its scene
    bool scene = false;      // its last pass drew (or continued) a 3D scene (soft particles)
};
std::atomic<bool> clear_after_top{false};
std::atomic<bool> key_black_bottom{false};  // set_key_black_bottom

TargetList<GRT> rts;
GpuOutputs gpu_outs;  // (texture filter: guest memory holding GPU output)




GRT &get_rt(u32 addr, u32 w, u32 h, u32 fmt, bool depth) {
    for (auto &r : rts)
        if (r->addr == addr && r->w == w && r->h == h && r->fmt == fmt && r->depth == depth) return *r;
    static u64 next_id;
    auto r = std::make_unique<GRT>();
    r->serial = ++next_id;
    r->addr = addr;
    r->w = w;
    r->h = h;
    r->fmt = fmt;
    r->depth = depth;
    MTLTextureDescriptor *d = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:depth ? MTLPixelFormatDepth32Float_Stencil8 : kColorPF
                                     width:w * S
                                    height:h * S
                                 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
              (depth ? MTLTextureUsagePixelFormatView : MTLTextureUsageShaderWrite);
    r->tex = [dev newTextureWithDescriptor:d];
    if (MS > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = MS;
        d.usage = MTLTextureUsageRenderTarget;
        if (ms_memoryless) d.storageMode = MTLStorageModeMemoryless;
        r->ms = [dev newTextureWithDescriptor:d];
    }
    rts.push_back(std::move(r));
    return *rts.back();
}

// scratch depth target for render targets without a guest depth buffer
std::unordered_map<u64, id<MTLTexture>> scratch_depth;
id<MTLTexture> get_scratch_depth(u32 w, u32 h) {
    const u64 key = (u64)w << 32 | h;
    auto it = scratch_depth.find(key);
    if (it != scratch_depth.end()) return it->second;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                 width:w * S
                                                                                height:h * S
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModeMemoryless;  // cleared at the start of each pass, never stored
    d.usage = MTLTextureUsageRenderTarget;
    if (MS > 1) {
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = MS;
    }
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    scratch_depth[key] = t;
    return t;
}

id<MTLBuffer> stage_color, stage_depth, stage_stencil, stage_dbytes;

// GPU_LABELS=1: encoders are labelled (what they do and to which guest memory), for Instruments and GPU captures
bool labels_on = getenv("GPU_LABELS") != nullptr;
template <class E>
void label(E e, const char *fmt, ...) {
    if (!labels_on) return;
    char b[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    e.label = [NSString stringWithUTF8String:b];
}

// a dispatch of one thread per pixel of a w x h grid
void dispatch2d(id<MTLComputeCommandEncoder> ce, u32 w, u32 h) {
    [ce dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}
// ---------------------------------------------------------------- ambient occlusion
// Esc menu "Ambient occlusion" (g_gpu_ao, hw.cpp; GPU_AO=0/1 overrides). A pass that draws a 3D scene (at least
// kAoMinDraws draws that test and write depth) marks its colour target; the AO is applied when the scene is finished:
// before anything reads the target (copies, transfers, sampling, write-back) or draws into it without depth (the
// glow chain and the HUD come after, so they are not darkened).
extern "C" int g_gpu_ao;
constexpr int kAoMinDraws = 4;
bool ao_on() {
    static const char *e = getenv("GPU_AO");
    return e ? atoi(e) != 0 : g_gpu_ao != 0;
}
float ao_param(const char *name, float def) {
    const char *e = getenv(name);
    return e ? (float)atof(e) : def;
}
id<MTLTexture> ao_tex[2];
void ao_apply(GRT &col) {
    const u64 ds = col.ao_dep;
    col.ao_dep = 0;
    if (!k_ao || !p_ao_mul) return;
    GRT *dep = nullptr;
    for (auto &r : rts)
        if (r->serial == ds && r->depth) dep = r.get();
    if (!dep || !dep->tex || !col.tex) return;
    const u32 W = (u32)col.tex.width, H = (u32)col.tex.height;
    for (auto &t : ao_tex)
        if (!t || t.width != W || t.height != H) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                         width:W height:H mipmapped:NO];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            t = [dev newTextureWithDescriptor:d];
        }
    id<MTLCommandBuffer> cb = list_cb();
    const float p[4] = {ao_param("GPU_AO_RADIUS", 10.0f) * (float)S, ao_param("GPU_AO_STRENGTH", 0.9f),
                        ao_param("GPU_AO_MAX", 0.35f),
                        getenv("GPU_AO_DEBUG") ? -1.0f : ao_param("GPU_AO_FAR", 48.0f)};
    const float pb[4] = {(float)std::max(1u, S / 2), 0, 0, 0};
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "ambient occlusion %08x", col.addr);
    [ce setComputePipelineState:k_ao];
    [ce setTexture:dep->tex atIndex:0];
    [ce setTexture:ao_tex[0] atIndex:1];
    const float p2[4] = {ao_param("GPU_AO_NEAR", 0.015f), ao_param("GPU_AO_RANGE", 0.05f), 0, 0};
    [ce setBytes:p length:sizeof p atIndex:0];
    [ce setBytes:p2 length:sizeof p2 atIndex:1];
    dispatch2d(ce, W, H);
    [ce setComputePipelineState:k_ao_blur];
    [ce setTexture:ao_tex[0] atIndex:0];
    [ce setTexture:dep->tex atIndex:1];
    [ce setTexture:ao_tex[1] atIndex:2];
    [ce setBytes:pb length:sizeof pb atIndex:0];
    dispatch2d(ce, W, H);
    [ce endEncoding];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = col.tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    label(re, "apply ambient occlusion %08x", col.addr);
    [re setRenderPipelineState:p_ao_mul];
    [re setFragmentTexture:ao_tex[1] atIndex:0];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re endEncoding];
    col.ms_valid = false;  // (the multisampled copy, if kept, is older now)
    col.gpu_newer = true;
    col.version++;
}
void ao_apply_all() {
    for (auto &r : rts)
        if (r->ao_dep) ao_apply(*r);
}

// ---------------------------------------------------------------- soft particles
// An unlit sprite alpha-blended over a 3D scene (depth test without depth write) sampling a smoke or dust texture
// listed in the game's soft_particles.txt (games/<title id>/, by the hash in HD texture names)
// is drawn with a fragment shader that fades it where it meets the scene behind it (fsgen.cpp, DrawState::soft),
// instead of being cut off in a hard line where it passes through the floor or a wall. The shader reads a copy of
// the pass's depth (soft_dep), taken when the first such draw comes after draws that wrote depth: the pass's encoder
// is ended for it and resumed. GPU_SOFT=0 turns it off.
bool soft_on() {
    static const char *e = getenv("GPU_SOFT");
    return !e || atoi(e) != 0;
}
// a list of texture hashes (hash_bytes of the texture data, as in .hdtex names) in games/<title id>/<file>, one per
// line, '#' comments
const std::unordered_set<u64> &hash_list(const char *file) {
    static std::unordered_map<std::string, std::unordered_set<u64>> lists;
    auto it = lists.find(file);
    if (it != lists.end()) return it->second;
    std::unordered_set<u64> &set = lists[file];
    for (const std::string &p : {g_game.dir + "/" + file,
                                 std::string(RECOMP_SOURCE_DIR) + "/games/" + title_id_hex() + "/" + file}) {
        FILE *f = fopen(p.c_str(), "r");
        if (!f) continue;
        char line[256];
        while (fgets(line, sizeof line, f))
            if (line[0] != '#') {
                char *end;
                const u64 h = strtoull(line, &end, 16);
                if (end != line) set.insert(h);
            }
        fclose(f);
        LOG("gpu metal: %zu textures listed in %s\n", set.size(), p.c_str());
        break;
    }
    return set;
}
// is this texture's current content in the list (cached by list, texture and its content's XXH3)
bool listed_texture(const TexEntry *e, const char *file) {
    static std::unordered_map<std::string, std::unordered_map<u64, std::pair<u64, bool>>> known;
    if (!e || !e->size || hash_list(file).empty()) return false;
    auto &k = known[file][(u64)e->addr << 32 | e->w << 20 | e->h << 8 | e->fmt << 4 | e->levels];
    if (k.first != e->hash || !k.first) {
        const u8 *p = pptr(e->addr);
        k = {e->hash, p && hash_list(file).count(hash_bytes(p, e->size))};
    }
    return k.second;
}
bool soft_texture(const TexEntry *e) { return listed_texture(e, "soft_particles.txt"); }
// procedural effect variants (fsgen.cpp, DrawState::fx) for draws whose first texture is listed:
// 1 the sand haze (procedural_sand.txt, GPU_SAND=0 off), 2 magic runes (procedural_magic.txt, GPU_MAGIC=0 off),
// 4 modern dust (the smoke and dust puffs of soft_particles.txt, GPU_DUST=0 off, GPU_DUST_AMOUNT),
// 5 a screen vignette made lighter (vignette.txt, GPU_VIGNETTE: its opacity, default 0.5; 1 as the game)
u8 fx_draw(const DrawState &d) {
    if (!d.need_shade || !d.need_tex[0] || d.tex[0].null_tex || d.tex[0].surf || d.tex[0].type != 0) return 0;
    auto on = [](const char *env) {
        const char *e = getenv(env);
        return !e || atoi(e) != 0;
    };
    static const bool sand_on = on("GPU_SAND"), magic_on = on("GPU_MAGIC"), dust_on = on("GPU_DUST");
    if (sand_on && listed_texture(d.tex[0].face[0], "procedural_sand.txt")) return 1;
    if (magic_on && listed_texture(d.tex[0].face[0], "procedural_magic.txt")) return 2;
    if (dust_on && listed_texture(d.tex[0].face[0], "soft_particles.txt")) return 4;  // modern dust
    if (listed_texture(d.tex[0].face[0], "vignette.txt")) return 5;  // vignette opacity (GPU_VIGNETTE)
    return 0;
}
bool soft_draw(const DrawState &d) {
    // (lit draws are parts of models: hair, cloth, wings; sprites are unlit)
    if (!d.need_shade || !d.blend || !d.depth_test || d.depth_write || d.wbuffer || d.stencil || !d.color_write ||
        d.lighting)
        return false;
    // alpha blending only: additive sprites are spell glows, meant to stay bright where they cross a body or the ground
    if (d.eq_rgb != 0 || d.sf_rgb != 6 || d.df_rgb != 7 || !hw_blend(d)) return false;
    for (int k = 0; k < 3; k++)
        if (d.need_tex[k] && !d.tex[k].null_tex && !d.tex[k].surf && soft_texture(d.tex[k].face[0])) return true;
    return false;
}
id<MTLTexture> soft_dep;
// costs of the extra passes, logged every 30 s by metal_poll ("[gpu] extras")
struct {
    u64 soft_splits = 0, stored_ms_passes = 0, magic_passes = 0, shadow_blurs = 0, bloom_curves = 0;
} xstats;
// with memoryless MSAA targets a pass can't be resumed: a pass with soft particles draws into these stored ones
id<MTLTexture> soft_ms[2];
id<MTLTexture> soft_ms_for(id<MTLTexture> like, int i) {
    id<MTLTexture> __strong &t = soft_ms[i];
    if (!t || t.width != like.width || t.height != like.height || t.pixelFormat != like.pixelFormat) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:like.pixelFormat
                                                                                     width:like.width
                                                                                    height:like.height
                                                                                 mipmapped:NO];
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = like.sampleCount;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageRenderTarget;
        t = [dev newTextureWithDescriptor:d];
    }
    return t;
}

// encodes the colour target's GPU copy as guest memory (its format, tiled, 1x) into dst
void encode_guest_color(id<MTLComputeCommandEncoder> ce, const GRT &r, id<MTLBuffer> dst) {
    [ce setComputePipelineState:k_enc];
    [ce setTexture:r.tex atIndex:0];
    [ce setBuffer:dst offset:0 atIndex:0];
    const u32 prm[4] = {r.w, r.h, S, cbuf_to_pixfmt(r.fmt)};
    [ce setBytes:prm length:16 atIndex:1];
    dispatch2d(ce, r.w, r.h);
}



// makes the GPU copy of a render target match guest memory (sync_target): the guest bytes decoded into it, or a clear
// of the render pass for one value
LoadAction sync_rt(GRT &r, id<MTLCommandBuffer> cb) {
    LoadAction la = sync_target(r);
    if (!la.upload) return la;
    const u8 *p = pptr(r.addr);
    // otherwise the guest bytes as they are, decoded by the GPU
    const Slice raw = arena(rt_bytes(r));
    memcpy(raw.p, p, rt_bytes(r));
    if (!r.depth) {
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        label(ce, "upload %08x %ux%u", r.addr, r.w, r.h);
        [ce setComputePipelineState:k_dec];
        [ce setBuffer:raw.buf offset:raw.off atIndex:0];
        [ce setTexture:r.tex atIndex:0];
        const u32 prm[4] = {r.w, r.h, S, cbuf_to_pixfmt(r.fmt)};
        [ce setBytes:prm length:16 atIndex:1];
        dispatch2d(ce, r.w * S, r.h * S);
        [ce endEncoding];
        return la;
    }
    // depth / stencil: as scaled rows of values, copied into the target
    const u32 W = r.w * S, H = r.h * S;
    const Slice upd = arena((size_t)W * H * 4), ups = arena((size_t)W * H);
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "upload depth %08x %ux%u", r.addr, r.w, r.h);
    [ce setComputePipelineState:k_dec_depth];
    [ce setBuffer:raw.buf offset:raw.off atIndex:0];
    [ce setBuffer:upd.buf offset:upd.off atIndex:1];
    [ce setBuffer:ups.buf offset:ups.off atIndex:2];
    const u32 prm[4] = {r.w, r.h, S, r.fmt};
    [ce setBytes:prm length:16 atIndex:3];
    dispatch2d(ce, W, H);
    [ce endEncoding];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromBuffer:upd.buf sourceOffset:upd.off sourceBytesPerRow:W * 4 sourceBytesPerImage:(NSUInteger)W * H * 4
            sourceSize:MTLSizeMake(W, H, 1) toTexture:r.tex destinationSlice:0 destinationLevel:0
     destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionDepthFromDepthStencil];
    [be copyFromBuffer:ups.buf sourceOffset:ups.off sourceBytesPerRow:W sourceBytesPerImage:(NSUInteger)W * H
            sourceSize:MTLSizeMake(W, H, 1) toTexture:r.tex destinationSlice:0 destinationLevel:0
     destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionStencilFromDepthStencil];
    [be endEncoding];
    return la;
}

// the GX thread waits for the GPU (GPU_STATS: logged when it actually had to wait)
void wait_cb(id<MTLCommandBuffer> cb, const char *why, u32 addr) {
    if (!g_stats) {
        [cb waitUntilCompleted];
        return;
    }
    const double t0 = now_ms();
    [cb waitUntilCompleted];
    const double t = now_ms() - t0;
    if (t > 0.05) LOG("gpu metal: waited %.2f ms for the GPU (%s %08x)\n", t, why, addr);
}


// write a colour target's GPU contents back to guest memory (box-filtered to 1x)
void write_back_color(GRT &r) {
    if (r.ao_dep) ao_apply(r);
    if (!guest_kept(r, "metal")) return;
    wb_log("colour", r.addr, r.w, r.h);
    ensure_buffer(stage_color, rt_bytes(r));
    id<MTLCommandBuffer> cb = list_cb();
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "write-back %08x %ux%u", r.addr, r.w, r.h);
    encode_guest_color(ce, r, stage_color);
    [ce endEncoding];
    commit_list_cb();
    wait_cb(cb, "colour write-back", r.addr);  // also waits for all earlier work on the queue
    r.hash = copy_hash(pptr(r.addr), (const u8 *)stage_color.contents, rt_bytes(r));
    r.checked = g_frame.load(std::memory_order_relaxed);
    r.synced = true;
    r.gpu_newer = false;
}

// write a depth target's GPU contents back to guest memory (top-left sample of each pixel)
void write_back_depth(GRT &r) {
    if (!guest_kept(r, "metal")) return;
    wb_log("depth", r.addr, r.w, r.h);
    const u32 W = r.w * S, H = r.h * S;
    ensure_buffer(stage_depth, (size_t)W * H * 4);
    ensure_buffer(stage_stencil, (size_t)W * H);
    id<MTLCommandBuffer> cb = list_cb();
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromTexture:r.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(W, H, 1) toBuffer:stage_depth destinationOffset:0
    destinationBytesPerRow:W * 4 destinationBytesPerImage:(NSUInteger)W * H * 4
                options:MTLBlitOptionDepthFromDepthStencil];
    [be copyFromTexture:r.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(W, H, 1) toBuffer:stage_stencil destinationOffset:0
    destinationBytesPerRow:W destinationBytesPerImage:(NSUInteger)W * H
                options:MTLBlitOptionStencilFromDepthStencil];
    [be endEncoding];
    // into guest memory's format (unchanged where a format has no stencil or fewer depth bytes)
    ensure_buffer(stage_dbytes, rt_bytes(r));
    u8 *p = pptr(r.addr);
    memcpy(stage_dbytes.contents, p, rt_bytes(r));
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "write-back depth %08x %ux%u", r.addr, r.w, r.h);
    [ce setComputePipelineState:k_enc_depth];
    [ce setBuffer:stage_depth offset:0 atIndex:0];
    [ce setBuffer:stage_stencil offset:0 atIndex:1];
    [ce setBuffer:stage_dbytes offset:0 atIndex:2];
    const u32 prm[4] = {r.w, r.h, S, r.fmt};
    [ce setBytes:prm length:16 atIndex:3];
    dispatch2d(ce, r.w, r.h);
    [ce endEncoding];
    commit_list_cb();
    wait_cb(cb, "depth write-back", r.addr);
    r.hash = copy_hash(p, (const u8 *)stage_dbytes.contents, rt_bytes(r));
    r.gpu_newer = false;
    r.checked = g_frame.load(std::memory_order_relaxed);
    r.synced = true;
}

// ---------------------------------------------------------------- textures and samplers
// Decoded textures as Metal textures, by guest address and layout. With a texture filter (set_texture_filter,
// GPU_TEX_FILTER) the 2D textures the game samples are upscaled once per decoded content by compute kernels
// (gpu/texfilter.mm): level 0 is the upscaled image, the next levels down to the original size are reduced from
// it, and the game's own levels follow (its level l is level l + ul), so get_sampler shifts the LOD clamps.
struct MTex {
    u64 hash = 0;
    id<MTLTexture> tex;
    int req = 0;               // texture filter requested when it was made (0: none)
    u32 ul = 0;                // log2 of the upscale factor (0: not upscaled)
    bool hd = false;           // loaded from an authored .hdtex replacement
    bool hd_wait = false;      // an .hdtex for it is being read on a worker thread: ask again (try_load_hd_texture)
    u32 wraps = 0;             // wrap modes of the neighbourhood it was upscaled with
    size_t bytes = 0;          // GPU memory of an upscaled texture (with src and mid)
    u64 last_use = 0;          // flush_no
    u32 changes = 0;           // content changes seen
    u64 win_start = 0;         // complete re-upscales since win_start (flush_no): textures the game keeps
    u32 win_changes = 0;       // rewriting completely (video) are no longer upscaled
    // A texture the game has rewritten (animated tiles in an atlas) keeps what its upscaled image was made
    // from, so that the next updates only redo the 8x8 tiles that changed.
    id<MTLTexture> src, mid;   // level 0 as decoded; the sharp filter's 2x image (at 4x)
    std::vector<u32> prev;     // level 0 as decoded (CPU copy, compared with the new contents)
};
std::unordered_map<u64, MTex> tex_cache;
// (sizes are below 2048, formats and level counts below 16)
u64 tex_key(const TexEntry &e) { return (u64)e.addr << 32 | e.w << 20 | e.h << 8 | e.fmt << 4 | e.levels; }
std::atomic<int> want_filter{0};  // set_texture_filter (any thread), applied by the GX thread at the next flush
int tf_mode = 0;
std::atomic<bool> want_hd{true};  // set_hd_textures (any thread), applied by the GX thread at the next flush
bool hd_on = true;

struct HdTexHeader {
    char magic[4];
    u32 version;
    u32 base_w, base_h, fmt, scale, levels, channels;
    u32 raw_bytes, comp_bytes;
};

id<MTLTexture> try_load_hd_texture(const TexEntry *e, u32 *out_ul, bool *pending = nullptr) {
    // Mipmapped textures (3D models, maps) work too: the file's name hashes all of the game's levels, as uploaded;
    // the HD level 0 is loaded and the whole mip chain is rebuilt from it on the GPU.
    if (!e || !e->size) return nil;
    static const bool log_misses = getenv("GPU_HD_LOG_MISSES") != nullptr;
    static std::unordered_set<std::string> missed;
    static bool indexed = false;
    static std::unordered_set<std::string> hd_files;
    if (!indexed) {
        indexed = true;
        std::error_code ec;
        for (const auto &de : std::filesystem::directory_iterator(g_game.dir + "/hdtextures", ec))
            if (de.is_regular_file(ec)) hd_files.insert(de.path().filename().string());
    }
    if (hd_files.empty()) return nil;
    const u8 *raw_guest = pptr(e->addr);
    if (!raw_guest) return nil;
    const u64 hb = hash_bytes(raw_guest, e->size);
    char fname[128];
    snprintf(fname, sizeof fname, "tex_%ux%u_%u_%016llx.hdtex",
             e->w, e->h, e->fmt, (unsigned long long)hb);
    if (!hd_files.count(fname)) {
        // GPU_HD_DUMP=<dir>: each texture without an HD file once, as uploaded (all levels), for making one:
        // <dir>/<name>.bin (raw guest bytes) and a line in <dir>/index.tsv (name, levels, frame)
        static const char *dump_dir = getenv("GPU_HD_DUMP");
        const bool first = missed.insert(fname).second;
        if (log_misses && first) LOG("gpu metal: no HD texture %s (levels %u)\n", fname, e->levels);
        if (dump_dir && first) {
            const std::string base = std::string(dump_dir) + "/" + fname;
            if (FILE *df = fopen((base + ".bin").c_str(), "wb")) {
                fwrite(raw_guest, 1, e->size, df);
                fclose(df);
            }
            if (FILE *ix = fopen((std::string(dump_dir) + "/index.tsv").c_str(), "a")) {
                fprintf(ix, "%s\t%u\t%llu\n", fname, e->levels, (unsigned long long)g_frame.load());
                fclose(ix);
            }
        }
        return nil;
    }
    // HD textures loaded before stay in memory by content (the file name), not by where the game keeps them: a
    // unit's textures land at other addresses in its next battle, and the GPU texture cache (by address) has let them
    // go by then. Least recently used ones go beyond the budget (set_hd_cache_mb: the menu's "HD texture memory").
    struct HdCached {
        id<MTLTexture> tex;
        u32 ul;
        size_t bytes;
        u64 used;
    };
    static std::unordered_map<std::string, HdCached> hd_cache;
    static size_t hd_cache_bytes = 0;
    static u64 hd_tick = 0;
    if (auto ci = hd_cache.find(fname); ci != hd_cache.end()) {
        ci->second.used = ++hd_tick;
        *out_ul = ci->second.ul;
        return ci->second.tex;
    }
    // The file is read and decompressed on a worker thread: doing it here stalled the frame (a battle's start loads
    // a few dozen at once). Until it is ready the caller keeps the original texture and asks again
    // (*pending; MTex::hd_wait). Deterministic runs (tests) and GPU_HD_SYNC=1 wait for it instead.
    struct HdJob {
        std::atomic<int> state{0};  // 0 reading, 1 ready, 2 failed
        HdTexHeader hdr{};
        std::vector<u8> raw;
    };
    static std::mutex jobs_mtx;
    static std::unordered_map<std::string, std::shared_ptr<HdJob>> jobs;
    static const bool sync_load = getenv("GPU_HD_SYNC") || getenv("RECOMP_DETERMINISTIC");
    std::shared_ptr<HdJob> job;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx);
        auto it = jobs.find(fname);
        if (it != jobs.end()) {
            job = it->second;
        } else {
            job = std::make_shared<HdJob>();
            jobs[fname] = job;
            const std::string path = g_game.dir + "/hdtextures/" + fname;
            const u32 bw = e->w, bh = e->h;
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                HdJob &j = *job;
                FILE *f = fopen(path.c_str(), "rb");
                HdTexHeader &h = j.hdr;
                bool ok = f && fread(&h, 1, sizeof h, f) == sizeof h && memcmp(h.magic, "HDTX", 4) == 0 &&
                          h.version == 1 && h.base_w == bw && h.base_h == bh && (h.channels == 1 || h.channels == 4) &&
                          (h.scale == 2 || h.scale == 4 || h.scale == 8) && h.levels && h.raw_bytes && h.comp_bytes;
                std::vector<u8> comp;
                if (ok) {
                    comp.resize(h.comp_bytes);
                    ok = fread(comp.data(), 1, h.comp_bytes, f) == h.comp_bytes;
                }
                if (f) fclose(f);
                if (ok) {
                    j.raw.resize(h.raw_bytes);
                    ok = compression_decode_buffer(j.raw.data(), j.raw.size(), comp.data(), comp.size(), nullptr,
                                                   COMPRESSION_LZFSE) == h.raw_bytes;
                }
                j.state.store(ok ? 1 : 2, std::memory_order_release);
            });
        }
    }
    if (sync_load)
        while (job->state.load(std::memory_order_acquire) == 0) std::this_thread::yield();
    if (job->state.load(std::memory_order_acquire) == 0) {
        if (pending) *pending = true;
        return nil;
    }
    {
        std::lock_guard<std::mutex> lk(jobs_mtx);
        jobs.erase(fname);
    }
    if (job->state.load() != 1) return nil;
    const HdTexHeader hdr = job->hdr;
    std::vector<u8> raw = std::move(job->raw);

    const u32 W = e->w * hdr.scale, H = e->h * hdr.scale;
    const MTLPixelFormat pf = hdr.channels == 1 ? MTLPixelFormatA8Unorm : MTLPixelFormatRGBA8Unorm;
    // the game mipmaps it: a full chain down to 1x1 (built below), so minified 3D surfaces stay smooth
    const bool full_chain = e->levels > 1 && hdr.channels == 4;  // (A8 can't be mip-generated; its 3 levels do)
    u32 nlev = hdr.levels;
    if (full_chain) {
        nlev = 1;
        while ((std::max(W, H) >> nlev) > 0) nlev++;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                 width:W
                                                                                height:H
                                                                             mipmapped:nlev > 1];
    if (nlev > 1) d.mipmapLevelCount = nlev;
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    if (!t) return nil;
    size_t off = 0;
    for (u32 l = 0; l < hdr.levels; l++) {
        const u32 lw = std::max(1u, W >> l), lh = std::max(1u, H >> l);
        const size_t lbytes = (size_t)lw * lh * hdr.channels;
        if (off + lbytes > raw.size()) break;
        [t replaceRegion:MTLRegionMake2D(0, 0, lw, lh)
             mipmapLevel:l
               withBytes:raw.data() + off
             bytesPerRow:lw * hdr.channels];
        off += lbytes;
    }
    if (full_chain) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
        [be generateMipmapsForTexture:t];
        [be endEncoding];
        [cb commit];
        [cb waitUntilCompleted];  // (before any draw that samples it is committed)
    }
    *out_ul = hdr.scale == 8 ? 3 : hdr.scale == 4 ? 2 : 1;  // (8x: very magnified effects, fx_haze.py)
    LOG("gpu metal: loaded %ux HD texture %s (%ux%u)\n", hdr.scale, fname, W, H);
    if (g_hd_cache_budget.load() < 0) set_hd_cache_mb(0);  // (not set by the frontend: auto)
    const size_t hd_budget = (size_t)g_hd_cache_budget.load();
    if (hd_budget) {
        const size_t bytes = (size_t)W * H * hdr.channels * (nlev > 1 ? 4 : 3) / 3;  // (a mip chain: a third more)
        hd_cache[fname] = {t, *out_ul, bytes, ++hd_tick};
        hd_cache_bytes += bytes;
        while (hd_cache_bytes > hd_budget && hd_cache.size() > 1) {  // (the new one stays)
            auto lru = hd_cache.begin();
            for (auto it = hd_cache.begin(); it != hd_cache.end(); ++it)
                if (it->second.used < lru->second.used) lru = it;
            hd_cache_bytes -= lru->second.bytes;
            hd_cache.erase(lru);  // (still drawn: the GPU texture cache keeps it alive)
        }
    }
    else if (!hd_cache.empty()) {  // (turned off)
        hd_cache.clear();
        hd_cache_bytes = 0;
    }
    return t;
}
u64 flush_no = 0;
size_t tf_bytes = 0;                      // upscaled textures' memory
constexpr size_t kTfBudget = 512u << 20;  // beyond: least recently used ones evicted, else no more upscaling
id<MTLCommandBuffer> tf_cb;               // this flush's upscaling work, committed before its draws
u32 st_uploads = 0, st_upscaled = 0, st_partial = 0, st_tiles = 0;  // RECOMP_STATS
double st_upload_ms = 0, st_upscale_ms = 0, st_upscale_gpu = 0;      // st_upscale_gpu: under busy_mtx


// upscale factor of a texture (0: not upscaled): 4x at internal scales above 2, else 2x, up to 1024x1024;
// never lookup / gradient tables (thin or tiny) or HILO8 (vectors, not colours)
u32 tf_factor(const TexEntry *e) {
    const u32 w = e->w, h = e->h, n = w * h;
    if (e->fmt == 6 || n < 256 || w >= 8 * h || h >= 8 * w || n > 1024 * 1024) return 0;
    return S > 2 ? 4 : 2;
}
u32 tf_wrap(u32 wrap) { return wrap == 2 || wrap == 6 || wrap == 7 ? 1 : wrap == 3 ? 2 : 0; }

void tf_drop_all() {
    tex_cache.clear();
    tf_bytes = 0;
}

void tf_cb_begin() {
    if (tf_cb) return;
    tf_cb = new_cb_raw();  // (while the list's command buffer is being encoded; committed before it)
    if (log_timing)
        [tf_cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
            std::lock_guard<std::mutex> lk(busy_mtx);
            st_upscale_gpu += c.GPUEndTime - c.GPUStartTime;
        }];
}

// The 8x8 tiles of an image (w x h texels) that differ between prev and cur, grown by one tile (the filters
// read up to 3 texels around: tiles next to a changed one change too; across the edges when the texture
// repeats), one rectangle per tile in rc (the kernels dispatch a grid of the largest one per rectangle);
// copies them from cur to prev. Returns the number of tiles.
u32 changed_tiles(std::vector<u32> &prev, const std::vector<u32> &cur, u32 w, u32 h, u32 wraps,
                  std::vector<TfRect> &rc) {
    const u32 tw = w / 8, th = h / 8;
    std::vector<u8> d((size_t)tw * th), g((size_t)tw * th);
    bool any = false;
    for (u32 ty = 0; ty < th; ty++)
        for (u32 tx = 0; tx < tw; tx++)
            for (u32 y = 0; y < 8; y++) {
                const size_t o = (size_t)(ty * 8 + y) * w + tx * 8;
                if (memcmp(&prev[o], &cur[o], 32)) {
                    d[ty * tw + tx] = 1;
                    any = true;
                    break;
                }
            }
    if (!any) return 0;
    const bool rs = (wraps & 3) == 1, rt = (wraps >> 2) == 1;
    for (u32 ty = 0; ty < th; ty++)
        for (u32 tx = 0; tx < tw; tx++) {
            if (!d[ty * tw + tx]) continue;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int x = (int)tx + dx, y = (int)ty + dy;
                    if (x < 0 || x >= (int)tw) {
                        if (!rs) continue;
                        x = (x + tw) % tw;
                    }
                    if (y < 0 || y >= (int)th) {
                        if (!rt) continue;
                        y = (y + th) % th;
                    }
                    g[y * tw + x] = 1;
                }
        }
    u32 n = 0;
    for (u32 ty = 0; ty < th; ty++)
        for (u32 tx = 0; tx < tw;) {
            if (!g[ty * tw + tx]) {
                tx++;
                continue;
            }
            u32 e = tx;
            while (e < tw && g[ty * tw + e]) e++;
            for (u32 x = tx; x < e; x++) rc.push_back({x * 8, ty * 8, 8, 8});
            for (u32 y = 0; y < 8; y++) {
                const size_t o = (size_t)(ty * 8 + y) * w + tx * 8;
                memcpy(&prev[o], &cur[o], (e - tx) * 32);
            }
            n += e - tx;
            tx = e;
        }
    return n;
}

// up: the unit sampling it, if it may be upscaled (2D / projected textures); *ul: log2 of the upscale factor
id<MTLTexture> get_texture(const TexEntry *e, const TexUnitState *up = nullptr, u32 *ul = nullptr, bool *is_hd = nullptr) {
    if (ul) *ul = 0;
    if (is_hd) *is_hd = false;
    if (!e || e->lv.empty() || e->lv[0].data.empty()) return nil;
    MTex &m = tex_cache[tex_key(*e)];
    const int want = (up ? tf_mode : 0) | (up && hd_on ? 0x100 : 0);
    if (m.tex && m.hash == e->hash && m.req == want && !m.hd_wait) {
        m.last_use = flush_no;
        if (ul) *ul = m.ul;
        if (is_hd) *is_hd = m.hd;
        return m.tex;
    }
    bool hd_pending = false;
    if (up && hd_on) {
        u32 hd_ul = 0;
        if (id<MTLTexture> ht = try_load_hd_texture(e, &hd_ul, &hd_pending)) {
            tf_bytes -= m.bytes;
            m = {};
            m.tex = ht;
            m.hash = e->hash;
            m.req = want;
            m.ul = hd_ul;
            m.hd = true;
            m.last_use = flush_no;
            if (ul) *ul = hd_ul;
            if (is_hd) *is_hd = true;
            return m.tex;
        }
        if (hd_pending && m.tex && m.hash == e->hash && m.req == want) {  // the original meanwhile
            m.last_use = flush_no;
            if (ul) *ul = m.ul;
            if (is_hd) *is_hd = m.hd;
            return m.tex;
        }
    }
    // (whatever is made below, ask for the HD file again while it is being read)
    struct HdWait {
        MTex &m;
        bool v;
        ~HdWait() { m.hd_wait = v; }
    } hd_wait_guard{m, hd_pending};
    const double t0 = log_timing ? now_ms() : 0;
    const bool changed = m.tex && m.hash != e->hash;
    if (changed) m.changes++;
    m.last_use = flush_no;
    u32 nl = 0;
    while (nl < e->lv.size() && !e->lv[nl].data.empty() && e->lv[nl].w >= 1) nl++;
    u32 f = (up && tf_mode) ? tf_factor(e) : 0;
    const u32 u = f == 4 ? 2 : f == 2 ? 1 : 0;
    const u32 wraps = up ? tf_wrap(up->wrap_s) | tf_wrap(up->wrap_t) << 2 : 0;
    const u32 w = e->w, h = e->h;

    // an upscaled texture of which only some tiles changed: redo those
    if (changed && f && m.req == want && m.ul == u && m.wraps == wraps && m.src && nl == 1 && m.prev.size() == (size_t)w * h) {
        std::vector<TfRect> rc;
        const u32 nt = changed_tiles(m.prev, e->lv[0].data, w, h, wraps, rc);
        if (nt * 2 <= (w / 8) * (h / 8)) {
            if (nt) {
                tf_cb_begin();
                size_t total = 0;
                for (const TfRect &r : rc) total += (size_t)r.w * r.h * 4;
                id<MTLBuffer> sb = pool_get(total, tf_cb);
                id<MTLBlitCommandEncoder> be = [tf_cb blitCommandEncoder];
                size_t off = 0;
                for (const TfRect &r : rc) {
                    u8 *dp = (u8 *)sb.contents + off;
                    for (u32 y = 0; y < r.h; y++)
                        memcpy(dp + (size_t)y * r.w * 4, &e->lv[0].data[(size_t)(r.y + y) * w + r.x], r.w * 4);
                    [be copyFromBuffer:sb sourceOffset:off sourceBytesPerRow:r.w * 4 sourceBytesPerImage:(size_t)r.w * r.h * 4
                            sourceSize:MTLSizeMake(r.w, r.h, 1) toTexture:m.src destinationSlice:0 destinationLevel:0
                     destinationOrigin:MTLOriginMake(r.x, r.y, 0)];
                    off += (size_t)r.w * r.h * 4;
                }
                [be endEncoding];
                texfilter_encode(dev, tf_cb, tf_mode, m.src, m.tex, m.mid, f, wraps & 3, wraps >> 2, rc.data(), (u32)rc.size());
                be = [tf_cb blitCommandEncoder];
                for (const TfRect &r : rc)  // the game's level 0
                    [be copyFromTexture:m.src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(r.x, r.y, 0)
                             sourceSize:MTLSizeMake(r.w, r.h, 1) toTexture:m.tex destinationSlice:0 destinationLevel:u
                      destinationOrigin:MTLOriginMake(r.x, r.y, 0)];
                [be endEncoding];
            }
            m.hash = e->hash;
            if (ul) *ul = u;
            if (log_timing) {
                st_partial++;
                st_tiles += nt;
                st_upscale_ms += now_ms() - t0;
            }
            return m.tex;
        }
    }

    if (changed) {
        if (flush_no - m.win_start > 600) {
            m.win_start = flush_no;
            m.win_changes = 0;
        }
        m.win_changes++;
    }
    tf_bytes -= m.bytes;
    m.bytes = 0;
    m.ul = 0;
    m.hd = false;
    m.req = want;
    m.wraps = wraps;
    m.hash = e->hash;
    m.src = m.mid = nil;
    m.prev.clear();
    m.prev.shrink_to_fit();
    if (f && (m.win_changes > 6 || gpu_outs.made(rts, e->addr, e->size))) f = 0;
    // rewritten before: keep what partial updates need
    const bool keep = f && m.changes > 0 && nl == 1;
    size_t bytes = 0;
    for (u32 l = 0; l < nl + u; l++) bytes += (size_t)std::max(1u, (w * f) >> l) * std::max(1u, (h * f) >> l) * 4;
    if (keep) bytes += (size_t)w * h * 4 * (tf_mode == kTexFilterSharp && f == 4 ? 5 : 1);
    if (f && tf_bytes + bytes > kTfBudget) {
        for (auto it = tex_cache.begin(); it != tex_cache.end();)
            if (it->second.bytes && it->second.last_use + 120 < flush_no) {
                tf_bytes -= it->second.bytes;
                it = tex_cache.erase(it);
            } else {
                ++it;
            }
        if (tf_bytes + bytes > kTfBudget) f = 0;
    }
    if (f) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                     width:w * f
                                                                                    height:h * f
                                                                                 mipmapped:YES];
        d.mipmapLevelCount = nl + u;
        d.storageMode = MTLStorageModePrivate;  // GPU layout: these are large, sampled a lot
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        // the decoded texture, upscaled from and copied below the upscaled levels
        MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:nl > 1];
        if (nl > 1) sd.mipmapLevelCount = nl;
        sd.storageMode = MTLStorageModeShared;
        sd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> src = [dev newTextureWithDescriptor:sd];
        for (u32 l = 0; l < nl; l++) {
            const TexImage &im = e->lv[l];
            if (!im.w || !im.h) continue;
            [src replaceRegion:MTLRegionMake2D(0, 0, im.w, im.h) mipmapLevel:l withBytes:im.data.data()
                   bytesPerRow:im.w * 4];
        }
        id<MTLTexture> mid = keep && tf_mode == kTexFilterSharp && f == 4 ? texfilter_new_mid(dev, w, h) : nil;
        tf_cb_begin();
        if (t && src && texfilter_encode(dev, tf_cb, tf_mode, src, t, mid, f, wraps & 3, wraps >> 2)) {
            id<MTLBlitCommandEncoder> be = [tf_cb blitCommandEncoder];
            for (u32 l = 0; l < nl; l++) {
                const TexImage &im = e->lv[l];
                if (!im.w || !im.h) continue;
                [be copyFromTexture:src sourceSlice:0 sourceLevel:l sourceOrigin:MTLOriginMake(0, 0, 0)
                         sourceSize:MTLSizeMake(im.w, im.h, 1) toTexture:t destinationSlice:0 destinationLevel:l + u
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
            [be endEncoding];
            m.tex = t;
            m.ul = u;
            m.bytes = bytes;
            tf_bytes += bytes;
            if (keep) {
                m.src = src;
                m.mid = mid;
                m.prev = e->lv[0].data;
            }
            if (ul) *ul = u;
            if (log_timing) {
                st_upscaled++;
                st_upscale_ms += now_ms() - t0;
            }
            return m.tex;
        }
        want_filter = tf_mode = 0;  // no kernels: filter off
        m.req = 0;
        m.bytes = 0;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:nl > 1];
    if (nl > 1) d.mipmapLevelCount = nl;
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    m.tex = [dev newTextureWithDescriptor:d];
    for (u32 l = 0; l < nl; l++) {
        const TexImage &im = e->lv[l];
        [m.tex replaceRegion:MTLRegionMake2D(0, 0, im.w, im.h) mipmapLevel:l withBytes:im.data.data()
                 bytesPerRow:im.w * 4];
    }
    if (log_timing) {
        st_uploads++;
        st_upload_ms += now_ms() - t0;
    }
    return m.tex;
}

std::unordered_map<u64, id<MTLSamplerState>> sampler_cache;
MTLSamplerAddressMode addr_mode(u32 wrap) {
    switch (wrap) {
    case 2:
    case 6:
    case 7: return MTLSamplerAddressModeRepeat;
    case 3: return MTLSamplerAddressModeMirrorRepeat;
    default: return MTLSamplerAddressModeClampToEdge;  // border modes are emulated in the shader
    }
}
// ul: log2 of the texture's upscale factor (its first ul levels come before the game's level 0)
id<MTLSamplerState> get_sampler(const TexUnitState &tu, u32 levels, u32 ul = 0, bool is_hd = false) {
    const u64 key = (u64)is_hd << 31 | (u64)ul << 28 | (u64)aniso << 22 | (u64)tu.mag_linear | (u64)tu.min_linear << 1 |
                    (u64)tu.mip_linear << 2 | (u64)tu.wrap_s << 3 | (u64)tu.wrap_t << 6 | (u64)levels << 9 |
                    (u64)(tu.min_level & 15) << 14 | (u64)(tu.max_level & 15) << 18;
    auto it = sampler_cache.find(key);
    if (it != sampler_cache.end()) return it->second;
    const u32 glevels = levels - ul;  // the game's
    MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
    if (is_hd) {
        d.magFilter = MTLSamplerMinMagFilterLinear;
        d.minFilter = MTLSamplerMinMagFilterLinear;
        d.mipFilter = levels > 1 ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNotMipmapped;
        d.lodMinClamp = 0.0f;
        d.lodMaxClamp = levels > 1 ? (float)(levels - 1) : 0.0f;
    } else {
        d.magFilter = tu.mag_linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.minFilter = tu.min_linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.mipFilter = glevels > 1 ? (tu.mip_linear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest)
                                  : MTLSamplerMipFilterNotMipmapped;
        d.lodMinClamp = (float)tu.min_level;
        d.lodMaxClamp = glevels > 1 ? (float)std::max(tu.min_level, tu.max_level) : 0.0f;
        if (ul) {
            // upscaled: what the game magnifies may now be minified (LOD 0..ul), so the minification filter follows
            // the magnification one; the game's levels moved down by ul
            if (tu.mag_linear) d.minFilter = MTLSamplerMinMagFilterLinear;
            d.mipFilter = glevels > 1 && !tu.mip_linear ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterLinear;
            if (!tu.mag_linear && !tu.min_linear) d.mipFilter = MTLSamplerMipFilterNearest;
            d.lodMinClamp = tu.min_level > 0 ? (float)(tu.min_level + ul) : 0.0f;
            d.lodMaxClamp += (float)ul;
        }
    }
    d.sAddressMode = addr_mode(tu.wrap_s);
    d.tAddressMode = addr_mode(tu.wrap_t);
    // anisotropic filtering where the game asked for linear minification of a mipmapped texture
    if (aniso > 1 && tu.min_linear && glevels > 1) d.maxAnisotropy = aniso;
    id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:d];
    sampler_cache[key] = s;
    return s;
}

// ---------------------------------------------------------------- pipeline cache
// A pipeline is fully described by its fs_key(). Every key a game uses is recorded in a per-user cache
// file, and a list can be shipped with the game (games/<title id>/pipelines.bin). The build compiles the
// shipped list's fragment shaders ahead of time into shaders.metallib (functions named after a hash of
// their MSL source, so a stale library is never used for a changed generator), and all known pipelines are
// created on background threads at startup. A pipeline never seen before is compiled in the background
// and its draws are skipped until it is ready (GPU_SYNC_SHADERS=1 compiles it on the spot instead); the screen
// keeps the previous image while a frame lacks draws.
struct Pipe {
    id<MTLRenderPipelineState> ps = nil;
    int state = 0;       // 0 queued, 1 compiling, 2 done (ps is nil if it failed)
    bool known = false;  // from a pipeline list: wait for it rather than skipping its draws
};
std::mutex pipe_mtx;
std::condition_variable pipe_cv;
std::unordered_map<std::string, std::unique_ptr<Pipe>> pipe_cache;
ShaderList pipe_list;  // known pipelines (hwshared.h)
std::deque<std::string> pipe_queue;
int pipe_workers = 0;
id<MTLLibrary> pre_lib;  // shaders.metallib
id<MTLFunction> pre_vs;
bool dump_shaders = false, sync_shaders = false, verify_keys = false;
struct {
    u32 lib = 0, src = 0, fresh = 0, waited = 0, skipped = 0;
    double lib_ms = 0, src_ms = 0, max_ms = 0, wait_ms = 0;
} pstats;

id<MTLRenderPipelineState> build_pipeline(const DrawState &ds) {
    @autoreleasepool {
        const double t0 = now_ms();
        const std::string src = gen_fs(ds);
        if (dump_shaders) LOG("gpu metal: new fragment shader:\n%s\n", src.c_str());
        NSError *err = nil;
        id<MTLFunction> vf = nil, ff = nil;
        if (pre_lib) {
            ff = [pre_lib newFunctionWithName:[NSString stringWithUTF8String:fs_name(src).c_str()]];
            vf = pre_vs;
        }
        const bool from_lib = ff != nil;
        if (!ff) {
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:(src + kVertexMSL).c_str()]
                                                   options:safe_math_options()
                                                     error:&err];
            if (!lib) {
                LOG("gpu metal: shader compile failed: %s\n%s\n", err.localizedDescription.UTF8String, src.c_str());
                return nil;
            }
            vf = [lib newFunctionWithName:@"vs_main"];
            ff = [lib newFunctionWithName:@"fs_main"];
        }
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = vf;
        pd.fragmentFunction = ff;
        pd.colorAttachments[0].pixelFormat = kColorPF;
        MTLColorWriteMask wm = MTLColorWriteMaskNone;
        if (ds.color_write && ds.need_shade) {
            if (!hw_blend(ds)) {
                wm = MTLColorWriteMaskAll;  // masking done in the shader
            } else {
                if (ds.color_mask & 0xff) wm |= MTLColorWriteMaskRed;
                if (ds.color_mask & 0xff00) wm |= MTLColorWriteMaskGreen;
                if (ds.color_mask & 0xff0000) wm |= MTLColorWriteMaskBlue;
                if (ds.color_mask & 0xff000000u) wm |= MTLColorWriteMaskAlpha;
            }
        }
        pd.colorAttachments[0].writeMask = wm;
        if (ds.need_shade && ds.blend && hw_blend(ds)) {
            static const MTLBlendFactor fac[15] = {
                MTLBlendFactorZero, MTLBlendFactorOne, MTLBlendFactorSourceColor, MTLBlendFactorOneMinusSourceColor,
                MTLBlendFactorDestinationColor, MTLBlendFactorOneMinusDestinationColor, MTLBlendFactorSourceAlpha,
                MTLBlendFactorOneMinusSourceAlpha, MTLBlendFactorDestinationAlpha, MTLBlendFactorOneMinusDestinationAlpha,
                MTLBlendFactorBlendColor, MTLBlendFactorOneMinusBlendColor, MTLBlendFactorBlendAlpha,
                MTLBlendFactorOneMinusBlendAlpha, MTLBlendFactorSourceAlphaSaturated};
            static const MTLBlendOperation ops[5] = {MTLBlendOperationAdd, MTLBlendOperationSubtract,
                                                     MTLBlendOperationReverseSubtract, MTLBlendOperationMin,
                                                     MTLBlendOperationMax};
            auto F = [](u32 f) { return fac[f < 15 ? f : 2]; };
            MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = ops[ds.eq_rgb];
            ca.alphaBlendOperation = ops[ds.eq_a];
            ca.sourceRGBBlendFactor = F(ds.sf_rgb);
            ca.destinationRGBBlendFactor = F(ds.df_rgb);
            ca.sourceAlphaBlendFactor = F(ds.sf_a);
            ca.destinationAlphaBlendFactor = F(ds.df_a);
        }
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        pd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        pd.rasterSampleCount = MS;
        if (ds.fx == 3) {  // the magic glow's emissive pass (magic_glow): single-sample, premultiplied, added up
            pd.rasterSampleCount = 1;
            MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
            ca.writeMask = MTLColorWriteMaskAll;
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationRGBBlendFactor = ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
        }
        id<MTLRenderPipelineState> ps = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!ps) LOG("gpu metal: pipeline creation failed: %s\n", err.localizedDescription.UTF8String);
        const double dt = now_ms() - t0;
        std::lock_guard<std::mutex> lk(pipe_mtx);
        (from_lib ? pstats.lib : pstats.src)++;
        (from_lib ? pstats.lib_ms : pstats.src_ms) += dt;
        pstats.max_ms = std::max(pstats.max_ms, dt);
        return ps;
    }
}

void pipe_worker() {
    std::unique_lock<std::mutex> lk(pipe_mtx);
    for (;;) {
        pipe_cv.wait(lk, [] { return !pipe_queue.empty(); });
        const std::string key = std::move(pipe_queue.front());
        pipe_queue.pop_front();
        Pipe &p = *pipe_cache[key];
        if (p.state != 0) continue;
        p.state = 1;
        lk.unlock();
        id<MTLRenderPipelineState> ps = build_pipeline(decode_key(key));
        lk.lock();
        p.ps = ps;
        p.state = 2;
        pipe_cv.notify_all();
        static bool reported = false;
        if (!reported && pipe_queue.empty() && pstats.lib + pstats.src == pipe_cache.size() && (reported = true))
            LOG("gpu metal: %zu pipelines ready (%u precompiled: %.1f ms avg, %u from source: %.1f ms avg, "
                "slowest %.1f ms; draws waited %u times, %.1f ms in all)\n",
                pipe_cache.size(), pstats.lib, pstats.lib ? pstats.lib_ms / pstats.lib : 0.0, pstats.src,
                pstats.src ? pstats.src_ms / pstats.src : 0.0, pstats.max_ms, pstats.waited, pstats.wait_ms);
    }
}
// with pipe_mtx held
void start_workers() {
    if (pipe_workers) return;
    pipe_workers = (int)std::clamp(std::thread::hardware_concurrency() / 2, 2u, 6u);
    for (int i = 0; i < pipe_workers; i++) std::thread(pipe_worker).detach();
}

// with pipe_mtx held
void record_key(const std::string &key) {
    pipe_list.record(key);
}

void verify_key(const std::string &key, const DrawState &ds) {
    const DrawState d = decode_key(key);
    if (fs_key(d) != key) LOG("gpu metal: KEY MISMATCH: fs_key(decode_key(k)) != k\n");
    else if (gen_fs(d) != gen_fs(ds)) LOG("gpu metal: KEY MISMATCH: decoded state generates another shader\n");
}

std::string exe_dir() {
    char exe[4096];
    uint32_t len = sizeof exe;
    if (_NSGetExecutablePath(exe, &len) != 0) return ".";
    return std::filesystem::path(exe).parent_path().string();
}

void vs_kernels_init();
// the shipped and user pipeline lists, the precompiled library, and the background workers
void pipelines_init() {
    sync_shaders = getenv("GPU_SYNC_SHADERS") != nullptr;
    verify_keys = getenv("GPU_VERIFY_KEYS") != nullptr;
    char tid[20];
    snprintf(tid, sizeof tid, "%016llx", (unsigned long long)g_game.program_id);
    const double t0 = now_ms();
    if (getenv("GPU_NO_PRECOMPILE")) {
        LOG("gpu metal: GPU_NO_PRECOMPILE: no precompiled shaders or known pipelines\n");
        return;
    }
    // precompiled fragment shaders
    if (!getenv("GPU_NO_METALLIB"))
        for (const auto &p : {g_game.dir + "/shaders.metallib", exe_dir() + "/shaders.metallib",
                              exe_dir() + "/../Resources/shaders.metallib"}) {  // (the game's own: in a multi-game app)
            if (!std::filesystem::exists(p)) continue;
            NSError *err = nil;
            pre_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err];
            if (pre_lib) pre_vs = [pre_lib newFunctionWithName:@"vs_main"];
            if (!pre_vs) pre_lib = nil;
            if (pre_lib)
                LOG("gpu metal: precompiled shaders from %s (%lu functions)\n", p.c_str(),
                    (unsigned long)pre_lib.functionNames.count);
            break;
        }
    {
        std::error_code ec;
        std::filesystem::create_directories(g_save_base + "/shadercache", ec);
    }
    vs_kernels_init();
    // known pipelines: shipped with the game, then the user's own
    pipe_list = load_shader_list("pipelines.bin", ".bin", kKeyMagic, kKeyVersion);
    if (!pipe_list.shipped_path.empty())
        LOG("gpu metal: %zu pipelines listed in %s\n", pipe_list.shipped, pipe_list.shipped_path.c_str());
    std::lock_guard<std::mutex> lk(pipe_mtx);
    for (auto &k : pipe_list.items) {
        auto &p = pipe_cache[k];
        if (p) continue;
        p = std::make_unique<Pipe>();
        p->known = true;
        pipe_queue.push_back(k);
    }
    if (!pipe_queue.empty()) start_workers();
    pipe_cv.notify_all();
    LOG("gpu metal: %zu known pipelines (%zu shipped, %zu in %s), building in the background%s (%.1f ms)\n",
        pipe_cache.size(), pipe_list.shipped, pipe_list.items.size() - pipe_list.shipped, pipe_list.user_path.c_str(), sync_shaders ? "; new ones synchronously" : "",
        now_ms() - t0);
}


// ---------------------------------------------------------------- vertex program kernels
// Vertex programs run as compute kernels (shader_msl()). A program seen for the first time is compiled in
// the background while the CPU shades its draws; programs are recorded like pipelines (blob: entry, code
// size, swizzle size, code words, swizzle words) and the shipped ones are in shaders.metallib.
// A blob may end with a specialization (SPEC, bool uniforms, int uniforms): the kernel is then
// shader_msl_spec()'s for those uniforms, much faster on the GPU; while it compiles, draws use the
// program's generic kernel if that one is ready.
struct VsKern {
    id<MTLComputePipelineState> ps = nil;
    bool done = false;
};
std::recursive_mutex vk_mtx;  // recursive: synchronous builds (GPU_SYNC_SHADERS) run under it
std::unordered_map<u64, std::unique_ptr<VsKern>> vk_cache;  // by program hash and entry
ShaderList vs_list;  // known vertex programs (hwshared.h)
struct {
    u32 lib = 0, src = 0, fail = 0, cpu_draws = 0;
    double ms = 0;
} vkstats;

// the kernel's source (named vk_<hash of the source>) or "" if the program cannot be translated
std::string vs_source(const VsBlob &v, std::string &name) {
    ShaderProgram *p = shader_decode(v.code.data(), v.code_size, v.swz.data());
    std::string src = v.spec ? shader_msl_spec(p, v.entry, "vk_main", v.sp.b, v.sp.iu) : std::string();
    if (src.empty()) src = shader_msl(p, v.entry, "vk_main");
    shader_free(p);
    if (src.empty()) return src;
    char b[24];
    snprintf(b, sizeof b, "vk_%016llx", (unsigned long long)fnv64(src));
    name = b;
    src.replace(src.find("vk_main("), 7, name);
    return src;
}

void build_vs_kernel(VsKern *k, const std::string &blob) {
    @autoreleasepool {
        const double t0 = now_ms();
        VsBlob v;
        std::string name;
        const std::string src = parse_vs_blob(blob, v) ? vs_source(v, name) : std::string();
        id<MTLComputePipelineState> ps = nil;
        bool from_lib = false;
        if (!src.empty()) {
            id<MTLFunction> fn = pre_lib ? [pre_lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]] : nil;
            from_lib = fn != nil;
            NSError *err = nil;
            if (!fn) {
                id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:(std::string(kVsCommonMSL) + src).c_str()]
                                                       options:safe_math_options()
                                                         error:&err];
                if (!lib) LOG("gpu metal: vertex kernel compile failed: %s\n%s\n", err.localizedDescription.UTF8String, src.c_str());
                fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
            }
            if (fn) ps = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (fn && !ps) LOG("gpu metal: vertex kernel pipeline failed: %s\n", err.localizedDescription.UTF8String);
            if (dump_shaders) LOG("gpu metal: vertex kernel %s:\n%s\n", name.c_str(), src.c_str());
        }
        std::lock_guard<std::recursive_mutex> lk(vk_mtx);
        k->ps = ps;
        k->done = true;
        if (!ps) vkstats.fail++;
        else (from_lib ? vkstats.lib : vkstats.src)++;
        vkstats.ms += now_ms() - t0;
    }
}

void vs_compile_async(VsKern *k, std::string blob) {
    if (sync_shaders) {
        build_vs_kernel(k, blob);
        return;
    }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        build_vs_kernel(k, blob);
    });
}

// with vk_mtx held
VsKern *vs_add(const std::string &blob) {
    VsBlob v;
    if (!parse_vs_blob(blob, v)) return nullptr;
    const u64 key = vk_key(vk_hash(v.code.data(), v.code_size, v.swz.data(), v.swz_size), v.entry);
    auto &k = vk_cache[v.spec ? spec_key(key, v.sp) : key];
    if (k) return nullptr;
    k = std::make_unique<VsKern>();
    vs_compile_async(k.get(), blob);
    return k.get();
}

void vs_kernels_init() {
    vs_list = load_shader_list("vsprograms.bin", ".vs.bin", kVsMagic, kVsVersion);
    std::lock_guard<std::recursive_mutex> lk(vk_mtx);
    for (const auto &b : vs_list.items) vs_add(b);
    LOG("gpu metal: %zu known vertex programs (%zu shipped, %zu in %s), compiling in the background\n", vk_cache.size(), vs_list.shipped, vs_list.items.size() - vs_list.shipped, vs_list.user_path.c_str());
}
}  // namespace

const void *metal_vs_kernel(const ShaderProgram *p, u32 entry, const ShaderSetup &s) {
    if (!active) return nullptr;
    std::lock_guard<std::recursive_mutex> lk(vk_mtx);
    const u64 ph = shader_program_hash(p);
    const VsSpec sp = vs_spec(p, s);
    const u64 key = vk_key(ph, entry);
    auto it = vk_cache.find(spec_key(key, sp));
    if (it == vk_cache.end()) {
        const std::string blob = vs_blob(s, entry, &sp);
        VsKern *k = vs_add(blob);
        if (k) vs_list.record(blob);
        LOG("gpu metal: new vertex program %016llx entry %u (bools %04x, loops %02x%02x%02x %02x%02x%02x %02x%02x%02x "
            "%02x%02x%02x)%s\n", (unsigned long long)ph, entry, sp.b, sp.iu[0][0], sp.iu[0][1], sp.iu[0][2], sp.iu[1][0],
            sp.iu[1][1], sp.iu[1][2], sp.iu[2][0], sp.iu[2][1], sp.iu[2][2], sp.iu[3][0], sp.iu[3][1], sp.iu[3][2],
            sync_shaders ? "" : ", compiling in the background");
        if (k && k->done && k->ps) return k;
    } else if (it->second->done && it->second->ps) {
        return it->second.get();
    }
    // not ready: the program's generic kernel if there is one, else the CPU
    auto g = vk_cache.find(key);
    if (g != vk_cache.end() && g->second->done && g->second->ps) return g->second.get();
    vkstats.cpu_draws++;
    return nullptr;
}

namespace {
id<MTLRenderPipelineState> get_pipeline(const DrawState &ds) {
    const std::string key = fs_key(ds);
    std::unique_lock<std::mutex> lk(pipe_mtx);
    auto it = pipe_cache.find(key);
    if (it == pipe_cache.end()) {
        if (verify_keys) verify_key(key, ds);
        record_key(key);
        Pipe &p = *(pipe_cache[key] = std::make_unique<Pipe>());
        pstats.fresh++;
        LOG("gpu metal: new pipeline %016llx (%u this session)%s\n", (unsigned long long)fnv64(key), pstats.fresh,
            sync_shaders ? "" : ", compiling in the background");
        if (!sync_shaders) {
            pipe_queue.push_front(key);
            start_workers();
            pipe_cv.notify_all();
            pstats.skipped++;
            return nil;
        }
        p.state = 1;
        lk.unlock();
        id<MTLRenderPipelineState> ps = build_pipeline(ds);
        lk.lock();
        p.ps = ps;
        p.state = 2;
        pipe_cv.notify_all();
        return ps;
    }
    Pipe &p = *it->second;
    if (p.state == 2) return p.ps;
    if (!p.known && !sync_shaders) {
        pstats.skipped++;
        return nil;  // still compiling
    }
    // a known pipeline needed before the background workers got to it
    const double t0 = now_ms();
    if (p.state == 0) {
        p.state = 1;
        lk.unlock();
        id<MTLRenderPipelineState> ps = build_pipeline(ds);
        lk.lock();
        p.ps = ps;
        p.state = 2;
        pipe_cv.notify_all();
    } else {
        pipe_cv.wait(lk, [&] { return p.state == 2; });
    }
    pstats.waited++;
    pstats.wait_ms += now_ms() - t0;
    if (g_stats) LOG("gpu metal: waited %.1f ms for a known pipeline\n", now_ms() - t0);
    return p.ps;
}

std::unordered_map<u64, id<MTLDepthStencilState>> dss_cache;
MTLCompareFunction cmp_fn(u32 f) {
    static const MTLCompareFunction m[8] = {MTLCompareFunctionNever,    MTLCompareFunctionAlways,
                                            MTLCompareFunctionEqual,    MTLCompareFunctionNotEqual,
                                            MTLCompareFunctionLess,     MTLCompareFunctionLessEqual,
                                            MTLCompareFunctionGreater,  MTLCompareFunctionGreaterEqual};
    return m[f & 7];
}
MTLStencilOperation st_op(u32 o) {
    static const MTLStencilOperation m[8] = {
        MTLStencilOperationKeep,           MTLStencilOperationZero,           MTLStencilOperationReplace,
        MTLStencilOperationIncrementClamp, MTLStencilOperationDecrementClamp, MTLStencilOperationInvert,
        MTLStencilOperationIncrementWrap,  MTLStencilOperationDecrementWrap};
    return m[o & 7];
}
id<MTLDepthStencilState> get_dss(const DrawState &ds) {
    u64 key = (u64)ds.depth_test | (u64)ds.depth_func << 1 | (u64)ds.depth_write << 4 | (u64)ds.stencil << 5;
    if (ds.stencil)
        key |= (u64)ds.st_func << 6 | (u64)ds.st_fail << 9 | (u64)ds.st_zfail << 12 | (u64)ds.st_zpass << 15 |
               (u64)ds.st_mask_in << 18 | (u64)ds.st_mask_w << 26;
    auto it = dss_cache.find(key);
    if (it != dss_cache.end()) return it->second;
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = ds.depth_test ? cmp_fn(ds.depth_func) : MTLCompareFunctionAlways;
    d.depthWriteEnabled = ds.depth_write;
    if (ds.stencil) {
        MTLStencilDescriptor *s = [MTLStencilDescriptor new];
        s.stencilCompareFunction = cmp_fn(ds.st_func);
        s.stencilFailureOperation = st_op(ds.st_fail);
        s.depthFailureOperation = st_op(ds.st_zfail);
        s.depthStencilPassOperation = st_op(ds.st_zpass);
        s.readMask = ds.st_mask_in;
        s.writeMask = ds.st_mask_w;
        d.frontFaceStencil = s;
        d.backFaceStencil = s;
    }
    id<MTLDepthStencilState> st = [dev newDepthStencilStateWithDescriptor:d];
    dss_cache[key] = st;
    return st;
}

// ---------------------------------------------------------------- display images
struct DisplayImage : DisplayImageBase {  // (the bookkeeping in hwshared.h)
    id<MTLBuffer> buf;        // the image (RGBA8 rows)
    id<MTLCommandBuffer> cb;  // while the image is still being made: its command buffer
};
std::mutex disp_mtx;
DisplayImages<DisplayImage> displays;  // (disp_mtx held)

bool eager_writeback = false;
bool warned_shadow = false, warned_proctex = false;

// ---------------------------------------------------------------- deferred display transfers
// A display transfer from a target with GPU work in flight is not waited for: one command buffer encodes the target
// as guest memory (k_enc), converts that as the transfer does (k_tconv) and makes the display image (k_rot); the CPU
// part (copying the target and the transfer output to guest memory) runs once it completed, when polled at a later
// GPU call or when something touches those memory ranges.
struct PendingXfer {
    id<MTLCommandBuffer> cb;
    id<MTLBuffer> gbytes;  // the target as guest memory
    id<MTLBuffer> obytes;  // the transfer's output
    id<MTLBuffer> disp;    // display image
    GRT *rt = nullptr;
    bool rt_writeback = true;  // the target's memory is still to be written (not overwritten since)
    u32 in_paddr = 0, out_paddr = 0, in_dims = 0, out_dims = 0, flags = 0, out_size = 0;
};
std::deque<std::unique_ptr<PendingXfer>> pending;
std::vector<id<MTLBuffer>> xbuf_free;  // GX thread only: gbytes / obytes buffers
std::vector<id<MTLBuffer>> disp_free;  // under disp_mtx
std::vector<id<MTLBuffer>> disp_reading;  // under disp_mtx: images the UI reads outside the lock (not reused meanwhile)
// (disp_mtx held) a display image buffer no longer needed may go back to disp_free
bool recyclable(id<MTLBuffer> b) {
    for (id<MTLBuffer> r : disp_reading)
        if (r == b) return false;
    return disp_free.size() < 6;
}

id<MTLBuffer> take_buffer(std::vector<id<MTLBuffer>> &fl, size_t n) {
    for (size_t i = 0; i < fl.size(); i++)
        if (fl[i].length >= n) {
            id<MTLBuffer> b = fl[i];
            fl.erase(fl.begin() + i);
            return b;
        }
    return make_buffer(n);
}


void finalize(PendingXfer &op) {
    wait_cb(op.cb, "display transfer", op.out_paddr);
    GRT &r = *op.rt;
    const u32 nb = rt_bytes(r);
    if (op.rt_writeback && guest_kept(r, "metal")) {
        r.hash = copy_hash(pptr(r.addr), (const u8 *)op.gbytes.contents, nb);
        r.checked = g_frame.load(std::memory_order_relaxed);
    }
    memcpy(pptr(op.out_paddr), op.obytes.contents, op.out_size);
    texcache_invalidate(op.out_paddr, op.out_size);
    rts_overwritten(rts, op.out_paddr, op.out_size);
    if (tf_mode) gpu_outs.note(op.out_paddr, op.out_size);
    xbuf_free.push_back(op.gbytes);
    xbuf_free.push_back(op.obytes);
    std::lock_guard<std::mutex> lk(disp_mtx);
    auto it = displays.by_addr.find(op.out_paddr);
    if (it != displays.by_addr.end() && it->second.cb == op.cb) {
        DisplayImage &d = it->second;
        d.out_hash = hash_mem(pptr(d.out_addr), d.out_size);
        d.cb = nil;  // the image stays in op.disp
    } else if (recyclable(op.disp)) {
        disp_free.push_back(op.disp);  // replaced meanwhile
    }
}

// finish pending transfers up to and including index i (in order)
void drain(size_t i) {
    for (size_t k = 0; k <= i; k++) {
        @autoreleasepool {
            finalize(*pending.front());
        }
        pending.pop_front();
    }
}
void drain_all() {
    if (!pending.empty()) drain(pending.size() - 1);
}
bool op_touches(const PendingXfer &op, u32 paddr, u32 size) {
    return overlaps(op.out_paddr, op.out_size, paddr, size) ||
           (op.rt_writeback && overlaps(op.rt->addr, rt_bytes(*op.rt), paddr, size));
}
void drain_touching(u32 paddr, u32 size) {
    for (size_t i = pending.size(); i-- > 0;)
        if (op_touches(*pending[i], paddr, size)) {
            drain(i);
            return;
        }
}

// ---------------------------------------------------------------- GPU copies of guest images
// Texture copies and tiled-to-tiled display transfers from a render target the GPU holds newer contents of (and
// from their own results) run on the GPU: their destinations become GPU copies too (GRTs, like render targets,
// written back to guest memory only when something reads it there), and draws sample them directly (a snapshot,
// surface_snapshot). A game's post-processing chain (copy a frame, shrink it a few times, blend it back) then
// never waits for the GPU nor goes through the CPU.
inline u32 pix_to_cbuf(u32 pf) {
    static constexpr u8 m[8] = {0, 1, 3, 2, 4, 0, 0, 0};
    return m[pf & 7];
}
inline u32 grt_bpp(const GRT &r) { return pixel_bytes(cbuf_to_pixfmt(r.fmt)); }

// r's GPU copy holds its current contents: newer than guest memory, or with a write-back of them queued
bool gpu_valid(const GRT &r) {
    if (r.depth || !r.synced) return false;
    if (r.gpu_newer) return true;
    for (const auto &op : pending)
        if (op->rt == &r && op->rt_writeback) return true;
    return false;
}


// r's GPU copy made guest memory's contents (unless it is already)
void fill_from_guest(GRT &r, id<MTLCommandBuffer> cb) {
    const LoadAction la = sync_rt(r, cb);
    if (!la.clear) return;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    if (r.depth) {
        rp.depthAttachment.texture = rp.stencilAttachment.texture = r.tex;
        rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = la.depth;
        rp.stencilAttachment.clearStencil = la.stencil;
        rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionStore;
    } else {
        rp.colorAttachments[0].texture = r.tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        const u32 c = la.color;
        rp.colorAttachments[0].clearColor =
            MTLClearColorMake((c & 255) / 255.0, ((c >> 8) & 255) / 255.0, ((c >> 16) & 255) / 255.0, (c >> 24) / 255.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    }
    id<MTLRenderCommandEncoder> ce = [cb renderCommandEncoderWithDescriptor:rp];
    label(ce, "clear %08x %ux%u", r.addr, r.w, r.h);
    [ce endEncoding];
    r.ms_valid = false;
    r.version++;
}

// a taller GPU copy of old's image (h rows): old's rows, then guest memory's; null if a queued transfer uses old
GRT *grow(GRT &old, u32 h, id<MTLCommandBuffer> cb) {
    for (const auto &op : pending)
        if (op->rt == &old) return nullptr;
    GRT &n = get_rt(old.addr, old.w, h, old.fmt, old.depth);
    n.synced = false;
    fill_from_guest(n, cb);
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromTexture:old.tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(old.w * S, old.h * S, 1) toTexture:n.tex destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [be endEncoding];
    n.gpu_newer = old.gpu_newer;
    n.ms_valid = false;
    n.version++;
    old.synced = false;
    old.gpu_newer = false;
    return &n;
}

// The GPU copy to draw a view of h rows (of an image at addr with this width and format) into, h tall: the tallest
// copy of that image (a shorter view draws into its first rows: one copy of the memory instead of two kept in step
// through guest memory), grown from a shorter one when this view is the tallest yet.
GRT &target_for(u32 addr, u32 w, u32 h, u32 fmt, bool depth) {
    GRT *t = find_view(rts, addr, w, fmt, depth, true);
    if (t && t->h == h) return *t;
    if (t && t->h < h && t->gpu_newer)
        if (GRT *n = grow(*t, h, list_cb())) return *n;
    return get_rt(addr, w, h, fmt, depth);
}

void drop_displays(u32 paddr, u32 size, bool definite);

// Before the GPU writes [paddr, paddr + size) into dst (reading src): queued CPU parts writing there go first; other
// GPU copies of that memory go back to it (or are dropped where the write covers them) and are no longer trusted.
// True if guest memory there changed meanwhile.
bool claim(GRT *src, GRT *dst, u32 paddr, u32 size) {
    drain_touching(paddr, size);
    return claim_memory(rts, src, dst, paddr, size, [](GRT &r) {
        if (r.depth) write_back_depth(r);
        else write_back_color(r);
    });
}

// The GPU copy that an operation reading src writes (all or the first rows of) the w x h image at addr in (bytes: the
// guest memory it writes); null if it can't be done on the GPU.
GRT *dest_surface(u32 addr, u32 w, u32 h, u32 fmt, GRT *src, u32 bytes) {
    if (overlaps(addr, bytes, src->addr, rt_bytes(*src))) return nullptr;
    GRT *d = find_color(rts, addr, w, fmt);
    if (d && overlaps(d->addr, rt_bytes(*d), src->addr, rt_bytes(*src))) return nullptr;
    if (claim(src, d, addr, bytes)) return nullptr;  // (rare: other GPU copies of it were newer; the CPU does it)
    id<MTLCommandBuffer> cb = list_cb();  // (after claim's write-backs, which commit it)
    if (!d) {
        d = &get_rt(addr, w, h, fmt, false);
        fill_from_guest(*d, cb);
    } else if (d->h < h) {
        d = grow(*d, h, cb);
    }
    return d;
}

// the GPU wrote dst's copy of [paddr, paddr + size)
void gpu_wrote(GRT &d, u32 paddr, u32 size) {
    d.gpu_newer = true;
    d.ms_valid = false;
    d.version++;
    texcache_invalidate(paddr, size);
    drop_displays(paddr, size, true);
}

// GPU_POST_1X=1 or g_gpu_post_1x (hw.cpp): post-processing chains read frame copies from guest memory at 1x
extern "C" int g_gpu_post_1x;
bool post_1x() {
    static const bool env = getenv("GPU_POST_1X") != nullptr;
    return env || g_gpu_post_1x;
}

// The GPU copy a w x h image at addr (format fmt) is sampled from: one at addr, or (mipmapped images: a post-processing
// chain's frame copy, e.g. Fire Emblem Awakening's at 0x18380000 read as a 256x512 texture at 0x18368000) one of the
// same width starting whole tile rows into the image's first level (row0: its first row in the image, memory order).
// GPU_POST_1X=1: not the second kind (the image from guest memory at 1x, as before).
GRT *surface_in(u32 addr, u32 w, u32 h, u32 fmt, u32 levels, u32 &row0) {
    row0 = 0;
    if (GRT *r = find_color(rts, addr, w, fmt)) return r;
    if (levels <= 1 || post_1x()) return nullptr;
    const u32 line = w * 8 * pixel_bytes(cbuf_to_pixfmt(fmt)), end = addr + w * h * pixel_bytes(cbuf_to_pixfmt(fmt));
    GRT *best = nullptr;
    for (auto &r : rts) {
        if (r->depth || !r->synced || r->w != w || r->fmt != fmt || r->addr <= addr || r->addr >= end ||
            (r->addr - addr) % line)
            continue;
        if (!best || r->addr < best->addr) best = r.get();
    }
    if (best) row0 = (best->addr - addr) / line * 8;
    return best;
}

// A texture (w x h, format fmt) at addr as its GPU copy holds it, rows in the decoded textures' order (made once per
// change of the copy); nil without a copy.
struct Snap {
    id<MTLTexture> tex;
    u64 id = 0, version = 0;
};
std::unordered_map<u64, Snap> snaps;
// (ce: the compute encoder of the flush's snapshots, made on cb by the first one needed)
// (levels > 1: with the game's levels below the scaled first one, made by generateMipmaps -- textures listed in
// snap_mips, for the flush to do after the snapshots)
std::vector<id<MTLTexture>> snap_mips;
// A snapshot with levels is made at a power-of-two scale (its levels halve down to the game's): at scale 3, 4x,
// resampled from the 3x copy
u32 snap_scale() { return S == 3 ? 4 : S; }
u32 snap_ul() { const u32 T = snap_scale(); return T == 4 ? 2 : T == 2 ? 1 : 0; }
id<MTLTexture> surface_snapshot(u32 addr, u32 w, u32 h, u32 fmt, u32 levels, id<MTLCommandBuffer> cb,
                                id<MTLComputeCommandEncoder> __strong &ce) {
    u32 row0 = 0;
    GRT *r = surface_in(addr, w, h, fmt, levels, row0);
    if (!r || (!row0 && r->h < h)) return nil;
    const u32 nlev = levels > 1 ? levels + snap_ul() : 1;
    const u32 T = nlev > 1 ? snap_scale() : S;
    Snap &sn = snaps[(u64)addr << 32 ^ (u64)w << 20 ^ (u64)h << 4 ^ fmt ^ (u64)nlev << 12];
    if (!sn.tex || sn.tex.width != w * T || sn.tex.height != h * T || sn.tex.mipmapLevelCount != nlev) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kColorPF
                                                                                     width:w * T
                                                                                    height:h * T
                                                                                 mipmapped:nlev > 1];
        if (nlev > 1) d.mipmapLevelCount = nlev;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        sn.tex = [dev newTextureWithDescriptor:d];
        sn.id = 0;
    } else if (sn.id == r->serial && sn.version == r->version) {
        return sn.tex;
    }
    if (nlev > 1) snap_mips.push_back(sn.tex);
    if (!ce) {
        ce = [cb computeCommandEncoder];
        label(ce, "snapshots");
    }
    [ce setComputePipelineState:k_snap];
    [ce setTexture:r->tex atIndex:0];
    [ce setTexture:sn.tex atIndex:1];
    // (the copy's first row is the image's row row0 in memory order; the snapshot's rows run the other way)
    const u32 p[4] = {w * T, h * T, fmt == 1 || fmt == 3 ? 1u : 0u, (h - row0) * T - 1};  // RGB8, RGB565: no alpha
    const float f = (float)S / T;  // (source pixels per snapshot pixel: 1, or 0.75 at scale 3)
    [ce setBytes:p length:16 atIndex:0];
    [ce setBytes:&f length:4 atIndex:1];
    [ce dispatchThreads:MTLSizeMake(w * T, h * T, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    sn.id = r->serial;
    sn.version = r->version;
    return sn.tex;
}
}  // namespace

// ---------------------------------------------------------------- public backend interface
bool metal_init() {
    if (tried) return active;
    tried = true;
    const char *be = getenv("GPU_BACKEND");
    if (be && strcmp(be, "sw") == 0) return false;  // default: Metal when available
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            LOG("gpu metal: no Metal device, using the software renderer\n");
            return false;
        }
        queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kKernelsMSL] options:nil error:&err];
        if (!lib) {
            LOG("gpu metal: kernel compile failed: %s\n", err.localizedDescription.UTF8String);
            return false;
        }
        k_rot = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_rot"] error:&err];
        k_xfer = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_xfer"] error:&err];
        k_snap = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_snap"] error:&err];
        k_enc = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_enc"] error:&err];
        k_dec = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_dec"] error:&err];
        k_dec_depth = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_dec_depth"] error:&err];
        k_enc_depth = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_enc_depth"] error:&err];
        k_tconv = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_tconv"] error:&err];
        if (!k_rot || !k_xfer || !k_snap || !k_enc || !k_dec || !k_dec_depth || !k_enc_depth || !k_tconv) {
            LOG("gpu metal: kernel pipelines failed: %s\n", err.localizedDescription.UTF8String);
            return false;
        }
        // GPU_SCALE: 1-4, or auto (default): the frontend picks it from the window size (set_scale)
        const char *sc = getenv("GPU_SCALE");
        scale_fixed = sc && atoi(sc) > 0;
        S = scale_fixed ? (u32)std::clamp(atoi(sc), 1, 4) : 2;
        if (const char *c8 = getenv("GPU_COLOR8"); c8 && atoi(c8)) kColorPF = MTLPixelFormatRGBA8Unorm;
        const char *ms = getenv("GPU_MSAA");
        MS = ms ? (u32)std::clamp(atoi(ms), 1, 8) : kDefaultMSAA;
        while (MS > 1 && ((MS & (MS - 1)) || ![dev supportsTextureSampleCount:MS])) MS--;
        ms_memoryless = [dev supportsFamily:MTLGPUFamilyApple1] && !getenv("GPU_MSAA_STORED");
        if (MS > 1) {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"k_full"];
            pd.fragmentFunction = [lib newFunctionWithName:@"k_rcolor"];
            pd.colorAttachments[0].pixelFormat = kColorPF;
            pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
            pd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
            pd.rasterSampleCount = MS;
            p_rcolor = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
            pd.fragmentFunction = [lib newFunctionWithName:@"k_rdepth"];
            pd.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
            p_rdepth = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
            MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
            dss_off = [dev newDepthStencilStateWithDescriptor:d];
            d.depthWriteEnabled = YES;
            MTLStencilDescriptor *st = [MTLStencilDescriptor new];
            st.depthStencilPassOperation = MTLStencilOperationReplace;  // with the shader's stencil value
            d.frontFaceStencil = st;
            d.backFaceStencil = st;
            dss_rdepth = [dev newDepthStencilStateWithDescriptor:d];
            if (!p_rcolor || !p_rdepth) {
                LOG("gpu metal: MSAA unavailable (%s)\n", err.localizedDescription.UTF8String);
                MS = 1;
            }
        }
        k_ao = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_ao"] error:&err];
        k_ao_blur = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_ao_blur"] error:&err];
        {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"k_full"];
            pd.fragmentFunction = [lib newFunctionWithName:@"k_ao_mul"];
            MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
            ca.pixelFormat = kColorPF;
            ca.blendingEnabled = YES;  // colour * AO, alpha kept
            ca.sourceRGBBlendFactor = MTLBlendFactorZero;
            ca.destinationRGBBlendFactor = MTLBlendFactorSourceColor;
            ca.sourceAlphaBlendFactor = MTLBlendFactorZero;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
            p_ao_mul = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        }
        if (!k_ao || !k_ao_blur || !p_ao_mul) LOG("gpu metal: ambient occlusion unavailable\n");
        k_mg_down = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_mg_down"] error:&err];
        k_shadow_blur = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_shadow_blur"] error:&err];
        k_bloom_curve = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_bloom_curve"] error:&err];
        k_mg_blur = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_mg_blur"] error:&err];
        {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"k_full"];
            pd.fragmentFunction = [lib newFunctionWithName:@"k_mg_comp"];
            MTLRenderPipelineColorAttachmentDescriptor *ca = pd.colorAttachments[0];
            ca.pixelFormat = kColorPF;
            ca.blendingEnabled = YES;  // added, alpha kept
            ca.sourceRGBBlendFactor = MTLBlendFactorOne;
            ca.destinationRGBBlendFactor = MTLBlendFactorOne;
            ca.sourceAlphaBlendFactor = MTLBlendFactorZero;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOne;
            p_mg_comp = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        }
        if (!k_mg_down || !k_mg_blur || !p_mg_comp) LOG("gpu metal: magic glow unavailable\n");
        if (id<MTLLibrary> sl = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSmoothMSL] options:nil error:&err]) {
            k_sm_acc = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:@"k_sm_acc"] error:&err];
            k_sm_proj = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:@"k_sm_proj"] error:&err];
            k_sm_borrow = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:@"k_sm_borrow"] error:&err];
            k_sm_refine = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:@"k_sm_refine"] error:&err];
        }
        if (!k_sm_acc || !k_sm_proj || !k_sm_borrow || !k_sm_refine) {
            LOG("gpu metal: model smoothing unavailable (%s)\n", err ? err.localizedDescription.UTF8String : "");
            k_sm_refine = nil;
        }
        const char *an = getenv("GPU_ANISO");
        aniso = an ? (u32)std::clamp(atoi(an), 1, 16) : kDefaultAniso;
    }
    dump_shaders = getenv("GPU_DUMP_SHADERS") != nullptr;
    eager_writeback = getenv("GPU_METAL_EAGER") != nullptr;
    log_timing = getenv("RECOMP_STATS") != nullptr;
    if (const char *tf = getenv("GPU_TEX_FILTER")) metal_set_texture_filter(atoi(tf));
    if (const char *hd = getenv("GPU_HD_TEXTURES")) want_hd = hd_on = atoi(hd) != 0;
    active = true;
    LOG("gpu: Metal backend on %s, internal scale %s%u, MSAA %ux, anisotropic filtering %ux\n", dev.name.UTF8String,
        scale_fixed ? "" : "auto, now ", S, MS, aniso);
    @autoreleasepool {
        pipelines_init();
    }
    return true;
}

// <outdir> <pipeline lists...>: one .metal file per fragment shader (fs_<hash of its source>) plus vs.metal,
// for building shaders.metallib ahead of time. Unchanged files are left alone and stale ones removed, so
// only new shaders get recompiled.
int metal_emit_shaders(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: --emit-shaders <outdir> <pipelines.bin...>\n");
        return 1;
    }
    const std::filesystem::path out = argv[0];
    std::filesystem::create_directories(out);
    std::unordered_map<std::string, std::string> files;  // file name -> contents
    files["vs.metal"] = std::string(kCommonMSL) + kVertexMSL;
    size_t nkeys = 0;
    for (int i = 1; i < argc; i++) {
        const std::vector<std::string> progs = read_blobs(argv[i], kVsMagic, kVsVersion);
        for (const auto &b : progs) {
            VsBlob v;
            std::string name;
            const std::string src = parse_vs_blob(b, v) ? vs_source(v, name) : std::string();
            if (!src.empty()) files[name + ".metal"] = std::string(kVsCommonMSL) + src;
        }
        if (!progs.empty()) continue;
        const std::vector<std::string> keys = read_keys(argv[i]);
        if (keys.empty()) fprintf(stderr, "emit-shaders: no pipelines in %s\n", argv[i]);
        for (const auto &k : keys) {
            const std::string src = gen_fs(decode_key(k)), name = fs_name(src);
            std::string s = src;
            s.replace(s.find("fs_main("), 7, name);
            files[name + ".metal"] = std::move(s);
            nkeys++;
        }
    }
    size_t written = 0, removed = 0;
    for (auto &[name, s] : files) {
        const auto p = out / name;
        std::string old;
        if (FILE *f = fopen(p.c_str(), "rb")) {
            char b[65536];
            size_t n;
            while ((n = fread(b, 1, sizeof b, f)) > 0) old.append(b, n);
            fclose(f);
        }
        if (old == s) continue;
        FILE *f = fopen(p.c_str(), "wb");
        if (!f) return 1;
        fwrite(s.data(), 1, s.size(), f);
        fclose(f);
        written++;
    }
    for (const auto &e : std::filesystem::directory_iterator(out)) {
        const auto ext = e.path().extension();
        if (ext != ".metal" && ext != ".air") continue;
        if (files.count(e.path().stem().string() + ".metal")) continue;
        std::filesystem::remove(e.path());
        removed++;
    }
    printf("emit-shaders: %zu pipelines, %zu shaders (%zu written, %zu removed)\n", nkeys, files.size(), written,
           removed);
    return 0;
}

namespace {
// change the internal resolution: render targets go back to guest memory and are recreated at the
// new scale (from guest memory) when next drawn to
void apply_scale(u32 ns) {
    drain_all();
    for (auto &r : rts)
        if (r->gpu_newer) {
            if (r->depth) write_back_depth(*r);
            else write_back_color(*r);
        }
    rts.clear();
    scratch_depth.clear();
    {
        std::lock_guard<std::mutex> lk(disp_mtx);
        disp_free.clear();  // display image buffers of the old size
    }
    LOG("gpu metal: internal scale %u -> %u\n", S, ns);
    if (tf_mode && (S > 2) != (ns > 2)) tf_drop_all();  // upscale factors follow the scale (tf_factor)
    S = ns;
}
}  // namespace

void metal_set_scale(int s) { want_scale = (u32)std::clamp(s, 1, 4); }
int metal_scale() { return active ? (int)(want_scale.load() ? want_scale.load() : S) : 0; }
bool metal_scale_is_auto() { return active && !scale_fixed; }
float metal_busy() { return active ? busy_frac.load() : 0; }

void metal_set_texture_filter(int mode) { want_filter = std::clamp(mode, 0, (int)kTexFilterCount - 1); }
int metal_texture_filter_count() { return kTexFilterCount; }
const char *metal_texture_filter_name(int mode) {
    static const char *const names[kTexFilterCount] = {"Off", "Sharp", "Smooth"};
    return mode >= 0 && mode < kTexFilterCount ? names[mode] : "?";
}
void metal_set_hd_textures(bool on) { want_hd = on; }
bool metal_gpu_made(u32 paddr, u32 size) { return active && tf_mode && size && gpu_outs.made(rts, paddr, size); }
void metal_note_gpu_output(u32 paddr, u32 size) {
    if (active && tf_mode && size) gpu_outs.note(paddr, size);
}

// ---------------------------------------------------------------- model smoothing
// Esc menu "Model smoothing" (g_gpu_smooth, hw.cpp; GPU_SMOOTH=0/1 overrides): lit 3D draws of at least
// kSmMinCorners corners (models, not sprites or flat effects) are split GPU_SMOOTH_LEVEL x GPU_SMOOTH_LEVEL (default 3)
// and bent along their normals (shaders/smooth.metal).
extern "C" int g_gpu_smooth;
constexpr u32 kSmMinCorners = 300;
struct SmSeg {  // (as in smooth.metal)
    u32 first, count, out, valid;
    float m[4][4];
};
u32 smooth_level() {
    static const char *e = getenv("GPU_SMOOTH");
    static const u32 lv = (u32)std::clamp(atoi(getenv("GPU_SMOOTH_LEVEL") ? getenv("GPU_SMOOTH_LEVEL") : "3"), 2, 6);
    const bool on = e ? atoi(e) != 0 : g_gpu_smooth != 0;
    return on ? lv : 0;
}
id<MTLBuffer> sm_hash;
void smooth_encode(id<MTLCommandBuffer> cb, const Slice &gbuf, const Slice &cbuf, const Slice &ibuf,
                   std::vector<SmSeg> &segs, u32 n) {
    u32 corners = 0;
    for (const SmSeg &s : segs) corners += s.count;
    u32 tsize = 1024;
    while (tsize < corners * 2) tsize <<= 1;
    const size_t hbytes = (size_t)tsize * 4 * 6;  // keys, 4 floats per slot (normal sum, count), largest size
    if (!sm_hash || sm_hash.length < hbytes) sm_hash = [dev newBufferWithLength:hbytes options:MTLResourceStorageModePrivate];
    const Slice sb = arena(segs.size() * sizeof(SmSeg));
    memcpy(sb.p, segs.data(), segs.size() * sizeof(SmSeg));
    struct {
        u32 n, mask;
        float strength;
        u32 pad;
    } P = {n, tsize - 1, (float)(getenv("GPU_SMOOTH_STRENGTH") ? atof(getenv("GPU_SMOOTH_STRENGTH")) : 1.0), 0};
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    label(be, "smoothing: clear");
    [be fillBuffer:sm_hash range:NSMakeRange(0, hbytes) value:0];
    [be endEncoding];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "model smoothing (%zu draws)", segs.size());
    [ce setBuffer:gbuf.buf offset:gbuf.off atIndex:0];
    [ce setBuffer:cbuf.buf offset:cbuf.off atIndex:1];
    [ce setBuffer:ibuf.buf offset:ibuf.off atIndex:2];
    [ce setBuffer:sb.buf offset:sb.off atIndex:3];
    [ce setBuffer:sm_hash offset:0 atIndex:4];
    [ce setBuffer:sm_hash offset:(size_t)tsize * 4 atIndex:5];
    [ce setBytes:&P length:sizeof P atIndex:6];
    [ce setBuffer:sm_hash offset:(size_t)tsize * 4 * 5 atIndex:8];
    auto run = [&](id<MTLComputePipelineState> ps, u32 threads) {
        [ce setComputePipelineState:ps];
        [ce dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, ps.maxTotalThreadsPerThreadgroup), 1, 1)];
    };
    for (u32 i = 0; i < segs.size(); i++) {
        [ce setBytes:&i length:4 atIndex:7];
        run(k_sm_acc, segs[i].count);
    }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const u32 ns = (u32)segs.size();
    [ce setBytes:&ns length:4 atIndex:4];
    run(k_sm_proj, ns);
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    run(k_sm_borrow, ns);
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [ce setBuffer:sm_hash offset:0 atIndex:4];
    for (u32 i = 0; i < segs.size(); i++) {
        [ce setBytes:&i length:4 atIndex:7];
        run(k_sm_refine, segs[i].count * n * n);
    }
    [ce endEncoding];
}

// ---------------------------------------------------------------- smooth cut-out edges
// With MSAA, alpha-tested cut-outs (grass, hair, feathers, leaves) normally keep a hard, aliased edge: the test
// passes or fails per pixel. Their shader instead covers the share of the pixel's samples that is past the
// threshold (fsgen.cpp, DrawState::a2c). Only for draws that write depth (the cut-outs of models and scenery) and
// the "greater/less" tests. GPU_A2C=0 turns it off.
bool a2c_draw(const DrawState &d) {
    static const char *e = getenv("GPU_A2C");
    if (MS <= 1 || (e && !atoi(e))) return false;
    return d.need_shade && d.alpha_test && d.alpha_func >= 4 && d.alpha_func <= 7 && d.depth_write && d.color_write &&
           hw_blend(d);
}

// ---------------------------------------------------------------- scratch textures for the extra passes
// kept and reused by role and size (a new texture each frame stalls and churns memory; later command buffers are
// ordered after earlier ones, so reusing them is safe)
id<MTLTexture> scratch_tex(int role, MTLPixelFormat pf, NSUInteger w, NSUInteger h) {
    static std::unordered_map<u64, id<MTLTexture>> cache;
    const u64 k = (u64)role << 56 ^ (u64)pf << 40 ^ (u64)w << 20 ^ (u64)h;
    id<MTLTexture> __strong &t = cache[k];
    if (!t) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h
                                                                                 mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        t = [dev newTextureWithDescriptor:d];
    }
    return t;
}

// ---------------------------------------------------------------- soft shadows
// Awakening's character shadows are a silhouette texture the game renders from above and copies to a GPU surface
// that the floor samples. At internal scale they are razor sharp; listed surfaces (games/<title id>/soft_shadow.txt:
// "<hex address> <width> <height>") are blurred before they are sampled (GPU_SOFT_SHADOW=0 off,
// GPU_SOFT_SHADOW_PX: sigma in original texels, default 1.5).
struct ShadowSurf {
    u32 addr, w, h;
};
const std::vector<ShadowSurf> &shadow_list() {
    static std::vector<ShadowSurf> v;
    static bool loaded = false;
    if (loaded) return v;
    loaded = true;
    const char *e = getenv("GPU_SOFT_SHADOW");
    if (e && !atoi(e)) return v;
    for (const std::string &p : {g_game.dir + "/soft_shadow.txt",
                                 std::string(RECOMP_SOURCE_DIR) + "/games/" + title_id_hex() + "/soft_shadow.txt"}) {
        FILE *f = fopen(p.c_str(), "r");
        if (!f) continue;
        char line[256];
        while (fgets(line, sizeof line, f)) {
            ShadowSurf s{};
            if (line[0] != '#' && sscanf(line, "%x %u %u", &s.addr, &s.w, &s.h) == 3) v.push_back(s);
        }
        fclose(f);
        LOG("gpu metal: %zu soft shadow surfaces (%s)\n", v.size(), p.c_str());
        break;
    }
    return v;
}
bool soft_shadow_surface(u32 addr, u32 w, u32 h) {
    for (const ShadowSurf &s : shadow_list())
        if (s.addr == addr && s.w == w && s.h == h) return true;
    return false;
}
id<MTLTexture> blur_surface(id<MTLTexture> src, id<MTLCommandBuffer> cb) {
    if (!k_shadow_blur) return src;
    static const float sig = getenv("GPU_SOFT_SHADOW_PX") ? (float)atof(getenv("GPU_SOFT_SHADOW_PX")) : 1.5f;
    id<MTLTexture> mid = scratch_tex(1, src.pixelFormat, src.width, src.height),
                   out = scratch_tex(2, src.pixelFormat, src.width, src.height);
    xstats.shadow_blurs++;
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "soft shadow");
    [ce setComputePipelineState:k_shadow_blur];
    const float px[2][4] = {{1, 0, sig * (float)S, 0}, {0, 1, sig * (float)S, 0}};
    [ce setTexture:src atIndex:0];
    [ce setTexture:mid atIndex:1];
    [ce setBytes:px[0] length:16 atIndex:0];
    dispatch2d(ce, (u32)src.width, (u32)src.height);
    [ce setTexture:mid atIndex:0];
    [ce setTexture:out atIndex:1];
    [ce setBytes:px[1] length:16 atIndex:0];
    dispatch2d(ce, (u32)src.width, (u32)src.height);
    [ce endEncoding];
    return out;
}

// ---------------------------------------------------------------- modern bloom
// Awakening's battle glow adds a blurred copy of the frame (section 4 of RENDERING.md): a haze that washes out
// contrast, strongest in bright scenes (the desert). Its glow texture (a GPU copy listed in games/<title id>/bloom.txt:
// "<address> <width> <height>") goes through a curve before it is sampled: scaled by GPU_BLOOM_GAIN (default 0.6).
// A threshold (GPU_BLOOM_T) and a uniform lift (GPU_BLOOM_LIFT) exist for experiments but are off: the texture is
// faint and smooth, and cutting it at a threshold leaves blocky patches. GPU_BLOOM=0: the game's own glow.
const std::vector<ShadowSurf> &bloom_list() {
    static std::vector<ShadowSurf> v;
    static bool loaded = false;
    if (loaded) return v;
    loaded = true;
    const char *e = getenv("GPU_BLOOM");
    if (e && !atoi(e)) return v;
    for (const std::string &p : {g_game.dir + "/bloom.txt",
                                 std::string(RECOMP_SOURCE_DIR) + "/games/" + title_id_hex() + "/bloom.txt"}) {
        FILE *f = fopen(p.c_str(), "r");
        if (!f) continue;
        char line[256];
        while (fgets(line, sizeof line, f)) {
            ShadowSurf s{};
            if (line[0] != '#' && sscanf(line, "%x %u %u", &s.addr, &s.w, &s.h) == 3) v.push_back(s);
        }
        fclose(f);
        break;
    }
    return v;
}
bool bloom_surface_listed(u32 addr, u32 w, u32 h) {
    for (const ShadowSurf &s : bloom_list())
        if (s.addr == addr && s.w == w && s.h == h) return true;
    return false;
}
id<MTLTexture> bloom_surface(id<MTLTexture> src, id<MTLCommandBuffer> cb) {
    if (!k_bloom_curve) return src;
    auto env = [](const char *n, float d) { return getenv(n) ? (float)atof(getenv(n)) : d; };
    static const float p[4] = {env("GPU_BLOOM_T", 0.0f), env("GPU_BLOOM_GAIN", 0.6f), env("GPU_BLOOM_LIFT", 0.0f), 0};
    id<MTLTexture> out = scratch_tex(3, src.pixelFormat, src.width, src.height);
    xstats.bloom_curves++;
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "modern bloom");
    [ce setComputePipelineState:k_bloom_curve];
    [ce setTexture:src atIndex:0];
    [ce setTexture:out atIndex:1];
    [ce setBytes:p length:sizeof p atIndex:0];
    dispatch2d(ce, (u32)src.width, (u32)src.height);
    [ce endEncoding];
    return out;
}

// ---------------------------------------------------------------- magic glow
// The draws of listed spell textures (procedural_magic.txt, fx 2) are drawn again after the pass into an emissive
// target (fx 3: premultiplied, added up, depth-tested against the scene without writing), which is reduced to a
// quarter, blurred, and added onto the frame with rising, twinkling sparkles where it glows (shaders/kernels.metal
// k_mg_*). That puts glow and particles around the spell, outside its thin geometry. GPU_MAGIC_GLOW=0 turns it off,
// GPU_MAGIC_AMOUNT scales it.
struct MagicDraw {
    DrawState ds;
    size_t uo = 0, lo = SIZE_MAX, fo = SIZE_MAX;
    id<MTLTexture> tex[3];
    id<MTLSamplerState> smp[3];
    MTLScissorRect sc;
    size_t seg = 0;
};
bool magic_glow_on() {
    static const char *e = getenv("GPU_MAGIC_GLOW");
    return (!e || atoi(e) != 0) && k_mg_down && k_mg_blur && p_mg_comp;
}
std::array<float, 2> magic_up() {
    static const std::array<float, 2> up = [] {
        float ux = 1.0f, uy = 0.0f;
        if (const char *w = getenv("GPU_MAGIC_UP")) sscanf(w, "%f,%f", &ux, &uy);
        const float l = std::max(1e-3f, std::sqrt(ux * ux + uy * uy));
        return std::array<float, 2>{ux / l, uy / l};
    }();
    return up;
}
float magic_amount() {
    static const float a = getenv("GPU_MAGIC_AMOUNT") ? (float)atof(getenv("GPU_MAGIC_AMOUNT")) : 1.0f;
    return a;
}
id<MTLTexture> mg_e, mg_q[2];
void magic_glow(const std::vector<MagicDraw> &draws, GRT &col, GRT &dep, const RTConfig &rt, const MBatch &mb,
                const Slice &gbuf, const Slice &cbuf, const Slice &ibuf, id<MTLBuffer> ubuf, size_t uoff,
                id<MTLCommandBuffer> cb) {
    const u32 W = (u32)col.tex.width, H = (u32)col.tex.height;
    if (!dep.tex || dep.tex.width != W || dep.tex.height != H) return;
    auto make = [&](id<MTLTexture> __strong &t, MTLPixelFormat pf, u32 w, u32 h, MTLTextureUsage use) {
        if (t && t.width == w && t.height == h) return;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = use;
        t = [dev newTextureWithDescriptor:d];
    };
    make(mg_e, kColorPF, W, H, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    const u32 qw = (W + 3) / 4, qh = (H + 3) / 4;
    for (auto &q : mg_q) make(q, MTLPixelFormatRGBA16Float, qw, qh, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    // 1. the spell, again, alone
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = mg_e;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.depthAttachment.texture = dep.tex;
    rp.stencilAttachment.texture = dep.tex;
    rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionLoad;
    rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    label(re, "magic glow: spell %08x", col.addr);
    [re setViewport:(MTLViewport){0, 0, (double)rt.w * S, (double)rt.h * S, 0, 1}];
    [re setDepthClipMode:MTLDepthClipModeClamp];
    [re setFrontFacingWinding:MTLWindingCounterClockwise];
    [re setVertexBuffer:gbuf.buf offset:gbuf.off atIndex:0];
    [re setVertexBuffer:cbuf.buf offset:cbuf.off atIndex:1];
    [re setVertexBuffer:ibuf.buf offset:ibuf.off atIndex:2];
    int drawn = 0;
    for (const MagicDraw &m : draws) {
        id<MTLRenderPipelineState> ps = get_pipeline(m.ds);
        if (!ps) continue;
        const DrawState &ds = m.ds;
        [re setRenderPipelineState:ps];
        [re setDepthStencilState:get_dss(ds)];
        struct {
            float rt[4], vp[4], clip[4];
            u32 flags[4];
        } vd = {{(float)rt.w, (float)rt.h, ds.depth_scale, ds.depth_offset},
                {ds.vp_hw, ds.vp_hh, ds.vp_x, ds.vp_y},
                {ds.clip[0], ds.clip[1], ds.clip[2], ds.clip[3]},
                {(u32)ds.clip_enable, 0, 0, 0}};
        [re setVertexBytes:&vd length:sizeof vd atIndex:3];
        [re setCullMode:ds.cull == 1 ? MTLCullModeFront : ds.cull == 2 ? MTLCullModeBack : MTLCullModeNone];
        const u32 bc = ds.blend_color;
        [re setBlendColorRed:(bc & 255) / 255.0f green:((bc >> 8) & 255) / 255.0f blue:((bc >> 16) & 255) / 255.0f
                       alpha:(bc >> 24) / 255.0f];
        [re setScissorRect:m.sc];
        [re setFragmentBuffer:ubuf offset:uoff + m.uo atIndex:0];
        if (m.lo != SIZE_MAX) [re setFragmentBuffer:ubuf offset:uoff + m.lo atIndex:1];
        if (m.fo != SIZE_MAX) [re setFragmentBuffer:ubuf offset:uoff + m.fo atIndex:2];
        for (int k = 0; k < 3; k++)
            if (m.tex[k]) {
                [re setFragmentTexture:m.tex[k] atIndex:k];
                [re setFragmentSamplerState:m.smp[k] atIndex:k];
            }
        const MSeg &seg = mb.segs[m.seg];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:seg.first vertexCount:seg.count];
        drawn++;
    }
    [re endEncoding];
    if (!drawn) return;
    xstats.magic_passes++;
    // 2. a quarter, blurred
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    label(ce, "magic glow: blur");
    [ce setComputePipelineState:k_mg_down];
    [ce setTexture:mg_e atIndex:0];
    [ce setTexture:mg_q[0] atIndex:1];
    dispatch2d(ce, qw, qh);
    [ce setComputePipelineState:k_mg_blur];
    const int dx[2] = {1, 0}, dy[2] = {0, 1};
    [ce setTexture:mg_q[0] atIndex:0];
    [ce setTexture:mg_q[1] atIndex:1];
    [ce setBytes:dx length:sizeof dx atIndex:0];
    dispatch2d(ce, qw, qh);
    [ce setTexture:mg_q[1] atIndex:0];
    [ce setTexture:mg_q[0] atIndex:1];
    [ce setBytes:dy length:sizeof dy atIndex:0];
    dispatch2d(ce, qw, qh);
    [ce endEncoding];
    // 3. added onto the frame, with the sparkles
    MTLRenderPassDescriptor *cp = [MTLRenderPassDescriptor renderPassDescriptor];
    cp.colorAttachments[0].texture = col.tex;
    cp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    cp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> ae = [cb renderCommandEncoderWithDescriptor:cp];
    label(ae, "magic glow: add %08x", col.addr);
    [ae setViewport:(MTLViewport){0, 0, (double)rt.w * S, (double)rt.h * S, 0, 1}];
    [ae setRenderPipelineState:p_mg_comp];
    [ae setFragmentTexture:mg_q[0] atIndex:0];
    const std::array<float, 2> up = magic_up();
    const float p[4] = {(float)((double)g_frame.load(std::memory_order_relaxed) / 60.0), up[0], up[1], magic_amount()};
    const float p2[4] = {(float)S, 0, 0, 0};
    [ae setFragmentBytes:p length:sizeof p atIndex:0];
    [ae setFragmentBytes:p2 length:sizeof p2 atIndex:1];
    [ae drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [ae endEncoding];
    col.ms_valid = false;  // (a kept multisampled copy is older now)
}

void metal_flush(const RTConfig &rt, const MBatch &mb) {
    if (!active || mb.empty() || !rt.color_addr || !pptr(rt.color_addr)) return;
    const int draw_base = frame_draw_base(mb.segs.size());
    if (ptrace_on()) {
        int di = draw_base;
        LOG("ptrace flush rt %08x %ux%u fmt %u depth %08x segs %zu\n", rt.color_addr, rt.w, rt.h, rt.color_fmt, rt.depth_addr, mb.segs.size());
        for (const MSeg &sg : mb.segs) {
            const DrawState &d = *sg.ds;
            char tx[400] = "";
            int n = 0;
            for (int k = 0; k < 3; k++) {
                const TexUnitState &t = d.tex[k];
                if (!d.need_tex[k] || t.null_tex) continue;
                const u32 ad = t.surf ? t.surf_addr : (t.face[0] ? t.face[0]->addr : 0);
                n += snprintf(tx + n, sizeof tx - n, " t%d=%08x %ux%u%s", k, ad, t.w, t.h, t.surf ? "(gpu)" : "");
                // (the hash in .hdtex names)
                if (!t.surf && t.face[0] && t.face[0]->size && pptr(t.face[0]->addr) && n < (int)sizeof tx)
                    n += snprintf(tx + n, sizeof tx - n, " #%016llx",
                                  (unsigned long long)hash_bytes(pptr(t.face[0]->addr), t.face[0]->size));
            }
            LOG("ptrace   #%d (p%d) vp %.0fx%.0f@%.0f,%.0f sc%u %d,%d-%d,%d\n", di, di - fd_post, d.vp_hw * 2, d.vp_hh * 2, d.vp_x, d.vp_y,
                d.scissor_mode, d.sc_x1, d.sc_y1, d.sc_x2, d.sc_y2);
            di++;
            LOG("ptrace   draw n=%u lit=%d at=%d/%u/%u blend=%d eq=%u/%u f=%u,%u/%u,%u bc=%08x depth t%d w%d f%u wbuf%d %.4g,%.4g cw=%d shade=%d tev=%u%s%s\n",
                sg.count, d.lighting, d.alpha_test, d.alpha_func, d.alpha_ref, d.blend, d.eq_rgb, d.eq_a, d.sf_rgb, d.df_rgb, d.sf_a, d.df_a, d.blend_color, d.depth_test,
                d.depth_write, d.depth_func, d.wbuffer, d.depth_scale, d.depth_offset, d.color_write, d.need_shade, d.tev_count,
                d.skip ? " SKIP" : "", tx);
            if (getenv("GPU_PTRACE_TEV"))  // the combiner stages: sources (c/a), modifiers, ops, scales
                for (u32 i = 0; i < d.tev_count; i++) {
                    const TevStageState &t = d.tev[d.tev_list[i]];
                    LOG("ptrace     tev%u c=%x,%x,%x m=%x,%x,%x op=%x x%u | a=%x,%x,%x m=%x,%x,%x op=%x x%u upd=%d%d\n",
                        d.tev_list[i], t.csrc[0], t.csrc[1], t.csrc[2], t.cmod[0], t.cmod[1], t.cmod[2], t.cop, t.cmul,
                        t.asrc[0], t.asrc[1], t.asrc[2], t.amod[0], t.amod[1], t.amod[2], t.aop, t.amul, t.upd_rgb, t.upd_a);
                }
        }
    }
    if (rt.color_fmt & 0x80) {
        if (!warned_shadow) LOG("gpu metal: shadow-map rendering is not supported, draws skipped\n");
        warned_shadow = true;
        return;
    }
    const double t0 = g_stats ? now_ms() : 0;
    flushes++;
    if (const u32 ws = want_scale.load(); ws && ws != S) apply_scale(ws);
    if (const int wf = want_filter.load(); wf != tf_mode) {
        LOG("gpu metal: texture filter %s -> %s\n", metal_texture_filter_name(tf_mode), metal_texture_filter_name(wf));
        tf_mode = wf;
        tf_drop_all();
        gpu_outs.outs.clear();
    }
    if (const bool wh = want_hd.load(); wh != hd_on) {
        LOG("gpu metal: HD textures %s -> %s\n", hd_on ? "On" : "Off", wh ? "On" : "Off");
        hd_on = wh;
        tf_drop_all();
    }
    flush_no++;
    @autoreleasepool {
        // a view shorter than an image the game drew taller before (the bottom screen's pass in the first rows of the
        // top screen's target) draws into that taller copy, if its depth buffer has one as tall too (the attachments
        // of a pass are as tall as each other)
        // a batch whose draws neither test nor write depth or stencil (full-screen post-processing) leaves the depth
        // buffer out of the pass: no restore, load or resolve of it
        bool uses_depth = false;
        for (const MSeg &seg : mb.segs) uses_depth |= seg.ds->depth_test || seg.ds->depth_write || seg.ds->stencil;
        const bool has_dep = uses_depth && rt.depth_addr && pptr(rt.depth_addr);
        const GRT *tall_c = find_view(rts, rt.color_addr, rt.w, rt.color_fmt, false, true);
        const GRT *tall_d = has_dep ? find_view(rts, rt.depth_addr, rt.w, rt.depth_fmt, true, true) : nullptr;
        const u32 hc = std::max(rt.h, tall_c ? tall_c->h : 0u), hd = has_dep ? std::max(rt.h, tall_d ? tall_d->h : 0u) : hc;
        const u32 H = hc == hd ? hc : rt.h;
        GRT &col = target_for(rt.color_addr, rt.w, H, rt.color_fmt, false);
        GRT *dep = has_dep ? &target_for(rt.depth_addr, rt.w, H, rt.depth_fmt, true) : nullptr;
        // pending transfers still to write these targets' memory (sync_rt below hashes it)
        drain_touching(col.addr, rt_bytes(col));
        if (dep) drain_touching(dep->addr, rt_bytes(*dep));
        // other targets sharing memory with these (another size or format at the same address):
        // flush their pending changes to guest memory first, and stop trusting their GPU copies
        for (auto &o : rts) {
            if (o.get() == &col || o.get() == dep) continue;
            const bool ov_c = o->addr < col.addr + rt_bytes(col) && col.addr < o->addr + rt_bytes(*o);
            const bool ov_d = dep && o->addr < dep->addr + rt_bytes(*dep) && dep->addr < o->addr + rt_bytes(*o);
            if (!ov_c && !ov_d) continue;
            if (o->gpu_newer) {
                if (o->depth) write_back_depth(*o);
                else write_back_color(*o);
            }
            o->synced = false;
        }
        // ambient occlusion: a finished scene's (another target's, or this one's when this batch is not more of
        // its 3D scene) goes on before this batch
        int ao_draws = 0;
        bool samples_surf = false;
        for (const MSeg &seg : mb.segs) {
            const DrawState &d = *seg.ds;
            if (!d.skip && d.depth_test && d.depth_write && d.color_write) ao_draws++;
            for (const TexUnitState &t : d.tex) samples_surf |= t.surf;
        }
        for (auto &o : rts)
            if (o->ao_dep && !(o.get() == &col && dep && ao_draws && !samples_surf)) ao_apply(*o);
        // textures sampled from GPU copies (TexUnitState::surf): a copy gone meanwhile (scale change) is written back
        // and decoded instead
        std::unordered_map<u64, const TexEntry *> surf_decoded;
        auto surf_key = [](const TexUnitState &t) { return (u64)t.surf_addr << 32 ^ (u64)t.w << 20 ^ (u64)t.h << 4 ^ t.surf_fmt; };
        for (const MSeg &seg : mb.segs)
            for (const TexUnitState &t : seg.ds->tex) {
                if (!t.surf || surf_decoded.count(surf_key(t))) continue;
                u32 row0 = 0;
                GRT *r = surface_in(t.surf_addr, t.w, t.h, t.surf_fmt, t.surf_levels, row0);
                if (r && (row0 || r->h >= t.h)) continue;
                u32 total = 0;
                for (u32 l = 0; l < t.surf_levels; l++)
                    total += texture_level_bytes(t.w >> l, t.h >> l, t.surf_fmt);
                metal_guest_read(t.surf_addr, total);
                surf_decoded[surf_key(t)] = texcache_get(t.surf_addr, t.w, t.h, t.surf_fmt, t.surf_levels);
            }
        id<MTLCommandBuffer> cb = list_cb();  // (after the write-backs above, which commit it)
        LoadAction cla = sync_rt(col, cb);
        if (col.clear_next) {  // (set_clear_after_top_transfer)
            col.clear_next = false;
            cla.clear = true;
            cla.color = 0;
        }
        LoadAction dla;
        if (dep) dla = sync_rt(*dep, cb);

        // vertices: compute kernels shade the draws' vertex arrays into gbuf; the CPU's are in cbuf
        auto upload = [&](const void *p, size_t n) {
            const Slice sl = arena(n);
            if (n) memcpy(sl.p, p, n);
            return sl;
        };
        // model smoothing (shaders/smooth.metal): the lit 3D draws chosen here are drawn from refined vertices,
        // written after the vertex kernels' in gbuf and indexed after the batch's own indices
        const u32 sm_n = smooth_level();
        std::vector<int> sm_of(mb.segs.size(), -1);
        std::vector<SmSeg> sm_segs;
        u32 sm_verts = 0;
        if (sm_n > 1 && k_sm_refine)
            for (size_t i = 0; i < mb.segs.size(); i++) {
                const MSeg &sg = mb.segs[i];
                const DrawState &d = *sg.ds;
                if (d.skip || d.shadow_mode || d.gas || !d.lighting || !d.depth_test || !d.depth_write || sg.count % 3 ||
                    sg.count < kSmMinCorners)
                    continue;
                sm_of[i] = (int)sm_segs.size();
                SmSeg ss{};
                ss.first = sg.first;
                ss.count = sg.count;
                ss.out = mb.gpu_verts + sm_verts;
                sm_segs.push_back(ss);
                sm_verts += sg.count * sm_n * sm_n;
            }
        const Slice gbuf = arena(((size_t)mb.gpu_verts + sm_verts) * sizeof(OutVertex));
        const Slice cbuf = upload(mb.cverts.data(), mb.cverts.size() * sizeof(OutVertex));
        const Slice ibuf = arena((mb.idx.size() + sm_verts) * 4);
        if (!mb.idx.empty()) memcpy(ibuf.p, mb.idx.data(), mb.idx.size() * 4);
        for (u32 k = 0; k < sm_verts; k++) ((u32 *)ibuf.p)[mb.idx.size() + k] = mb.gpu_verts + k;
        if (!mb.jobs.empty()) {
            const Slice dbuf = upload(mb.vdata.data(), mb.vdata.size());
            // one dispatch per kernel: its draws' vertices one after the other, with their parameter blocks
            // in a buffer and each thread's draw in tj (draws are often only a few vertices, and a dispatch
            // per draw costs far more GPU time than the shading). The draws write disjoint ranges of gbuf.
            // Each group's parameter blocks, vertex ids and draw-of-vertex table are written straight into the
            // arena: counted first, then filled.
            struct Group {
                id<MTLComputePipelineState> ps;
                u32 njobs = 0, nverts = 0;  // counted, then how many are written
                Slice vb, pb, tb;
            };
            std::vector<Group> groups;
            auto group_of = [&](const GpuVsJob &j) -> Group & {
                id<MTLComputePipelineState> ps = ((const VsKern *)j.kernel)->ps;
                for (Group &x : groups)
                    if (x.ps == ps) return x;
                return groups.emplace_back(Group{ps});
            };
            for (const GpuVsJob &j : mb.jobs) {
                Group &g = group_of(j);
                g.njobs++;
                g.nverts += j.p.nverts;
            }
            for (Group &g : groups) {
                g.vb = arena((size_t)g.nverts * 4);
                g.pb = arena((size_t)g.njobs * sizeof(VsParamsG));
                g.tb = arena((size_t)g.nverts * 4);
                g.njobs = g.nverts = 0;
            }
            for (const GpuVsJob &j : mb.jobs) {
                Group &g = group_of(j);
                VsParamsG &P = ((VsParamsG *)g.pb.p)[g.njobs];
                memcpy(&P, &j.p, sizeof P);
                P.first = g.nverts;
                if (j.p.nverts) memcpy(g.vb.p + (size_t)g.nverts * 4, mb.vids.data() + j.vids_off, (size_t)j.p.nverts * 4);
                std::fill_n((u32 *)g.tb.p + g.nverts, j.p.nverts, g.njobs);
                g.nverts += j.p.nverts;
                g.njobs++;
            }
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            label(ce, "vertex kernels %08x", rt.color_addr);
            [ce setBuffer:dbuf.buf offset:dbuf.off atIndex:0];
            [ce setBuffer:gbuf.buf offset:gbuf.off atIndex:3];
            vs_dispatches += groups.size();
            vs_passes++;
            vs_verts += mb.vids.size();
            for (const Group &g : groups) {
                if (!g.nverts) continue;
                [ce setComputePipelineState:g.ps];
                [ce setBuffer:g.vb.buf offset:g.vb.off atIndex:1];
                [ce setBuffer:g.pb.buf offset:g.pb.off atIndex:2];
                [ce setBuffer:g.tb.buf offset:g.tb.off atIndex:4];
                const NSUInteger tg = std::min<NSUInteger>(64, g.ps.maxTotalThreadsPerThreadgroup);
                [ce dispatchThreads:MTLSizeMake(g.nverts, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
            [ce endEncoding];
        }

        if (!sm_segs.empty()) smooth_encode(cb, gbuf, cbuf, ibuf, sm_segs, sm_n);
        std::unordered_map<u64, id<MTLTexture>> surf_tex;
        std::unordered_set<const void *> blurred;
        id<MTLComputeCommandEncoder> snap_ce = nil;
        for (const MSeg &seg : mb.segs)
            for (const TexUnitState &t : seg.ds->tex)
                if (t.surf && !surf_decoded.count(surf_key(t)) && !surf_tex.count(surf_key(t)))
                    surf_tex[surf_key(t)] = surface_snapshot(t.surf_addr, t.w, t.h, t.surf_fmt, t.surf_levels, cb, snap_ce);
        if (snap_ce) [snap_ce endEncoding];
        // soft shadows: GPU copies the game uses as a shadow texture (soft_shadow.txt) are sampled blurred
        for (const MSeg &seg : mb.segs)
            for (const TexUnitState &t : seg.ds->tex)
                if (t.surf && (soft_shadow_surface(t.surf_addr, t.w, t.h) || bloom_surface_listed(t.surf_addr, t.w, t.h))) {
                    auto it = surf_tex.find(surf_key(t));
                    if (it != surf_tex.end() && it->second && !blurred.count((__bridge const void *)it->second)) {
                        it->second = soft_shadow_surface(t.surf_addr, t.w, t.h) ? blur_surface(it->second, cb)
                                                                               : bloom_surface(it->second, cb);
                        blurred.insert((__bridge const void *)it->second);
                    }
                }
        if (!snap_mips.empty()) {
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            label(be, "snapshot levels");
            for (id<MTLTexture> t : snap_mips) [be generateMipmapsForTexture:t];
            [be endEncoding];
            snap_mips.clear();
        }

        // with MSAA the pass draws into the multisampled targets and resolves them into the single-sample
        // ones (which everything else reads); a multisampled target older than its resolved copy (guest
        // memory uploaded since) is restored from it by a full-screen draw at the start of the pass
        const bool msaa = MS > 1;
        // soft particles: the pass is split to copy its depth so far; with memoryless multisampled targets it draws
        // into stored ones instead (they are restored at the start of every pass anyway)
        const bool soft_ok = soft_on() && dep && (ao_draws >= kAoMinDraws || (col.scene && !cla.clear)) &&
                             std::any_of(mb.segs.begin(), mb.segs.end(), [](const MSeg &sg) { return soft_draw(*sg.ds); });
        const bool soft_stored = soft_ok && msaa && ms_memoryless;
        const bool restore_c = msaa && !cla.clear && !col.ms_valid;
        const bool restore_d = msaa && dep && !dla.clear && !dep->ms_valid;
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaa ? (soft_stored ? soft_ms_for(col.ms, 0) : col.ms) : col.tex;
        rp.colorAttachments[0].loadAction = cla.clear ? MTLLoadActionClear
                                            : restore_c ? MTLLoadActionDontCare
                                                        : MTLLoadActionLoad;
        rp.colorAttachments[0].clearColor =
            MTLClearColorMake((cla.color & 255) / 255.0, ((cla.color >> 8) & 255) / 255.0,
                              ((cla.color >> 16) & 255) / 255.0, (cla.color >> 24) / 255.0);
        const MTLStoreAction ms_store = ms_memoryless && !soft_stored ? MTLStoreActionMultisampleResolve
                                                                      : MTLStoreActionStoreAndMultisampleResolve;
        rp.colorAttachments[0].storeAction = msaa ? ms_store : MTLStoreActionStore;
        if (msaa) rp.colorAttachments[0].resolveTexture = col.tex;
        id<MTLTexture> dt = dep ? (msaa ? (soft_stored ? soft_ms_for(dep->ms, 1) : dep->ms) : dep->tex)
                                : get_scratch_depth(rt.w, H);
        rp.depthAttachment.texture = dt;
        rp.stencilAttachment.texture = dt;
        if (dep) {
            const MTLLoadAction la = dla.clear ? MTLLoadActionClear : restore_d ? MTLLoadActionDontCare : MTLLoadActionLoad;
            rp.depthAttachment.loadAction = la;
            rp.stencilAttachment.loadAction = la;
            rp.depthAttachment.clearDepth = dla.depth;
            rp.stencilAttachment.clearStencil = dla.stencil;
            if (msaa) {
                rp.depthAttachment.storeAction = ms_store;
                rp.stencilAttachment.storeAction = ms_store;
                rp.depthAttachment.resolveTexture = dep->tex;
                rp.stencilAttachment.resolveTexture = dep->tex;
                rp.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                rp.stencilAttachment.stencilResolveFilter = MTLMultisampleStencilResolveFilterSample0;
            } else {
                rp.depthAttachment.storeAction = MTLStoreActionStore;
                rp.stencilAttachment.storeAction = MTLStoreActionStore;
            }
        } else {
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        }
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
        label(re, "draw %08x %ux%u (%zu runs of draws)", rt.color_addr, rt.w, rt.h, mb.segs.size());
        bool soft_fresh = false, soft_taken = false;
        if (soft_stored) xstats.stored_ms_passes++;
        DrawState soft_ds;
        auto soft_snapshot = [&] {
            [re endEncoding];
            if (!soft_dep || soft_dep.width != dep->tex.width || soft_dep.height != dep->tex.height) {
                MTLTextureDescriptor *d =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:dep->tex.pixelFormat width:dep->tex.width
                                                                      height:dep->tex.height mipmapped:NO];
                d.storageMode = MTLStorageModePrivate;
                d.usage = MTLTextureUsageShaderRead;
                soft_dep = [dev newTextureWithDescriptor:d];
            }
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            label(be, "soft particles: depth %08x", dep->addr);
            [be copyFromTexture:dep->tex toTexture:soft_dep];
            [be endEncoding];
            rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
            rp.depthAttachment.loadAction = MTLLoadActionLoad;
            rp.stencilAttachment.loadAction = MTLLoadActionLoad;
            re = [cb renderCommandEncoderWithDescriptor:rp];
            label(re, "draw %08x %ux%u (soft particles)", rt.color_addr, rt.w, rt.h);
            [re setViewport:(MTLViewport){0, 0, (double)rt.w * S, (double)rt.h * S, 0, 1}];
            [re setDepthClipMode:MTLDepthClipModeClamp];
            [re setFrontFacingWinding:MTLWindingCounterClockwise];
            [re setVertexBuffer:gbuf.buf offset:gbuf.off atIndex:0];
            [re setVertexBuffer:cbuf.buf offset:cbuf.off atIndex:1];
            [re setVertexBuffer:ibuf.buf offset:ibuf.off atIndex:2];
            soft_fresh = true;
        };
        [re setViewport:(MTLViewport){0, 0, (double)rt.w * S, (double)H * S, 0, 1}];  // (the restores: all of it)
        [re setDepthClipMode:MTLDepthClipModeClamp];
        [re setFrontFacingWinding:MTLWindingCounterClockwise];
        [re setVertexBuffer:gbuf.buf offset:gbuf.off atIndex:0];
        [re setVertexBuffer:cbuf.buf offset:cbuf.off atIndex:1];
        [re setVertexBuffer:ibuf.buf offset:ibuf.off atIndex:2];
        if (restore_c) {
            [re setRenderPipelineState:p_rcolor];
            [re setDepthStencilState:dss_off];
            [re setFragmentTexture:col.tex atIndex:0];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        if (restore_d) {
            [re setRenderPipelineState:p_rdepth];
            [re setDepthStencilState:dss_rdepth];
            [re setFragmentTexture:dep->tex atIndex:0];
            if (!dep->stencil_view) dep->stencil_view = [dep->tex newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
            [re setFragmentTexture:dep->stencil_view atIndex:1];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        col.ms_valid = !ms_memoryless;
        if (dep) dep->ms_valid = !ms_memoryless;
        [re setViewport:(MTLViewport){0, 0, (double)rt.w * S, (double)rt.h * S, 0, 1}];

        // per-draw uniforms and LUTs go into one shared buffer
        size_t uoff = 0;
        auto ualloc = [&](size_t n) {
            const size_t o = (uoff + kUniformAlign - 1) & ~(kUniformAlign - 1);
            uoff = o + n;
            return o;
        };
        std::unordered_map<const void *, size_t> lut_map;  // a LUT snapshot's place in the buffer
        const Slice us = arena(uniform_bytes(mb));
        id<MTLBuffer> ubuf = us.buf;
        u8 *ub = us.p;
        bool wrote_color = false, wrote_depth = false;
        std::vector<MagicDraw> magic;
        int seg_i = draw_base - 1;
        for (const MSeg &seg : mb.segs) {
            const DrawState &ds = *seg.ds;
            seg_i++;
            if (ds.skip || ds.shadow_mode || ds.gas) continue;
            if (skip_draw_idx(seg_i)) continue;
            {  // GPU_SKIP_TEX="addr,...": skip draws sampling one of these guest textures (to dissect post-processing)
                static std::vector<u32> skip_tex = [] {
                    std::vector<u32> v;
                    if (const char *e = getenv("GPU_SKIP_TEX"))
                        for (const char *p = e; *p;) {
                            char *end;
                            v.push_back((u32)strtoul(p, &end, 16));
                            p = *end ? end + 1 : end;
                        }
                    return v;
                }();
                bool hit = false;
                for (int k = 0; k < 3 && !skip_tex.empty(); k++) {
                    const TexUnitState &t = ds.tex[k];
                    if (!ds.need_tex[k] || t.null_tex) continue;
                    const u32 ad = t.surf ? t.surf_addr : (t.face[0] ? t.face[0]->addr : 0);
                    for (u32 s : skip_tex) hit |= ad == s;
                }
                if (hit) continue;
            }
            const bool soft = soft_ok && soft_draw(ds);
            const u8 fx = fx_draw(ds);
            const bool a2c = a2c_draw(ds);
            // (one depth copy per pass: each copy pauses the pass, storing and reloading its multisampled
            // targets; later particles use it even if more depth was drawn since)
            if (soft && !soft_fresh && !soft_taken) {
                soft_snapshot();
                soft_taken = true;
                xstats.soft_splits++;
            }
            if (soft || fx || a2c) {
                soft_ds = ds;
                soft_ds.soft = soft;
                soft_ds.fx = fx;
                soft_ds.a2c = a2c;
            }
            id<MTLRenderPipelineState> ps = get_pipeline(soft || fx || a2c ? soft_ds : ds);
            if (!ps) {
                col.skipped++;
                continue;
            }
            if (ds.need_tex[3] && !warned_proctex) {
                LOG("gpu metal: procedural textures are not supported (texture 3 reads as 0)\n");
                warned_proctex = true;
            }
            [re setRenderPipelineState:ps];
            [re setDepthStencilState:get_dss(ds)];
            {
                struct {
                    float rt[4], vp[4], clip[4];
                    u32 flags[4];
                } vd = {{(float)rt.w, (float)rt.h, ds.depth_scale, ds.depth_offset},
                        {ds.vp_hw, ds.vp_hh, ds.vp_x, ds.vp_y},
                        {ds.clip[0], ds.clip[1], ds.clip[2], ds.clip[3]},
                        {(u32)ds.clip_enable, 0, 0, 0}};
                [re setVertexBytes:&vd length:sizeof vd atIndex:3];
                // PICA culling (by the winding in PICA window coordinates, y up)
                [re setCullMode:ds.cull == 1 ? MTLCullModeFront : ds.cull == 2 ? MTLCullModeBack : MTLCullModeNone];
                const u32 bc = ds.blend_color;
                [re setBlendColorRed:(bc & 255) / 255.0f green:((bc >> 8) & 255) / 255.0f
                                blue:((bc >> 16) & 255) / 255.0f alpha:(bc >> 24) / 255.0f];
            }
            if (ds.stencil) [re setStencilReferenceValue:ds.st_ref];
            // scissor
            u32 sc[4];
            if (!scissor_rect(ds, rt, S, sc)) continue;
            [re setScissorRect:(MTLScissorRect){sc[0], sc[1], sc[2], sc[3]}];
            size_t rec_lo = SIZE_MAX, rec_fo = SIZE_MAX;  // (for the magic glow's second drawing of this draw)
            id<MTLTexture> rec_tex[3] = {nil, nil, nil};
            id<MTLSamplerState> rec_smp[3] = {nil, nil, nil};
            // uniforms
            const size_t uo = ualloc(sizeof(Uni));
            Uni &u = *(Uni *)(ub + uo);
            fill_uniforms(u, ds, rt, S);
            if (ds.lighting) {
                const LightingState &l = ds.light;
                // LUTs (once per distinct snapshot)
                const void *lk = l.luts.get();
                auto it = lut_map.find(lk);
                size_t lo;
                if (it == lut_map.end()) {
                    lo = ualloc(sizeof(LightLuts));
                    memcpy(ub + lo, l.luts->vd, sizeof(LightLuts));
                    lut_map[lk] = lo;
                } else {
                    lo = it->second;
                }
                [re setFragmentBuffer:ubuf offset:us.off + lo atIndex:1];
                rec_lo = lo;
            }
            if (ds.fog) {
                const void *fk = ds.fog_lut.get();
                auto it = lut_map.find(fk);
                size_t fo;
                if (it == lut_map.end()) {
                    fo = ualloc(sizeof(FogLut));
                    memcpy(ub + fo, ds.fog_lut->vd, sizeof(FogLut));
                    lut_map[fk] = fo;
                } else {
                    fo = it->second;
                }
                [re setFragmentBuffer:ubuf offset:us.off + fo atIndex:2];
                rec_fo = fo;
            }
            [re setFragmentBuffer:ubuf offset:us.off + uo atIndex:0];
            // textures
            if (ds.need_shade) {
                for (int k = 0; k < 3; k++) {
                    const TexUnitState &t = ds.tex[k];
                    if (!ds.need_tex[k] || t.null_tex) continue;
                    // upscaling / HD replacements: 2D and projected textures only (not cube or shadow maps)
                    const bool two_d = k != 0 || t.type == 0 || t.type == 3;
                    u32 ul = 0;
                    bool is_hd = false;
                    id<MTLTexture> tex = nil;
                    if (t.surf) {
                        auto si = surf_tex.find(surf_key(t));
                        if (si != surf_tex.end()) tex = si->second;
                        if (tex && tex.mipmapLevelCount > 1) ul = snap_ul();
                        auto di = surf_decoded.find(surf_key(t));
                        if (di != surf_decoded.end()) tex = get_texture(di->second);
                    } else {
                        tex = get_texture(t.face[0], two_d ? &t : nullptr, &ul, &is_hd);
                    }
                    if (!tex) {
                        // missing texture data: bind a 1x1 black texture
                        static id<MTLTexture> black;
                        if (!black) {
                            MTLTextureDescriptor *d = [MTLTextureDescriptor
                                texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
                            black = [dev newTextureWithDescriptor:d];
                            const u32 z = 0;
                            [black replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&z bytesPerRow:4];
                        }
                        tex = black;
                    }
                    [re setFragmentTexture:tex atIndex:k];
                    rec_tex[k] = tex;
                    rec_smp[k] = get_sampler(t, (u32)tex.mipmapLevelCount, ul, is_hd);
                    if (getenv("GPU_PTRACE") && t.surf && tex.mipmapLevelCount > 1)
                        LOG("ptrace   (surface %08x sampled: levels %u ul %u min_level %u max_level %u bias %.3f min %d mip %d)\n",
                            t.surf_addr, (u32)tex.mipmapLevelCount, ul, t.min_level, t.max_level, u.bias[k], t.min_linear,
                            t.mip_linear);
                    [re setFragmentSamplerState:rec_smp[k] atIndex:k];
                    // the LOD bias of a texture without mipmaps does nothing on the PICA (games leave any value);
                    // upscaled, it has levels: no bias then, or a positive one would pick the original level
                    if (is_hd || (ul && tex.mipmapLevelCount == ul + 1)) u.bias[k] = 0;
                    if (k == 0 && (t.type == 1 || t.type == 4))
                        for (int f = 1; f < 6; f++) {
                            id<MTLTexture> ft = get_texture(t.face[f]);
                            [re setFragmentTexture:ft ? ft : tex atIndex:2 + f];
                        }
                }
            }
            if (soft) [re setFragmentTexture:soft_dep atIndex:8];
            if (fx == 2) {
                // magic: x time, yz up on screen in target coordinates, w amount (GPU_MAGIC_UP, GPU_MAGIC_AMOUNT)
                const std::array<float, 2> up = magic_up();
                const float fxp[4] = {(float)((double)g_frame.load(std::memory_order_relaxed) / 60.0), up[0], up[1],
                                      magic_amount()};
                [re setFragmentBytes:fxp length:sizeof fxp atIndex:3];
            }
            if (fx == 4) {
                static const float amount = getenv("GPU_DUST_AMOUNT") ? (float)atof(getenv("GPU_DUST_AMOUNT")) : 1.0f;
                const std::array<float, 2> up = magic_up();
                const float fxp[4] = {(float)((double)g_frame.load(std::memory_order_relaxed) / 60.0), up[0], up[1], amount};
                [re setFragmentBytes:fxp length:sizeof fxp atIndex:3];
            }
            if (fx == 1) {
                static const std::array<float, 2> wind = [] {
                    float wx = 0.0f, wy = -1.0f;  // (in the target: the screens are drawn turned, +y is right): leftward, as the game's clouds drift
                    if (const char *w = getenv("GPU_SAND_WIND")) sscanf(w, "%f,%f", &wx, &wy);
                    const float l = std::max(1e-3f, std::sqrt(wx * wx + wy * wy));
                    return std::array<float, 2>{wx / l, wy / l};
                }();
                static const float grains = getenv("GPU_SAND_GRAINS") ? (float)atof(getenv("GPU_SAND_GRAINS")) : 1.6f;
                const float fxp[4] = {(float)((double)g_frame.load(std::memory_order_relaxed) / 60.0), wind[0], wind[1],
                                      grains};
                [re setFragmentBytes:fxp length:sizeof fxp atIndex:3];
            }
            if (const int si = sm_of[&seg - mb.segs.data()]; si >= 0)
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:mb.idx.size() + (sm_segs[si].out - mb.gpu_verts)
                       vertexCount:seg.count * sm_n * sm_n];
            else
                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:seg.first vertexCount:seg.count];
            if (fx == 2 && dep && magic_glow_on()) {
                MagicDraw md;
                md.ds = ds;
                md.ds.fx = 3;
                md.ds.soft = false;
                md.uo = uo;
                md.lo = rec_lo;
                md.fo = rec_fo;
                for (int k = 0; k < 3; k++) md.tex[k] = rec_tex[k], md.smp[k] = rec_smp[k];
                md.sc = (MTLScissorRect){sc[0], sc[1], sc[2], sc[3]};
                md.seg = &seg - mb.segs.data();
                magic.push_back(md);
            }
            if (ds.color_write) wrote_color = true;
            if (ds.depth_write || (ds.stencil && ds.st_mask_w)) {
                wrote_depth = true;
                soft_fresh = false;
            }
        }
        [re endEncoding];
        if (!magic.empty()) magic_glow(magic, col, *dep, rt, mb, gbuf, cbuf, ibuf, ubuf, us.off, cb);
        arena_trim(us, uoff);
        const double t1 = g_stats ? now_ms() : 0;
        if (tf_cb) {  // texture upscaling, before the draws that sample the results
            [tf_cb commit];
            tf_cb = nil;
        }
        // no wait: write-back happens when something reads the target. With a texture filter, the passes go now:
        // a later flush's upscaling (committed before the list's command buffer) may update textures they sample
        if (tf_mode) commit_list_cb();
        if (wrote_color) col.gpu_newer = true;
        col.version++;
        if (dep && ao_draws >= kAoMinDraws && ao_on()) col.ao_dep = dep->serial;
        col.scene = dep && (ao_draws >= kAoMinDraws || (col.scene && !cla.clear));
        if (g_stats)
            LOG("gpu metal: flush %zu tris (%zu kernel draws): prepare+encode %.2f ms%s%s%s\n", mb.idx.size() / 3, mb.jobs.size(),
                t1 - t0, eager_writeback ? " (eager write-back)" : "", restore_c ? ", colour restored" : "",
                restore_d ? ", depth restored" : "");
    }
}

void metal_poll() {
    if (!active) return;
    {
        static double last_x = now_ms();
        if (now_ms() - last_x >= 30000) {
            last_x = now_ms();
            LOG("[gpu] extras/30s: soft-particle depth copies %llu, passes on stored MSAA %llu, magic glow %llu, "
                "shadow blurs %llu, glow curves %llu; GPU busy %.0f%% (scale %u)\n",
                (unsigned long long)xstats.soft_splits, (unsigned long long)xstats.stored_ms_passes,
                (unsigned long long)xstats.magic_passes, (unsigned long long)xstats.shadow_blurs,
                (unsigned long long)xstats.bloom_curves, busy_frac * 100.0, S);
            xstats = {};
        }
    }
    {
        static double last = now_ms();
        const double t = now_ms();
        if (t - last >= 2000) {
            double b;
            {
                std::lock_guard<std::mutex> lk(busy_mtx);
                b = gpu_busy;
                gpu_busy = 0;
            }
            busy_frac = (float)(b * 1000 / (t - last));
            if (log_timing)
                LOG("[gpu] GPU busy %.1f ms/s (scale %u, MSAA %ux), %llu command buffers, %llu passes (%llu with vertex "
                    "kernels: %llu dispatches, %llu vertices)\n",
                    b * 1000 / ((t - last) / 1000), S, MS, (unsigned long long)cbs_made.exchange(0),
                    (unsigned long long)flushes.exchange(0),
                    (unsigned long long)vs_passes.exchange(0), (unsigned long long)vs_dispatches.exchange(0),
                    (unsigned long long)vs_verts.exchange(0));
            if (log_timing) {
                double ug;
                {
                    std::lock_guard<std::mutex> lk(busy_mtx);
                    ug = st_upscale_gpu;
                    st_upscale_gpu = 0;
                }
                LOG("[gpu] textures: %u decoded in %.2f ms, %u uploaded in %.2f ms; filter %s: %u upscaled + %u updated "
                    "(%u tiles) in %.2f ms (GPU %.2f ms), %zu MiB\n",
                    g_tex_decodes, g_tex_decode_ms, st_uploads, st_upload_ms, metal_texture_filter_name(tf_mode), st_upscaled,
                    st_partial, st_tiles, st_upscale_ms, ug * 1000, tf_bytes >> 20);
                g_tex_decodes = st_uploads = st_upscaled = st_partial = st_tiles = 0;
                g_tex_decode_ms = st_upload_ms = st_upscale_ms = 0;
            }
            last = t;
        }
    }
    while (!pending.empty()) {
        const MTLCommandBufferStatus st = pending.front()->cb.status;
        if (st != MTLCommandBufferStatusCompleted && st != MTLCommandBufferStatusError) break;
        drain(0);
    }
}

void metal_end_list() {
    if (!active) return;
    // While the GPU has time to spare the list's command buffer stays open: the transfer or write-back that shows
    // its result follows within the frame, goes into the same buffer and commits it, and each command buffer less is
    // a submission to the kernel less. A busy GPU gets the list at once, to draw it while the next one is encoded.
    if (busy_frac.load(std::memory_order_relaxed) < kEagerCommitBusy) return;
    @autoreleasepool {
        commit_list_cb();
    }
}

void metal_guest_read(u32 paddr, u32 size) {
    if (!active) return;
    drain_touching(paddr, size);
    for (auto &r : rts)
        if (r->gpu_newer && overlaps(r->addr, rt_bytes(*r), paddr, size)) {
            @autoreleasepool {
                if (r->depth)
                    write_back_depth(*r);
                else
                    write_back_color(*r);
            }
        }
}

void metal_guest_prewrite(u32 paddr, u32 size) {
    if (!active) return;
    // targets the write replaces completely need no write-back of what the GPU holds
    for (auto &op : pending)
        if (op->rt_writeback && op->rt->addr >= paddr && op->rt->addr + rt_bytes(*op->rt) <= paddr + size)
            op->rt_writeback = false;
    drain_touching(paddr, size);
    for (auto &r : rts) {
        if (!r->gpu_newer || !overlaps(r->addr, rt_bytes(*r), paddr, size)) continue;
        if (r->addr >= paddr && r->addr + rt_bytes(*r) <= paddr + size) {
            r->gpu_newer = false;
        } else {
            @autoreleasepool {
                if (r->depth)
                    write_back_depth(*r);
                else
                    write_back_color(*r);
            }
        }
    }
}

void metal_writeback_all() {
    if (!active) return;
    drain_all();
    metal_guest_read(0, 0xffffffffu);
}

void metal_guest_written(u32 paddr, u32 size, bool definite) {
    if (!active) return;
    // A definite write (fill, transfer, copy) makes the guest copy authoritative again (a hash can't
    // tell when e.g. a clear writes the same bytes as last time while the GPU holds newer depth).
    // A possible write (cache flush / invalidate reported by the OS layer) only counts if the
    // guest bytes really changed.
    for (auto &r : rts)
        if (overlaps(r->addr, rt_bytes(*r), paddr, size)) {
            if (definite || !r->synced || hash_mem(pptr(r->addr), rt_bytes(*r)) != r->hash) r->synced = false;
        }
    drop_displays(paddr, size, definite);
}

namespace {
// display images made from guest memory in [paddr, paddr + size): dropped if it was written (definite: certainly)
void drop_displays(u32 paddr, u32 size, bool definite) {
    std::lock_guard<std::mutex> lk(disp_mtx);
    displays.written(paddr, size, definite, "metal", [](const DisplayImage &d) { return !d.cb; }, [](DisplayImage &d) {
        if (!d.cb && recyclable(d.buf)) disp_free.push_back(d.buf);
    });
}
}  // namespace

namespace {

// TW: the target's first columns (scaled) the transfer keeps (all, or fewer)
void encode_rot(id<MTLComputeCommandEncoder> ce, GRT &src, id<MTLBuffer> dst, u32 rows, u32 TW, u32 flags, u32 row0) {
    [ce setComputePipelineState:k_rot];
    [ce setTexture:src.tex atIndex:0];
    [ce setBuffer:dst offset:0 atIndex:0];
    const u32 key = key_black_bottom && rows == 320 * S ? 2 : 0;  // (a bottom screen: 320 rows)
    const u32 prm[4] = {TW, rows, (flags & 1) | key, row0 * S};
    [ce setBytes:prm length:16 atIndex:1];
    [ce dispatchThreads:MTLSizeMake(rows, TW, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

// new display image entry for out_paddr (lock held), replacing any image the output overlaps; the
// buffers of finished images go back to disp_free (those of unfinished ones when they finish)
DisplayImage &new_display(u32 out_paddr, u32 out_size, u32 out_dims, u32 flags, u32 w, u32 h) {
    return displays.add(out_paddr, out_size, out_dims, flags, w, h, S, [](DisplayImage &d) {
        if (!d.cb && recyclable(d.buf)) disp_free.push_back(d.buf);
    });
}
}  // namespace

// (set_clear_after_top_transfer) a target transferred again with no draw since its clear was asked for: cleared
// now, so the transfer shows nothing (the bottom screen's pass drew nothing over the top screen's picture)
void clear_now(GRT &r, id<MTLCommandBuffer> cb) {
    r.clear_next = false;
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = r.tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
    r.ms_valid = false;
}

bool metal_defer_transfer(u32 in_paddr, u32 out_paddr, u32 in_dims, u32 out_dims, u32 flags, u32 out_size) {
    if (!active || eager_writeback || (flags & 2)) return false;
    ao_apply_all();
    u32 row0 = 0;
    GRT *src = transfer_source(rts, in_paddr, in_dims, out_dims, row0);
    if (!src || !src->gpu_newer || overlaps(src->addr, rt_bytes(*src), out_paddr, out_size)) return false;
    for (auto &op : pending)
        if (op->rt_writeback && op->rt == src) return false;
    metal_guest_prewrite(out_paddr, out_size);
    auto op = std::make_unique<PendingXfer>();
    const u32 TW = (out_dims & 0xffff) * S, rows = (out_dims >> 16) * S;
    @autoreleasepool {
        op->cb = list_cb();
        if (src->clear_next) clear_now(*src, op->cb);
        op->gbytes = take_buffer(xbuf_free, rt_bytes(*src));
        op->obytes = take_buffer(xbuf_free, out_size);
        {
            std::lock_guard<std::mutex> lk(disp_mtx);
            op->disp = take_buffer(disp_free, (size_t)TW * rows * 4);
        }
        id<MTLComputeCommandEncoder> ce = [op->cb computeCommandEncoder];
        label(ce, "display transfer %08x -> %08x", in_paddr, out_paddr);
        encode_guest_color(ce, *src, op->gbytes);
        [ce setComputePipelineState:k_tconv];
        [ce setBuffer:op->gbytes offset:0 atIndex:0];
        [ce setBuffer:op->obytes offset:0 atIndex:1];
        const u32 scaling = (flags >> 24) & 3;
        const u32 out_w = (out_dims & 0xffff) >> (scaling ? 1 : 0), out_h = (out_dims >> 16) >> (scaling == 2 ? 1 : 0);
        const u32 tp[4] = {in_dims & 0xffff, out_w, out_h, flags}, tq[4] = {in_paddr - src->addr, 0, 0, 0};
        [ce setBytes:tp length:16 atIndex:2];
        [ce setBytes:tq length:16 atIndex:3];
        dispatch2d(ce, out_w, out_h);
        encode_rot(ce, *src, op->disp, rows, TW, flags, row0);
        [ce endEncoding];
        commit_list_cb();
    }
    src->gpu_newer = false;  // the pending transfer writes it back
    src->own = false;
    if (clear_after_top) clear_overlapping(rts, *src);
    op->rt = src;
    op->in_paddr = in_paddr;
    op->out_paddr = out_paddr;
    op->in_dims = in_dims;
    op->out_dims = out_dims;
    op->flags = flags;
    op->out_size = out_size;
    {
        std::lock_guard<std::mutex> lk(disp_mtx);
        DisplayImage &d = new_display(out_paddr, out_size, out_dims, flags, rows, TW);
        d.cb = op->cb;
        d.buf = op->disp;
        d.incomplete = src->skipped > 0;
        src->skipped = 0;
    }
    pending.push_back(std::move(op));
    return true;
}

bool metal_texture_copy(u32 in_paddr, u32 out_paddr, u32 size, u32 in_width, u32 in_gap, u32 out_width, u32 out_gap) {
    if (size >= 0x60000) frame_draw_mark_copy();
    if (ptrace_on()) LOG("ptrace copy %08x -> %08x size %x in %u/%u out %u/%u\n", in_paddr, out_paddr, size, in_width, in_gap, out_width, out_gap);
    if (!active || !size) return false;
    ao_apply_all();
    // the source: a GPU copy the copy starts in at one of its tile rows
    GRT *src = nullptr;
    u32 row = 0, bpp = 0;
    for (auto &r : rts) {
        if (!gpu_valid(*r) || in_paddr < r->addr || in_paddr >= r->addr + rt_bytes(*r)) continue;
        const u32 b = grt_bpp(*r), rw = r->w * 8 * b;
        if ((in_paddr - r->addr) % rw) continue;
        src = r.get();
        row = rw;
        bpp = b;
        break;
    }
    if (!src || src->clear_next) return false;
    // whole tiles of the first columns of whole tile rows (a contiguous copy: whole tile rows)
    if (in_gap && in_width + in_gap != row) return false;
    const u32 line = in_gap ? in_width : row;
    if (line % (64 * bpp) || size % line) return false;
    const u32 cols = line / (8 * bpp), rows = size / line * 8, sy0 = (in_paddr - src->addr) / row * 8;
    if (sy0 + rows > src->h) return false;
    // into the first columns of an image as wide as the output's rows with their gaps (contiguous: packed)
    if (out_gap && (out_width != line || (out_width + out_gap) % (64 * bpp))) return false;
    const u32 wd = out_gap ? (out_width + out_gap) / (8 * bpp) : cols;
    const u32 bytes = (rows / 8 - 1) * wd * 8 * bpp + line;
    GRT *d = dest_surface(out_paddr, wd, rows, src->fmt, src, bytes);
    if (!d) return false;
    @autoreleasepool {
        id<MTLBlitCommandEncoder> be = [list_cb() blitCommandEncoder];
        label(be, "copy %08x -> %08x", in_paddr, out_paddr);
        [be copyFromTexture:src->tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, sy0 * S, 0)
                 sourceSize:MTLSizeMake(cols * S, rows * S, 1) toTexture:d->tex destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
        [be endEncoding];
    }
    gpu_wrote(*d, out_paddr, bytes);
    if (ptrace_on()) LOG("ptrace   (copy on the GPU: %08x %ux%u)\n", d->addr, d->w, d->h);
    return true;
}

bool metal_gpu_transfer(u32 in_paddr, u32 out_paddr, u32 in_dims, u32 out_dims, u32 flags) {
    if (!active || (flags & 2) || !(flags & 0x20) || (flags & 4)) return false;  // tiled to tiled, not cropped
    ao_apply_all();
    const u32 in_w = in_dims & 0xffff, in_h = in_dims >> 16, out_w0 = out_dims & 0xffff, out_h0 = out_dims >> 16;
    const u32 in_fmt = (flags >> 8) & 7, out_fmt = (flags >> 12) & 7, scaling = (flags >> 24) & 3;
    if (in_w != out_w0 || in_h != out_h0 || in_fmt > 4 || out_fmt > 4 || scaling > 2 || in_w % 8 || in_h % 8) return false;
    const u32 hs = scaling ? 1 : 0, vs = scaling == 2 ? 1 : 0;
    const u32 out_w = out_w0 >> hs, out_h = out_h0 >> vs;
    if (!out_w || !out_h || out_w % 8 || out_h % 8) return false;
    const u32 sfmt = pix_to_cbuf(in_fmt), rw = in_w * 8 * pixel_bytes(in_fmt);
    GRT *src = nullptr;
    u32 sy0 = 0;
    for (auto &r : rts) {
        if (r->w != in_w || r->fmt != sfmt || !gpu_valid(*r) || in_paddr < r->addr || in_paddr >= r->addr + rt_bytes(*r) ||
            (in_paddr - r->addr) % rw)
            continue;
        src = r.get();
        sy0 = (in_paddr - r->addr) / rw * 8;
        break;
    }
    // or a GPU copy that starts whole tile rows into the image (Fire Emblem Awakening reduces its frame copy at
    // 0x18380000 as a 256x512 image at 0x18368000): the rows before it, in guest memory only, are converted by the
    // CPU, the rest by the GPU, so the copy needn't be read back
    u32 pre = 0;
    if (!src && !post_1x() && !(flags & 1)) {
        const u32 in_end = in_paddr + in_w * in_h * pixel_bytes(in_fmt);
        for (auto &r : rts) {
            if (r->depth || r->w != in_w || r->fmt != sfmt || !gpu_valid(*r) || r->addr <= in_paddr || r->addr >= in_end ||
                (r->addr - in_paddr) % rw)
                continue;
            if (!src || r->addr < src->addr) src = r.get();
        }
        if (src) {
            pre = (src->addr - in_paddr) / rw * 8;
            if (pre + src->h < in_h) return false;  // (rows after the copy: guest memory, the CPU does it all)
        }
    }
    if (!src || src->clear_next) return false;
    if (pre) {
        const u32 out_pre = pre >> vs, obpp = pixel_bytes(out_fmt);
        const u32 pre_in = pre * in_w * pixel_bytes(in_fmt), pre_out = (out_pre + 7) / 8 * 8 * out_w * obpp;
        // the output's GPU copy from last time is replaced whole (these rows from guest memory, the rest below): not
        // written back first
        for (auto &r : rts)
            if (!r->depth && r->addr == out_paddr && r->w == out_w && r->h == out_h && r->fmt == pix_to_cbuf(out_fmt))
                r->gpu_newer = false;
        metal_guest_read(in_paddr, pre_in);
        metal_guest_prewrite(out_paddr, pre_out);
        transfer_convert(pptr(in_paddr), pptr(out_paddr), (in_dims & 0xffff) | pre << 16,
                         (out_dims & 0xffff) | pre << 16, flags);
        texcache_invalidate(out_paddr, pre_out);
        metal_guest_written(out_paddr, pre_out);
    }
    if (sy0 + in_h > src->h && !pre) {  // (an image read taller than what was copied there)
        if (sy0) return false;
        @autoreleasepool {
            src = grow(*src, in_h, list_cb());
        }
        if (!src) return false;
    }
    const u32 bytes = out_w * out_h * pixel_bytes(out_fmt);
    GRT *d = dest_surface(out_paddr, out_w, out_h, pix_to_cbuf(out_fmt), src, bytes);
    if (!d) return false;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> ce = [list_cb() computeCommandEncoder];
        label(ce, "transfer %08x -> %08x", in_paddr, out_paddr);
        [ce setComputePipelineState:k_xfer];
        [ce setTexture:src->tex atIndex:0];
        [ce setTexture:d->tex atIndex:1];
        const u32 p[4] = {out_w * S, (out_h - (pre >> vs)) * S, sy0 * S, (pre >> vs) * S};
        const u32 q[4] = {hs, vs, flags & 1, in_fmt == 1 || in_fmt == 2 ? 1u : 0u};  // RGB8, RGB565: no alpha
        [ce setBytes:p length:16 atIndex:0];
        [ce setBytes:q length:16 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(out_w * S, (out_h - (pre >> vs)) * S, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [ce endEncoding];
    }
    gpu_wrote(*d, out_paddr, bytes);
    if (ptrace_on()) LOG("ptrace   (transfer on the GPU: %08x %ux%u%s)\n", d->addr, d->w, d->h, pre ? ", first rows by the CPU" : "");
    return true;
}

bool metal_surface_for(u32 addr, u32 w, u32 h, u32 fmt) {
    const u32 levels = std::max(fmt >> 8, 1u);
    fmt &= 0xff;
    if (!active || fmt > 4) return false;
    u32 row0 = 0;
    GRT *r = surface_in(addr, w, h, fmt, levels, row0);
    if (!r || r->clear_next) return false;
    // a frame copy inside a larger image: the game's own reductions of that image (display transfers on the CPU)
    // write it back first; its scaled copy still holds the same picture while guest memory is unchanged since
    if (!gpu_valid(*r) && !(row0 && r->synced && hash_mem(pptr(r->addr), rt_bytes(*r)) == r->hash)) return false;
    if (!row0 && r->h < h) {
        @autoreleasepool {
            r = grow(*r, h, list_cb());
        }
    }
    return r != nullptr;
}

void metal_display_transfer(u32 in_paddr, u32 out_paddr, u32 in_dims, u32 out_dims, u32 flags) {
    if (ptrace_on()) LOG("ptrace xfer %08x (%ux%u) -> %08x (%ux%u) flags %x\n", in_paddr, in_dims & 0xffff, in_dims >> 16, out_paddr, out_dims & 0xffff, out_dims >> 16, flags);
    if (!active) return;
    if (flags & 2) return;  // linear input: not a render target
    ao_apply_all();
    u32 row0 = 0;
    GRT *src = transfer_source(rts, in_paddr, in_dims, out_dims, row0);
    if (!src) {
        if (g_stats) LOG("gpu metal: transfer %08x -> %08x: no matching render target, no display image\n", in_paddr, out_paddr);
        return;
    }
    if (hash_mem(pptr(src->addr), rt_bytes(*src)) != src->hash) {  // guest changed since
        if (g_stats) LOG("gpu metal: transfer %08x -> %08x: target changed in guest memory, no display image\n", in_paddr, out_paddr);
        return;
    }
    const u32 out_w0 = out_dims & 0xffff, out_h0 = out_dims >> 16;
    const u32 TW = out_w0 * S, rows = out_h0 * S;
    id<MTLBuffer> buf;
    {
        std::lock_guard<std::mutex> lk(disp_mtx);
        buf = take_buffer(disp_free, (size_t)TW * rows * 4);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = list_cb();
        if (src->clear_next) clear_now(*src, cb);
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        encode_rot(ce, *src, buf, rows, TW, flags, row0);
        [ce endEncoding];
        commit_list_cb();
        wait_cb(cb, "display image", out_paddr);
    }
    const u32 hs = ((flags >> 24) & 3) ? 1 : 0, vs = ((flags >> 24) & 3) == 2 ? 1 : 0;
    const u32 out_size = (out_w0 >> hs) * (out_h0 >> vs) * pixel_bytes((flags >> 12) & 7);
    std::lock_guard<std::mutex> lk(disp_mtx);
    DisplayImage &d = new_display(out_paddr, out_size, out_dims, flags, rows, TW);
    d.out_hash = hash_mem(pptr(out_paddr), out_size);
    d.cb = nil;
    d.buf = buf;
    d.incomplete = src->skipped > 0;
    src->skipped = 0;
    src->own = false;
    if (clear_after_top) clear_overlapping(rts, *src);
}

// The bottom screen's pass of some games (Animal Crossing: New Leaf) reuses the render target the top screen's
// picture came from and covers it with a background; with that background hidden (a game profile's "set"), the
// target is cleared to transparent after each display transfer (before the next draw into it, so a picture
// transferred again unchanged stays), so the bottom screen's picture keeps only what its pass draws (and its
// alpha says where that is). The top screen's pass draws all of its picture anyway.
void metal_set_clear_after_top_transfer(bool on) { clear_after_top = on; }
// One-screen play shows the bottom screen over the top one: black there is made transparent as the display image is
// made (a screen left black shows nothing; a dialog's choices on it float), and what the game drew translucent, to
// blend with a background now hidden, more opaque.
void metal_set_key_black_bottom(bool on) { key_black_bottom = on; }

namespace {
// The image for the framebuffer finished on the GPU, waited for without disp_mtx held (the GX thread takes it to
// finish transfers and to replace images meanwhile); false: no image there.
bool wait_for_view(u32 fb, u32 stride, u32 lines) {
    id<MTLCommandBuffer> cb;
    {
        std::lock_guard<std::mutex> lk(disp_mtx);
        DisplayView<DisplayImage> v;
        if (!displays.view(fb, stride, lines, v)) return false;
        cb = v.d->cb;
    }
    if (cb) [cb waitUntilCompleted];
    return true;
}
// Present images: textures on IOSurfaces (pixel buffers), which SDL's Metal renderer wraps and draws, so a screen's
// image reaches the window without leaving the GPU. By their pixel buffer's address.
struct PresentImage {
    CVPixelBufferRef pb;
    id<MTLTexture> tex;
};
std::mutex present_mtx;
std::unordered_map<u64, PresentImage> present_images;
// (UI thread) the copies of this frame's images, sent by metal_present_images_done; their display buffers, kept from
// being reused until then
id<MTLCommandBuffer> present_cb;
std::vector<id<MTLBuffer>> present_bufs;
// copies the view of a display image (rows of dw pixels) into a present image of its size
bool copy_view(id<MTLBuffer> buf, u32 dw, const DisplayView<DisplayImage> &v, u64 image) {
    id<MTLTexture> tex;
    {
        std::lock_guard<std::mutex> lk(present_mtx);
        auto it = present_images.find(image);
        if (it == present_images.end()) return false;
        tex = it->second.tex;
    }
    if (tex.width != v.w || tex.height != v.h) return false;
    @autoreleasepool {
        if (!present_cb) present_cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> be = [present_cb blitCommandEncoder];
        [be copyFromBuffer:buf
                   sourceOffset:((size_t)v.y0 * dw + v.x0) * 4
              sourceBytesPerRow:(size_t)dw * 4
            sourceBytesPerImage:(size_t)dw * 4 * v.h
                     sourceSize:MTLSizeMake(v.w, v.h, 1)
                      toTexture:tex
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        [be endEncoding];
    }
    present_bufs.push_back(buf);
    std::lock_guard<std::mutex> lk(disp_mtx);
    disp_reading.push_back(buf);
    return true;
}
// calls fn with the view of a display image (buf: its pixels, rows of dw), in place
void view_pixels(id<MTLBuffer> buf, u32 dw, const DisplayView<DisplayImage> &v, const std::function<void(const ScreenImage &)> &fn) {
    ScreenImage si{(const u32 *)buf.contents + (size_t)v.y0 * dw + v.x0, (int)v.w, (int)v.h, (int)dw, {}};
    si.copy_to = [&](u64 image) { return copy_view(buf, dw, v, image); };
    fn(si);
}
void with_view(const DisplayView<DisplayImage> &v, const std::function<void(const ScreenImage &)> &fn) {
    if (v.d->cb) [v.d->cb waitUntilCompleted];
    view_pixels(v.d->buf, v.d->w, v, fn);
}
}  // namespace

bool metal_get_display_image_for(u32 fb_paddr, u32 stride, u32 lines, const u32 **rgba, int *w, int *h) {
    thread_local std::vector<u32> out;
    if (!wait_for_view(fb_paddr, stride, lines)) return false;
    std::lock_guard<std::mutex> lk(disp_mtx);
    DisplayView<DisplayImage> v;
    if (!displays.view(fb_paddr, stride, lines, v)) return false;
    with_view(v, [&](const ScreenImage &si) {
        out.resize((size_t)si.w * si.h);
        for (int y = 0; y < si.h; y++) memcpy(&out[(size_t)y * si.w], si.px + (size_t)y * si.pitch, (size_t)si.w * 4);
        *w = si.w;
        *h = si.h;
    });
    *rgba = out.data();
    return true;
}

u64 metal_use_display_image(u32 fb_paddr, u32 stride, u32 lines, u64 have, const std::function<void(const ScreenImage &)> &fn) {
    if (!wait_for_view(fb_paddr, stride, lines)) return 0;
    // fn (an upload to the UI's texture: slow for a large image) runs without disp_mtx held, the buffer kept from
    // being reused meanwhile
    DisplayView<DisplayImage> v;
    id<MTLBuffer> buf;
    u32 dw;
    {
        std::unique_lock<std::mutex> lk(disp_mtx);
        if (!displays.view(fb_paddr, stride, lines, v)) return 0;
        if (v.key == have) return have;
        // a frame drawn while new pipelines were compiling lacks those draws (often most of the scene: a flash of
        // the clear colour); keep showing the last image instead, for a few frames at most
        static int held[2];
        int &h = held[lines == 400 ? 0 : 1];
        if (v.d->incomplete && have && h < 6) {
            h++;
            return have;
        }
        h = 0;
        if (v.d->cb) [v.d->cb waitUntilCompleted];  // (an image made since wait_for_view: rare)
        buf = v.d->buf;
        dw = v.d->w;
        disp_reading.push_back(buf);
    }
    view_pixels(buf, dw, v, fn);
    std::lock_guard<std::mutex> lk(disp_mtx);
    for (size_t i = 0; i < disp_reading.size(); i++)
        if (disp_reading[i] == buf) {
            disp_reading.erase(disp_reading.begin() + i);
            break;
        }
    return v.key;
}

u64 metal_present_image_create(int w, int h) {
    if (!active || w <= 0 || h <= 0) return 0;
    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES};
    CVPixelBufferRef pb = nullptr;
    // (the surface's bytes are the display images' RGBA: SDL's texture of it and ours both say so)
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)attrs,
                            &pb) != kCVReturnSuccess)
        return 0;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:(NSUInteger)w
                                                                                 height:(NSUInteger)h
                                                                              mipmapped:NO];
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td iosurface:CVPixelBufferGetIOSurface(pb) plane:0];
    if (!tex) {
        CVPixelBufferRelease(pb);
        return 0;
    }
    std::lock_guard<std::mutex> lk(present_mtx);
    present_images[(u64)pb] = {pb, tex};
    return (u64)pb;
}
void metal_present_images_done() {
    if (!present_cb) return;
    @autoreleasepool {
        [present_cb commit];
        [present_cb waitUntilCompleted];  // (the renderer draws them from its own queue)
        present_cb = nil;
    }
    std::lock_guard<std::mutex> lk(disp_mtx);
    for (id<MTLBuffer> buf : present_bufs)
        disp_reading.erase(std::find(disp_reading.begin(), disp_reading.end(), buf));
    present_bufs.clear();
}
void metal_present_image_destroy(u64 image) {
    std::lock_guard<std::mutex> lk(present_mtx);
    auto it = present_images.find(image);
    if (it == present_images.end()) return;
    CVPixelBufferRelease(it->second.pb);
    present_images.erase(it);
}

bool metal_get_display_image(int screen, const u32 **rgba, int *w, int *h) {
    u32 addr;
    {
        std::lock_guard<std::mutex> lk(disp_mtx);
        if (screen < 0 || screen > 1 || !displays.last_screen_addr[screen]) return false;
        addr = displays.last_screen_addr[screen];
    }
    return metal_get_display_image_for(addr, 0, screen ? 320 : 400, rgba, w, h);
}

const HwBackend *metal_backend() {
    static const HwBackend b = {
        .name = "metal",
        .init = metal_init,
        .flush = metal_flush,
        .vs_kernel = metal_vs_kernel,
        .guest_read = metal_guest_read,
        .guest_written = metal_guest_written,
        .guest_prewrite = metal_guest_prewrite,
        .writeback_all = metal_writeback_all,
        .poll = metal_poll,
        .texture_copy = metal_texture_copy,
        .gpu_transfer = metal_gpu_transfer,
        .surface_for = metal_surface_for,
        .end_list = metal_end_list,
        .defer_transfer = metal_defer_transfer,
        .display_transfer = metal_display_transfer,
        .gpu_made = metal_gpu_made,
        .note_gpu_output = metal_note_gpu_output,
        .get_display_image_for = metal_get_display_image_for,
        .use_display_image = metal_use_display_image,
        .get_display_image = metal_get_display_image,
        .set_scale = metal_set_scale,
        .scale = metal_scale,
        .scale_is_auto = metal_scale_is_auto,
        .busy = metal_busy,
        .set_texture_filter = metal_set_texture_filter,
        .texture_filter_count = metal_texture_filter_count,
        .texture_filter_name = metal_texture_filter_name,
        .set_hd_textures = metal_set_hd_textures,
        .set_clear_after_top_transfer = metal_set_clear_after_top_transfer,
        .set_key_black_bottom = metal_set_key_black_bottom,
        .emit_shaders = metal_emit_shaders,
        .present_image_create = metal_present_image_create,
        .present_image_destroy = metal_present_image_destroy,
        .present_images_done = metal_present_images_done,
    };
    return &b;
}

}  // namespace gpu
