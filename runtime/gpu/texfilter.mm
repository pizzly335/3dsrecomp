// Texture upscaling filters (Metal compute), used by the Metal backend's texture cache (metal.mm) when
// gpu::set_texture_filter() / GPU_TEX_FILTER selects one. Each decoded texture is upscaled once, when it is
// uploaded; the result replaces it (normalized texture coordinates need no change) and keeps the game's own
// mip levels below the upscaled ones.
//
// Both filters work on straight (not premultiplied) RGBA and weight colours by alpha when mixing texels, so
// that the colour of fully transparent texels (often black) does not bleed into cut-out edges, while texels
// that are all transparent (or alpha used as a mask) keep their own colours.
//
// - Sharp: an edge-directed 2x pass in the spirit of xBR (applied twice for 4x). For each output quarter
//   of a source texel E it compares, over a 5x5 neighbourhood, how much the colours vary along the two
//   diagonals around the corner; when the diagonal towards the corner is crossed by an edge (the other
//   diagonal being the more uniform one), the corner takes the colour of the side it belongs to, which
//   turns staircases into straight diagonal edges. A corner is only cut when the edge continues along the
//   diagonal (one of the two texels diagonally next to E is close to E), which keeps square corners square.
//   Half the corner quarter is cut for a 45 degree edge; for a shallower or steeper one (the far side also
//   continues beside or above E) three quarters of it and a quarter of the next quarter. The base is a
//   contrast-adaptive bilinear 2x: it interpolates between similar texels (gradients, shading, compression
//   noise) and across ramps (anti-aliased edges), and keeps hard steps, so that only real edges become crisp
//   and smooth areas do not turn into flat blocks.
// - Smooth: an edge-adaptive Lanczos-2 resampler (in the spirit of FSR1's EASU). The local structure
//   tensor of the 2x2 texels around the sample gives the edge direction and how directional it is; the
//   16-tap kernel is stretched along edges and narrowed across them, and the result is clamped to the
//   range of the 4 nearest texels (no ringing halos).
//
// Written for this project from the published descriptions of these algorithms (no code taken from them).
#include "gpu/texfilter.h"

#include "gpu/pica.h"

namespace gpu {
namespace {

const char *kTexFilterMSL =
#include "texfilter.metal.inc"
    ;

id<MTLComputePipelineState> k_sharp, k_smooth, k_down;
bool tried = false;

bool tf_init(id<MTLDevice> dev) {
    if (tried) return k_sharp && k_smooth && k_down;
    tried = true;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kTexFilterMSL] options:nil error:&err];
    if (!lib) {
        LOG("gpu metal: texture filter kernels failed to compile: %s\n", err.localizedDescription.UTF8String);
        return false;
    }
    k_sharp = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_tf_sharp"] error:&err];
    k_smooth = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_tf_smooth"] error:&err];
    k_down = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_tf_down"] error:&err];
    if (!k_sharp || !k_smooth || !k_down) LOG("gpu metal: texture filter kernels unavailable\n");
    return k_sharp && k_smooth && k_down;
}

struct TFP {
    u32 sw, sh, dw, dh, wrap_s, wrap_t, factor, pad;
};

id<MTLTexture> level_view(id<MTLTexture> t, u32 l) {
    return [t newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2D levels:NSMakeRange(l, 1)
                                     slices:NSMakeRange(0, 1)];
}

// one dispatch over the rectangles rc (source rectangles scaled by num / den, in output texels)
void dispatch(id<MTLDevice> dev, id<MTLComputeCommandEncoder> ce, const TfRect *rc, u32 n, u32 num, u32 den) {
    std::vector<u32> v(n * 4);
    u32 mw = 1, mh = 1;
    for (u32 i = 0; i < n; i++) {
        v[i * 4] = rc[i].x * num / den;
        v[i * 4 + 1] = rc[i].y * num / den;
        v[i * 4 + 2] = std::max(1u, rc[i].w * num / den);
        v[i * 4 + 3] = std::max(1u, rc[i].h * num / den);
        mw = std::max(mw, v[i * 4 + 2]);
        mh = std::max(mh, v[i * 4 + 3]);
    }
    id<MTLBuffer> b = [dev newBufferWithBytes:v.data() length:v.size() * 4 options:MTLResourceStorageModeShared];
    [ce setBuffer:b offset:0 atIndex:1];
    [ce dispatchThreads:MTLSizeMake(mw, mh, n) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}
}  // namespace

bool texfilter_encode(id<MTLDevice> dev, id<MTLCommandBuffer> cb, int mode, id<MTLTexture> src, id<MTLTexture> dst,
                      id<MTLTexture> mid, u32 factor, u32 wrap_s, u32 wrap_t, const TfRect *rects, u32 nrects) {
    if (!tf_init(dev) || (factor != 2 && factor != 4)) return false;
    const u32 w = (u32)src.width, h = (u32)src.height;
    const TfRect all = {0, 0, w, h};
    if (!rects || !nrects) {
        rects = &all;
        nrects = 1;
    }
    id<MTLTexture> top = dst.mipmapLevelCount > 1 ? level_view(dst, 0) : dst;
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (mode == kTexFilterSmooth) {
        const TFP p = {w, h, w * factor, h * factor, wrap_s, wrap_t, factor, 0};
        [ce setComputePipelineState:k_smooth];
        [ce setTexture:src atIndex:0];
        [ce setTexture:top atIndex:1];
        [ce setBytes:&p length:sizeof p atIndex:0];
        dispatch(dev, ce, rects, nrects, factor, 1);
    } else {
        // 2x, or 2x twice through the intermediate texture mid
        [ce setComputePipelineState:k_sharp];
        if (factor == 4 && !mid) mid = texfilter_new_mid(dev, w, h);
        id<MTLTexture> in = src;
        u32 iw = w, ih = h, scale = 1;
        for (u32 f = factor; f > 1; f /= 2) {
            id<MTLTexture> out = f > 2 ? mid : top;
            const TFP q = {iw, ih, iw * 2, ih * 2, wrap_s, wrap_t, 2, 0};
            [ce setTexture:in atIndex:0];
            [ce setTexture:out atIndex:1];
            [ce setBytes:&q length:sizeof q atIndex:0];
            dispatch(dev, ce, rects, nrects, scale, 1);  // a thread per input texel
            scale *= 2;
            if (f > 2) [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
            in = out;
            iw *= 2;
            ih *= 2;
        }
    }
    // the levels between the upscaled one and the original size
    u32 ul = 0;
    while ((1u << ul) < factor) ul++;
    if (ul > 1) {
        [ce setComputePipelineState:k_down];
        id<MTLTexture> prev = top;
        for (u32 l = 1; l < ul; l++) {
            [ce memoryBarrierWithScope:MTLBarrierScopeTextures];
            id<MTLTexture> v = level_view(dst, l);
            [ce setTexture:prev atIndex:0];
            [ce setTexture:v atIndex:1];
            dispatch(dev, ce, rects, nrects, factor, 1u << l);
            prev = v;
        }
    }
    [ce endEncoding];
    return true;
}

id<MTLTexture> texfilter_new_mid(id<MTLDevice> dev, u32 w, u32 h) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w * 2
                                                                                height:h * 2
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [dev newTextureWithDescriptor:d];
}

}  // namespace gpu
