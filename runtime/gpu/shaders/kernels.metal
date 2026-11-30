// Utility kernels of the Metal backend: MSAA restore, display images, guest-format conversion, transfers,
// ambient occlusion (see metal.mm).
// Embedded into the binary at build time (tools/embed_text.cmake); compiled by Metal at run time.
#include <metal_stdlib>
using namespace metal;
// MSAA: fill a multisampled target from its resolved (single-sample) copy, every sample alike
struct RVOut { float4 pos [[position]]; };
vertex RVOut k_full(uint vid [[vertex_id]]) {
    RVOut o;
    const float2 p = float2((vid << 1) & 2, vid & 2);
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}
fragment float4 k_rcolor(RVOut in [[stage_in]], texture2d<float, access::read> t [[texture(0)]]) {
    return t.read(uint2(in.pos.xy));
}
struct RDOut { float d [[depth(any)]]; uint s [[stencil]]; };
fragment RDOut k_rdepth(RVOut in [[stage_in]], depth2d<float, access::read> d [[texture(0)]],
                        texture2d<uint, access::read> s [[texture(1)]]) {
    RDOut o;
    o.d = d.read(uint2(in.pos.xy));
    o.s = s.read(uint2(in.pos.xy)).r;
    return o;
}
// upright display image: p = texture width, rows used, flip (bit 0) and black keyed out (bit 1), first row
kernel void k_rot(texture2d<float, access::read> src [[texture(0)]], device uint *dst [[buffer(0)]],
                  constant uint4 &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.y || gid.y >= p.x) return;
    const uint row = ((p.z & 1) ? p.y - 1 - gid.x : gid.x) + p.w;
    const uint col = p.x - 1 - gid.y;
    // (dithered below half a step: 8-bit values come out unchanged, finer ones as a fine pattern instead of bands)
    const float dz = fract(52.9829189 * fract(0.06711056 * float(col) + 0.00583715 * float(row))) - 0.5;
    const uint4 b = uint4(clamp(round(saturate(src.read(uint2(col, row))) * 255.0 + dz * 0.98), 0.0, 255.0));
    uint a = b.a;
    if (p.z & 2) {  // black keyed out; what was drawn translucent over a background (now hidden) more opaque
        a = min(255u, a * 17u / 10u);
        a = min(a, uint(clamp((int(max(b.r, max(b.g, b.b))) - 3) * 64, 0, 255)));
    }
    dst[gid.y * p.y + gid.x] = b.r | (b.g << 8) | (b.b << 16) | (a << 24);
}
// Guest memory formats, as gpu.cpp and transfer.cpp handle them on the CPU (bit for bit): pixel formats 0 RGBA8,
// 1 RGB8, 2 RGB565, 3 RGB5A1, 4 RGBA4; depth formats 0 D16, 2 D24, 3 D24S8; tiled images in 8x8 tiles, Morton order.
inline uint g_bpp(uint f) { return f == 0 ? 4u : f == 1 ? 3u : 2u; }
inline uint g_dbpp(uint f) { return f == 0 ? 2u : f == 2 ? 3u : 4u; }
inline uint g_tiled(uint x, uint y, uint w, uint bpp) {
    const uint m = (x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2) | ((x & 4) << 2) | ((y & 4) << 3);
    return ((y & ~7u) * w + (x & ~7u) * 8 + m) * bpp;
}
inline uint c5to8(uint v) { return (v << 3) | (v >> 2); }
inline uint c6to8(uint v) { return (v << 2) | (v >> 4); }
inline uint c4to8(uint v) { return (v << 4) | v; }
inline uint4 g_decode(uint f, device const uchar *p) {
    const uint v = p[0] | (uint(p[1]) << 8);
    switch (f) {
    case 0: return uint4(p[3], p[2], p[1], p[0]);
    case 1: return uint4(p[2], p[1], p[0], 255);
    case 2: return uint4(c5to8(v >> 11), c6to8((v >> 5) & 63), c5to8(v & 31), 255);
    case 3: return uint4(c5to8(v >> 11), c5to8((v >> 6) & 31), c5to8((v >> 1) & 31), (v & 1) * 255);
    default: return uint4(c4to8(v >> 12), c4to8((v >> 8) & 15), c4to8((v >> 4) & 15), c4to8(v & 15));
    }
}
inline void g_encode(uint f, uint4 c, device uchar *p) {
    uint v;
    switch (f) {
    case 0: p[0] = c.a; p[1] = c.b; p[2] = c.g; p[3] = c.r; return;
    case 1: p[0] = c.b; p[1] = c.g; p[2] = c.r; return;
    case 2: v = ((c.r >> 3) << 11) | ((c.g >> 2) << 5) | (c.b >> 3); break;
    case 3: v = ((c.r >> 3) << 11) | ((c.g >> 3) << 6) | ((c.b >> 3) << 1) | (c.a >> 7); break;
    default: v = ((c.r >> 4) << 12) | ((c.g >> 4) << 8) | ((c.b >> 4) << 4) | (c.a >> 4); break;
    }
    p[0] = v;
    p[1] = v >> 8;
}
// a colour target's GPU copy as guest memory (box-filtered to 1x): p = w, h (1x), scale, pixel format
kernel void k_enc(texture2d<float, access::read> src [[texture(0)]], device uchar *dst [[buffer(0)]],
                  constant uint4 &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.x || gid.y >= p.y) return;
    const uint s = p.z;
    uint4 acc = uint4(0);
    for (uint j = 0; j < s; j++)
        for (uint i = 0; i < s; i++) acc += uint4(round(src.read(uint2(gid.x * s + i, gid.y * s + j)) * 255.0));
    const uint n = s * s;
    g_encode(p.w, (acc + n / 2) / n, dst + g_tiled(gid.x, gid.y, p.x, g_bpp(p.w)));
}
// guest memory into a colour target's GPU copy (each pixel scale x scale times): p = w, h (1x), scale, pixel format
kernel void k_dec(device const uchar *src [[buffer(0)]], texture2d<float, access::write> dst [[texture(0)]],
                  constant uint4 &p [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.x * p.z || gid.y >= p.y * p.z) return;
    const uint4 c = g_decode(p.w, src + g_tiled(gid.x / p.z, gid.y / p.z, p.x, g_bpp(p.w)));
    dst.write(float4(c) / 255.0, gid);
}
// guest depth / stencil memory as scaled rows of depth and stencil values: p = w, h (1x), scale, depth format
kernel void k_dec_depth(device const uchar *src [[buffer(0)]], device float *dz [[buffer(1)]], device uchar *dsn [[buffer(2)]],
                        constant uint4 &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint W = p.x * p.z;
    if (gid.x >= W || gid.y >= p.y * p.z) return;
    device const uchar *q = src + g_tiled(gid.x / p.z, gid.y / p.z, p.x, g_dbpp(p.w));
    const uint z = p.w == 0 ? (q[0] | (uint(q[1]) << 8)) : (q[0] | (uint(q[1]) << 8) | (uint(q[2]) << 16));
    dz[gid.y * W + gid.x] = float(z) * (p.w == 0 ? 1.0 / 65536.0 : 1.0 / 16777216.0);
    dsn[gid.y * W + gid.x] = p.w == 3 ? q[3] : 0;
}
// scaled rows of depth and stencil values (the top-left sample of each pixel) as guest memory: p as k_dec_depth
kernel void k_enc_depth(device const float *dz [[buffer(0)]], device const uchar *dsn [[buffer(1)]], device uchar *dst [[buffer(2)]],
                        constant uint4 &p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.x || gid.y >= p.y) return;
    const uint i = gid.y * p.z * (p.x * p.z) + gid.x * p.z;
    const uint z = uint(dz[i] * (p.w == 0 ? 65536.0 : 16777216.0));
    device uchar *q = dst + g_tiled(gid.x, gid.y, p.x, g_dbpp(p.w));
    q[0] = z;
    q[1] = z >> 8;
    if (p.w != 0) q[2] = z >> 16;
    if (p.w == 3) q[3] = dsn[i];
}
// a display transfer's conversion (transfer_convert in transfer.cpp) from a tiled image in guest format: p = input
// width, output width and rows (after downscaling), flags; q.x = first input byte
kernel void k_tconv(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]], constant uint4 &p [[buffer(2)]],
                    constant uint4 &q [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint out_w = p.y, out_h = p.z, flags = p.w;
    if (gid.x >= out_w || gid.y >= out_h) return;
    const bool flip = flags & 1, in_linear = (flags >> 1) & 1, dont_swizzle = (flags >> 5) & 1;
    const uint in_fmt = (flags >> 8) & 7, out_fmt = (flags >> 12) & 7, scaling = (flags >> 24) & 3;
    const uint ibpp = g_bpp(in_fmt), obpp = g_bpp(out_fmt);
    const uint hs = scaling != 0 ? 1 : 0, vs = scaling == 2 ? 1 : 0;
    const uint x = gid.x, y = gid.y, ix = x << hs, iy = y << vs, oy = flip ? out_h - 1 - y : y;
    uint so, doff;
    if (in_linear) {
        so = (ix + iy * p.x) * ibpp;
        doff = dont_swizzle ? (x + oy * out_w) * obpp : g_tiled(x, oy, out_w, obpp);
    } else {
        so = g_tiled(ix, iy, p.x, ibpp);
        doff = dont_swizzle ? g_tiled(x, oy, out_w, obpp) : (x + oy * out_w) * obpp;
    }
    device const uchar *sp = src + q.x + so;
    uint4 c = g_decode(in_fmt, sp);
    if (scaling == 1) c = (c + g_decode(in_fmt, sp + ibpp)) / 2;
    else if (scaling == 2)
        c = (c + g_decode(in_fmt, sp + ibpp) + g_decode(in_fmt, sp + 2 * ibpp) + g_decode(in_fmt, sp + 3 * ibpp)) / 4;
    g_encode(out_fmt, c, dst + doff);
}
// tiled-to-tiled display transfer between GPU copies of guest images: p = output width, rows (scaled), first source
// row (scaled); q = horizontal and vertical downscale shifts, flip, source without alpha
kernel void k_xfer(texture2d<float, access::read> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]],
                   constant uint4 &p [[buffer(0)]], constant uint4 &q [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.x || gid.y >= p.y) return;
    const uint y = q.z ? p.y - 1 - gid.y : gid.y;
    const uint fx = 1u << q.x, fy = 1u << q.y;
    float4 acc = float4(0.0);
    for (uint j = 0; j < fy; j++)
        for (uint i = 0; i < fx; i++) acc += src.read(uint2(gid.x * fx + i, p.z + y * fy + j));
    acc /= float(fx * fy);
    if (q.w) acc.a = 1.0;
    dst.write(acc, uint2(gid.x, gid.y + p.w));  // (p.w: the first output row the GPU writes, scaled)
}
// a GPU copy of a guest image as a texture: rows upside down (the order of decoded textures), alpha opaque for formats
// without one; p = width, rows (scaled), opaque
kernel void k_snap(texture2d<float, access::sample> src [[texture(0)]], texture2d<float, access::write> dst [[texture(1)]],
                   constant uint4 &p [[buffer(0)]], constant float &f [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    // f: source pixels per snapshot pixel (1; 0.75 when a scale-3 copy is resampled to 4x, bilinear)
    if (gid.x >= p.x || gid.y >= p.y) return;
    const int sy = int(p.w) - int(gid.y);  // the image's rows run up from its first one in memory
    float4 c = float4(0.0);
    if (f == 1.0) {
        if (sy >= 0 && uint(sy) < src.get_height() && gid.x < src.get_width()) {
            c = src.read(uint2(gid.x, uint(sy)));
            if (p.z) c.a = 1.0;
        }
    } else if (sy >= 0) {
        constexpr sampler bl(filter::linear, address::clamp_to_edge, coord::pixel);
        const float2 at = (float2(gid.x, sy) + 0.5) * f;
        if (at.y < float(src.get_height())) {
            c = src.sample(bl, at);
            if (p.z) c.a = 1.0;
        }
    }
    dst.write(c, gid);
}
// Ambient occlusion of a finished 3D scene, from its depth buffer alone (ao_apply). Depth is the game's -z/w: 0 near,
// 1 far, affine across the screen on any plane. Each sample is compared with this pixel's own plane extended to it
// (so flat or slanted surfaces get none, whatever the projection); a sample in front of that plane occludes when the
// gap is a small fraction of the distance (1/(1-d) is proportional to it): creases, folds, where feet meet the
// ground, but no dark halo around a model in front of a far background.
// Distant scenery (sky boxes, crowds of cut-out cards) gets none: the AO fades out between far/2 and far (in the
// same units as 1/(1-d)).
// p: radius (px), strength, max darkening, far (< 0: debug, log2 distance / 24)
inline float ao_lin(float d) { return 1.0 / max(1.0 - d, 1e-5); }
// p2: the gap (fraction of the distance) over which an occluder counts fully, and where it stops counting (a hat
// brim well in front of a face is not a crease)
kernel void k_ao(depth2d<float, access::read> dt [[texture(0)]], texture2d<float, access::write> out [[texture(1)]],
                 constant float4 &p [[buffer(0)]], constant float4 &p2 [[buffer(1)]], uint2 gid [[thread_position_in_grid]]) {
    const uint W = out.get_width(), H = out.get_height();
    if (gid.x >= W || gid.y >= H) return;
    const int2 mx = int2(min(W, dt.get_width()), min(H, dt.get_height())) - 1;
    auto rd = [&](int2 q) { return dt.read(uint2(clamp(q, int2(0), mx))); };
    const int2 c = int2(gid);
    const float dc = rd(c);
    if (dc >= 0.9999 || dc <= 0.0) { out.write(float4(1.0), gid); return; }
    // the plane: of the two one-sided slopes, the smaller (not across an edge)
    const float l = rd(c - int2(1, 0)), r = rd(c + int2(1, 0)), u = rd(c - int2(0, 1)), b = rd(c + int2(0, 1));
    const float gx = abs(r - dc) < abs(dc - l) ? r - dc : dc - l;
    const float gy = abs(b - dc) < abs(dc - u) ? b - dc : dc - u;
    const float zc = ao_lin(dc);
    if (p.w < 0.0) { out.write(float4(saturate(log2(zc) / 24.0)), gid); return; }
    const float fade = 1.0 - smoothstep(p.w * 0.5, p.w, zc);
    if (fade <= 0.0) { out.write(float4(1.0), gid); return; }
    const float rot = 6.2831853 * fract(52.9829189 * fract(0.06711056 * float(gid.x) + 0.00583715 * float(gid.y)));
    float occ = 0.0;
    const int N = 16;
    for (int i = 0; i < N; i++) {
        const float t = (float(i) + 0.5) / float(N);
        const float a = rot + float(i) * 2.3999632;
        const float2 o = float2(cos(a), sin(a)) * (p.x * t);
        const int2 q = c + int2(round(o));
        const float2 of = float2(q - c);
        const float dpred = dc + gx * of.x + gy * of.y;
        const float gap = (ao_lin(dpred) - ao_lin(rd(q))) / zc;  // > 0: the sample is in front of the plane
        occ += smoothstep(0.002, p2.x, gap) * (1.0 - smoothstep(p2.x, p2.y, gap));
    }
    const float ao = 1.0 - min(p.y * occ / float(N), p.z) * fade;
    out.write(float4(ao), gid);
}
// depth-aware blur of the AO (stride p.x px, 5x5 taps), then applied
kernel void k_ao_blur(texture2d<float, access::read> ain [[texture(0)]], depth2d<float, access::read> dt [[texture(1)]],
                      texture2d<float, access::write> out [[texture(2)]], constant float4 &p [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint W = out.get_width(), H = out.get_height();
    if (gid.x >= W || gid.y >= H) return;
    const int2 mx = int2(min(W, dt.get_width()), min(H, dt.get_height())) - 1;
    const int2 c = int2(gid);
    const float zc = ao_lin(dt.read(uint2(clamp(c, int2(0), mx))));
    float s = 0.0, w = 0.0;
    const int st = int(p.x);
    for (int j = -2; j <= 2; j++)
        for (int i = -2; i <= 2; i++) {
            const int2 q = clamp(c + int2(i, j) * st, int2(0), mx);
            const float z = ao_lin(dt.read(uint2(q)));
            const float k = exp(-abs(z - zc) / zc * 40.0) * (1.0 - 0.1 * float(abs(i) + abs(j)));
            s += ain.read(uint2(q)).r * k;
            w += k;
        }
    out.write(float4(s / max(w, 1e-4)), gid);
}
fragment float4 k_ao_mul(RVOut in [[stage_in]], texture2d<float, access::read> a [[texture(0)]]) {
    const float v = a.read(uint2(in.pos.xy)).r;
    return float4(v, v, v, 1.0);
}

// ---------------------------------------------------------------- magic glow (metal.mm magic_glow)
// The spell draws (DrawState::fx 3) are drawn again into an emissive target (premultiplied); it is reduced to a
// quarter, blurred, and added onto the frame with sparkles where it glows.
kernel void k_mg_down(texture2d<float, access::sample> e [[texture(0)]], texture2d<float, access::write> o [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= o.get_width() || gid.y >= o.get_height()) return;
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    const float2 d = 1.0 / float2(e.get_width(), e.get_height());
    const float2 uv = (float2(gid) + 0.5) / float2(o.get_width(), o.get_height());
    const float4 c = e.sample(s, uv + float2(-1.0, -1.0) * d) + e.sample(s, uv + float2(1.0, -1.0) * d) +
                     e.sample(s, uv + float2(-1.0, 1.0) * d) + e.sample(s, uv + float2(1.0, 1.0) * d);
    o.write(c * 0.25, gid);
}
kernel void k_mg_blur(texture2d<float, access::read> i [[texture(0)]], texture2d<float, access::write> o [[texture(1)]],
                      constant int2 &dir [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    const int W = int(o.get_width()), H = int(o.get_height());
    if (int(gid.x) >= W || int(gid.y) >= H) return;
    float4 s = float4(0.0);
    float w = 0.0;
    for (int k = -14; k <= 14; k++) {
        const float g = exp(-float(k * k) / (2.0 * 6.0 * 6.0));
        const int2 q = clamp(int2(gid) + dir * k, int2(0), int2(W - 1, H - 1));
        s += i.read(uint2(q)) * g;
        w += g;
    }
    o.write(s / w, gid);
}
inline float mg_h(float2 p) { return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }
// p: x time (s), yz up on screen (target coordinates), w strength; p2: x internal scale
fragment float4 k_mg_comp(RVOut in [[stage_in]], texture2d<float, access::sample> g [[texture(0)]],
                          constant float4 &p [[buffer(0)]], constant float4 &p2 [[buffer(1)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    const float2 uv = in.pos.xy / (float2(g.get_width(), g.get_height()) * 4.0);
    const float4 gl = g.sample(s, uv);
    const float3 hue = gl.rgb / max(gl.a, 1e-3);
    // soft saturation: thin glow adds about half its colour, piled-up ribbons no more than 0.4
    float3 col = (1.0 - exp(-gl.rgb * 1.4)) * 0.4 * p.w;
    // sparkles: rising motes, twinkling, where the glow is
    const float T = p.x; const float2 up = p.yz, sd = float2(-up.y, up.x);
    const float2 q0 = in.pos.xy / p2.x;
    float sp = 0.0;
    for (int L = 0; L < 3; L++) {
        const float cs = L == 0 ? 5.0 : L == 1 ? 9.0 : 16.0, spd = L == 0 ? 18.0 : L == 1 ? 30.0 : 45.0;
        const float2 q = float2(dot(q0, sd), dot(q0, up) - T * spd) / cs;
        const float2 ci = floor(q), f = q - ci;
        const float r = mg_h(ci + float2(31.0 * float(L), 5.0));
        if (r < (L == 0 ? 0.40 : L == 1 ? 0.30 : 0.20)) {
            const float2 d = (f - (float2(mg_h(ci + 2.1), mg_h(ci + 8.3)) * 0.5 + 0.25)) * cs;
            const float life = fract(T * (0.7 + 1.1 * mg_h(ci + 3.7)) + r * 7.0);
            const float tw = sin(life * 3.14159);
            const float sz = (L == 0 ? 0.5 : L == 1 ? 0.75 : 1.1) * (0.6 + 0.6 * tw);
            const float core = exp(-dot(d, d) / (sz * sz));
            const float flare = L == 2 ? exp(-abs(d.x) * 1.6 / sz - d.y * d.y / (0.05 * sz * sz)) +
                                             exp(-abs(d.y) * 1.6 / sz - d.x * d.x / (0.05 * sz * sz))
                                       : 0.0;
            sp = max(sp, (core + 0.5 * flare) * tw * tw);
        }
    }
    sp = saturate(sp) * smoothstep(0.01, 0.12, gl.a) * p.w;
    col += sp * mix(hue, float3(1.0, 0.97, 0.88), 0.55) * 1.8;
    return float4(col, 0.0);
}

// soft shadows (metal.mm blur_surface): a separable gaussian, p.xy the direction, p.z sigma in pixels
kernel void k_shadow_blur(texture2d<float, access::read> i [[texture(0)]], texture2d<float, access::write> o [[texture(1)]],
                          constant float4 &p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    const int W = int(o.get_width()), H = int(o.get_height());
    if (int(gid.x) >= W || int(gid.y) >= H) return;
    const float sg = max(p.z, 0.5);
    const int R = min(int(ceil(sg * 2.5)), 32);
    const int2 dir = int2(p.xy);
    float4 s = float4(0.0);
    float w = 0.0;
    for (int k = -R; k <= R; k++) {
        const float g = exp(-float(k * k) / (2.0 * sg * sg));
        s += i.read(uint2(clamp(int2(gid) + dir * k, int2(0), int2(W - 1, H - 1)))) * g;
        w += g;
    }
    o.write(s / w, gid);
}

// modern bloom (metal.mm bloom_surface): the game's glow texture is a blurred copy of the whole frame, added back
// (haze). Here only what is brighter than a threshold glows; a uniform lift keeps the overall exposure.
// p: x threshold, y gain over it, z lift, w (unused)
kernel void k_bloom_curve(texture2d<float, access::read> i [[texture(0)]], texture2d<float, access::write> o [[texture(1)]],
                          constant float4 &p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= o.get_width() || gid.y >= o.get_height()) return;
    const float4 c = i.read(gid);
    const float l = max(c.r, max(c.g, c.b));
    const float k = max(l - p.x, 0.0) / max(l, 1e-4) * p.y;  // (keeps the hue)
    o.write(float4(c.rgb * k + p.z, c.a), gid);
}
