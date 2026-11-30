
struct VsDraw {
    float4 rt;    // w, h, depth scale, depth offset
    float4 vp;    // viewport half width, half height, x, y
    float4 clip;  // user clip plane
    uint4 flags;  // x: user clip plane enabled
};
struct VOutV {
    float4 pos [[position]];
    float4 color;
    float4 tc01;
    float4 tc2w;
    float4 quat;
    float4 view;
    float2 zw;
    float clip [[clip_distance]] [4];
};
static inline device const float *vs_vertex(device const float *gv, device const float *cv, uint i) {
    return (i & 0x80000000u) != 0u ? cv + (i & 0x7fffffffu) * 24u : gv + i * 24u;
}
vertex VOutV vs_main(uint vid [[vertex_id]], device const float *gv [[buffer(0)]], device const float *cv [[buffer(1)]],
                     device const uint *idx [[buffer(2)]], constant VsDraw &D [[buffer(3)]]) {
    device const float *v = vs_vertex(gv, cv, idx[vid]);
    VOutV o;
    const float x = v[0], y = v[1], z = v[2], w = v[3];
    float px, py;
    if (w > 0.0) {
        const float iw = 1.0 / w;
        px = (x * iw + 1.0) * D.vp.x + D.vp.z;
        py = (y * iw + 1.0) * D.vp.y + D.vp.w;
        if (abs(px) < 8192.0 && abs(py) < 8192.0) {
            px = round(px * 16.0) / 16.0;
            py = round(py * 16.0) / 16.0;
        }
        o.pos.x = (px / D.rt.x * 2.0 - 1.0) * w;
        o.pos.y = (py / D.rt.y * 2.0 - 1.0) * w;
    } else {
        o.pos.x = ((x + w) * D.vp.x + D.vp.z * w) / D.rt.x * 2.0 - w;
        o.pos.y = ((y + w) * D.vp.y + D.vp.w * w) / D.rt.y * 2.0 - w;
    }
    o.pos.z = z * D.rt.z + D.rt.w * w;  // depth z/w * scale + offset, clamped by the depth clip mode
    o.pos.w = w;
    // inside up to raster.cpp's EPS_Z, as in the software renderer: values below the PICA's f24 range are 0
    // there (Picross 3D: Round 2 draws its 2D menus at z = 1e-37, which a strict near plane would clip)
    const float eps = 0.00000001;
    o.clip[0] = eps - z;
    o.clip[1] = z + w + eps;
    o.clip[2] = w - 0.00001 + eps;
    o.clip[3] = D.flags.x != 0u ? x * D.clip.x + y * D.clip.y + z * D.clip.z + w * D.clip.w + eps : 1.0;
    float4 q = float4(v[4], v[5], v[6], v[7]);
    const uint first = vid - vid % 3u;
    if (vid != first) {
        device const float *v0 = vs_vertex(gv, cv, idx[first]);
        const float4 q0 = float4(v0[4], v0[5], v0[6], v0[7]);
        if (q.x * q0.x + q.y * q0.y + q.z * q0.z + q.w * q0.w < 0.0) q = -q;
    }
    o.quat = q;
    o.color = float4(v[8], v[9], v[10], v[11]);
    o.tc01 = float4(v[12], v[13], v[14], v[15]);
    o.tc2w = float4(v[22], v[23], v[16], 0.0);
    o.view = float4(v[18], v[19], v[20], 0.0);
    o.zw = float2(z, w);
    return o;
}
