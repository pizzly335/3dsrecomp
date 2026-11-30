// Model smoothing: each triangle of a lit 3D draw is split into n x n and the new points are bent along the vertex
// normals (PN triangles, Vlachos et al. 2001), so low-poly silhouettes come out round. Runs after the vertex kernels,
// on their output (the OutVertex layout: clip position 0-3, normal quaternion 4-7, colour 8-11, texture coordinates
// 12-17 and 21-23, view vector 18-20).
//
// Space: the game's view vector is minus the view-space position (checked on Awakening: view.z == w), so P = -view;
// clip space is an affine function of it, solved per draw from its own vertices (k_sm_proj). A draw whose vertices
// are all in one plane cannot be solved and is only split, not bent.
// No cracks: the normal used to bend is the average of all normals at that exact position (k_sm_acc, a hash table),
// so two triangles sharing an edge bend it identically, even across split (hard-edged or UV-seam) vertices. Where the
// normals at a position disagree a lot (a hard edge, a corner), or its triangles are large for their distance
// (scenery), it is bent less; these too are per position.
// Embedded into the binary at build time (tools/embed_text.cmake); compiled by Metal at run time.
#include <metal_stdlib>
using namespace metal;

struct SmSeg {
    uint first, count;  // the draw's triangle corners in the index buffer
    uint out;           // first refined vertex (in the vertex buffer)
    uint valid;         // k_sm_proj: projection solved (1), or borrowed from another draw (2, k_sm_borrow)
    float4 m[4];        // clip = clip_lin + (dot(m[r].xyz, view - view_lin)) per row r
};
struct SmParams {
    uint n;         // split factor
    uint mask;      // hash table size - 1
    float strength;
    uint pad;
};

static inline device const float *sm_vtx(device const float *gv, device const float *cv, uint i) {
    return (i & 0x80000000u) != 0u ? cv + (i & 0x7fffffffu) * 24u : gv + i * 24u;
}
static inline float3 sm_normal(float4 q) {  // as the fragment shaders do it (fsgen.cpp), surface normal (0, 0, 1)
    const float ql = length(q);
    if (ql <= 0.0) return float3(0.0);
    const float3 qv = q.xyz / ql;
    const float qw = q.w / ql;
    const float3 sn = float3(0.0, 0.0, 1.0);
    return sn + cross(qv, cross(qv, sn) + sn * qw) * 2.0;
}
static inline uint sm_key(float3 p) {
    const uint3 b = as_type<uint3>(p);
    const uint h = b.x * 73856093u ^ b.y * 19349663u ^ b.z * 83492791u;
    return h ? h : 1u;
}
// the slot of a key (inserted if new); ~0u when the table is full around it
static inline uint sm_slot(device atomic_uint *hk, uint h, uint mask, bool insert) {
    for (uint k = 0; k < 64u; k++) {
        const uint s = (h + k * k) & mask;
        uint e = atomic_load_explicit(&hk[s], memory_order_relaxed);
        if (e == h) return s;
        if (e != 0u) continue;
        if (!insert) return ~0u;
        while (!atomic_compare_exchange_weak_explicit(&hk[s], &e, h, memory_order_relaxed, memory_order_relaxed))
            if (e != 0u) break;
        if (e == 0u || e == h) return s;
    }
    return ~0u;
}

// 1. every corner adds its unit normal at its position, and the size of its triangle for its distance (longest edge
// / w; the largest at a position wins: big scenery triangles are not bent, and a point bent across w = 0 would
// project to a streak across the screen)
kernel void k_sm_acc(device const float *gv [[buffer(0)]], device const float *cv [[buffer(1)]],
                     device const uint *idx [[buffer(2)]], device const SmSeg *segs [[buffer(3)]],
                     device atomic_uint *hk [[buffer(4)]], device atomic_float *hn [[buffer(5)]],
                     constant SmParams &P [[buffer(6)]], constant uint &si [[buffer(7)]],
                     device atomic_uint *hs [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const SmSeg s = segs[si];
    if (gid >= s.count) return;
    device const float *v = sm_vtx(gv, cv, idx[s.first + gid]);
    const float3 n = sm_normal(float4(v[4], v[5], v[6], v[7]));
    if (all(n == 0.0)) return;
    const uint slot = sm_slot(hk, sm_key(-float3(v[18], v[19], v[20])), P.mask, true);
    if (slot == ~0u) return;
    const float3 u = normalize(n);
    atomic_fetch_add_explicit(&hn[slot * 4u + 0u], u.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&hn[slot * 4u + 1u], u.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&hn[slot * 4u + 2u], u.z, memory_order_relaxed);
    atomic_fetch_add_explicit(&hn[slot * 4u + 3u], 1.0, memory_order_relaxed);
    const uint t0 = s.first + gid - gid % 3u;
    float3 p[3];
    for (uint k = 0; k < 3u; k++) {
        device const float *c = sm_vtx(gv, cv, idx[t0 + k]);
        p[k] = float3(c[18], c[19], c[20]);
    }
    const float edge = max(length(p[1] - p[0]), max(length(p[2] - p[1]), length(p[0] - p[2])));
    const float r = v[3] > 0.0 ? edge / v[3] : 1e9;
    atomic_fetch_max_explicit(&hs[slot], as_type<uint>(r), memory_order_relaxed);  // (positive floats order as uints)
}

// 2. per draw: clip space as a linear function of the view vector, by least squares over up to 96 of its corners
// (centred, so a 3x3 system per clip row). Kept only if well conditioned and if it reproduces those corners (a thin
// draw, e.g. a sword, gives a nearly singular system that would turn a small bend into a streak).
static inline bool sm_fits(device const float *gv, device const float *cv, device const uint *idx, uint first, uint count,
                           float4 m0, float4 m1, float4 m2, float4 m3, float3 mv, float4 mc) {
    const uint step = max(1u, count / 96u);
    for (uint i = 0; i < count; i += step) {
        device const float *v = sm_vtx(gv, cv, idx[first + i]);
        const float3 d = float3(v[18], v[19], v[20]) - mv;
        const float4 c = float4(v[0], v[1], v[2], v[3]);
        const float4 pr = mc + float4(dot(m0.xyz, d), dot(m1.xyz, d), dot(m2.xyz, d), dot(m3.xyz, d));
        if (any(abs(pr - c) > 1e-3 * (abs(c.w) + length(d) + 1.0))) return false;
    }
    return true;
}
kernel void k_sm_proj(device const float *gv [[buffer(0)]], device const float *cv [[buffer(1)]],
                      device const uint *idx [[buffer(2)]], device SmSeg *segs [[buffer(3)]],
                      constant uint &nsegs [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= nsegs) return;
    device SmSeg &s = segs[gid];
    const uint step = max(1u, s.count / 96u);
    float3 mv = 0.0;
    float4 mc = 0.0;
    uint k = 0;
    for (uint i = 0; i < s.count; i += step, k++) {
        device const float *v = sm_vtx(gv, cv, idx[s.first + i]);
        mv += float3(v[18], v[19], v[20]);
        mc += float4(v[0], v[1], v[2], v[3]);
    }
    mv /= float(k);
    mc /= float(k);
    float3x3 C = float3x3(0.0);
    float3 b[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint i = 0; i < s.count; i += step) {
        device const float *v = sm_vtx(gv, cv, idx[s.first + i]);
        const float3 d = float3(v[18], v[19], v[20]) - mv;
        C += float3x3(d * d.x, d * d.y, d * d.z);
        const float4 c = float4(v[0], v[1], v[2], v[3]) - mc;
        for (int r = 0; r < 4; r++) b[r] += d * c[r];
    }
    const float det = determinant(C);
    const float sc = C[0][0] + C[1][1] + C[2][2];
    s.valid = 0u;
    if (!(det > 1e-4 * sc * sc * sc)) return;  // (nearly) flat or thin
    const float3x3 Ci = float3x3(cross(C[1], C[2]), cross(C[2], C[0]), cross(C[0], C[1])) * (1.0 / det);  // (C symmetric)
    for (int r = 0; r < 4; r++) s.m[r] = float4(Ci * b[r], 0.0);
    s.valid = sm_fits(gv, cv, idx, s.first, s.count, s.m[0], s.m[1], s.m[2], s.m[3], mv, mc) ? 1u : 0u;
}
// 2b. a draw without its own: another draw's of the same pass (same camera), if it reproduces this one's corners
kernel void k_sm_borrow(device const float *gv [[buffer(0)]], device const float *cv [[buffer(1)]],
                        device const uint *idx [[buffer(2)]], device SmSeg *segs [[buffer(3)]],
                        constant uint &nsegs [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= nsegs || segs[gid].valid == 1u) return;
    const uint first = segs[gid].first, count = segs[gid].count;
    // the clip position is linear in the view vector without a constant term only if the offset is fitted too:
    // take this draw's own centroid with the other draw's linear part
    const uint step = max(1u, count / 96u);
    float3 mv = 0.0;
    float4 mc = 0.0;
    uint k = 0;
    for (uint i = 0; i < count; i += step, k++) {
        device const float *v = sm_vtx(gv, cv, idx[first + i]);
        mv += float3(v[18], v[19], v[20]);
        mc += float4(v[0], v[1], v[2], v[3]);
    }
    mv /= float(k);
    mc /= float(k);
    for (uint o = 0; o < nsegs; o++) {
        if (o == gid || segs[o].valid != 1u) continue;
        if (sm_fits(gv, cv, idx, first, count, segs[o].m[0], segs[o].m[1], segs[o].m[2], segs[o].m[3], mv, mc)) {
            for (int r = 0; r < 4; r++) segs[gid].m[r] = segs[o].m[r];
            segs[gid].valid = 2u;
            return;
        }
    }
}

// 3. the refined vertices: n x n sub-triangles per triangle, same winding
kernel void k_sm_refine(device float *gv [[buffer(0)]], device const float *cv [[buffer(1)]],
                        device const uint *idx [[buffer(2)]], device const SmSeg *segs [[buffer(3)]],
                        device atomic_uint *hk [[buffer(4)]], device const float *hn [[buffer(5)]],
                        constant SmParams &P [[buffer(6)]], constant uint &si [[buffer(7)]],
                        device const float *hs [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const SmSeg s = segs[si];
    const uint n = P.n, per = 3u * n * n;
    if (gid >= s.count / 3u * per) return;
    const uint tri = gid / per, rem = gid % per, sub = rem / 3u, corner = rem % 3u;
    // sub-triangle `sub` of the grid (i along corner 1, j along corner 2), then its corner
    uint i = 0, j = 0, c = 0;
    bool found = false;
    for (uint a = 0; a < n && !found; a++)
        for (uint b2 = 0; b2 + a < n && !found; b2++) {
            if (c == sub) { i = a; j = b2; found = true; break; }  // up: (a,b) (a+1,b) (a,b+1)
            c++;
            if (a + b2 + 1u < n) {
                if (c == sub) { i = a; j = b2; found = true; c = 0xffffffffu; break; }  // down: (a+1,b) (a+1,b+1) (a,b+1)
                c++;
            }
        }
    const bool down = c == 0xffffffffu;
    uint2 g = down ? (corner == 0u ? uint2(i + 1u, j) : corner == 1u ? uint2(i + 1u, j + 1u) : uint2(i, j + 1u))
                   : (corner == 0u ? uint2(i, j) : corner == 1u ? uint2(i + 1u, j) : uint2(i, j + 1u));
    const float bu = float(g.x) / float(n), bv = float(g.y) / float(n), bw = 1.0 - bu - bv;  // corners 1, 2, 0

    device const float *V[3];
    for (uint k = 0; k < 3u; k++) V[k] = sm_vtx(gv, cv, idx[s.first + tri * 3u + k]);
    float out[24];
    // everything but position and view: barycentric (quaternions turned to agree with corner 0's sign first)
    const float4 q0 = float4(V[0][4], V[0][5], V[0][6], V[0][7]);
    for (uint e = 0; e < 24u; e++) out[e] = V[0][e] * bw + V[1][e] * bu + V[2][e] * bv;
    for (uint k = 1; k < 3u; k++) {
        const float4 qk = float4(V[k][4], V[k][5], V[k][6], V[k][7]);
        if (dot(qk, q0) < 0.0) {
            const float wk = k == 1u ? bu : bv;
            for (uint e = 4; e < 8u; e++) out[e] -= 2.0 * wk * V[k][e];
        }
    }
    float3 Pp[3], N[3];
    float wgt[3];
    for (uint k = 0; k < 3u; k++) {
        Pp[k] = -float3(V[k][18], V[k][19], V[k][20]);
        const uint slot = sm_slot(hk, sm_key(Pp[k]), P.mask, false);
        float4 a = slot == ~0u ? float4(0.0) : float4(hn[slot * 4u], hn[slot * 4u + 1u], hn[slot * 4u + 2u], hn[slot * 4u + 3u]);
        const float len = a.w > 0.0 ? length(a.xyz) / a.w : 0.0;  // 1: all normals here agree
        N[k] = len > 0.0 ? normalize(a.xyz) : float3(0.0);
        // bent where the normals at this position agree (not hard edges or corners) and its triangles are small
        // for their distance (characters, not scenery)
        const float sz = slot == ~0u ? 1e9 : hs[slot];
        wgt[k] = smoothstep(0.80, 0.95, len) * (1.0 - smoothstep(0.03, 0.06, sz));
    }
    const float3 lin = Pp[0] * bw + Pp[1] * bu + Pp[2] * bv;
    float3 pos = lin;
    if (s.valid) {
        auto ctl = [&](uint a, uint b) { return (2.0 * Pp[a] + Pp[b] - dot(Pp[b] - Pp[a], N[a]) * N[a]) / 3.0; };
        const float3 b210 = ctl(0, 1), b120 = ctl(1, 0), b021 = ctl(1, 2), b012 = ctl(2, 1), b102 = ctl(2, 0), b201 = ctl(0, 2);
        const float3 E = (b210 + b120 + b021 + b012 + b102 + b201) / 6.0, Vc = (Pp[0] + Pp[1] + Pp[2]) / 3.0;
        const float3 b111 = E + (E - Vc) * 0.5;
        const float w = bw, u = bu, v = bv;
        const float3 pn = Pp[0] * w * w * w + Pp[1] * u * u * u + Pp[2] * v * v * v + b210 * 3.0 * w * w * u +
                          b120 * 3.0 * w * u * u + b201 * 3.0 * w * w * v + b021 * 3.0 * u * u * v + b102 * 3.0 * w * v * v +
                          b012 * 3.0 * u * v * v + b111 * 6.0 * w * u * v;
        // every factor is per position, blended: along an edge only its two ends count, so the triangles on both
        // sides bend it alike (no cracks)
        const float k = P.strength * (wgt[0] * bw + wgt[1] * bu + wgt[2] * bv);
        const float3 d = (pn - lin) * k;
        pos = lin + d;
    }
    const float3 dview = -(pos - lin);
    for (int r = 0; r < 4; r++) out[r] += dot(s.m[r].xyz, dview);
    out[18] = -pos.x;
    out[19] = -pos.y;
    out[20] = -pos.z;
    device float *o = gv + (s.out + gid) * 24u;
    for (uint e = 0; e < 24u; e++) o[e] = out[e];
}
