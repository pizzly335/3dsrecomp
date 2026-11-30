
#include <metal_stdlib>
using namespace metal;
struct VsAttr { int offset; uint stride, fmt, elems; };
struct VsParams {
    float4 f[96];
    float4 defaults[16];
    VsAttr attr[16];
    int reg_attr[16];
    int slot_src[24];
    uint4 iu[4];
    uint b, nverts, out_base, first;
};
struct VsFlow {
    uint ie[8], iend[8], nif;
    uint ce[4], cr[4], ncall;
    uint le[4], lend[4], lc[4], li[4], lp[4], nloop;
    int aL;
};
static inline float vs_rdf(device const uchar *d, int a) {
    return as_type<float>(uint(d[a]) | (uint(d[a + 1]) << 8) | (uint(d[a + 2]) << 16) | (uint(d[a + 3]) << 24));
}
static inline float4 vs_input(device const uchar *d, constant VsParams &P, uint r, uint vid) {
    const int a = P.reg_attr[r];
    if (a < 0) return float4(0.0);
    const VsAttr A = P.attr[a];
    if (A.elems == 5u) return P.defaults[a];
    float4 v = float4(0.0, 0.0, 0.0, 1.0);
    if (A.elems == 0u) return v;
    const int base = A.offset + int(A.stride * vid);
    for (uint c = 0; c < A.elems; c++) {
        switch (A.fmt) {
        case 0: v[c] = float(as_type<char>(d[base + int(c)])); break;
        case 1: v[c] = float(d[base + int(c)]); break;
        case 2: v[c] = float(as_type<short>(ushort(ushort(d[base + int(2 * c)]) | (ushort(d[base + int(2 * c) + 1]) << 8)))); break;
        default: v[c] = vs_rdf(d, base + int(4 * c)); break;
        }
    }
    return v;
}
// PICA multiplication: 0 * inf = 0
static inline float4 vs_mul(float4 a, float4 b) {
    const float4 r = a * b;
    return select(r, float4(0.0), isnan(r) && !isnan(a) && !isnan(b));
}
static inline float4 vs_dp3(float4 a, float4 b) { const float4 p = vs_mul(a, b); float d = 0.0; d += p.x; d += p.y; d += p.z; return float4(d); }
static inline float4 vs_dp4(float4 a, float4 b) { const float4 p = vs_mul(a, b); float d = 0.0; d += p.x; d += p.y; d += p.z; d += p.w; return float4(d); }
static inline float4 vs_dph(float4 a, float4 b) { a.w = 1.0; return vs_dp4(a, b); }
static inline float4 vs_dst(float4 a, float4 b) { return float4(1.0, vs_mul(a, b).y, a.z, b.w); }
static inline float4 vs_max(float4 a, float4 b) { return select(b, a, a > b); }
static inline float4 vs_min(float4 a, float4 b) { return select(b, a, a < b); }
static inline int vs_s32(float f) {
    if (isnan(f)) return 0;
    if (f >= 2147483647.0) return 0x7fffffff;
    if (f <= -2147483648.0) return int(0x80000000u);
    return int(f);
}
static inline float4 vs_rel(constant VsParams &P, int base, int off) {
    if (off < -128 || off > 127) off = 0;
    const uint u = uint(base + off) & 0x7fu;
    return u >= 96u ? float4(1.0) : P.f[u];
}
static inline void vs_push_if(thread VsFlow &S, uint e, uint end) {
    if (S.nif == 8u) { for (int i = 0; i < 7; i++) { S.ie[i] = S.ie[i + 1]; S.iend[i] = S.iend[i + 1]; } S.nif = 7u; }
    S.ie[S.nif] = e; S.iend[S.nif] = end; S.nif++;
}
static inline void vs_push_call(thread VsFlow &S, uint end, uint ret) {
    if (S.ncall == 4u) { for (int i = 0; i < 3; i++) { S.ce[i] = S.ce[i + 1]; S.cr[i] = S.cr[i + 1]; } S.ncall = 3u; }
    S.ce[S.ncall] = end; S.cr[S.ncall] = ret; S.ncall++;
}
static inline void vs_push_loop(thread VsFlow &S, uint entry, uint end, uint cnt, uint inc, uint prev) {
    if (S.nloop == 4u) {
        for (int i = 0; i < 3; i++) { S.le[i] = S.le[i + 1]; S.lend[i] = S.lend[i + 1]; S.lc[i] = S.lc[i + 1]; S.li[i] = S.li[i + 1]; S.lp[i] = S.lp[i + 1]; }
        S.nloop = 3u;
    }
    S.le[S.nloop] = entry; S.lend[S.nloop] = end; S.lc[S.nloop] = cnt & 255u; S.li[S.nloop] = inc & 255u; S.lp[S.nloop] = prev & 255u;
    S.nloop++;
}
// shader_run()'s bookkeeping after the instruction at `old` (pc: the next instruction)
static inline uint vs_flow(thread VsFlow &S, uint old, uint pc, bool brk) {
    if ((S.ncall | S.nif | S.nloop) == 0u) return pc;
    uint next = old + 1u;
    for (uint i = 0; i < 4u; i++) {
        if (S.ncall == 0u || S.ce[S.ncall - 1u] != next) break;
        if (i < 3u) { pc = S.cr[S.ncall - 1u]; next = pc; }
        S.ncall--;
    }
    if (S.nif != 0u && S.ie[S.nif - 1u] == old + 1u) { pc = S.iend[S.nif - 1u]; S.nif--; }
    if (S.nloop != 0u && (S.lend[S.nloop - 1u] == old + 1u || brk)) {
        const uint k = S.nloop - 1u;
        S.aL += int(S.li[k]);
        const uint c = S.lc[k];
        S.lc[k] = (c - 1u) & 255u;
        if (!brk && c != 0u) {
            pc = S.le[k];
        } else {
            pc = S.lend[k];
            if (S.nloop > 1u) S.aL = int(S.lp[k]);
            S.nloop--;
        }
    }
    return pc;
}
static inline void vs_output(constant VsParams &P, thread float4 *o, device float *outv, uint tid) {
    device float *d = outv + (P.out_base + tid) * 24u;
    for (int i = 0; i < 24; i++) {
        const int s = P.slot_src[i];
        float v = s >= 0 ? o[s >> 2][s & 3] : 1.0;
        if (i >= 8 && i < 12) v = min(abs(v), 1.0);
        d[i] = v;
    }
}
