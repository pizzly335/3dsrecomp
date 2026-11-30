// Generates 4x vector-redrawn Japanese HD UI, button, header, banner, class-title,
// and chapter-title texture replacements (.hdtex) for Fire Emblem: Awakening
// (Fire Emblem: Kakusei, 0004000000072000) from data/awakening/romfs.bin.
//
// Pipeline adapted from Zelkin1/fe-awakening-recomp (zakuro hdtext) for Japanese Kakusei:
//   1. ETC1/ETC1A4 bilateral deblocking (calm) + flat-panel denoising + subtle parchment grain
//   2. Crisp 4x edge-steepened / colour-faithful UI chrome upscaling (sharp_art / faithful_art)
//   3. Automatic ink/plate/button letter segmentation, background fill, and 4x CoreText vector redraw
//   4. Premultiplied 3-level mipmap generation (4x, 2x, 1x), PICA Y-flip, and LZFSE .hdtex output
//
// Usage:
//   clang++ -O3 -std=c++20 -x objective-c++ tools/gen_hdui.mm \
//     -framework CoreText -framework CoreGraphics -framework ImageIO -framework Foundation \
//     -lcompression -o /tmp/gen_hdui
//   /tmp/gen_hdui data/awakening/romfs.bin data/awakening/hdtextures [--preview /tmp/hdui_preview]

#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <compression.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static constexpr int SCALE = 4;
static constexpr int SS = 3;

// Exact match to gpu::hash_bytes in runtime/gpu/gpu.cpp
static u64 hash_bytes(const u8 *p, size_t n) {
    const u64 k1 = 0x9E3779B97F4A7C15ull, k2 = 0xC2B2AE3D27D4EB4Full;
    u64 h0 = n * k1, h1 = k2, h2 = 0x165667B19E3779F9ull, h3 = 0x27D4EB2F165667C5ull;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        u64 a, b, c, d;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + i + 8, 8);
        memcpy(&c, p + i + 16, 8);
        memcpy(&d, p + i + 24, 8);
        h0 = (h0 ^ a) * k1;
        h1 = (h1 ^ b) * k2;
        h2 = (h2 ^ c) * k1;
        h3 = (h3 ^ d) * k2;
        h0 = (h0 << 31) | (h0 >> 33);
        h1 = (h1 << 29) | (h1 >> 35);
        h2 = (h2 << 27) | (h2 >> 37);
        h3 = (h3 << 33) | (h3 >> 31);
    }
    for (; i < n; i++) h0 = (h0 ^ p[i]) * k1;
    u64 h = h0 ^ (h1 * 3) ^ (h2 * 5) ^ (h3 * 7);
    h ^= h >> 33;
    h *= k2;
    h ^= h >> 29;
    return h;
}

static u16 rd16(const u8 *p) { u16 v; memcpy(&v, p, 2); return v; }
static u32 rd32(const u8 *p) { u32 v; memcpy(&v, p, 4); return v; }
static int32_t rds32(const u8 *p) { int32_t v; memcpy(&v, p, 4); return v; }
static u64 rd64(const u8 *p) { u64 v; memcpy(&v, p, 8); return v; }

static std::vector<u8> lz_unpack(const std::vector<u8> &raw) {
    if (raw.size() < 8) return raw;
    size_t off = (raw[0] == 0x13) ? 4 : 0;
    if (off >= raw.size()) return raw;
    const u8 *src = raw.data() + off;
    size_t n = raw.size() - off;
    u8 kind = src[0];
    if (kind != 0x10 && kind != 0x11) return raw;
    size_t len = src[1] | (size_t(src[2]) << 8) | (size_t(src[3]) << 16);
    size_t at = 4;
    if (len == 0) {
        if (n < 8) return raw;
        len = rd32(src + 4);
        at = 8;
    }
    std::vector<u8> out;
    out.reserve(len);
    while (out.size() < len && at < n) {
        u8 flags = src[at++];
        for (int bit = 0; bit < 8 && out.size() < len; bit++) {
            if (!(flags & (0x80 >> bit))) {
                if (at >= n) break;
                out.push_back(src[at++]);
                continue;
            }
            if (at + 1 >= n) break;
            u32 b0 = src[at];
            size_t count = 0, disp = 0;
            if (kind == 0x10) {
                count = (b0 >> 4) + 3;
                disp = ((b0 & 0xF) << 8 | src[at + 1]) + 1;
                at += 2;
            } else {
                u32 top = b0 >> 4;
                if (top == 0) {
                    if (at + 2 >= n) break;
                    u32 b1 = src[at + 1], b2 = src[at + 2];
                    count = ((b0 & 0xF) << 4 | (b1 >> 4)) + 0x11;
                    disp = ((b1 & 0xF) << 8 | b2) + 1;
                    at += 3;
                } else if (top == 1) {
                    if (at + 3 >= n) break;
                    u32 b1 = src[at + 1], b2 = src[at + 2], b3 = src[at + 3];
                    count = ((b0 & 0xF) << 12 | (b1 << 4) | (b2 >> 4)) + 0x111;
                    disp = ((b2 & 0xF) << 8 | b3) + 1;
                    at += 4;
                } else {
                    count = top + 1;
                    disp = ((b0 & 0xF) << 8 | src[at + 1]) + 1;
                    at += 2;
                }
            }
            if (disp == 0 || disp > out.size()) break;
            for (size_t k = 0; k < count && out.size() < len; k++) out.push_back(out[out.size() - disp]);
        }
    }
    return out;
}

// ---------------------------------------------------------------- PICA200 decoder (top-down memory order)
static constexpr u32 kFmtBits[16] = {32, 24, 16, 16, 16, 16, 16, 8, 8, 8, 4, 4, 4, 8, 0, 0};
static inline u32 c4(u32 v) { return (v << 4) | v; }
static inline u32 c5(u32 v) { return (v << 3) | (v >> 2); }
static inline u32 c6(u32 v) { return (v << 2) | (v >> 4); }
static inline int sbits3(u32 v) { return v >= 4 ? (int)v - 8 : (int)v; }
static inline u32 morton8(u32 x, u32 y) {
    static constexpr u8 xl[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
    static constexpr u8 yl[8] = {0x00, 0x02, 0x08, 0x0a, 0x20, 0x22, 0x28, 0x2a};
    return xl[x & 7] + yl[y & 7];
}

struct Px8 { u8 r, g, b, a; };

static void decode_etc1_sub(u64 blk, Px8 out[16]) {
    static constexpr int mod[8][2] = {{2, 8}, {5, 17}, {9, 29}, {13, 42}, {18, 60}, {24, 80}, {33, 106}, {47, 183}};
    bool flip = (blk >> 32) & 1, diff = (blk >> 33) & 1;
    u32 t0 = (blk >> 37) & 7, t1 = (blk >> 34) & 7;
    int r0, g0, b0, r1, g1, b1;
    if (diff) {
        u32 br = (blk >> 59) & 31, bg = (blk >> 51) & 31, bb = (blk >> 43) & 31;
        r0 = c5(br); g0 = c5(bg); b0 = c5(bb);
        r1 = c5((br + sbits3((blk >> 56) & 7)) & 31);
        g1 = c5((bg + sbits3((blk >> 48) & 7)) & 31);
        b1 = c5((bb + sbits3((blk >> 40) & 7)) & 31);
    } else {
        r0 = c4((blk >> 60) & 15); g0 = c4((blk >> 52) & 15); b0 = c4((blk >> 44) & 15);
        r1 = c4((blk >> 56) & 15); g1 = c4((blk >> 48) & 15); b1 = c4((blk >> 40) & 15);
    }
    auto cl = [](int v) -> u8 { return (u8)std::clamp(v, 0, 255); };
    for (u32 x = 0; x < 4; x++) {
        for (u32 y = 0; y < 4; y++) {
            u32 texel = 4 * x + y;
            bool sec = flip ? (y >= 2) : (x >= 2);
            int br = sec ? r1 : r0, bg = sec ? g1 : g0, bb = sec ? b1 : b0;
            int m = mod[sec ? t1 : t0][(blk >> texel) & 1];
            if ((blk >> (16 + texel)) & 1) m = -m;
            out[y * 4 + x] = {cl(br + m), cl(bg + m), cl(bb + m), 255};
        }
    }
}

static std::vector<Px8> decode_pica_topdown(const u8 *src, u32 w, u32 h, u32 fmt) {
    std::vector<Px8> img((size_t)w * h, {0, 0, 0, 0});
    u32 bits = kFmtBits[fmt & 15];
    if (!bits) return img;
    u32 tile_bytes = 64 * bits / 8;
    u32 tw = w / 8, th = h / 8;
    for (u32 ty = 0; ty < th; ty++) {
        for (u32 tx = 0; tx < tw; tx++) {
            const u8 *tile = src + (size_t)(ty * tw + tx) * tile_bytes;
            if (fmt == 12 || fmt == 13) {
                bool alpha = (fmt == 13);
                for (u32 sy = 0; sy < 2; sy++) {
                    for (u32 sx = 0; sx < 2; sx++) {
                        u32 sub = sx + 2 * sy;
                        const u8 *sp = tile + sub * (alpha ? 16 : 8);
                        u64 pa = 0xFFFFFFFFFFFFFFFFull;
                        if (alpha) { memcpy(&pa, sp, 8); sp += 8; }
                        u64 blk; memcpy(&blk, sp, 8);
                        Px8 rgb16[16];
                        decode_etc1_sub(blk, rgb16);
                        for (u32 y = 0; y < 4; y++) {
                            for (u32 x = 0; x < 4; x++) {
                                Px8 p = rgb16[y * 4 + x];
                                if (alpha) p.a = (u8)c4((pa >> (4 * (x * 4 + y))) & 15);
                                img[(size_t)(ty * 8 + sy * 4 + y) * w + tx * 8 + sx * 4 + x] = p;
                            }
                        }
                    }
                }
            } else {
                for (u32 y = 0; y < 8; y++) {
                    for (u32 x = 0; x < 8; x++) {
                        u32 m = morton8(x, y);
                        Px8 p{255, 255, 255, 255};
                        switch (fmt) {
                        case 0: { const u8 *q = tile + m * 4; p = {q[3], q[2], q[1], q[0]}; break; }
                        case 1: { const u8 *q = tile + m * 3; p = {q[2], q[1], q[0], 255}; break; }
                        case 2: { u32 v = tile[m * 2] | (tile[m * 2 + 1] << 8); p = {(u8)c5(v >> 11), (u8)c5((v >> 6) & 31), (u8)c5((v >> 1) & 31), (u8)((v & 1) * 255)}; break; }
                        case 3: { u32 v = tile[m * 2] | (tile[m * 2 + 1] << 8); p = {(u8)c5(v >> 11), (u8)c6((v >> 5) & 63), (u8)c5(v & 31), 255}; break; }
                        case 4: { u32 v = tile[m * 2] | (tile[m * 2 + 1] << 8); p = {(u8)c4(v >> 12), (u8)c4((v >> 8) & 15), (u8)c4((v >> 4) & 15), (u8)c4(v & 15)}; break; }
                        case 5: { const u8 *q = tile + m * 2; p = {q[1], q[1], q[1], q[0]}; break; }
                        case 6: { const u8 *q = tile + m * 2; p = {q[1], q[0], 0, 255}; break; }
                        case 7: { u8 i = tile[m]; p = {i, i, i, 255}; break; }
                        case 8: { p = {255, 255, 255, tile[m]}; break; }
                        case 9: { u8 i = (u8)c4(tile[m] >> 4), a = (u8)c4(tile[m] & 15); p = {i, i, i, a}; break; }
                        case 10: { u8 b = tile[m / 2]; u8 i = (u8)c4((m & 1) ? (b >> 4) : (b & 15)); p = {i, i, i, 255}; break; }
                        case 11: { u8 b = tile[m / 2]; u8 a = (u8)c4((m & 1) ? (b >> 4) : (b & 15)); p = {255, 255, 255, a}; break; }
                        }
                        img[(size_t)(ty * 8 + y) * w + tx * 8 + x] = p;
                    }
                }
            }
        }
    }
    return img;
}

// ---------------------------------------------------------------- ROMFS & Container Parser
struct RomArchive {
    std::string path;
    std::unordered_map<std::string, std::pair<u64, u64>> files;

    bool open(const std::string &p) {
        path = p;
        FILE *f = fopen(p.c_str(), "rb");
        if (!f) return false;
        u8 hdr[0x28];
        if (fread(hdr, 1, 0x28, f) != 0x28) { fclose(f); return false; }
        u32 dir_off = rd32(hdr + 12), dir_len = rd32(hdr + 16);
        u32 file_off = rd32(hdr + 28), file_len = rd32(hdr + 32);
        u32 data_off = rd32(hdr + 36);
        std::vector<u8> dmeta(dir_len), fmeta(file_len);
        fseek(f, dir_off, SEEK_SET); fread(dmeta.data(), 1, dir_len, f);
        fseek(f, file_off, SEEK_SET); fread(fmeta.data(), 1, file_len, f);
        fclose(f);

        auto utf16_to_utf8 = [](const u8 *ptr, u32 bytes) -> std::string {
            if (!bytes) return {};
            NSString *s = [[NSString alloc] initWithBytes:ptr length:bytes encoding:NSUTF16LittleEndianStringEncoding];
            return s ? std::string(s.UTF8String) : std::string();
        };
        auto walk = [&](auto &self, u32 off, const std::string &prefix) -> u32 {
            u32 sib = rd32(dmeta.data() + off + 4);
            u32 child = rd32(dmeta.data() + off + 8);
            u32 fchild = rd32(dmeta.data() + off + 12);
            u32 nlen = rd32(dmeta.data() + off + 20);
            std::string name = utf16_to_utf8(dmeta.data() + off + 24, nlen);
            std::string cur = name.empty() ? prefix : (prefix + "/" + name);
            for (u32 fo = fchild; fo != 0xFFFFFFFF;) {
                u32 fsib = rd32(fmeta.data() + fo + 4);
                u64 fdoff = rd64(fmeta.data() + fo + 8);
                u64 fdlen = rd64(fmeta.data() + fo + 16);
                u32 fnlen = rd32(fmeta.data() + fo + 28);
                std::string fname = utf16_to_utf8(fmeta.data() + fo + 32, fnlen);
                files[cur + "/" + fname] = {u64(data_off) + fdoff, fdlen};
                fo = fsib;
            }
            for (u32 co = child; co != 0xFFFFFFFF;) co = self(self, co, cur);
            return sib;
        };
        walk(walk, 0, "");
        return true;
    }

    std::vector<u8> read_file(const std::string &vpath) const {
        auto it = files.find(vpath);
        if (it == files.end()) return {};
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return {};
        std::vector<u8> buf(it->second.second);
        fseeko(f, (off_t)it->second.first, SEEK_SET);
        fread(buf.data(), 1, buf.size(), f);
        fclose(f);
        if (vpath.size() >= 3 && vpath.substr(vpath.size() - 3) == ".lz") return lz_unpack(buf);
        return buf;
    }
};

struct RomTex {
    size_t offset;
    u32 w, h, fmt;
    u64 hash;
    std::string name;
    std::vector<Px8> texels;
};

static std::vector<RomTex> textures_in(const std::vector<u8> &d) {
    std::vector<RomTex> out;
    auto try_add = [&](size_t at, u32 w, u32 h, u32 fmt, const std::string &nm) {
        if (w < 8 || h < 8 || w > 1024 || h > 1024 || fmt > 13 || (w & 7) || (h & 7)) return;
        u32 bits = kFmtBits[fmt];
        if (!bits) return;
        size_t sz = (size_t)w * h * bits / 8;
        if (at + sz > d.size()) return;
        RomTex rt;
        rt.offset = at;
        rt.w = w; rt.h = h; rt.fmt = fmt;
        rt.hash = hash_bytes(d.data() + at, sz);
        rt.name = nm;
        rt.texels = decode_pica_topdown(d.data() + at, w, h, fmt);
        out.push_back(std::move(rt));
    };
    for (size_t i = 0; i + 8 <= d.size(); i += 4) {
        if (memcmp(d.data() + i, "CTPK", 4) == 0 && i + 0x20 <= d.size()) {
            u32 cnt = rd16(d.data() + i + 6);
            size_t sec = i + rd32(d.data() + i + 8);
            for (u32 t = 0; t < std::min(cnt, 1024u); t++) {
                size_t e = i + 0x20 + (size_t)t * 0x20;
                if (e + 0x20 > d.size()) break;
                u32 noff = rd32(d.data() + e);
                u32 off = rd32(d.data() + e + 8);
                u32 fmt = rd32(d.data() + e + 12);
                u32 w = rd16(d.data() + e + 16), h = rd16(d.data() + e + 18);
                std::string nm;
                if (i + noff < d.size()) {
                    size_t p = i + noff;
                    while (p < d.size() && d[p] != 0 && nm.size() < 120) nm.push_back((char)d[p++]);
                }
                try_add(sec + off, w, h, fmt, nm);
            }
        } else if (i >= 4 && memcmp(d.data() + i, "TXOB", 4) == 0 && i + 0x3C <= d.size()) {
            size_t t = i - 4;
            u32 h = rd32(d.data() + t + 0x18);
            u32 w = rd32(d.data() + t + 0x1C);
            u32 fmt = rd32(d.data() + t + 0x34);
            int32_t rel1 = rds32(d.data() + t + 0x38);
            int64_t img = (int64_t)(t + 0x38) + rel1;
            if (rel1 != 0 && img >= 0 && (size_t)(img + 0x10) <= d.size()) {
                int32_t rel2 = rds32(d.data() + img + 0x0C);
                int64_t bits_at = img + 0x0C + rel2;
                if (rel2 != 0 && bits_at >= 0 && (size_t)bits_at < d.size()) {
                    char buf[32];
                    snprintf(buf, sizeof buf, "txob_0x%zx", (size_t)bits_at);
                    try_add((size_t)bits_at, w, h, fmt, buf);
                }
            }
        }
    }
    return out;
}

static std::unordered_map<std::string, std::string> parse_messages(const std::vector<u8> &d) {
    std::unordered_map<std::string, std::string> out;
    if (d.size() < 0x20) return out;
    size_t data_sz = rd32(d.data() + 4), ptrs = rd32(d.data() + 8), lbls = rd32(d.data() + 12);
    size_t tbl = 0x20 + data_sz + ptrs * 4;
    size_t nms = tbl + lbls * 8;
    if (nms > d.size()) return out;
    for (size_t i = 0; i < lbls; i++) {
        if (tbl + i * 8 + 8 > d.size()) break;
        size_t ta = rd32(d.data() + tbl + i * 8);
        size_t na = rd32(d.data() + tbl + i * 8 + 4);
        if (nms + na >= d.size()) continue;
        std::string key;
        for (size_t p = nms + na; p < d.size() && d[p] != 0; p++) key.push_back((char)d[p]);
        size_t st = 0x20 + ta, sp = st;
        while (sp + 1 < d.size() && !(d[sp] == 0 && d[sp + 1] == 0)) sp += 2;
        if (sp > st) {
            NSString *s = [[NSString alloc] initWithBytes:d.data() + st length:(sp - st) encoding:NSUTF16LittleEndianStringEncoding];
            if (s) out[key] = std::string(s.UTF8String);
        }
    }
    return out;
}

// ---------------------------------------------------------------- Floating-point Image & Ops
struct F4 {
    float r, g, b, a;
    float &operator[](int i) { return (&r)[i]; }
    float operator[](int i) const { return (&r)[i]; }
};
struct F3 {
    float r, g, b;
    float &operator[](int i) { return (&r)[i]; }
    float operator[](int i) const { return (&r)[i]; }
};

static inline float lum_of(F3 c) { return c.r * 0.299f + c.g * 0.587f + c.b * 0.114f; }
static inline float lum_of(F4 c) { return c.r * 0.299f + c.g * 0.587f + c.b * 0.114f; }
static inline F4 premul(F4 p) { return {p.r * p.a, p.g * p.a, p.b * p.a, p.a}; }
static inline F4 unpremul(F4 p) {
    float a = std::clamp(p.a, 0.0f, 1.0f);
    if (a > 1e-4f) return {std::clamp(p.r / a, 0.0f, 1.0f), std::clamp(p.g / a, 0.0f, 1.0f), std::clamp(p.b / a, 0.0f, 1.0f), a};
    return {0, 0, 0, 0};
}

struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(int w_, int h_, float init = 0.0f) : w(w_), h(h_), v((size_t)w_ * h_, init) {}
    float at(int x, int y) const { return v[(size_t)y * w + x]; }
    void set(int x, int y, float val) { v[(size_t)y * w + x] = val; }
    Plane crop(int x0, int y0, int x1, int y1) const {
        x0 = std::clamp(x0, 0, w); x1 = std::clamp(x1, x0, w);
        y0 = std::clamp(y0, 0, h); y1 = std::clamp(y1, y0, h);
        Plane out(x1 - x0, y1 - y0);
        for (int y = y0; y < y1; y++)
            memcpy(&out.v[(size_t)(y - y0) * out.w], &v[(size_t)y * w + x0], (size_t)out.w * sizeof(float));
        return out;
    }
    void paste(const Plane &o, int x0, int y0) {
        for (int y = 0; y < o.h; y++) {
            int ty = y + y0;
            if (ty < 0 || ty >= h) continue;
            for (int x = 0; x < o.w; x++) {
                int tx = x + x0;
                if (tx < 0 || tx >= w) continue;
                v[(size_t)ty * w + tx] = o.v[(size_t)y * o.w + x];
            }
        }
    }
    Plane down(int factor) const {
        int nw = std::max(1, w / factor), nh = std::max(1, h / factor);
        Plane out(nw, nh);
        float inv = 1.0f / (factor * factor);
        for (int y = 0; y < nh; y++)
            for (int dy = 0; dy < factor; dy++)
                for (int x = 0; x < nw; x++) {
                    float s = 0;
                    const float *row = &v[(size_t)(y * factor + dy) * w + x * factor];
                    for (int dx = 0; dx < factor; dx++) s += row[dx];
                    out.v[(size_t)y * nw + x] += s * inv;
                }
        return out;
    }
    float row_max(int y) const {
        float m = 0;
        for (int x = 0; x < w; x++) m = std::max(m, v[(size_t)y * w + x]);
        return m;
    }
    float col_max(int x) const {
        float m = 0;
        for (int y = 0; y < h; y++) m = std::max(m, v[(size_t)y * w + x]);
        return m;
    }
    std::optional<std::tuple<int, int, int, int>> bbox(float thr) const {
        int x0 = w, x1 = -1, y0 = h, y1 = -1;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (at(x, y) > thr) { x0 = std::min(x0, x); x1 = std::max(x1, x + 1); y0 = std::min(y0, y); y1 = std::max(y1, y + 1); }
        if (x1 < 0) return std::nullopt;
        return std::make_tuple(x0, x1, y0, y1);
    }
};

struct Mask {
    int w = 0, h = 0;
    std::vector<u8> v;
    Mask() = default;
    Mask(int w_, int h_, u8 init = 0) : w(w_), h(h_), v((size_t)w_ * h_, init) {}
    bool at(int x, int y) const { return v[(size_t)y * w + x] != 0; }
    void set(int x, int y, bool b) { v[(size_t)y * w + x] = b ? 1 : 0; }
    size_t count() const { size_t c = 0; for (u8 b : v) if (b) c++; return c; }
    bool any() const { for (u8 b : v) if (b) return true; return false; }
    Plane as_plane() const {
        Plane p(w, h);
        for (size_t i = 0; i < v.size(); i++) p.v[i] = v[i] ? 1.0f : 0.0f;
        return p;
    }
};

struct Rgba {
    int w = 0, h = 0;
    std::vector<F4> v;
    Rgba() = default;
    Rgba(int w_, int h_) : w(w_), h(h_), v((size_t)w_ * h_, {0, 0, 0, 0}) {}
    static Rgba from_texels(const std::vector<Px8> &tx, int w, int h) {
        Rgba out(w, h);
        for (size_t i = 0; i < tx.size(); i++)
            out.v[i] = {tx[i].r / 255.0f, tx[i].g / 255.0f, tx[i].b / 255.0f, tx[i].a / 255.0f};
        return out;
    }
    F4 at(int x, int y) const { return v[(size_t)y * w + x]; }
    Plane channel(int c) const {
        Plane p(w, h);
        for (size_t i = 0; i < v.size(); i++) p.v[i] = v[i][c];
        return p;
    }
    Plane lum() const {
        Plane p(w, h);
        for (size_t i = 0; i < v.size(); i++) p.v[i] = lum_of(v[i]);
        return p;
    }
    Rgba crop(int x0, int y0, int x1, int y1) const {
        x0 = std::clamp(x0, 0, w); x1 = std::clamp(x1, x0, w);
        y0 = std::clamp(y0, 0, h); y1 = std::clamp(y1, y0, h);
        Rgba out(x1 - x0, y1 - y0);
        for (int y = y0; y < y1; y++)
            memcpy(&out.v[(size_t)(y - y0) * out.w], &v[(size_t)y * w + x0], (size_t)out.w * sizeof(F4));
        return out;
    }
    void paste(const Rgba &o, int x0, int y0) {
        for (int y = 0; y < o.h; y++) {
            int ty = y + y0;
            if (ty < 0 || ty >= h) continue;
            for (int x = 0; x < o.w; x++) {
                int tx = x + x0;
                if (tx < 0 || tx >= w) continue;
                v[(size_t)ty * w + tx] = o.v[(size_t)y * o.w + x];
            }
        }
    }
};

static float median_of(std::vector<float> &vals) {
    if (vals.empty()) return 0.0f;
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    float hi = vals[mid];
    if (vals.size() % 2 == 1) return hi;
    float lo = *std::max_element(vals.begin(), vals.begin() + mid);
    return 0.5f * (lo + hi);
}

static float percentile_of(const std::vector<float> &vals, float q) {
    if (vals.empty()) return 0.0f;
    std::vector<float> s = vals;
    std::sort(s.begin(), s.end());
    float pos = (q / 100.0f) * (float)(s.size() - 1);
    size_t lo = (size_t)std::floor(pos), hi = (size_t)std::ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - (float)lo);
}

static F4 median4(const std::vector<F4> &samples) {
    if (samples.empty()) return {0, 0, 0, 0};
    F4 res{};
    std::vector<float> col(samples.size());
    for (int k = 0; k < 4; k++) {
        for (size_t i = 0; i < samples.size(); i++) col[i] = samples[i][k];
        res[k] = median_of(col);
    }
    return res;
}

static inline int reflect_idx(int i, int n) {
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - i - 1;
    }
    return i;
}

static Plane gaussian(const Plane &p, float sigma) {
    if (sigma <= 0.0f || p.w == 0 || p.h == 0) return p;
    int r = std::max(1, (int)(3.5f * sigma + 0.5f));
    std::vector<float> k(2 * r + 1);
    float sum = 0;
    for (int i = -r; i <= r; i++) {
        k[i + r] = std::exp(-(float)(i * i) / (2.0f * sigma * sigma));
        sum += k[i + r];
    }
    for (float &v : k) v /= sum;
    Plane mid(p.w, p.h), out(p.w, p.h);
    for (int y = 0; y < p.h; y++) {
        const float *row = &p.v[(size_t)y * p.w];
        for (int x = 0; x < p.w; x++) {
            float s = 0;
            for (int d = -r; d <= r; d++) s += k[d + r] * row[reflect_idx(x + d, p.w)];
            mid.v[(size_t)y * p.w + x] = s;
        }
    }
    for (int y = 0; y < p.h; y++) {
        float *dst = &out.v[(size_t)y * p.w];
        for (int d = -r; d <= r; d++) {
            const float *src = &mid.v[(size_t)reflect_idx(y + d, p.h) * p.w];
            float kv = k[d + r];
            for (int x = 0; x < p.w; x++) dst[x] += kv * src[x];
        }
    }
    return out;
}

static Mask dilate(const Mask &m, int iters) {
    Mask cur = m;
    for (int it = 0; it < iters; it++) {
        Mask nxt = cur;
        for (int y = 0; y < m.h; y++)
            for (int x = 0; x < m.w; x++) {
                if (cur.at(x, y)) continue;
                if ((x > 0 && cur.at(x - 1, y)) || (x + 1 < m.w && cur.at(x + 1, y)) ||
                    (y > 0 && cur.at(x, y - 1)) || (y + 1 < m.h && cur.at(x, y + 1)))
                    nxt.set(x, y, true);
            }
        cur = std::move(nxt);
    }
    return cur;
}

static Mask erode(const Mask &m, int iters) {
    Mask cur = m;
    for (int it = 0; it < iters; it++) {
        Mask nxt = cur;
        for (int y = 0; y < m.h; y++)
            for (int x = 0; x < m.w; x++) {
                if (!cur.at(x, y)) continue;
                if (!(x > 0 && cur.at(x - 1, y) && x + 1 < m.w && cur.at(x + 1, y) &&
                      y > 0 && cur.at(x, y - 1) && y + 1 < m.h && cur.at(x, y + 1)))
                    nxt.set(x, y, false);
            }
        cur = std::move(nxt);
    }
    return cur;
}

enum class Resample { Nearest, Bilinear, Bicubic, Lanczos };

static inline float filter_wt(Resample f, float x) {
    x = std::fabs(x);
    switch (f) {
    case Resample::Nearest: return x < 0.5f ? 1.0f : 0.0f;
    case Resample::Bilinear: return std::max(0.0f, 1.0f - x);
    case Resample::Bicubic: {
        const float a = -0.5f;
        if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
        if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
        return 0.0f;
    }
    case Resample::Lanczos: {
        if (x >= 3.0f) return 0.0f;
        auto sinc = [](float t) { return t < 1e-5f ? 1.0f : std::sin(float(M_PI) * t) / (float(M_PI) * t); };
        return sinc(x) * sinc(x / 3.0f);
    }
    }
    return 0.0f;
}

static Plane resize_plane(const Plane &p, int nw, int nh, Resample f) {
    if (nw <= 0 || nh <= 0 || p.w <= 0 || p.h <= 0) return Plane(std::max(1, nw), std::max(1, nh));
    if (f == Resample::Nearest) {
        Plane out(nw, nh);
        for (int y = 0; y < nh; y++) {
            int sy = std::min(p.h - 1, (int)((y + 0.5f) * p.h / nh));
            for (int x = 0; x < nw; x++) {
                int sx = std::min(p.w - 1, (int)((x + 0.5f) * p.w / nw));
                out.v[(size_t)y * nw + x] = p.v[(size_t)sy * p.w + sx];
            }
        }
        return out;
    }
    auto make_axis = [&](int slen, int dlen) {
        float sc = (float)slen / (float)dlen;
        float fsc = std::max(1.0f, sc);
        float sup = (f == Resample::Bilinear ? 1.0f : f == Resample::Bicubic ? 2.0f : 3.0f) * fsc;
        struct Tap { int start; std::vector<float> w; };
        std::vector<Tap> taps(dlen);
        for (int i = 0; i < dlen; i++) {
            float c = (i + 0.5f) * sc;
            int st = std::max(0, (int)std::floor(c - sup + 0.5f));
            int en = std::min(slen, (int)std::floor(c + sup + 0.5f));
            if (en <= st) { st = std::clamp((int)c, 0, slen - 1); en = st + 1; }
            std::vector<float> wt(en - st);
            float tot = 0;
            for (int j = st; j < en; j++) {
                wt[j - st] = filter_wt(f, (j + 0.5f - c) / fsc);
                tot += wt[j - st];
            }
            if (tot != 0.0f) for (float &v : wt) v /= tot;
            taps[i] = {st, std::move(wt)};
        }
        return taps;
    };
    auto hx = make_axis(p.w, nw);
    Plane mid(nw, p.h);
    for (int y = 0; y < p.h; y++) {
        const float *row = &p.v[(size_t)y * p.w];
        for (int x = 0; x < nw; x++) {
            float s = 0;
            const auto &t = hx[x];
            for (size_t k = 0; k < t.w.size(); k++) s += t.w[k] * row[t.start + k];
            mid.v[(size_t)y * nw + x] = s;
        }
    }
    auto vy = make_axis(p.h, nh);
    Plane out(nw, nh);
    for (int y = 0; y < nh; y++) {
        float *dst = &out.v[(size_t)y * nw];
        const auto &t = vy[y];
        for (size_t k = 0; k < t.w.size(); k++) {
            const float *src = &mid.v[(size_t)(t.start + k) * nw];
            float wt = t.w[k];
            for (int x = 0; x < nw; x++) dst[x] += wt * src[x];
        }
    }
    return out;
}

// 1D & 2D Euclidean Distance Transform (exact Felzenszwalb-Huttenlocher, matching ops::distance)
static void edt_1d(const float *f, int n, float *d, int *idx) {
    std::vector<int> v(n, 0);
    std::vector<float> z(n + 1, 0.0f);
    int k = 0;
    v[0] = 0;
    z[0] = -1e30f;
    z[1] = 1e30f;
    for (int q = 1; q < n; q++) {
        for (;;) {
            int p = v[k];
            float s = ((f[q] + float(q * q)) - (f[p] + float(p * p))) / float(2 * q - 2 * p);
            if (s <= z[k] && k > 0) { k--; continue; }
            if (s <= z[k]) { v[k] = q; z[k + 1] = 1e30f; break; }
            k++; v[k] = q; z[k] = s; z[k + 1] = 1e30f; break;
        }
    }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < (float)q) k++;
        int p = v[k];
        float dq = float(q - p);
        d[q] = dq * dq + f[p];
        idx[q] = p;
    }
}

static std::pair<Plane, std::vector<std::pair<int, int>>> edt_2d(const Mask &m) {
    const float big = 1e20f;
    int w = m.w, h = m.h;
    std::vector<float> col_d((size_t)w * h), f(std::max(w, h)), d(std::max(w, h));
    std::vector<int> col_i((size_t)w * h), ix(std::max(w, h));
    for (int x = 0; x < w; x++) {
        bool any0 = false;
        for (int y = 0; y < h; y++) { f[y] = m.at(x, y) ? big : 0.0f; if (!m.at(x, y)) any0 = true; }
        if (!any0) {
            for (int y = 0; y < h; y++) { col_d[(size_t)y * w + x] = big; col_i[(size_t)y * w + x] = y; }
            continue;
        }
        edt_1d(f.data(), h, d.data(), ix.data());
        for (int y = 0; y < h; y++) { col_d[(size_t)y * w + x] = d[y]; col_i[(size_t)y * w + x] = ix[y]; }
    }
    Plane out(w, h);
    std::vector<std::pair<int, int>> nearest((size_t)w * h);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) f[x] = col_d[(size_t)y * w + x];
        edt_1d(f.data(), w, d.data(), ix.data());
        for (int x = 0; x < w; x++) {
            out.v[(size_t)y * w + x] = std::sqrt(std::min(d[x], big));
            nearest[(size_t)y * w + x] = {ix[x], col_i[(size_t)y * w + ix[x]]};
        }
    }
    return {std::move(out), std::move(nearest)};
}

// ---------------------------------------------------------------- UI Chrome Deblocker & 4x Upscalers
// Bilateral ETC1/ETC1A4 deblocker + subtle parchment grain (removes 4x4 compression blocks cleanly)
static Rgba calm_deblock(const Rgba &image, u32 fmt, u64 seed_hash) {
    if (fmt != 12 && fmt != 13) return image;
    int w = image.w, h = image.h;
    std::vector<F4> px(image.v.size());
    for (size_t i = 0; i < px.size(); i++) px[i] = premul(image.v[i]);
    for (int pass = 0; pass < 2; pass++) {
        std::vector<F4> nxt(px.size());
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                F4 p = px[(size_t)y * w + x];
                if (p.a < 0.02f) { nxt[(size_t)y * w + x] = p; continue; }
                F4 sum{0, 0, 0, 0};
                float wt = 0.0f;
                for (int yy = std::max(0, y - 2); yy <= std::min(h - 1, y + 2); yy++) {
                    for (int xx = std::max(0, x - 2); xx <= std::min(w - 1, x + 2); xx++) {
                        F4 q = px[(size_t)yy * w + xx];
                        float d2 = float((xx - x) * (xx - x) + (yy - y) * (yy - y));
                        float c2 = 0.0f;
                        for (int c = 0; c < 4; c++) { float df = q[c] - p[c]; c2 += df * df; }
                        float k = std::exp(-d2 / (2.0f * 1.45f * 1.45f) - c2 / (2.0f * 0.075f * 0.075f));
                        for (int c = 0; c < 4; c++) sum[c] += k * q[c];
                        wt += k;
                    }
                }
                nxt[(size_t)y * w + x] = {sum.r / wt, sum.g / wt, sum.b / wt, p.a}; // preserve exact alpha
            }
        }
        px = std::move(nxt);
    }
    Rgba out(w, h);
    for (size_t i = 0; i < px.size(); i++) {
        F4 u = unpremul(px[i]);
        // Add tiny deterministic parchment paper grain on flat warm tan regions
        float hi = std::max({u.r, u.g, u.b}), lo = std::min({u.r, u.g, u.b});
        if (u.a > 0.98f && hi > 0.55f && hi < 0.97f && hi > lo) {
            float sat = (hi - lo) / hi;
            if (sat >= 0.22f && sat <= 0.80f && u.r >= u.g && u.g >= u.b) {
                u64 z = seed_hash + (i + 1) * 0x9E3779B97F4A7C15ull;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                z ^= z >> 31;
                float n = ((double)(z >> 11) / (double)(1ull << 53) * 2.0 - 1.0) * 0.007f;
                u.r = std::clamp(u.r + n, 0.0f, 1.0f);
                u.g = std::clamp(u.g + n, 0.0f, 1.0f);
                u.b = std::clamp(u.b + n, 0.0f, 1.0f);
            }
        }
        out.v[i] = u;
    }
    return out;
}

// Crisp 4x UI upscaler: bleeds solid RGB into transparent neighbours first (eliminating ETC1
// transparent-block garbage and division-by-alpha colour fringes), steepens interior RGB edges,
// and produces smooth anti-aliased 4x alpha contours on diagonal/curved button silhouettes.
static Rgba sharp_art(const Rgba &image) {
    int w = image.w, h = image.h;
    Plane alpha = image.channel(3);

    // 1. Bleed opaque/semi-opaque RGB into transparent pixels so edges never sample ETC1 garbage
    Rgba bled = image;
    std::vector<u8> known((size_t)w * h, 0);
    for (size_t i = 0; i < bled.v.size(); i++) if (bled.v[i].a >= 0.75f) known[i] = 1;
    for (int pass = 0; pass < 8; pass++) {
        Rgba nxt = bled;
        std::vector<u8> nk = known;
        bool any = false;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                size_t i = (size_t)y * w + x;
                if (known[i]) continue;
                F3 s{0, 0, 0}; float wt = 0;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx, ny = y + dy;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                        size_t j = (size_t)ny * w + nx;
                        if (known[j]) {
                            float wv = (dx == 0 || dy == 0) ? 1.0f : 0.7f;
                            s.r += bled.v[j].r * wv; s.g += bled.v[j].g * wv; s.b += bled.v[j].b * wv;
                            wt += wv;
                        }
                    }
                if (wt > 0.0f) {
                    nxt.v[i] = {s.r / wt, s.g / wt, s.b / wt, bled.v[i].a};
                    nk[i] = 1;
                    any = true;
                }
            }
        }
        bled = std::move(nxt);
        known = std::move(nk);
        if (!any) break;
    }

    // 2. Upscale bled RGB with coupled luminance-guided edge steepening (zero colour shift!)
    Plane rgb_up[3];
    for (int k = 0; k < 3; k++) rgb_up[k] = resize_plane(bled.channel(k), w * SCALE, h * SCALE, Resample::Bicubic);
    Plane lum1 = bled.lum();
    Plane lo1(w, h), hi1(w, h);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float mn = 1.0f, mx = 0.0f;
            for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1); yy++)
                for (int xx = std::max(0, x - 1); xx <= std::min(w - 1, x + 1); xx++) {
                    float v = lum1.at(xx, yy);
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
            lo1.set(x, y, mn);
            hi1.set(x, y, mx);
        }
    }
    Plane lo = resize_plane(lo1, w * SCALE, h * SCALE, Resample::Bilinear);
    Plane hi = resize_plane(hi1, w * SCALE, h * SCALE, Resample::Bilinear);
    Plane rgb_lin[3];
    for (int k = 0; k < 3; k++) rgb_lin[k] = resize_plane(bled.channel(k), w * SCALE, h * SCALE, Resample::Nearest);

    // 3. Smooth anti-aliased 4x silhouette on alpha
    Plane a_soft = gaussian(alpha, 0.36f);
    Plane edge1(w, h);  // 1 at a silhouette (alpha changes around the pixel), 0 in flat areas
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float mn = 1.0f, mx = 0.0f;
            for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1); yy++)
                for (int xx = std::max(0, x - 1); xx <= std::min(w - 1, x + 1); xx++) {
                    mn = std::min(mn, alpha.at(xx, yy));
                    mx = std::max(mx, alpha.at(xx, yy));
                }
            if (mx - mn < 0.05f) a_soft.set(x, y, alpha.at(x, y));
            edge1.set(x, y, std::clamp((mx - mn - 0.05f) / 0.15f, 0.0f, 1.0f));
        }
    }
    Plane up_a = resize_plane(a_soft, w * SCALE, h * SCALE, Resample::Bicubic);
    Plane edge = resize_plane(edge1, w * SCALE, h * SCALE, Resample::Bilinear);
    Plane raw_a = resize_plane(alpha, w * SCALE, h * SCALE, Resample::Bilinear);

    Rgba out(w * SCALE, h * SCALE);
    for (size_t i = 0; i < out.v.size(); i++) {
        float a = 0.7f * up_a.v[i] + 0.3f * raw_a.v[i];
        if (a > 0.02f && a < 0.98f) {
            // steepen silhouettes only: a flat translucent area (e.g. the class intro's 87% black stat-chart disc)
            // keeps its alpha
            float t = std::clamp((a - 0.30f) / 0.40f, 0.0f, 1.0f);
            const float e = std::clamp(edge.v[i], 0.0f, 1.0f);
            a = a + (t * t * (3.0f - 2.0f * t) - a) * e;
        } else {
            a = std::clamp(a, 0.0f, 1.0f);
        }
        if (a <= 1e-4f) {
            out.v[i] = {0, 0, 0, 0};
            continue;
        }
        float r = std::clamp(rgb_up[0].v[i], 0.0f, 1.0f);
        float g = std::clamp(rgb_up[1].v[i], 0.0f, 1.0f);
        float b = std::clamp(rgb_up[2].v[i], 0.0f, 1.0f);
        float span = hi.v[i] - lo.v[i];
        if (span > 0.12f) {
            float ul = lum_of(F3{r, g, b});
            float t = std::clamp((ul - lo.v[i]) / span, 0.0f, 1.0f);
            float ts = t * t * (3.0f - 2.0f * t);
            float target_l = lo.v[i] + span * ts;
            float delta = (target_l - ul) * 0.65f;
            r = std::clamp(r + delta, 0.0f, 1.0f);
            g = std::clamp(g + delta, 0.0f, 1.0f);
            b = std::clamp(b + delta, 0.0f, 1.0f);
        }
        (void)rgb_lin;
        out.v[i] = {r, g, b, a};
    }
    return out;
}

// Zelkin1's faithful_art: 2x2 supersampled colour-similarity-gated bilinear (crisp icons, cursors, small sprites)
static Rgba faithful_art(const Rgba &image) {
    int w = image.w, h = image.h;
    std::vector<F4> pre(image.v.size()), plain(image.v.size());
    for (size_t i = 0; i < image.v.size(); i++) {
        pre[i] = premul(image.v[i]);
        plain[i] = unpremul(pre[i]);
    }
    auto alike = [](F4 a, F4 b) {
        if (a.a < 0.02f || b.a < 0.02f) return a.a < 0.02f && b.a < 0.02f;
        return std::fabs(a.r - b.r) <= 0.10f && std::fabs(a.g - b.g) <= 0.10f && std::fabs(a.b - b.b) <= 0.10f;
    };
    const int FS = 2, samples = SCALE * FS;
    Rgba out(w * SCALE, h * SCALE);
    for (int oy = 0; oy < h * SCALE; oy++) {
        for (int ox = 0; ox < w * SCALE; ox++) {
            F4 sum{0, 0, 0, 0};
            for (int sy = 0; sy < FS; sy++) {
                for (int sx = 0; sx < FS; sx++) {
                    float u = (float(ox * FS + sx) + 0.5f) / float(samples);
                    float v = (float(oy * FS + sy) + 0.5f) / float(samples);
                    int own = std::min(h - 1, (int)v) * w + std::min(w - 1, (int)u);
                    float bx = std::floor(u - 0.5f), by = std::floor(v - 0.5f);
                    float tx = u - 0.5f - bx, ty = v - 0.5f - by;
                    auto at = [&](int dx, int dy) {
                        int xx = std::clamp((int)bx + dx, 0, w - 1);
                        int yy = std::clamp((int)by + dy, 0, h - 1);
                        return yy * w + xx;
                    };
                    std::pair<int, float> corners[4] = {
                        {at(0, 0), (1.0f - tx) * (1.0f - ty)},
                        {at(1, 0), tx * (1.0f - ty)},
                        {at(0, 1), (1.0f - tx) * ty},
                        {at(1, 1), tx * ty},
                    };
                    auto share = [&](int idx) {
                        float s = 0;
                        for (auto &c : corners) if (alike(plain[c.first], plain[idx])) s += c.second;
                        return s;
                    };
                    int best = own;
                    float most = share(own);
                    for (auto &c : corners) {
                        float s = share(c.first);
                        if (s > most + 1e-4f) { best = c.first; most = s; }
                    }
                    float inv = 1.0f / std::max(most, 1e-6f);
                    for (auto &c : corners) {
                        if (alike(plain[c.first], plain[best])) {
                            for (int k = 0; k < 4; k++) sum[k] += pre[c.first][k] * c.second * inv;
                        }
                    }
                }
            }
            out.v[(size_t)oy * out.w + ox] = unpremul({sum.r * 0.25f, sum.g * 0.25f, sum.b * 0.25f, sum.a * 0.25f});
        }
    }
    return out;
}

// ---------------------------------------------------------------- CoreText Line Renderer
enum class FontKind { Serif, Sans, SlantedLatin };

struct TextFace {
    CTFontRef serif = nullptr;
    CTFontRef latinSerif = nullptr;
    CTFontRef sans = nullptr;
    CTFontRef cjkSans = nullptr;

    void init(CGFloat pxSize = 120.0) {
        serif = CTFontCreateWithName(CFSTR("HiraMinProN-W6"), pxSize, nullptr);
        latinSerif = CTFontCreateWithName(CFSTR("Palatino-Bold"), pxSize * 0.96, nullptr);
        sans = CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"), pxSize * 0.94, nullptr);
        cjkSans = CTFontCreateWithName(CFSTR("HiraginoSans-W7"), pxSize * 0.94, nullptr);
    }

    // Renders UTF-8 text into a tightly cropped Plane (with 2px margin avoided; exact ink bbox cropped)
    std::optional<Plane> render_line(const std::string &utf8, FontKind kind = FontKind::Serif, float tracking_em = 0.0f, float slant = 0.0f, float stroke_w = -1.6f) const {
        if (utf8.empty()) return std::nullopt;
        NSString *str = [NSString stringWithUTF8String:utf8.c_str()];
        if (!str || str.length == 0) return std::nullopt;

        const CGFloat em = 120.0;
        CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
        CGColorRef white = CGColorCreateGenericGray(1.0, 1.0);

        NSMutableAttributedString *mas = [[NSMutableAttributedString alloc] initWithString:str];
        for (NSUInteger i = 0; i < str.length; i++) {
            unichar uc = [str characterAtIndex:i];
            bool is_ascii = (uc < 0x0250);
            CTFontRef f = serif;
            if (kind == FontKind::Sans) f = is_ascii ? sans : cjkSans;
            else if (kind == FontKind::SlantedLatin) f = is_ascii ? latinSerif : serif;
            else f = is_ascii ? latinSerif : serif;
            // Keep Japanese punctuation/kana/kanji in HiraMinProN-W6 for Serif
            if (kind == FontKind::Serif && (uc >= 0x80 || utf8.size() > str.length)) {
                if (!is_ascii) f = serif;
            }
            [mas addAttribute:(id)kCTFontAttributeName value:(__bridge id)f range:NSMakeRange(i, 1)];
        }
        NSDictionary *common = @{
            (id)kCTForegroundColorAttributeName : (__bridge id)white,
            (id)kCTStrokeColorAttributeName : (__bridge id)white,
            (id)kCTStrokeWidthAttributeName : @(stroke_w),
            (id)kCTKernAttributeName : @(tracking_em * em),
        };
        [mas addAttributes:common range:NSMakeRange(0, str.length)];

        CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)mas);
        CGFloat asc = 0, desc = 0, lead = 0;
        double adv = CTLineGetTypographicBounds(line, &asc, &desc, &lead);
        int bw = std::max(64, (int)std::ceil(adv + em * 2.5));
        int bh = std::max(64, (int)std::ceil(asc + desc + em * 1.5));

        std::vector<u8> buf((size_t)bw * bh, 0);
        CGContextRef ctx = CGBitmapContextCreate(buf.data(), bw, bh, 8, bw, gray, kCGImageAlphaNone);
        CGContextSetAllowsAntialiasing(ctx, true);
        CGContextSetShouldAntialias(ctx, true);
        CGContextSetAllowsFontSmoothing(ctx, false);
        CGContextSetShouldSmoothFonts(ctx, false);
        CGContextSetAllowsFontSubpixelPositioning(ctx, true);
        CGContextSetShouldSubpixelPositionFonts(ctx, true);

        CGFloat ox = em * 0.75;
        CGFloat oy = desc + em * 0.55;
        CGContextSaveGState(ctx);
        CGContextTranslateCTM(ctx, ox, oy);
        if (std::fabs(slant) > 1e-4f) {
            CGAffineTransform sh = CGAffineTransformMake(1.0, 0.0, slant, 1.0, 0.0, 0.0);
            CGContextConcatCTM(ctx, sh);
        }
        CGContextSetTextPosition(ctx, 0, 0);
        CTLineDraw(line, ctx);
        CGContextRestoreGState(ctx);

        CFRelease(line);
        CGContextRelease(ctx);
        CGColorRelease(white);
        CGColorSpaceRelease(gray);

        // CGBitmapContext row 0 is top row! Find tight ink bounding box:
        int x0 = bw, x1 = -1, y0 = bh, y1 = -1;
        for (int y = 0; y < bh; y++) {
            for (int x = 0; x < bw; x++) {
                if (buf[(size_t)y * bw + x] > 4) {
                    x0 = std::min(x0, x); x1 = std::max(x1, x + 1);
                    y0 = std::min(y0, y); y1 = std::max(y1, y + 1);
                }
            }
        }
        if (x1 <= x0 || y1 <= y0) return std::nullopt;
        Plane out(x1 - x0, y1 - y0);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
                out.v[(size_t)(y - y0) * out.w + (x - x0)] = buf[(size_t)y * bw + x] / 255.0f;
        return out;
    }
};

// ---------------------------------------------------------------- Engine 1: words::buttons (Plates, Glossy Buttons, Ribbons, Icons)
enum class Ink { Light, Dark, Opaque };
enum class Look { Flat, Graded, Shadow, GradedShadow, GradedOutline };
enum class Align { Centre, Left, Right };

struct Box4 { int x0, y0, x1, y1; };

struct WordSpec {
    Box4 at;
    const char *text;
    Ink ink = Ink::Light;
    Look look = Look::Flat;
    Align align = Align::Centre;
    float slant = 0.0f;
    float size = 1.0f;
    FontKind font = FontKind::Serif;
    float stroke = -1.6f;
    // index of an earlier word (same box size) whose measured ink rows / edges this one reuses, so states of one
    // button that the game crossfades (e.g. a focused "breathing" glow) get pixel-identical text; -1: measure own
    int like = -1;
};

struct SplitRes {
    F4 letter;
    std::vector<F4> rows;
    Plane mask;
    Mask faint;
};

static std::optional<SplitRes> split_word_box(const Rgba &region, Ink ink) {
    int w = region.w, h = region.h;
    if (w < 4 || h < 4) return std::nullopt;
    std::vector<F4> pixels(region.v.size());
    std::vector<float> lum(region.v.size());
    for (size_t i = 0; i < region.v.size(); i++) {
        pixels[i] = premul(region.v[i]);
        lum[i] = (ink == Ink::Opaque) ? pixels[i].a : lum_of(pixels[i]);
    }
    std::vector<size_t> order(pixels.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return lum[a] < lum[b]; });
    if (ink != Ink::Dark) std::reverse(order.begin(), order.end());
    size_t extreme = order.size() / 10;
    if (extreme < 4 || std::fabs(lum[order.front()] - lum[order.back()]) < 0.12f) return std::nullopt;
    std::vector<F4> top_s(extreme);
    for (size_t i = 0; i < extreme; i++) top_s[i] = pixels[order[i]];
    F4 letter = median4(top_s);

    if (ink == Ink::Opaque) {
        Plane mask(w, h);
        Mask faint(w, h);
        for (size_t i = 0; i < pixels.size(); i++) {
            mask.v[i] = std::clamp((pixels[i].a - 0.15f) / 0.5f, 0.0f, 1.0f);
            faint.v[i] = pixels[i].a > 0.02f ? 1 : 0;
        }
        return SplitRes{letter, std::vector<F4>(h, {0, 0, 0, 0}), std::move(mask), std::move(faint)};
    }

    auto gap = [](F4 a, F4 b) {
        return std::fabs(a.r - b.r) + std::fabs(a.g - b.g) + std::fabs(a.b - b.b) + std::fabs(a.a - b.a);
    };
    std::vector<std::pair<float, F4>> far(pixels.size());
    for (size_t i = 0; i < pixels.size(); i++) far[i] = {gap(pixels[i], letter), pixels[i]};
    std::sort(far.begin(), far.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<F4> half_far((far.size() + 1) / 2);
    for (size_t i = 0; i < half_far.size(); i++) half_far[i] = far[i].second;
    float reach = gap(letter, median4(half_far)) * 0.5f;

    std::vector<F4> rows(h);
    for (int y = 0; y < h; y++) {
        std::vector<F4> plain;
        for (int x = 0; x < w; x++) {
            F4 p = pixels[(size_t)y * w + x];
            if (gap(p, letter) > reach) plain.push_back(p);
        }
        if (plain.size() >= 3) {
            rows[y] = median4(plain);
        } else {
            std::vector<std::pair<float, F4>> rfar(w);
            for (int x = 0; x < w; x++) rfar[x] = {gap(pixels[(size_t)y * w + x], letter), pixels[(size_t)y * w + x]};
            std::sort(rfar.begin(), rfar.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            std::vector<F4> rhalf((w + 1) / 2);
            for (size_t i = 0; i < rhalf.size(); i++) rhalf[i] = rfar[i].second;
            rows[y] = median4(rhalf);
        }
    }

    Plane mask(w, h);
    Mask faint(w, h);
    for (int y = 0; y < h; y++) {
        F4 bg = rows[y];
        float sp[4] = {letter.r - bg.r, letter.g - bg.g, letter.b - bg.b, letter.a - bg.a};
        float len = std::max(1e-4f, sp[0] * sp[0] + sp[1] * sp[1] + sp[2] * sp[2] + sp[3] * sp[3]);
        for (int x = 0; x < w; x++) {
            F4 p = pixels[(size_t)y * w + x];
            float t = ((p.r - bg.r) * sp[0] + (p.g - bg.g) * sp[1] + (p.b - bg.b) * sp[2] + (p.a - bg.a) * sp[3]) / len;
            mask.set(x, y, std::clamp((t - 0.15f) / 0.5f, 0.0f, 1.0f));
            faint.set(x, y, std::fabs(t) > 0.05f);
        }
    }
    // Strip full-span border lines from letter mask
    for (int x = 0; x < w; x++) {
        int c = 0; for (int y = 0; y < h; y++) if (mask.at(x, y) > 0.5f) c++;
        if ((float)c >= 0.80f * h) for (int y = 0; y < h; y++) mask.set(x, y, 0.0f);
    }
    for (int y = 0; y < h; y++) {
        int c = 0; for (int x = 0; x < w; x++) if (mask.at(x, y) > 0.5f) c++;
        if ((float)c >= 0.80f * w) for (int x = 0; x < w; x++) mask.set(x, y, 0.0f);
    }
    return SplitRes{letter, std::move(rows), std::move(mask), std::move(faint)};
}

static Rgba fill_erased_box(const Rgba &region, const SplitRes &found, const Mask &erase) {
    int w = region.w, h = region.h;
    std::vector<F4> pixels(region.v.size());
    std::vector<u8> known(region.v.size());
    for (size_t i = 0; i < pixels.size(); i++) {
        pixels[i] = premul(region.v[i]);
        known[i] = (!erase.v[i] && found.mask.v[i] == 0.0f) ? 1 : 0;
    }
    const float sigma = 2.6f;
    const int reach = 8;
    Rgba out = region;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            if (!erase.v[i]) continue;
            // Prefer same-row background first (preserves horizontal glossy bevels on buttons!)
            F4 rsum{0, 0, 0, 0}; float rwt = 0.0f;
            for (int xx = 0; xx < w; xx++) {
                size_t j = (size_t)y * w + xx;
                if (known[j] && pixels[j].a > 0.5f) {
                    float dx = float(xx - x);
                    float k = std::exp(-(dx * dx) / (2.0f * 6.0f * 6.0f));
                    for (int c = 0; c < 4; c++) rsum[c] += k * pixels[j][c];
                    rwt += k;
                }
            }
            if (rwt > 0.25f) {
                out.v[i] = unpremul({rsum.r / rwt, rsum.g / rwt, rsum.b / rwt, rsum.a / rwt});
                continue;
            }
            F4 sum{0, 0, 0, 0}; float wt = 0.0f;
            for (int yy = std::max(0, y - reach); yy <= std::min(h - 1, y + reach); yy++) {
                for (int xx = std::max(0, x - reach); xx <= std::min(w - 1, x + reach); xx++) {
                    size_t j = (size_t)yy * w + xx;
                    if (!known[j]) continue;
                    float d2 = float((xx - x) * (xx - x) + (yy - y) * (yy - y));
                    float k = std::exp(-d2 / (2.0f * sigma * sigma));
                    for (int c = 0; c < 4; c++) sum[c] += k * pixels[j][c];
                    wt += k;
                }
            }
            out.v[i] = unpremul(wt > 1e-3f ? F4{sum.r / wt, sum.g / wt, sum.b / wt, sum.a / wt} : found.rows[y]);
        }
    }
    return out;
}

static Plane swell_plane(const Plane &p, float radius) {
    int r = (int)std::ceil(radius);
    Plane out(p.w, p.h);
    for (int y = 0; y < p.h; y++) {
        for (int x = 0; x < p.w; x++) {
            float most = 0.0f;
            for (int dy = -r; dy <= r; dy++) {
                int sy = y + dy;
                if (sy < 0 || sy >= p.h) continue;
                for (int dx = -r; dx <= r; dx++) {
                    int sx = x + dx;
                    if (sx < 0 || sx >= p.w) continue;
                    float dist = std::sqrt(float(dx * dx + dy * dy));
                    if (dist > radius + 0.5f) continue;
                    most = std::max(most, p.at(sx, sy) * std::min(1.0f, radius + 0.5f - dist));
                }
            }
            out.set(x, y, most);
        }
    }
    return out;
}

static void blend_over(Rgba &out, const Plane &layer, int ox, int oy, const std::function<F3(int)> &col_fn) {
    for (int y = 0; y < layer.h; y++) {
        int ty = oy + y;
        if (ty < 0 || ty >= out.h) continue;
        F3 c = col_fn(y);
        for (int x = 0; x < layer.w; x++) {
            int tx = ox + x;
            if (tx < 0 || tx >= out.w) continue;
            float m = std::clamp(layer.at(x, y), 0.0f, 1.0f);
            if (m <= 1e-4f) continue;
            F4 under = premul(out.v[(size_t)ty * out.w + tx]);
            F4 mixed = {
                std::clamp(c.r, 0.0f, 1.0f) * m + under.r * (1.0f - m),
                std::clamp(c.g, 0.0f, 1.0f) * m + under.g * (1.0f - m),
                std::clamp(c.b, 0.0f, 1.0f) * m + under.b * (1.0f - m),
                m + under.a * (1.0f - m),
            };
            out.v[(size_t)ty * out.w + tx] = unpremul(mixed);
        }
    }
}

// under: optional, paints on the enlarged background (old letters erased) before the words are drawn
static Rgba redraw_buttons(const Rgba &image, const std::vector<WordSpec> &words, const TextFace &face,
                           Rgba (*enlarge_fn)(const Rgba &), const std::function<void(Rgba &)> &under = nullptr) {
    Rgba cleaned = image;
    struct PendingWord {
        int x, y;
        Plane ink;
        Look look;
        std::vector<F3> rows;
        F3 dark;
    };
    std::vector<PendingWord> drawn;
    struct Measured { int y0 = -1, y1 = -1, first = 0, last = 0; };
    std::vector<Measured> measured(words.size());

    for (size_t wi = 0; wi < words.size(); wi++) {
        const WordSpec &w = words[wi];
        Box4 b = w.at;
        Rgba region = image.crop(b.x0, b.y0, b.x1, b.y1);
        auto found_opt = split_word_box(region, w.ink);
        if (!found_opt) continue;
        const SplitRes &found = *found_opt;

        int y0 = -1, last_y = -1;
        int min_row_px = (std::strlen(w.text) <= 2) ? 1 : 2;
        for (int y = 0; y < region.h; y++) {
            int cnt = 0;
            for (int x = 0; x < region.w; x++) if (found.mask.at(x, y) > 0.45f) cnt++;
            if (cnt >= min_row_px) {
                if (y0 < 0) y0 = y;
                last_y = y;
            }
        }
        if (y0 < 0) continue;
        int y1 = last_y + 1;
        int first_x = 0, last_x = region.w - 1;
        for (int x = 0; x < region.w; x++) {
            bool hit = false; for (int y = y0; y < y1; y++) if (found.mask.at(x, y) > 0.45f) hit = true;
            if (hit) { first_x = x; break; }
        }
        for (int x = region.w - 1; x >= 0; x--) {
            bool hit = false; for (int y = y0; y < y1; y++) if (found.mask.at(x, y) > 0.45f) hit = true;
            if (hit) { last_x = x; break; }
        }
        if (w.like >= 0 && (size_t)w.like < wi && measured[w.like].y0 >= 0) {
            const Measured &m = measured[w.like];
            y0 = m.y0; y1 = m.y1; first_x = m.first; last_x = m.last;
        }
        measured[wi] = {y0, y1, first_x, last_x};

        int reach = ((w.look == Look::Shadow || w.look == Look::GradedShadow) && w.ink != Ink::Opaque) ? 2 : 1;
        Mask core(region.w, region.h), touched(region.w, region.h);
        for (size_t i = 0; i < found.mask.v.size(); i++) {
            core.v[i] = found.mask.v[i] > 0.45f ? 1 : 0;
            touched.v[i] = (found.mask.v[i] > 0.05f || found.faint.v[i]) ? 1 : 0;
        }
        Mask d1 = dilate(core, reach), d2 = dilate(core, reach + 1);
        Mask erase(region.w, region.h);
        for (size_t i = 0; i < erase.v.size(); i++) erase.v[i] = (d1.v[i] || (d2.v[i] && touched.v[i])) ? 1 : 0;

        cleaned.paste(fill_erased_box(region, found, erase), b.x0, b.y0);

        // Measure ink & dark colours
        std::vector<F4> near_px;
        for (size_t i = 0; i < region.v.size(); i++)
            if (erase.v[i] && region.v[i].a > 0.5f) near_px.push_back(region.v[i]);
        std::sort(near_px.begin(), near_px.end(), [](F4 p, F4 q) { return lum_of(p) < lum_of(q); });
        size_t share = std::max<size_t>(1, (near_px.size() + 5) / 6);
        F3 dark = {0, 0, 0};
        if (!near_px.empty()) {
            F4 md = median4(std::vector<F4>(near_px.begin(), near_px.begin() + std::min(share, near_px.size())));
            dark = {md.r, md.g, md.b};
        }
        float la = std::max(1e-4f, found.letter.a);
        F3 letter = {found.letter.r / la, found.letter.g / la, found.letter.b / la};
        if (w.ink == Ink::Opaque && !near_px.empty()) {
            F4 ml = median4(std::vector<F4>(near_px.end() - std::min(share, near_px.size()), near_px.end()));
            letter = {ml.r, ml.g, ml.b};
        }
        std::vector<F3> row_cols = {letter};
        if (w.look == Look::Graded || w.look == Look::GradedShadow || w.look == Look::GradedOutline) {
            float mid_l = 0.5f * (lum_of(dark) + lum_of(letter));
            auto is_bright = [&](F4 p) { return p.a > 0.5f && (lum_of(p) - mid_l) * (lum_of(letter) - mid_l) > 0.0f; };
            int top_r = -1, bot_r = -1;
            for (int y = y0; y < y1; y++) {
                bool any_b = false;
                for (int x = 0; x < region.w; x++) if (found.mask.at(x, y) > 0.45f && is_bright(region.at(x, y))) any_b = true;
                if (any_b) { if (top_r < 0) top_r = y; bot_r = y; }
            }
            if (top_r >= 0) {
                row_cols.clear();
                for (int y = top_r; y <= bot_r; y++) {
                    std::vector<F4> picked;
                    for (int x = 0; x < region.w; x++) if (is_bright(region.at(x, y))) picked.push_back(region.at(x, y));
                    if (picked.empty()) row_cols.push_back(letter);
                    else { F4 m = median4(picked); row_cols.push_back({m.r, m.g, m.b}); }
                }
            }
        }

        float above = (w.ink == Ink::Opaque && w.look == Look::GradedOutline) ? 0.75f : 0.0f;
        float below = (w.ink == Ink::Opaque && (w.look == Look::Shadow || w.look == Look::GradedShadow)) ? 0.5f
                    : (w.ink == Ink::Opaque && w.look == Look::GradedOutline) ? 0.75f : 0.0f;

        auto raw_line = face.render_line(w.text, w.font, 0.0f, w.slant, w.stroke);
        if (!raw_line) continue;

        float margin4 = (b.x1 - b.x0 <= 14 || b.y1 - b.y0 <= 14) ? 2.0f : 4.0f;
        float room_w = std::max(4.0f, float((b.x1 - b.x0) * SCALE) - 2.0f * margin4);
        float room_h = std::max(4.0f, float((b.y1 - b.y0) * SCALE) - 2.0f * margin4);
        float target_h = std::max(4.0f, (float(y1 - y0) - above - below) * SCALE * w.size);

        float tall = std::min(target_h / raw_line->h, room_h / raw_line->h);
        float squeeze = std::clamp(room_w / (raw_line->w * tall), 0.68f, 1.0f);
        tall = std::min(tall, room_w / (raw_line->w * squeeze));
        int dw = std::max(1, (int)std::lround(raw_line->w * tall * squeeze));
        int dh = std::max(1, (int)std::lround(raw_line->h * tall));
        Plane ink = resize_plane(*raw_line, dw, dh, Resample::Lanczos);
        for (float &v : ink.v) v = std::clamp(v, 0.0f, 1.0f);

        int px_x = b.x0 * SCALE + ((b.x1 - b.x0) * SCALE - ink.w) / 2;
        if (w.align == Align::Left) {
            px_x = std::min((b.x0 + first_x) * SCALE, b.x1 * SCALE - ink.w);
        } else if (w.align == Align::Right) {
            px_x = std::max(b.x0 * SCALE, (b.x0 + last_x + 1) * SCALE - ink.w);
        }
        float centre_y = (b.y0 + 0.5f * (y0 + above + y1 - below)) * SCALE;
        int px_y = std::clamp((int)std::lround(centre_y - 0.5f * ink.h), b.y0 * SCALE, std::max(b.y0 * SCALE, b.y1 * SCALE - ink.h));
        drawn.push_back({px_x, px_y, std::move(ink), w.look, std::move(row_cols), dark});
    }

    Rgba out = enlarge_fn(cleaned);
    if (under) under(out);
    for (const auto &d : drawn) {
        int pad = 8;
        Plane big(d.ink.w + 2 * pad, d.ink.h + 2 * pad);
        big.paste(d.ink, pad, pad);
        int at_x = d.x - pad, at_y = d.y - pad;
        if (d.look == Look::Shadow || d.look == Look::GradedShadow) {
            int step = (int)std::lround(0.5f * SCALE);
            Plane moved(big.w, big.h);
            moved.paste(big, step, step);
            Plane sh = gaussian(moved, 0.2f * SCALE);
            for (float &v : sh.v) v = std::clamp(v * 0.85f, 0.0f, 1.0f);
            blend_over(out, sh, at_x, at_y, [&](int) { return d.dark; });
        } else if (d.look == Look::GradedOutline) {
            Plane ol = swell_plane(big, 0.75f * SCALE);
            blend_over(out, ol, at_x, at_y, [&](int) { return d.dark; });
        }
        blend_over(out, big, at_x, at_y, [&](int r) {
            int idx = std::clamp((int)((size_t)std::max(0, r - pad) * d.rows.size() / std::max(1, d.ink.h)), 0, (int)d.rows.size() - 1);
            return d.rows[idx];
        });
    }
    return out;
}

// The class-intro stat chart (profile_window.tga): its two rings, three spokes and the disc's rim are 1-pixel lines
// in the original, which come out stair-stepped when enlarged, so the disc is repainted with vector shapes: its colour
// from the original's average at each radius (lines and words left out), the rings and spokes antialiased on top.
// Geometry measured on the 1x texture: centre (416, 112), rings at r 27.5 and 55.5, spokes at 90 and +-30 degrees out
// to the outer ring, rim at r 82-85. It is painted on the enlarged background before redraw_buttons draws the words
// over it, so it runs on under them.
struct RadarSpec {
    float cx, cy, rings[2], spoke_r, disc_r;
    float line_w;  // 1x pixels
    F4 line;       // straight colour
};
static const RadarSpec kRadar = {416.0f, 112.0f, {27.5f, 55.5f}, 55.5f, 87.0f, 0.62f,
                                 {135 / 255.0f, 115 / 255.0f, 82 / 255.0f, 1.0f}};
static bool in_boxes(const std::vector<WordSpec> &words, float x, float y, float pad) {
    for (const WordSpec &w : words)
        if (x >= w.at.x0 - pad && x < w.at.x1 + pad && y >= w.at.y0 - pad && y < w.at.y1 + pad) return true;
    return false;
}
// premultiplied average colour of the disc at each radius (1x, 0.5 px bins): words and bright line pixels left out
static std::vector<F4> radar_profile(const Rgba &src, const RadarSpec &R, const std::vector<WordSpec> &words) {
    const int nb = (int)(R.disc_r * 2) + 2;
    std::vector<F4> sum(nb, {0, 0, 0, 0});
    std::vector<float> n(nb, 0);
    for (int y = 0; y < src.h; y++)
        for (int x = 0; x < src.w; x++) {
            const float d = std::hypot(x + 0.5f - R.cx, y + 0.5f - R.cy);
            const int b = (int)(d * 2);
            if (b >= nb || in_boxes(words, x + 0.5f, y + 0.5f, 1)) continue;
            const F4 c = src.at(x, y);
            if (d < R.rings[1] + 2 && std::max({c.r, c.g, c.b}) > 30 / 255.0f) continue;  // the old lines
            sum[b] = {sum[b].r + c.r * c.a, sum[b].g + c.g * c.a, sum[b].b + c.b * c.a, sum[b].a + c.a};
            n[b]++;
        }
    F4 last = {0, 0, 0, 0};
    for (int b = 0; b < nb; b++) {
        if (n[b] > 0) last = {sum[b].r / n[b], sum[b].g / n[b], sum[b].b / n[b], sum[b].a / n[b]};
        sum[b] = last;
    }
    return sum;
}
static F4 radar_at(const std::vector<F4> &pr, float d) {  // linear in radius
    const float f = std::max(0.0f, d * 2 - 0.5f);
    const int i = std::min((int)f, (int)pr.size() - 2);
    const float t = std::min(1.0f, f - i);
    const F4 a = pr[i], b = pr[i + 1];
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t};
}
static Rgba redraw_radar(const Rgba &src, const std::vector<WordSpec> &words, const TextFace &face,
                         Rgba (*enlarge_fn)(const Rgba &)) {
    const RadarSpec &R = kRadar;
    const std::vector<F4> prof = radar_profile(src, R, words);
    // the disc painted on the enlarged background, under the words (which are drawn over it afterwards)
    return redraw_buttons(src, words, face, enlarge_fn, [&](Rgba &out) {
        const float sc = (float)out.w / src.w;
        const float spoke_a[3] = {90.0f, 30.0f, 150.0f};
        for (int y = 0; y < out.h; y++)
            for (int x = 0; x < out.w; x++) {
                const float px = (x + 0.5f) / sc, py = (y + 0.5f) / sc;  // 1x coordinates
                const float d = std::hypot(px - R.cx, py - R.cy);
                if (d >= R.disc_r) continue;
                F4 p = radar_at(prof, d);  // premultiplied
                float cov = 0;  // the lines' coverage (1x pixels, a 4x pixel of antialiasing)
                const float hw = R.line_w * 0.5f, aa = 0.5f / sc;
                for (float r : R.rings) cov = std::max(cov, std::clamp((hw + aa - std::fabs(d - r)) / (2 * aa), 0.0f, 1.0f));
                for (float ang : spoke_a) {
                    const float a = ang * (float)M_PI / 180.0f, ux = std::cos(a), uy = std::sin(a);
                    const float along = (px - R.cx) * ux + (py - R.cy) * uy, across = std::fabs(-(px - R.cx) * uy + (py - R.cy) * ux);
                    if (std::fabs(along) > R.spoke_r) continue;
                    cov = std::max(cov, std::clamp((hw + aa - across) / (2 * aa), 0.0f, 1.0f));
                }
                const F4 L = R.line;
                p = {p.r + (L.r * p.a - p.r) * cov, p.g + (L.g * p.a - p.g) * cov, p.b + (L.b * p.a - p.b) * cov, p.a};
                out.v[(size_t)y * out.w + x] = p.a > 0 ? F4{p.r / p.a, p.g / p.a, p.b / p.a, p.a} : F4{0, 0, 0, 0};
            }
    });
}

// ---------------------------------------------------------------- Engine 2: Banner / Halo / Menu / Chapter-Title Redraw
enum class BannerKind { Plain, Bare, Glow, Stone };

static Plane banner_core(const Rgba &img) {
    float min_a = 1.0f;
    for (const F4 &p : img.v) min_a = std::min(min_a, p.a);
    if (min_a >= 0.98f) {
        Plane l = img.lum();
        float top = std::max(1e-3f, percentile_of(l.v, 99.5f));
        for (float &v : l.v) v = std::clamp(v / top, 0.0f, 1.0f);
        return l;
    }
    std::vector<F4> solid, edge;
    for (const F4 &p : img.v) {
        if (p.a > 0.85f) solid.push_back(p);
        else if (p.a > 0.15f && p.a < 0.60f) edge.push_back(p);
    }
    F4 fill = solid.size() > 10 ? median4(solid) : F4{1, 1, 1, 1};
    F4 rim = edge.size() > 10 ? median4(edge) : fill;
    float dir[3] = {fill.r - rim.r, fill.g - rim.g, fill.b - rim.b};
    float len = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if (len < 1e-3f) return img.channel(3);
    Plane out(img.w, img.h);
    for (size_t i = 0; i < img.v.size(); i++) {
        F4 p = img.v[i];
        float t = std::clamp(((p.r - rim.r) * dir[0] + (p.g - rim.g) * dir[1] + (p.b - rim.b) * dir[2]) / len, 0.0f, 1.0f);
        out.v[i] = p.a * t;
    }
    return out;
}

static Plane signed_dist_1x(const Mask &inside4x) {
    Mask inv(inside4x.w, inside4x.h);
    for (size_t i = 0; i < inv.v.size(); i++) inv.v[i] = inside4x.v[i] ? 0 : 1;
    Plane out_d = edt_2d(inv).first;
    Plane in_d = edt_2d(inside4x).first;
    Plane sdf(inside4x.w, inside4x.h);
    const float inv_s = 1.0f / SCALE;
    for (size_t i = 0; i < sdf.v.size(); i++) sdf.v[i] = (out_d.v[i] - in_d.v[i]) * inv_s;
    return sdf;
}

static Rgba banner_reconstruct(const Rgba &image, const Plane &old_core1x, BannerKind kind, float share, float grey, const Plane &big4x) {
    Plane letters4x = resize_plane(old_core1x, image.w * SCALE, image.h * SCALE, Resample::Bicubic);
    float edge_thr = (kind == BannerKind::Glow) ? 0.85f : 0.50f;
    Mask old_in(letters4x.w, letters4x.h);
    for (size_t i = 0; i < old_in.v.size(); i++) old_in.v[i] = letters4x.v[i] >= edge_thr ? 1 : 0;
    Plane old_sdf = signed_dist_1x(old_in);

    constexpr float NEAR = -4.0f, FAR = 16.0f, BIN = 0.25f, HOLD = 0.75f;
    int nbins = (int)((FAR - NEAR) / BIN) + 1;
    std::vector<std::vector<F4>> samples(nbins);
    std::vector<F4> inside;
    for (int y = 0; y < image.h; y++) {
        for (int x = 0; x < image.w; x++) {
            float d = old_sdf.at(x * SCALE + SCALE / 2, y * SCALE + SCALE / 2);
            F4 p = premul(image.at(x, y));
            int b = std::clamp((int)std::lround((d - NEAR) / BIN), 0, nbins - 1);
            samples[b].push_back(p);
            if (d < 0.0f) inside.push_back(p);
        }
    }
    std::vector<std::optional<F4>> obins(nbins);
    for (int i = 0; i < nbins; i++) if (!samples[i].empty()) obins[i] = median4(samples[i]);
    for (int i = 1; i < nbins; i++) if (!obins[i]) obins[i] = obins[i - 1];
    for (int i = nbins - 2; i >= 0; i--) if (!obins[i]) obins[i] = obins[i + 1];
    std::vector<F4> bins(nbins, {0, 0, 0, 0});
    for (int i = 0; i < nbins; i++) {
        if (obins[i]) {
            bins[i] = *obins[i];
            if (bins[i].a < 0.02f) bins[i] = {0, 0, 0, 0};
        }
    }
    bins[nbins - 1] = {0, 0, 0, 0};

    F4 edge_c = bins[(int)((1.0f - NEAR) / BIN)];
    auto contrast = [&](F4 p) {
        return std::fabs(p.r - edge_c.r) + std::fabs(p.g - edge_c.g) + std::fabs(p.b - edge_c.b) + std::fabs(p.a - edge_c.a);
    };
    std::sort(inside.begin(), inside.end(), [&](F4 a, F4 b) { return contrast(a) > contrast(b); });
    size_t take = std::min(inside.size(), (size_t)std::ceil(inside.size() * share));
    F4 med = take > 0 ? median4(std::vector<F4>(inside.begin(), inside.begin() + take)) : bins[0];
    F4 fill = {med.r * grey, med.g * grey, med.b * grey, med.a};

    auto prof_at = [&](float d) -> F4 {
        float t = std::clamp((d - NEAR) / BIN, 0.0f, float(nbins - 1));
        int i = (int)std::floor(t);
        float f = t - i;
        F4 a = bins[i], b = bins[std::min(nbins - 1, i + 1)];
        return {a.r + (b.r - a.r) * f, a.g + (b.g - a.g) * f, a.b + (b.b - a.b) * f, a.a + (b.a - a.a) * f};
    };

    Mask our_in(big4x.w, big4x.h);
    for (size_t i = 0; i < our_in.v.size(); i++) our_in.v[i] = big4x.v[i] >= 0.50f ? 1 : 0;
    Plane ours = signed_dist_1x(our_in);

    // Optional stone texture (for You Lose...)
    Plane stone[3];
    if (kind == BannerKind::Stone) {
        Mask out_m(old_core1x.w, old_core1x.h);
        for (size_t i = 0; i < out_m.v.size(); i++) out_m.v[i] = old_core1x.v[i] <= 0.6f ? 1 : 0;
        auto nearest = edt_2d(out_m).second;
        for (int k = 0; k < 3; k++) {
            Plane p1(image.w, image.h);
            for (size_t i = 0; i < nearest.size(); i++) p1.v[i] = image.at(nearest[i].first, nearest[i].second)[k];
            stone[k] = resize_plane(p1, big4x.w, big4x.h, Resample::Bicubic);
        }
    }

    std::vector<F4> halo(big4x.v.size(), {0, 0, 0, 0});
    if (kind != BannerKind::Bare) {
        for (size_t i = 0; i < ours.v.size(); i++) halo[i] = prof_at(std::max(ours.v[i], HOLD));
    }
    if (kind == BannerKind::Glow) {
        Plane small = big4x.down(SCALE);
        Plane target = image.lum();
        float bright = lum_of(fill);
        float best_err = 1e30f, best_sig = 2.5f, best_gain = 1.5f;
        for (float sig : {2.0f, 2.5f, 3.0f, 4.0f, 5.0f}) {
            Plane bl = gaussian(small, sig);
            for (int st = 1; st <= 20; st++) {
                float gn = st * 0.25f, err = 0.0f;
                for (size_t i = 0; i < small.v.size(); i++) {
                    if (small.v[i] >= 0.05f) continue;
                    float df = (1.0f - std::exp(-gn * bl.v[i])) * bright - target.v[i];
                    err += df * df;
                }
                if (err < best_err) { best_err = err; best_sig = sig; best_gain = gn; }
            }
        }
        Plane bloom = gaussian(big4x, best_sig * SCALE);
        for (size_t i = 0; i < halo.size(); i++) {
            float sf = 1.0f - std::exp(-best_gain * bloom.v[i]);
            halo[i].r = sf * fill.r;
            halo[i].g = sf * fill.g;
            halo[i].b = sf * fill.b;
        }
    }

    Rgba out(big4x.w, big4x.h);
    for (size_t i = 0; i < big4x.v.size(); i++) {
        float c = std::clamp(big4x.v[i], 0.0f, 1.0f);
        F4 f = (kind == BannerKind::Stone) ? F4{stone[0].v[i], stone[1].v[i], stone[2].v[i], 1.0f} : fill;
        F4 h = halo[i];
        F4 p = {c * f.r + (1.0f - c) * h.r, c * f.g + (1.0f - c) * h.g, c * f.b + (1.0f - c) * h.b, c * f.a + (1.0f - c) * h.a};
        out.v[i] = unpremul(p);
    }
    return out;
}

static std::optional<Plane> place_line_in_bbox(const TextFace &face, const std::string &text, const Plane &core1x,
                                               Box4 box, FontKind fkind = FontKind::Serif, float slant = 0.0f, float thr = 0.35f) {
    Plane sub = core1x.crop(box.x0, box.y0, box.x1, box.y1);
    auto bb = sub.bbox(thr);
    if (!bb) bb = sub.bbox(0.15f);
    if (!bb) return std::nullopt;
    auto [lx0, lx1, ly0, ly1] = *bb;
    int gx0 = box.x0 + lx0, gx1 = box.x0 + lx1;
    int gy0 = box.y0 + ly0, gy1 = box.y0 + ly1;

    auto line = face.render_line(text, fkind, (fkind == FontKind::Serif && slant == 0.0f) ? 0.02f : 0.0f, slant);
    if (!line) return std::nullopt;

    float old_w4 = std::max(4.0f, float((gx1 - gx0) * SCALE));
    float old_h4 = std::max(4.0f, float((gy1 - gy0) * SCALE));
    float room_w4 = std::max(4.0f, float((box.x1 - box.x0) * SCALE) - 8.0f);
    float room_h4 = std::max(4.0f, float((box.y1 - box.y0) * SCALE) - 4.0f);

    float sc_y = std::min(old_h4 / line->h, room_h4 / line->h);
    float nat_w = line->w * sc_y;
    float stretch_x = std::clamp(old_w4 / std::max(1.0f, nat_w), 0.76f, 1.16f);
    if (nat_w * stretch_x > room_w4) stretch_x = room_w4 / std::max(1.0f, nat_w);
    if (stretch_x < 0.68f) {
        sc_y *= stretch_x / 0.68f;
        stretch_x = 0.68f;
    }

    int dw = std::max(1, (int)std::lround(line->w * sc_y * stretch_x));
    int dh = std::max(1, (int)std::lround(line->h * sc_y));
    Plane scaled = resize_plane(*line, dw, dh, Resample::Lanczos);
    for (float &v : scaled.v) v = std::clamp(v, 0.0f, 1.0f);

    int cx4 = ((gx0 + gx1) * SCALE - dw) / 2;
    int cy4 = ((gy0 + gy1) * SCALE - dh) / 2;
    cx4 = std::clamp(cx4, box.x0 * SCALE + 2, std::max(box.x0 * SCALE + 2, box.x1 * SCALE - 2 - dw));
    cy4 = std::clamp(cy4, box.y0 * SCALE + 1, std::max(box.y0 * SCALE + 1, box.y1 * SCALE - 1 - dh));

    Plane canvas(core1x.w * SCALE, core1x.h * SCALE);
    canvas.paste(scaled, cx4, cy4);
    return canvas;
}

static std::optional<Rgba> redraw_words_sheet(const Rgba &image, const std::vector<std::pair<Box4, std::string>> &words,
                                              const std::vector<Box4> &keep, BannerKind kind, float share, float grey,
                                              const TextFace &face, FontKind fkind = FontKind::Serif, float slant = 0.0f) {
    Plane core = banner_core(image);
    Mask keep_mask(core.w, core.h);
    for (const Box4 &k : keep)
        for (int y = std::max(0, k.y0); y < std::min(core.h, k.y1); y++)
            for (int x = std::max(0, k.x0); x < std::min(core.w, k.x1); x++)
                if (image.at(x, y).a > 0.02f) keep_mask.set(x, y, true);

    Plane text_core = core;
    for (size_t i = 0; i < text_core.v.size(); i++) if (keep_mask.v[i]) text_core.v[i] = 0.0f;

    Plane big(image.w * SCALE, image.h * SCALE);
    bool any_placed = false;
    for (const auto &[b, wtxt] : words) {
        if (wtxt.empty()) continue;
        auto placed = place_line_in_bbox(face, wtxt, text_core, b, fkind, slant);
        if (!placed) continue;
        any_placed = true;
        for (size_t i = 0; i < big.v.size(); i++) big.v[i] = std::max(big.v[i], placed->v[i]);
    }
    if (!any_placed) return std::nullopt;

    Rgba cleared = image;
    for (size_t i = 0; i < cleared.v.size(); i++) if (keep_mask.v[i]) cleared.v[i] = {0, 0, 0, 0};
    Rgba out = banner_reconstruct(cleared, text_core, kind, share, grey, big);

    if (keep_mask.any()) {
        // Clean anti-aliased enlargement for kept icons (copy/erase icons in filemenu_menu, scrolls in press.tga)
        Rgba base_up = sharp_art(image);
        for (int y = 0; y < out.h; y++)
            for (int x = 0; x < out.w; x++)
                if (keep_mask.at(x / SCALE, y / SCALE))
                    out.v[(size_t)y * out.w + x] = base_up.v[(size_t)y * out.w + x];
    }
    return out;
}

// Chapter title card redraw (dark ink on warm golden glow, 1 or 2 lines)
static std::optional<Rgba> redraw_chapter_title(const Rgba &image, const std::vector<std::string> &lines, const TextFace &face) {
    Plane a = image.channel(3);
    Plane lum = image.lum();
    std::vector<float> solid_l;
    for (size_t i = 0; i < a.v.size(); i++) if (a.v[i] > 0.5f) solid_l.push_back(lum.v[i]);
    if (solid_l.size() < 10) return std::nullopt;
    float low = percentile_of(solid_l, 5.0f), high = percentile_of(solid_l, 95.0f);
    float span = std::max(1e-3f, high - low);
    Plane core(image.w, image.h);
    for (size_t i = 0; i < core.v.size(); i++)
        core.v[i] = a.v[i] * std::clamp((high - lum.v[i]) / span, 0.0f, 1.0f);

    // Find horizontal row bands where row_max > 0.35
    std::vector<std::pair<int, int>> bands;
    int st = -1;
    for (int y = 0; y <= core.h; y++) {
        bool on = (y < core.h && core.row_max(y) > 0.35f);
        if (on && st < 0) st = y;
        else if (!on && st >= 0) { if (y - st >= 4) bands.push_back({st, y}); st = -1; }
    }
    if (bands.empty()) return std::nullopt;
    std::vector<Box4> line_boxes;
    if (lines.size() == 1 || bands.size() == 1) {
        line_boxes.push_back({0, std::max(0, bands.front().first - 2), image.w, std::min(image.h, bands.back().second + 2)});
    } else {
        // Split into 2 bands at biggest gap
        size_t best_g = 0; int max_gap = -1;
        for (size_t i = 0; i + 1 < bands.size(); i++) {
            int g = bands[i + 1].first - bands[i].second;
            if (g > max_gap) { max_gap = g; best_g = i; }
        }
        line_boxes.push_back({0, std::max(0, bands.front().first - 2), image.w, bands[best_g].second + max_gap / 2});
        line_boxes.push_back({0, bands[best_g + 1].first - max_gap / 2, image.w, std::min(image.h, bands.back().second + 2)});
    }

    Plane big(image.w * SCALE, image.h * SCALE);
    size_t n = std::min(lines.size(), line_boxes.size());
    for (size_t i = 0; i < n; i++) {
        auto placed = place_line_in_bbox(face, lines[i], core, line_boxes[i], FontKind::Serif, 0.0f, 0.35f);
        if (!placed) return std::nullopt;
        for (size_t j = 0; j < big.v.size(); j++) big.v[j] = std::max(big.v[j], placed->v[j]);
    }
    return banner_reconstruct(image, core, BannerKind::Plain, 0.25f, 1.0f, big);
}

// ---------------------------------------------------------------- Engine 3: Round Face-Button Redraw (A/B/X/Y)
// Rebuilds small circular face-button icons as true 4x vector discs. The 1x art is analysed per button:
// the letter is the minority luminance cluster of the disc interior (Otsu split), the disc body is a
// radial colour profile (separately for the upper and lower half, so bevels/gradients survive), and the
// letter is redrawn with CoreText at the original letter's size and position. Old blocky pixels around
// each disc are cleared first, then all discs are composited, so touching buttons stay intact.
struct RoundBtn {
    float cx, cy, r;  // 1x texel units (continuous coordinates, top-down)
    const char *letter;
};

static void redraw_round_buttons(Rgba &out, const Rgba &src, const std::vector<RoundBtn> &btns, const TextFace &face) {
    struct Plan {
        RoundBtn b;
        int nb;
        std::vector<F3> prof[2];
        F3 lcol;
        float lx0, lx1, ly0, ly1;
        bool ok;
    };
    std::vector<Plan> plans;
    auto px_at = [&](int x, int y) -> F4 {
        if (x < 0 || y < 0 || x >= src.w || y >= src.h) return {0, 0, 0, 0};
        return src.at(x, y);
    };
    for (const RoundBtn &b : btns) {
        Plan pl{};
        pl.b = b;
        pl.ok = false;
        const int x0 = (int)std::floor(b.cx - b.r - 1), x1 = (int)std::ceil(b.cx + b.r + 1);
        const int y0 = (int)std::floor(b.cy - b.r - 1), y1 = (int)std::ceil(b.cy + b.r + 1);
        const int bw = x1 - x0, bh = y1 - y0;
        std::vector<float> L((size_t)bw * bh), D((size_t)bw * bh);
        std::vector<u8> inner((size_t)bw * bh, 0);
        std::vector<float> ivals;
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                F4 p = px_at(x0 + x, y0 + y);
                size_t i = (size_t)y * bw + x;
                L[i] = lum_of(p);
                D[i] = std::hypot(x0 + x + 0.5f - b.cx, y0 + y + 0.5f - b.cy) / b.r;
                if (D[i] < 0.72f && p.a > 0.5f) { inner[i] = 1; ivals.push_back(L[i]); }
            }
        if (ivals.size() < 8) { plans.push_back(pl); continue; }
        // Otsu split of the interior luminance
        std::sort(ivals.begin(), ivals.end());
        float vmin = ivals.front(), vmax = ivals.back(), thr = 0.5f * (vmin + vmax), best = 1e30f;
        for (int k = 1; k < 63; k++) {
            float t = vmin + (vmax - vmin) * k / 63.0f;
            double sa = 0, sa2 = 0, sb = 0, sb2 = 0;
            int na = 0, nbn = 0;
            for (float v : ivals) {
                if (v <= t) { sa += v; sa2 += v * v; na++; }
                else { sb += v; sb2 += v * v; nbn++; }
            }
            if (!na || !nbn) continue;
            double s = (sa2 - sa * sa / na) + (sb2 - sb * sb / nbn);
            if (s < best) { best = (float)s; thr = t; }
        }
        int nhi = 0, nlo = 0;
        for (size_t i = 0; i < L.size(); i++)
            if (inner[i]) (L[i] > thr ? nhi : nlo)++;
        const bool letter_hi = nhi < nlo;
        std::vector<u8> lm((size_t)bw * bh, 0);
        std::vector<float> far;
        for (size_t i = 0; i < L.size(); i++)
            if (inner[i] && ((L[i] > thr) == letter_hi)) { lm[i] = 1; far.push_back(std::fabs(L[i] - thr)); }
        if (far.empty()) { plans.push_back(pl); continue; }
        float far_med = median_of(far);
        double cr = 0, cg = 0, cb = 0;
        int cn = 0;
        int lx0 = bw, lx1 = -1, ly0 = bh, ly1 = -1;
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                size_t i = (size_t)y * bw + x;
                if (!lm[i]) continue;
                lx0 = std::min(lx0, x); lx1 = std::max(lx1, x + 1);
                ly0 = std::min(ly0, y); ly1 = std::max(ly1, y + 1);
                if (std::fabs(L[i] - thr) >= far_med) {
                    F4 p = px_at(x0 + x, y0 + y);
                    cr += p.r; cg += p.g; cb += p.b; cn++;
                }
            }
        pl.lcol = {(float)(cr / std::max(cn, 1)), (float)(cg / std::max(cn, 1)), (float)(cb / std::max(cn, 1))};
        pl.lx0 = (float)(x0 + lx0); pl.lx1 = (float)(x0 + lx1);
        pl.ly0 = (float)(y0 + ly0); pl.ly1 = (float)(y0 + ly1);
        // Body = opaque disc texels that are neither letter nor next to it
        auto near_letter = [&](int x, int y) {
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    if (std::abs(dx) + std::abs(dy) > 1) continue;
                    int xx = x + dx, yy = y + dy;
                    if (xx >= 0 && yy >= 0 && xx < bw && yy < bh && lm[(size_t)yy * bw + xx]) return true;
                }
            return false;
        };
        pl.nb = std::max(6, (int)std::lround(2.0f * b.r));
        for (int half = 0; half < 2; half++) {
            std::vector<std::vector<float>> ch[3];
            for (int c = 0; c < 3; c++) ch[c].resize(pl.nb);
            for (int y = 0; y < bh; y++)
                for (int x = 0; x < bw; x++) {
                    size_t i = (size_t)y * bw + x;
                    F4 p = px_at(x0 + x, y0 + y);
                    if (p.a <= 0.6f || D[i] >= 1.05f || near_letter(x, y)) continue;
                    bool upper = (y0 + y + 0.5f - b.cy) < 0;
                    if (upper != (half == 0)) continue;
                    int k = std::clamp((int)(D[i] * pl.nb), 0, pl.nb - 1);
                    ch[0][k].push_back(p.r); ch[1][k].push_back(p.g); ch[2][k].push_back(p.b);
                }
            pl.prof[half].assign(pl.nb, {-1, -1, -1});
            for (int k = 0; k < pl.nb; k++)
                if (!ch[0][k].empty())
                    pl.prof[half][k] = {median_of(ch[0][k]), median_of(ch[1][k]), median_of(ch[2][k])};
            for (int k = 0; k < pl.nb; k++) {
                if (pl.prof[half][k].r >= 0) continue;
                int bestj = -1;
                for (int j = 0; j < pl.nb; j++)
                    if (pl.prof[half][j].r >= 0 && ch[0][j].size() && (bestj < 0 || std::abs(j - k) < std::abs(bestj - k))) bestj = j;
                pl.prof[half][k] = bestj >= 0 ? pl.prof[half][bestj] : pl.lcol;
            }
        }
        pl.ok = true;
        plans.push_back(pl);
    }

    const float S = (float)SCALE;
    // 1. Clear the old (upscaled, blocky) disc pixels
    for (const Plan &pl : plans) {
        if (!pl.ok) continue;
        const RoundBtn &b = pl.b;
        int X0 = std::max(0, (int)std::floor((b.cx - b.r - 1) * S)), X1 = std::min(out.w, (int)std::ceil((b.cx + b.r + 1) * S));
        int Y0 = std::max(0, (int)std::floor((b.cy - b.r - 1) * S)), Y1 = std::min(out.h, (int)std::ceil((b.cy + b.r + 1) * S));
        for (int y = Y0; y < Y1; y++)
            for (int x = X0; x < X1; x++)
                if (std::hypot((x + 0.5f) / S - b.cx, (y + 0.5f) / S - b.cy) < b.r + 0.6f) out.v[(size_t)y * out.w + x] = {0, 0, 0, 0};
    }
    // 2. Draw each disc + vector letter
    for (const Plan &pl : plans) {
        if (!pl.ok) continue;
        const RoundBtn &b = pl.b;
        int X0 = std::max(0, (int)std::floor((b.cx - b.r - 1) * S)), X1 = std::min(out.w, (int)std::ceil((b.cx + b.r + 1) * S));
        int Y0 = std::max(0, (int)std::floor((b.cy - b.r - 1) * S)), Y1 = std::min(out.h, (int)std::ceil((b.cy + b.r + 1) * S));
        Plane G(X1 - X0, Y1 - Y0);
        if (auto glyph = face.render_line(pl.b.letter, FontKind::Sans, 0.0f, 0.0f, -2.0f)) {
            int gh = std::max(4, (int)std::lround((pl.ly1 - pl.ly0) * S * 0.94f));
            int gw = std::max(1, (int)std::lround((float)glyph->w * gh / glyph->h));
            Plane g = resize_plane(*glyph, gw, gh, Resample::Lanczos);
            int gx = (int)std::lround((pl.lx0 + pl.lx1) * 0.5f * S - gw * 0.5f) - X0;
            int gy = (int)std::lround((pl.ly0 + pl.ly1) * 0.5f * S - gh * 0.5f) - Y0;
            G.paste(g, gx, gy);
        }
        for (int y = Y0; y < Y1; y++)
            for (int x = X0; x < X1; x++) {
                float fx = (x + 0.5f) / S - b.cx, fy = (y + 0.5f) / S - b.cy;
                float d = std::hypot(fx, fy);
                float cov = std::clamp((b.r - d) * S + 0.5f, 0.0f, 1.0f);
                if (cov <= 0.0f) continue;
                float t = std::clamp(d / b.r * pl.nb - 0.5f, 0.0f, (float)(pl.nb - 1));
                int k0 = (int)std::floor(t), k1 = std::min(k0 + 1, pl.nb - 1);
                float ft = std::clamp((t - k0 - 0.5f) * 2.5f + 0.5f, 0.0f, 1.0f);
                float wy = std::clamp(fy / b.r * 1.5f + 0.5f, 0.0f, 1.0f);
                F3 col;
                for (int c = 0; c < 3; c++) {
                    float top = pl.prof[0][k0][c] * (1 - ft) + pl.prof[0][k1][c] * ft;
                    float bot = pl.prof[1][k0][c] * (1 - ft) + pl.prof[1][k1][c] * ft;
                    col[c] = top * (1 - wy) + bot * wy;
                }
                float g = std::clamp(G.at(x - X0, y - Y0), 0.0f, 1.0f);
                for (int c = 0; c < 3; c++) col[c] = col[c] * (1 - g) + pl.lcol[c] * g;
                F4 &o = out.v[(size_t)y * out.w + x];
                float na = cov + o.a * (1 - cov);
                if (na > 1e-6f) {
                    o.r = (col.r * cov + o.r * o.a * (1 - cov)) / na;
                    o.g = (col.g * cov + o.g * o.a * (1 - cov)) / na;
                    o.b = (col.b * cov + o.b * o.a * (1 - cov)) / na;
                }
                o.a = na;
            }
    }
}

// ---------------------------------------------------------------- .hdtex & Preview Writer
struct HdTexHeader {
    char magic[4];
    u32 version;
    u32 base_w, base_h, fmt, scale, levels, channels;
    u32 raw_bytes, comp_bytes;
};

static void save_png_rgba(const std::string &path, int w, int h, const Rgba &img) {
    std::vector<u8> bytes((size_t)w * h * 4);
    for (size_t i = 0; i < img.v.size(); i++) {
        bytes[i * 4 + 0] = (u8)std::lround(std::clamp(img.v[i].r, 0.0f, 1.0f) * 255.0f);
        bytes[i * 4 + 1] = (u8)std::lround(std::clamp(img.v[i].g, 0.0f, 1.0f) * 255.0f);
        bytes[i * 4 + 2] = (u8)std::lround(std::clamp(img.v[i].b, 0.0f, 1.0f) * 255.0f);
        bytes[i * 4 + 3] = (u8)std::lround(std::clamp(img.v[i].a, 0.0f, 1.0f) * 255.0f);
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, bytes.data(), bytes.size(), nullptr);
    CGImageRef cg = CGImageCreate(w, h, 8, 32, w * 4, cs, (CGBitmapInfo)kCGImageAlphaLast | (CGBitmapInfo)kCGBitmapByteOrderDefault, prov, nullptr, false, kCGRenderingIntentDefault);
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
    if (dst) {
        CGImageDestinationAddImage(dst, cg, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    CGImageRelease(cg);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
}

static bool write_hdtex(const std::string &out_dir, u32 base_w, u32 base_h, u32 fmt, u64 hash, const Rgba &topdown4x) {
    const u32 W4 = base_w * SCALE, H4 = base_h * SCALE;
    if ((u32)topdown4x.w != W4 || (u32)topdown4x.h != H4) return false;
    const u32 channels = (fmt == 8 || fmt == 11) ? 1 : 4;

    // Flip Y to match runtime/gpu/texture.cpp:112
    auto down2x_rgba = [](const std::vector<F4> &src, u32 sw, u32 sh) {
        u32 dw = sw / 2, dh = sh / 2;
        std::vector<F4> dst((size_t)dw * dh);
        for (u32 y = 0; y < dh; y++) {
            for (u32 x = 0; x < dw; x++) {
                F4 p00 = premul(src[(size_t)(y * 2) * sw + x * 2]);
                F4 p01 = premul(src[(size_t)(y * 2) * sw + x * 2 + 1]);
                F4 p10 = premul(src[(size_t)(y * 2 + 1) * sw + x * 2]);
                F4 p11 = premul(src[(size_t)(y * 2 + 1) * sw + x * 2 + 1]);
                F4 avg = {(p00.r + p01.r + p10.r + p11.r) * 0.25f,
                          (p00.g + p01.g + p10.g + p11.g) * 0.25f,
                          (p00.b + p01.b + p10.b + p11.b) * 0.25f,
                          (p00.a + p01.a + p10.a + p11.a) * 0.25f};
                dst[(size_t)y * dw + x] = unpremul(avg);
            }
        }
        return dst;
    };

    std::vector<F4> f0((size_t)W4 * H4);
    for (u32 y = 0; y < H4; y++) {
        memcpy(&f0[(size_t)(H4 - 1 - y) * W4], &topdown4x.v[(size_t)y * W4], (size_t)W4 * sizeof(F4));
    }
    std::vector<F4> f1 = down2x_rgba(f0, W4, H4);
    std::vector<F4> f2 = down2x_rgba(f1, W4 / 2, H4 / 2);

    std::vector<u8> raw_mips;
    raw_mips.reserve((f0.size() + f1.size() + f2.size()) * channels);
    auto append_lv = [&](const std::vector<F4> &lv) {
        for (const F4 &p : lv) {
            if (channels == 1) {
                raw_mips.push_back((u8)std::lround(std::clamp(p.a, 0.0f, 1.0f) * 255.0f));
            } else {
                raw_mips.push_back((u8)std::lround(std::clamp(p.r, 0.0f, 1.0f) * 255.0f));
                raw_mips.push_back((u8)std::lround(std::clamp(p.g, 0.0f, 1.0f) * 255.0f));
                raw_mips.push_back((u8)std::lround(std::clamp(p.b, 0.0f, 1.0f) * 255.0f));
                raw_mips.push_back((u8)std::lround(std::clamp(p.a, 0.0f, 1.0f) * 255.0f));
            }
        }
    };
    append_lv(f0);
    append_lv(f1);
    append_lv(f2);

    std::vector<u8> comp(raw_mips.size() + 65536);
    size_t comp_sz = compression_encode_buffer(comp.data(), comp.size(), raw_mips.data(), raw_mips.size(), nullptr, COMPRESSION_LZFSE);
    if (!comp_sz) return false;

    char fname[128];
    snprintf(fname, sizeof fname, "tex_%ux%u_%u_%016llx.hdtex", base_w, base_h, fmt, (unsigned long long)hash);
    std::string out_path = out_dir + "/" + fname;

    HdTexHeader hdr{};
    memcpy(hdr.magic, "HDTX", 4);
    hdr.version = 1;
    hdr.base_w = base_w;
    hdr.base_h = base_h;
    hdr.fmt = fmt;
    hdr.scale = SCALE;
    hdr.levels = 3;
    hdr.channels = channels;
    hdr.raw_bytes = (u32)raw_mips.size();
    hdr.comp_bytes = (u32)comp_sz;

    FILE *of = fopen(out_path.c_str(), "wb");
    if (!of) return false;
    fwrite(&hdr, 1, sizeof hdr, of);
    fwrite(comp.data(), 1, comp_sz, of);
    fclose(of);
    return true;
}

// ---------------------------------------------------------------- Japanese Kakusei Job Definitions
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <romfs.bin> <hdtextures_out_dir> [--preview <dir>]\n", argv[0]);
            return 1;
        }
        std::string romfs_path = argv[1];
        std::string out_dir = argv[2];
        std::string preview_dir;
        for (int i = 3; i + 1 < argc; i++) {
            if (strcmp(argv[i], "--preview") == 0) preview_dir = argv[i + 1];
        }
        std::filesystem::create_directories(out_dir);
        if (!preview_dir.empty()) std::filesystem::create_directories(preview_dir);

        RomArchive rom;
        if (!rom.open(romfs_path)) {
            fprintf(stderr, "Failed to open %s\n", romfs_path.c_str());
            return 1;
        }

        TextFace face;
        face.init(120.0);

        auto msgs = parse_messages(rom.read_file("/m/GameData.bin.lz"));
        printf("Loaded ROMFS (%zu files, %zu GameData messages)\n", rom.files.size(), msgs.size());

        struct Job {
            std::string tag;
            int priority; // 2 = redrawn text/UI, 1 = clean 4x chrome only
            std::function<void()> run;
        };
        std::vector<Job> jobs;
        std::mutex seen_mtx;
        std::unordered_map<u64, int> best_prio; // hash -> highest priority written
        std::atomic<int> n_redrawn{0}, n_chrome{0};

        auto emit = [&](const RomTex &rt, const Rgba &img4x, int prio, const std::string &preview_name = "") {
            {
                std::lock_guard<std::mutex> lk(seen_mtx);
                auto it = best_prio.find(rt.hash);
                if (it != best_prio.end() && it->second >= prio) return;
                best_prio[rt.hash] = prio;
            }
            if (write_hdtex(out_dir, rt.w, rt.h, rt.fmt, rt.hash, img4x)) {
                if (prio >= 2) n_redrawn++;
                else n_chrome++;
                if (!preview_dir.empty() && !preview_name.empty()) {
                    save_png_rgba(preview_dir + "/" + preview_name + ".png", img4x.w, img4x.h, img4x);
                }
            }
        };

        auto prep_tex = [](const RomTex &rt) {
            return calm_deblock(Rgba::from_texels(rt.texels, rt.w, rt.h), rt.fmt, rt.hash);
        };

        // 1. Top-left Golden Headers: /ui/header.ctpk.lz [0], /ui/filemenu.ctpk.lz [3], /ui/edge.ctpk.lz [0]
        static const char *kHeaders[15] = {
            "メインメニュー", "続きから始める", "中断から再開する", "最初から始める", "章セーブから始める",
            "どこでもセーブから始める", "セーブする", "エキストラ", "章セーブをコピーする", "どこでもセーブをコピーする",
            "章セーブを消す", "どこでもセーブを消す", "部隊編成", "部隊表", "マイユニット作成"
        };
        for (const char *hpath : {"/ui/header.ctpk.lz", "/ui/filemenu.ctpk.lz", "/ui/edge.ctpk.lz"}) {
            std::string sp = hpath;
            jobs.push_back({sp + ":headers", 2, [&, sp] {
                auto texs = textures_in(rom.read_file(sp));
                for (const auto &rt : texs) {
                    if (rt.name != "filemenu_title.tga") continue;
                    int rows = (sp == "/ui/edge.ctpk.lz") ? 13 : 15;
                    std::vector<std::pair<Box4, std::string>> wlist;
                    for (int r = 0; r < rows; r++) wlist.push_back({{0, r * 32, (int)rt.w, (r + 1) * 32}, kHeaders[r]});
                    Rgba src = Rgba::from_texels(rt.texels, rt.w, rt.h);
                    if (auto out = redraw_words_sheet(src, wlist, {}, sp == "/ui/edge.ctpk.lz" ? BannerKind::Bare : BannerKind::Plain, 0.85f, 0.96f, face)) {
                        emit(rt, *out, 2, sp == "/ui/header.ctpk.lz" ? "header_title" : "");
                    }
                }
            }});
        }

        // 2. Main Menu & Mode Cards: /ui/filemenu.ctpk.lz [1] filemenu_menu.tga
        jobs.push_back({"filemenu_menu", 2, [&] {
            auto texs = textures_in(rom.read_file("/ui/filemenu.ctpk.lz"));
            for (const auto &rt : texs) {
                if (rt.name != "filemenu_menu.tga") continue;
                std::vector<std::pair<Box4, std::string>> wlist = {
                    {{0, 0, 170, 24}, "続きから始める"},
                    {{0, 24, 170, 50}, "中断から始める"},
                    {{0, 50, 170, 73}, "最初から始める"},
                    {{0, 73, 170, 97}, "クラシック"},
                    {{0, 97, 170, 126}, "カジュアル"},
                    {{170, 26, 256, 40}, "コピー"},
                    {{170, 67, 256, 84}, "消去"},
                    {{170, 88, 256, 124}, "エキストラ"},
                };
                std::vector<Box4> keep = {{170, 0, 256, 26}, {170, 40, 256, 67}};
                Rgba src = Rgba::from_texels(rt.texels, rt.w, rt.h);
                if (auto out = redraw_words_sheet(src, wlist, keep, BannerKind::Plain, 1.0f, 0.96f, face)) {
                    emit(rt, *out, 2, "filemenu_menu");
                }
            }
        }});

        // 3. Difficulty & Mode Hex Buttons + Hand Cursor + Parchment:
        //    /ui/filemenu.ctpk.lz [4] filemenu_window.tga, /ui/mode.ctpk.lz [0], /room/system.ctpk.lz [2]
        for (const char *mpath : {"/ui/filemenu.ctpk.lz", "/ui/mode.ctpk.lz", "/room/system.ctpk.lz"}) {
            std::string sp = mpath;
            jobs.push_back({sp + ":difficulty_buttons", 2, [&, sp] {
                auto texs = textures_in(rom.read_file(sp));
                for (const auto &rt : texs) {
                    bool is_win = (rt.name == "filemenu_window.tga" && rt.fmt == 13);
                    bool is_mode = (rt.name == "filemenu_mode.tga");
                    if (!is_win && !is_mode) continue;
                    static const char *kDiff[4] = {"ノーマル", "ハード", "ルナティック", "ルナティック+"};
                    static constexpr float kLeftSz[4] = {0.82f, 0.82f, 0.94f, 0.94f};
                    static constexpr float kRightSz[4] = {0.92f, 0.92f, 0.96f, 0.96f};
                    std::vector<WordSpec> ws = {
                        {{9, 73, 33, 87}, "ca", Ink::Light, Look::Shadow, Align::Centre, 0.0f, 0.92f, FontKind::Serif},
                        {{49, 73, 74, 87}, "cl", Ink::Light, Look::Shadow, Align::Centre, 0.0f, 0.92f, FontKind::Serif},
                    };
                    for (int j = 0; j < 4; j++) {
                        ws.push_back({{11, 105 + 32 * j, 96, 120 + 32 * j}, kDiff[j], Ink::Light, Look::Shadow, Align::Left, 0.0f, kLeftSz[j]});
                    }
                    if (is_win) {
                        // rows 4-7 (focused, bright) first; rows 0-3 (dark) reuse their measurements: the game
                        // crossfades the two states for the focus "breathing", so their text must coincide
                        const int bright0 = (int)ws.size();
                        for (int k = 4; k < 8; k++) {
                            ws.push_back({{137, 8 + 32 * k, 246, 25 + 32 * k}, kDiff[k % 4], Ink::Light, Look::Shadow, Align::Centre, 0.0f, kRightSz[k % 4]});
                        }
                        for (int k = 0; k < 4; k++) {
                            WordSpec s{{137, 8 + 32 * k, 246, 25 + 32 * k}, kDiff[k], Ink::Light, Look::Shadow, Align::Centre, 0.0f, kRightSz[k]};
                            s.like = bright0 + k;
                            ws.push_back(s);
                        }
                    }
                    Rgba out = redraw_buttons(prep_tex(rt), ws, face, sharp_art);
                    emit(rt, out, 2, is_win ? "filemenu_window" : "");
                }
            }});
        }

        // 4. Avatar Creation: /ui/unitEdit.ctpk.lz [0] unit_create_window.tga
        jobs.push_back({"unitEdit", 2, [&] {
            auto texs = textures_in(rom.read_file("/ui/unitEdit.ctpk.lz"));
            for (const auto &rt : texs) {
                if (rt.name != "unit_create_window.tga") continue;
                std::vector<WordSpec> ws = {
                    {{18, 156, 72, 176}, "タイプ", Ink::Light, Look::Shadow},
                    {{18, 183, 72, 203}, "顔", Ink::Light, Look::Shadow},
                    {{18, 210, 72, 230}, "髪", Ink::Light, Look::Shadow},
                    {{18, 237, 72, 257}, "髪色", Ink::Light, Look::Shadow},
                    {{18, 264, 72, 284}, "口調", Ink::Light, Look::Shadow},
                    {{18, 340, 72, 360}, "名前", Ink::Light, Look::Shadow},
                    {{18, 367, 72, 387}, "誕生月", Ink::Light, Look::Shadow},
                    {{18, 394, 72, 414}, "誕生日", Ink::Light, Look::Shadow},
                    {{18, 421, 72, 441}, "得意", Ink::Light, Look::Shadow},
                    {{18, 448, 72, 468}, "苦手", Ink::Light, Look::Shadow},
                    {{125, 368, 155, 384}, "の月", Ink::Dark, Look::Flat},
                    {{125, 396, 155, 412}, "の日", Ink::Dark, Look::Flat},
                    {{213, 247, 250, 262}, "ズーム", Ink::Dark, Look::Flat, Align::Centre, 0.0f, 1.0f, FontKind::Sans},
                };
                Rgba out = redraw_buttons(prep_tex(rt), ws, face, sharp_art);
                emit(rt, out, 2, "unit_create_window");
            }
        }});

        // 5. System Forecast & Button Icons: /ui/system.ctpk.lz [8] system_window.tga & [6] map_window.tga
        jobs.push_back({"system_window", 2, [&] {
            auto texs = textures_in(rom.read_file("/ui/system.ctpk.lz"));
            for (const auto &rt : texs) {
                if (rt.name == "system_window.tga") {
                    std::vector<WordSpec> ws = {
                        // Top A B X Y & L R START
                        {{139, 2, 149, 14}, "A", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{155, 2, 165, 14}, "B", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{171, 2, 181, 14}, "X", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{187, 2, 197, 14}, "Y", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{91, 378, 102, 391}, "L", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{107, 378, 118, 391}, "R", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{125, 378, 146, 391}, "START", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -1.5f},
                        // Forecast labels
                        {{66, 57, 119, 73}, "命中率", Ink::Light, Look::Shadow},
                        {{193, 113, 245, 129}, "命中率", Ink::Light, Look::Shadow},
                        {{124, 78, 150, 94}, "HP", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                        {{57, 134, 86, 150}, "HP", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                        {{64, 167, 92, 183}, "HP", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                        {{101, 167, 129, 183}, "HP", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                        {{62, 186, 93, 200}, "攻撃", Ink::Light, Look::Shadow},
                        {{100, 186, 131, 200}, "攻撃", Ink::Light, Look::Shadow},
                        {{62, 202, 93, 216}, "命中", Ink::Light, Look::Shadow},
                        {{100, 202, 131, 216}, "命中", Ink::Light, Look::Shadow},
                        {{62, 218, 93, 232}, "必殺", Ink::Light, Look::Shadow},
                        {{100, 218, 131, 232}, "必殺", Ink::Light, Look::Shadow},
                        {{218, 314, 247, 329}, "攻撃", Ink::Light, Look::Shadow},
                        {{218, 330, 247, 345}, "命中", Ink::Light, Look::Shadow},
                        {{218, 346, 247, 361}, "必殺", Ink::Light, Look::Shadow},
                        {{141, 277, 160, 294}, "攻", Ink::Light, Look::Shadow},
                        {{197, 277, 216, 294}, "防", Ink::Light, Look::Shadow},
                        {{62, 494, 93, 510}, "魔防", Ink::Light, Look::Shadow},
                        {{180, 491, 212, 509}, "親子", Ink::Light, Look::Shadow},
                        {{220, 491, 252, 509}, "兄弟", Ink::Light, Look::Shadow},
                        // Outlined badges: HELP, NEW!, CLEAR!, UP, MAX, x2, x4
                        {{24, 458, 56, 470}, "HELP", Ink::Opaque, Look::GradedOutline, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{22, 473, 56, 486}, "NEW!", Ink::Opaque, Look::GradedOutline, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{0, 491, 40, 503}, "CLEAR!", Ink::Opaque, Look::GradedOutline, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{39, 489, 57, 503}, "UP", Ink::Opaque, Look::GradedOutline, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{41, 297, 72, 312}, "MAX", Ink::Opaque, Look::GradedOutline, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{52, 278, 71, 289}, "×2", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{92, 278, 111, 289}, "×4", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    };
                    Rgba out = redraw_buttons(prep_tex(rt), ws, face, sharp_art);
                    redraw_round_buttons(out, Rgba::from_texels(rt.texels, rt.w, rt.h),
                                         {{144, 8, 8, "A"}, {160, 8, 8, "B"}, {176, 8, 8, "X"}, {192, 8, 8, "Y"}}, face);
                    emit(rt, out, 2, "system_window");
                } else if (rt.name == "map_window.tga") {
                    std::vector<WordSpec> ws = {
                        {{88, 0, 136, 15}, "侵入不可", Ink::Light, Look::Shadow},
                        {{88, 16, 136, 31}, "歩行不可", Ink::Light, Look::Shadow},
                        {{88, 32, 136, 47}, "待機不可", Ink::Light, Look::Shadow},
                        {{129, 193, 158, 208}, "Lv.", Ink::Opaque, Look::GradedOutline, Align::Left},
                        {{172, 192, 212, 206}, "あなた", Ink::Light, Look::Flat},
                        {{94, 212, 123, 226}, "圏外", Ink::Opaque, Look::Flat},
                        {{150, 233, 222, 255}, "VS", Ink::Light, Look::Graded, Align::Centre, 0.18f},
                    };
                    Rgba out = redraw_buttons(prep_tex(rt), ws, face, sharp_art);
                    emit(rt, out, 2, "map_window");
                }
            }
        }});

        // Also cover /ui/map.ctpk.lz & /ui/sortie.ctpk.lz if their map_window.tga hash differs
        for (const char *mp : {"/ui/map.ctpk.lz", "/ui/sortie.ctpk.lz"}) {
            std::string sp = mp;
            jobs.push_back({sp, 2, [&, sp] {
                for (const auto &rt : textures_in(rom.read_file(sp))) {
                    std::vector<WordSpec> ws = {
                        {{88, 0, 136, 15}, "侵入不可", Ink::Light, Look::Shadow},
                        {{88, 16, 136, 31}, "歩行不可", Ink::Light, Look::Shadow},
                        {{88, 32, 136, 47}, "待機不可", Ink::Light, Look::Shadow},
                        {{129, 193, 158, 208}, "Lv.", Ink::Opaque, Look::GradedOutline, Align::Left},
                        {{172, 192, 212, 206}, "あなた", Ink::Light, Look::Flat},
                        {{94, 212, 123, 226}, "圏外", Ink::Opaque, Look::Flat},
                        {{150, 233, 222, 255}, "VS", Ink::Light, Look::Graded, Align::Centre, 0.18f},
                    };
                    emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2);
                }
            }});
        }

        // 6. Status Screens & Level-Up Dialog: /ui/status.ctpk.lz [0..2] & /ui/dialog_lvup.ctpk.lz [0]
        jobs.push_back({"status_sheets", 2, [&] {
            for (const auto &rt : textures_in(rom.read_file("/ui/status.ctpk.lz"))) {
                if (rt.name == "condition_window.tga") {
                    std::vector<WordSpec> ws = {
                        {{188, 22, 274, 39}, "勝利条件", Ink::Light, Look::Shadow},
                        {{210, 79, 266, 98}, "ターン", Ink::Dark, Look::Flat},
                        {{180, 201, 204, 216}, "Lv.", Ink::Light, Look::GradedShadow},
                        {{228, 201, 252, 216}, "EX", Ink::Light, Look::GradedShadow},
                        {{180, 219, 204, 234}, "HP", Ink::Light, Look::GradedShadow},
                        {{417, 162, 442, 174}, "MAP", Ink::Dark, Look::Flat},
                        {{417, 201, 442, 213}, "MAP", Ink::Dark, Look::Flat},
                        {{417, 241, 442, 253}, "MAP", Ink::Dark, Look::Flat},
                    };
                    emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2, "condition_window");
                } else if (rt.name == "status_window.tga") {
                    std::vector<WordSpec> ws = {
                        {{70, 42, 100, 58}, "Lv.", Ink::Light, Look::GradedShadow},
                        {{129, 42, 159, 58}, "EXP", Ink::Light, Look::GradedShadow},
                        {{70, 59, 100, 75}, "HP", Ink::Light, Look::GradedShadow},
                        {{191, 4, 222, 21}, "攻撃", Ink::Light, Look::Shadow},
                        {{191, 22, 222, 39}, "命中", Ink::Light, Look::Shadow},
                        {{191, 40, 222, 57}, "必殺", Ink::Light, Look::Shadow},
                        {{191, 58, 222, 75}, "回避", Ink::Light, Look::Shadow},
                        {{4, 80, 35, 97}, "力", Ink::Light, Look::Shadow},
                        {{4, 98, 35, 115}, "魔力", Ink::Light, Look::Shadow},
                        {{4, 116, 35, 133}, "技", Ink::Light, Look::Shadow},
                        {{4, 134, 35, 151}, "速さ", Ink::Light, Look::Shadow},
                        {{4, 152, 35, 169}, "幸運", Ink::Light, Look::Shadow},
                        {{4, 170, 35, 187}, "守備", Ink::Light, Look::Shadow},
                        {{4, 188, 35, 205}, "魔防", Ink::Light, Look::Shadow},
                        {{421, 9, 450, 29}, "詳細", Ink::Light, Look::Flat},
                        {{421, 49, 451, 69}, "詳細", Ink::Light, Look::Shadow},
                        {{421, 89, 450, 109}, "詳細", Ink::Dark, Look::Flat},
                        {{321, 208, 353, 225}, "父親", Ink::Light, Look::Shadow},
                        {{361, 208, 393, 225}, "子供", Ink::Light, Look::Shadow},
                        {{321, 232, 353, 249}, "母親", Ink::Light, Look::Shadow},
                        {{361, 232, 393, 249}, "夫", Ink::Light, Look::Shadow},
                        {{401, 232, 433, 249}, "妻", Ink::Light, Look::Shadow},
                        {{441, 232, 473, 249}, "伴侶", Ink::Light, Look::Shadow},
                    };
                    emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2, "status_window");
                } else if (rt.name == "status_window_simple.tga") {
                    std::vector<WordSpec> ws = {
                        {{70, 42, 100, 58}, "Lv.", Ink::Light, Look::GradedShadow},
                        {{70, 59, 100, 75}, "HP", Ink::Light, Look::GradedShadow},
                        {{192, 4, 242, 21}, "戦闘力", Ink::Light, Look::GradedShadow},
                        {{192, 66, 280, 83}, "弱点", Ink::Light, Look::Shadow},
                        {{192, 105, 280, 122}, "スキル", Ink::Light, Look::Shadow},
                        {{133, 181, 280, 198}, "武器レベル", Ink::Light, Look::Shadow},
                        {{321, 208, 353, 225}, "父親", Ink::Light, Look::Shadow},
                        {{361, 208, 393, 225}, "子供", Ink::Light, Look::Shadow},
                        {{321, 232, 353, 249}, "母親", Ink::Light, Look::Shadow},
                        {{361, 232, 393, 249}, "夫", Ink::Light, Look::Shadow},
                        {{401, 232, 433, 249}, "妻", Ink::Light, Look::Shadow},
                        {{441, 232, 473, 249}, "伴侶", Ink::Light, Look::Shadow},
                    };
                    emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2, "status_window_simple");
                }
            }
            for (const auto &rt : textures_in(rom.read_file("/ui/dialog_lvup.ctpk.lz"))) {
                std::vector<WordSpec> ws = {
                    {{32, 39, 64, 56}, "HP", Ink::Light, Look::GradedShadow},
                    {{32, 59, 64, 76}, "力", Ink::Light, Look::Shadow},
                    {{32, 77, 64, 94}, "魔力", Ink::Light, Look::Shadow},
                    {{32, 95, 64, 112}, "技", Ink::Light, Look::Shadow},
                    {{32, 113, 64, 130}, "速さ", Ink::Light, Look::Shadow},
                    {{32, 131, 64, 148}, "幸運", Ink::Light, Look::Shadow},
                    {{32, 149, 64, 166}, "守備", Ink::Light, Look::Shadow},
                    {{32, 167, 64, 184}, "魔防", Ink::Light, Look::Shadow},
                };
                emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2);
            }
        }});

        // 7. Tutorial, World Map (gmap), Battle Overlay (bs/btl, bs/intro, bs/press)
        jobs.push_back({"tutorial_gmap_battle", 2, [&] {
            for (const auto &rt : textures_in(rom.read_file("/ui/tutorial.ctpk.lz"))) {
                if (rt.name != "tutorial_window.tga") continue;
                std::vector<WordSpec> ws = {
                    {{394, 8, 428, 28}, "閉じる", Ink::Light, Look::Shadow},
                    {{394, 49, 430, 69}, "閉じる", Ink::Dark, Look::Flat},
                    {{394, 88, 428, 108}, "閉じる", Ink::Light, Look::Shadow},
                    {{4, 195, 76, 208}, "閉じる", Ink::Light, Look::Shadow},
                    {{4, 235, 76, 248}, "閉じる", Ink::Dark, Look::Flat},
                    {{4, 183, 76, 195}, "START", Ink::Light, Look::Shadow, Align::Centre, 0, 1, FontKind::Sans},
                    {{4, 224, 76, 236}, "START", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                    {{312, 46, 340, 65}, "L", Ink::Light, Look::Shadow, Align::Centre, 0, 1, FontKind::Sans},
                    {{352, 46, 380, 65}, "R", Ink::Light, Look::Shadow, Align::Centre, 0, 1, FontKind::Sans},
                    {{312, 118, 340, 137}, "L", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                    {{352, 118, 380, 137}, "R", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                    {{312, 190, 340, 209}, "L", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                    {{352, 190, 380, 209}, "R", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                };
                emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2);
            }
            for (const auto &rt : textures_in(rom.read_file("/gmap/gmap.ctpk.lz"))) {
                if (rt.name == "gmap_button.tga") {
                    std::vector<WordSpec> ws = {
                        {{147, 11, 181, 30}, "閉じる", Ink::Dark, Look::Flat},
                        {{186, 21, 221, 34}, "STORY", Ink::Light, Look::Shadow, Align::Centre, 0, 1, FontKind::Sans},
                        {{147, 61, 181, 75}, "SHOP", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                        {{187, 61, 221, 74}, "STORY", Ink::Dark, Look::Flat, Align::Centre, 0, 1, FontKind::Sans},
                        {{66, 91, 101, 110}, "閉じる", Ink::Light, Look::Shadow},
                        {{107, 91, 141, 110}, "閉じる", Ink::Dark, Look::Flat},
                        {{146, 100, 181, 116}, "SHOP", Ink::Light, Look::Shadow, Align::Centre, 0, 1, FontKind::Sans},
                        {{187, 91, 221, 110}, "閉じる", Ink::Dark, Look::Flat},
                    };
                    emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2);
                } else if (rt.name == "icon_spot.tga") {
                    std::vector<WordSpec> ws = {
                        {{156, 349, 181, 362}, "SALE", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{131, 378, 141, 390}, "B", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{146, 374, 175, 394}, "戻る", Ink::Light, Look::Shadow},
                        {{112, 405, 152, 425}, "へ移動", Ink::Light, Look::Shadow},
                        {{169, 405, 200, 425}, "停止", Ink::Light, Look::Shadow},
                        {{21, 442, 31, 454}, "X", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{36, 438, 66, 458}, "編成", Ink::Light, Look::Shadow},
                        {{78, 440, 88, 455}, "R", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                        {{92, 438, 133, 458}, "見渡す", Ink::Light, Look::Shadow},
                        {{144, 440, 165, 455}, "START", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -1.5f},
                        {{169, 438, 216, 458}, "目的地へ", Ink::Light, Look::Shadow},
                        {{139, 489, 151, 501}, "A", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    };
                    emit(rt, redraw_buttons(Rgba::from_texels(rt.texels, rt.w, rt.h), ws, face, faithful_art), 2);
                }
            }
            for (const auto &rt : textures_in(rom.read_file("/bs/btl.tp.lz"))) {
                if (rt.name != "battle_icon.tga") continue;
                std::vector<WordSpec> ws;
                static const char *kDigits[10] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
                for (int d = 0; d < 10; d++)
                    ws.push_back({{d * 24, 0, (d + 1) * 24, 26}, kDigits[d], Ink::Opaque, Look::GradedOutline, Align::Centre, 0.18f, 0.92f});
                static const char *kNoDmg[8] = {"N", "O", "D", "A", "M", "G", "E", "!"};
                for (int c = 0; c < 8; c++)
                    ws.push_back({{c * 16, 32, (c + 1) * 16, 48}, kNoDmg[c], Ink::Opaque, Look::GradedOutline, Align::Centre, 0.18f, 1.0f});
                static const char *kMiss[4] = {"M", "I", "S", "!"};
                for (int c = 0; c < 4; c++)
                    ws.push_back({{c * 16, 48, (c + 1) * 16, 64}, kMiss[c], Ink::Opaque, Look::GradedOutline, Align::Centre, 0.18f, 1.0f});
                ws.push_back({{64, 48, 72, 64}, "+", Ink::Opaque, Look::GradedOutline, Align::Centre, 0.18f, 1.0f, FontKind::Sans});
                ws.push_back({{72, 48, 96, 64}, "10", Ink::Opaque, Look::GradedOutline, Align::Centre, 0.18f, 1.0f, FontKind::Sans});
                ws.push_back({{96, 48, 120, 64}, "15", Ink::Opaque, Look::GradedOutline, Align::Centre, 0.18f, 1.0f, FontKind::Sans});
                ws.push_back({{120, 48, 144, 64}, "20", Ink::Opaque, Look::GradedOutline, Align::Centre, 0.18f, 1.0f, FontKind::Sans});
                ws.push_back({{169, 31, 200, 47}, "命中", Ink::Opaque, Look::GradedOutline, Align::Centre});
                ws.push_back({{225, 31, 256, 47}, "必殺", Ink::Opaque, Look::GradedOutline, Align::Centre});
                ws.push_back({{169, 47, 199, 64}, "回避", Ink::Opaque, Look::GradedOutline, Align::Centre});
                ws.push_back({{200, 47, 256, 64}, "必殺回避", Ink::Opaque, Look::GradedOutline, Align::Centre});
                ws.push_back({{0, 68, 128, 100}, "CRITICAL!", Ink::Opaque, Look::GradedOutline, Align::Left, 0.18f, 1.0f});
                emit(rt, redraw_buttons(prep_tex(rt), ws, face, sharp_art), 2, "battle_icon");
            }
            for (const char *ip : {"/bs/intro.tp.lz", "/jobintro/status.ctpk.lz"}) {
                for (const auto &rt : textures_in(rom.read_file(ip))) {
                    if (rt.name != "profile_window.tga") continue;
                    std::vector<WordSpec> ws = {
                        {{395, 40, 437, 56}, "力", Ink::Light, Look::Flat, Align::Centre},
                        {{330, 70, 368, 89}, "速さ", Ink::Light, Look::Flat, Align::Right},
                        {{463, 70, 500, 88}, "守備", Ink::Light, Look::Flat, Align::Left},
                        {{330, 133, 369, 151}, "魔防", Ink::Light, Look::Flat, Align::Right},
                        {{462, 133, 500, 151}, "技", Ink::Light, Look::Flat, Align::Left},
                        {{395, 169, 437, 188}, "魔力", Ink::Light, Look::Flat, Align::Centre},
                    };
                    emit(rt, redraw_radar(prep_tex(rt), ws, face, sharp_art), 2, "profile_window");
                }
            }
            for (const auto &rt : textures_in(rom.read_file("/bs/press.tp.lz"))) {
                Rgba src = Rgba::from_texels(rt.texels, rt.w, rt.h);
                if (auto out = redraw_words_sheet(src, {{{44, 0, 212, 32}, "PRESS ANY BUTTON"}}, {{0, 0, 47, 32}, {211, 0, 256, 32}}, BannerKind::Plain, 1.0f, 0.96f, face)) {
                    emit(rt, *out, 2, "press_any_button");
                }
            }
        }});

        // 8. Telop Phase / Result / Copyright Banners
        struct TelopSpec { const char *file; size_t idx; const char *text; BannerKind kind; };
        static const TelopSpec kTelops[] = {
            {"/telop/Tlp_PlayerPhase.r.lz", 1, "PLAYER PHASE", BannerKind::Plain},
            {"/telop/Tlp_PlayerPhase.r.lz", 3, "PLAYER PHASE", BannerKind::Glow},
            {"/telop/Tlp_EnemyPhase.r.lz", 1, "ENEMY PHASE", BannerKind::Plain},
            {"/telop/Tlp_EnemyPhase.r.lz", 3, "ENEMY PHASE", BannerKind::Glow},
            {"/telop/Tlp_AllyPhase.r.lz", 1, "ALLY PHASE", BannerKind::Plain},
            {"/telop/Tlp_AllyPhase.r.lz", 3, "ALLY PHASE", BannerKind::Glow},
            {"/telop/Tlp_Classchange.r.lz", 1, "CLASS CHANGE!!", BannerKind::Glow},
            {"/telop/Tlp_Classchange.r.lz", 2, "CLASS CHANGE!!", BannerKind::Plain},
            {"/telop/Tlp_Levelup.r.lz", 1, "LEVEL UP!!", BannerKind::Glow},
            {"/telop/Tlp_Levelup.r.lz", 2, "LEVEL UP!!", BannerKind::Plain},
            {"/telop/Tlp_Mission01.r.lz", 1, "敵将撃破", BannerKind::Glow},
            {"/telop/Tlp_Mission01.r.lz", 2, "勝利条件", BannerKind::Glow},
            {"/telop/Tlp_Mission01.r.lz", 3, "敵将撃破", BannerKind::Plain},
            {"/telop/Tlp_Mission01.r.lz", 4, "勝利条件", BannerKind::Plain},
            {"/telop/Tlp_Mission02.r.lz", 1, "敵全滅", BannerKind::Glow},
            {"/telop/Tlp_Mission02.r.lz", 2, "勝利条件", BannerKind::Glow},
            {"/telop/Tlp_Mission02.r.lz", 3, "敵全滅", BannerKind::Plain},
            {"/telop/Tlp_Mission02.r.lz", 4, "勝利条件", BannerKind::Plain},
            {"/telop/Tlp_YouWin.r.lz", 1, "YOU WIN!", BannerKind::Glow},
            {"/telop/Tlp_YouLose.r.lz", 1, "You Lose...", BannerKind::Stone},
            {"/telop/Tlp_YouLose.r.lz", 2, "You Lose...", BannerKind::Glow},
            {"/telop/Tlp_YouRetire.r.lz", 1, "You Retire", BannerKind::Plain},
            {"/telop/Tlp_Title_02.r.lz", 3, "©2012 Nintendo / INTELLIGENT SYSTEMS", BannerKind::Plain},
        };
        jobs.push_back({"telop_banners", 2, [&] {
            std::unordered_map<std::string, std::vector<RomTex>> cache;
            for (const auto &ts : kTelops) {
                auto &vec = cache[ts.file];
                if (vec.empty()) {
                    vec = textures_in(rom.read_file(ts.file));
                    std::sort(vec.begin(), vec.end(), [](const RomTex &a, const RomTex &b) { return a.offset < b.offset; });
                }
                if (ts.idx >= vec.size()) continue;
                const RomTex &rt = vec[ts.idx];
                Rgba src = Rgba::from_texels(rt.texels, rt.w, rt.h);
                if (auto out = redraw_words_sheet(src, {{{0, 0, (int)rt.w, (int)rt.h}, ts.text}}, {}, ts.kind, 0.5f, 1.0f, face)) {
                    emit(rt, *out, 2);
                }
            }
        }});

        // 9. Class Intro Slanted Titles: /jobintro/jobname.ctpk.lz (49 rows across 4 A4 textures)
        jobs.push_back({"jobname", 2, [&] {
            static const char *kJobNames[49] = {
                "Lord", "Master Lord", "Strategist", "Grandmaster", "Social Knight", "Armor Knight", "Paladin", "Great Knight",
                "General", "Barbarian", "Fighter", "Mercenary", "Archer", "Berserker", "Warrior", "Hero",
                "Bow Knight", "Sniper", "Sword Fighter", "Thief", "Swordmaster", "Assassin", "Trickster", "Pegasus Knight",
                "Falcon Knight", "Dark Pegasus", "Dragon Knight", "Dragonmaster", "Griffon Knight", "Troubadour", "Priest", "Sister",
                "Mage", "Dark Mage", "Valkyria", "Battle Monk", "Battle Sister", "Sage", "Dark Knight", "Sorcerer",
                "Dancer", "Mamkute", "Taguel", "Soldier", "Villager", "Merchant", "Zombie", "Mummy",
                "Overlord"
            };
            auto texs = textures_in(rom.read_file("/jobintro/jobname.ctpk.lz"));
            std::sort(texs.begin(), texs.end(), [](const RomTex &a, const RomTex &b) { return a.offset < b.offset; });
            int idx = 0;
            for (const auto &rt : texs) {
                int rows = std::min(16, (int)rt.h / 32);
                std::vector<std::pair<Box4, std::string>> wlist;
                for (int r = 0; r < rows && idx < 49; r++, idx++) {
                    wlist.push_back({{0, r * 32, (int)rt.w, (r + 1) * 32}, kJobNames[idx]});
                }
                Rgba src = Rgba::from_texels(rt.texels, rt.w, rt.h);
                if (auto out = redraw_words_sheet(src, wlist, {}, BannerKind::Bare, 0.5f, 1.0f, face, FontKind::SlantedLatin, 0.20f)) {
                    emit(rt, *out, 2);
                }
            }
        }});

        // 10. All 101 Chapter Title Cards: /chapter/title/*.ctpk.lz + /m/GameData.bin.lz
        for (const auto &[vpath, _] : rom.files) {
            if (vpath.rfind("/chapter/title/", 0) != 0 || vpath.find(".ctpk.lz") == std::string::npos) continue;
            std::string stem = std::filesystem::path(vpath).filename().string();
            stem = stem.substr(0, stem.size() - 8); // strip .ctpk.lz
            std::vector<std::string> lines;
            auto it_t = msgs.find("MCID_" + stem + "_T");
            auto it_n = msgs.find("MCID_" + stem);
            if (it_t != msgs.end() && !it_t->second.empty()) lines.push_back(it_t->second);
            if (it_n != msgs.end() && !it_n->second.empty()) lines.push_back(it_n->second);
            if (lines.empty()) continue;
            std::string sp = vpath;
            jobs.push_back({sp, 2, [&, sp, lines, stem] {
                for (const auto &rt : textures_in(rom.read_file(sp))) {
                    Rgba src = prep_tex(rt);
                    if (auto out = redraw_chapter_title(src, lines, face)) {
                        emit(rt, *out, 2, stem == "001" ? "chapter_001" : "");
                    }
                }
            }});
        }

        // 11. Dialogue & Prompt Button Icons: /systems/icon.ctpk.lz (A_button.tga, belong.tga) & /ui/ボタン表示.ctpk.lz
        jobs.push_back({"button_prompts", 2, [&] {
            for (const auto &rt : textures_in(rom.read_file("/systems/icon.ctpk.lz"))) {
                if (rt.name == "A_button.tga") {
                    // Render 4 true anti-aliased 4x vector circular bronze buttons + crisp "A" for the 4 pulse frames
                    Rgba orig = Rgba::from_texels(rt.texels, rt.w, rt.h);
                    Rgba out(rt.w * SCALE, rt.h * SCALE);
                    auto glyph = face.render_line("A", FontKind::Sans, 0.0f, 0.0f, -2.0f);
                    struct Cell { float cx, cy, rad; F3 top_c, bot_c, txt_c; };
                    Cell cells[4] = {
                        {7.5f, 7.0f, 6.8f, {0.62f, 0.48f, 0.33f}, {0.26f, 0.20f, 0.18f}, {1.00f, 0.96f, 0.86f}},
                        {23.5f, 7.5f, 6.5f, {0.58f, 0.45f, 0.31f}, {0.25f, 0.19f, 0.17f}, {0.90f, 0.86f, 0.74f}},
                        {7.5f, 24.0f, 6.5f, {0.30f, 0.23f, 0.20f}, {0.54f, 0.41f, 0.28f}, {0.86f, 0.81f, 0.68f}},
                        {23.5f, 23.5f, 6.5f, {0.58f, 0.45f, 0.31f}, {0.25f, 0.19f, 0.17f}, {0.90f, 0.86f, 0.74f}},
                    };
                    (void)orig;
                    for (int ci = 0; ci < 4; ci++) {
                        const Cell &c = cells[ci];
                        float cx4 = c.cx * SCALE, cy4 = c.cy * SCALE, r4 = c.rad * SCALE;
                        int x0 = (ci & 1) * 16 * SCALE, y0 = (ci >> 1) * 16 * SCALE;
                        for (int y = y0; y < y0 + 16 * SCALE; y++) {
                            for (int x = x0; x < x0 + 16 * SCALE; x++) {
                                float dx = (x + 0.5f) - cx4, dy = (y + 0.5f) - cy4;
                                float dist = std::sqrt(dx * dx + dy * dy);
                                float cov = std::clamp(r4 + 0.5f - dist, 0.0f, 1.0f);
                                if (cov <= 0.0f) continue;
                                float rim_t = std::clamp((dist - (r4 - 3.2f)) / 3.2f, 0.0f, 1.0f);
                                float gt = std::clamp((dy / r4) * 0.5f + 0.5f, 0.0f, 1.0f);
                                F3 fill = {c.top_c.r * (1 - gt) + c.bot_c.r * gt,
                                           c.top_c.g * (1 - gt) + c.bot_c.g * gt,
                                           c.top_c.b * (1 - gt) + c.bot_c.b * gt};
                                F3 rim = {0.13f, 0.10f, 0.08f};
                                out.v[(size_t)y * out.w + x] = {
                                    fill.r * (1 - rim_t * 0.85f) + rim.r * (rim_t * 0.85f),
                                    fill.g * (1 - rim_t * 0.85f) + rim.g * (rim_t * 0.85f),
                                    fill.b * (1 - rim_t * 0.85f) + rim.b * (rim_t * 0.85f),
                                    cov};
                            }
                        }
                        if (glyph) {
                            int gh = (ci == 0) ? 34 : 32;
                            int gw = std::max(1, (int)std::lround((float)glyph->w * gh / glyph->h));
                            Plane a4 = resize_plane(*glyph, gw, gh, Resample::Lanczos);
                            int gx = (int)std::lround(cx4 - gw * 0.5f);
                            int gy = (int)std::lround(cy4 - gh * 0.5f);
                            Plane sh(gw + 8, gh + 8);
                            sh.paste(a4, 4, 4);
                            sh = gaussian(sh, 1.0f);
                            blend_over(out, sh, gx - 2, gy - 2, [&](int) { return F3{0.10f, 0.07f, 0.05f}; });
                            blend_over(out, a4, gx, gy, [&](int) { return c.txt_c; });
                        }
                    }
                    emit(rt, out, 2, "a_button");
                } else if (rt.name == "belong.tga" || rt.name == "talk_cursor.tga") {
                    emit(rt, sharp_art(prep_tex(rt)), 1);
                }
            }
            for (const auto &rt : textures_in(rom.read_file("/ui/ボタン表示.ctpk.lz"))) {
                std::vector<WordSpec> ws = {
                    {{18, 2, 29, 14}, "A", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    {{34, 2, 45, 14}, "B", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    {{50, 2, 61, 14}, "X", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    {{66, 2, 77, 14}, "Y", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    {{83, 3, 101, 13}, "R", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    {{107, 3, 125, 13}, "L", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -2.0f},
                    {{3, 20, 36, 30}, "START", Ink::Light, Look::Flat, Align::Centre, 0, 1, FontKind::Sans, -1.5f},
                };
                Rgba out = redraw_buttons(prep_tex(rt), ws, face, sharp_art);
                redraw_round_buttons(out, Rgba::from_texels(rt.texels, rt.w, rt.h),
                                     {{23.5f, 7.5f, 7.5f, "A"}, {39.5f, 7.5f, 7.5f, "B"}, {55.5f, 7.5f, 7.5f, "X"}, {71.5f, 7.5f, 7.5f, "Y"}}, face);
                emit(rt, out, 2, "button_sheet");
            }
        }});

        // 11b. Header button hints (A 決定 / B 戻る) and the bottom button legend: /ui/edge.ctpk.lz [1] system_window.tga.
        //      A different copy from /ui/system.ctpk.lz's; its 1x circles used to get only the generic 4x chrome pass.
        jobs.push_back({"edge_system_window", 2, [&] {
            for (const auto &rt : textures_in(rom.read_file("/ui/edge.ctpk.lz"))) {
                if (rt.name != "system_window.tga") continue;
                Rgba out = sharp_art(prep_tex(rt));
                redraw_round_buttons(out, Rgba::from_texels(rt.texels, rt.w, rt.h),
                                     {{143.5f, 7.5f, 7.5f, "A"}, {159.5f, 7.5f, 7.5f, "B"}, {175.5f, 7.5f, 7.5f, "X"}, {191.5f, 7.5f, 7.5f, "Y"},
                                      {164, 500, 10, "A"}, {188, 500, 10, "B"}, {212, 500, 10, "X"}, {236, 500, 10, "Y"}}, face);
                emit(rt, out, 2, "edge_system_window");
            }
        }});

        // 12. Clean 4x Deblocked UI Chrome Sheets (parchment windows, dialogue boxes, battle camera buttons, cursors, title logo)
        static const char *kChromePacks[] = {
            "/ui/filemenu.ctpk.lz",
            "/ui/system.ctpk.lz",
            "/ui/resident/dialog_L.ctpk",
            "/ui/resident/dialog_LL.ctpk",
            "/ui/resident/dialog_M.ctpk",
            "/ui/resident/dialog_S.ctpk",
            "/ui/resident/dialog_SS.ctpk",
            "/ui/resident/dialog_shop.ctpk",
            "/ui/dialog_dual.ctpk.lz",
            "/ui/btl_btns.ctpk.lz",
            "/ui/attackfirst_dual.ctpk.lz",
            "/ui/window_only.ctpk.lz",
            "/ui/edge.ctpk.lz",
            "/ui/unitEdit.ctpk.lz",
            "/ui/tutorial.ctpk.lz",
            "/ui/title.ctpk.lz",
            "/telop/Tlp_Title_01.r.lz",
        };
        for (const char *cp : kChromePacks) {
            std::string sp = cp;
            jobs.push_back({sp + ":chrome", 1, [&, sp] {
                for (const auto &rt : textures_in(rom.read_file(sp))) {
                    // For Tlp_Title_01, only upscale the main 512x512 RGBA4 logo texture (0x6200)
                    if (sp == "/telop/Tlp_Title_01.r.lz" && rt.offset != 0x6200) continue;
                    // Skip flat 64x64 A8 gradations
                    if (rt.fmt == 8 && rt.w <= 64 && rt.h <= 64) continue;
                    Rgba out = sharp_art(prep_tex(rt));
                    emit(rt, out, 1);
                }
            }});
        }

        // Run redrawn jobs (priority 2) first, then chrome jobs (priority 1), across worker threads!
        std::sort(jobs.begin(), jobs.end(), [](const Job &a, const Job &b) { return a.priority > b.priority; });

        auto run_tier = [&](int prio) {
            std::vector<size_t> idxs;
            for (size_t i = 0; i < jobs.size(); i++) if (jobs[i].priority == prio) idxs.push_back(i);
            std::atomic<size_t> next{0};
            unsigned nthreads = std::clamp(std::thread::hardware_concurrency(), 2u, 10u);
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < nthreads; t++) {
                pool.emplace_back([&] {
                    @autoreleasepool {
                        for (;;) {
                            size_t k = next.fetch_add(1);
                            if (k >= idxs.size()) break;
                            jobs[idxs[k]].run();
                        }
                    }
                });
            }
            for (auto &th : pool) th.join();
        };

        run_tier(2);
        run_tier(1);

        printf("Done! Generated %d vector-redrawn HD UI/banner/chapter sheets + %d clean 4x UI chrome sheets in %s\n",
               n_redrawn.load(), n_chrome.load(), out_dir.c_str());
        return 0;
    }
}
