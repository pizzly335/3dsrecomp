// Generates 4x CoreText vector-rendered HD font texture replacements (.hdtex)
// for Fire Emblem: Awakening (Kakusei, 0004000000072000) from data/awakening/romfs.bin.
//
// Usage:
//   clang++ -O3 -std=c++20 -x objective-c++ tools/gen_hdfonts.mm \
//     -framework CoreText -framework CoreGraphics -framework ImageIO -framework Foundation \
//     -lcompression -o /tmp/gen_hdfonts
//   /tmp/gen_hdfonts data/awakening/romfs.bin data/awakening/hdtextures

#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <compression.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using s8 = int8_t;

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
static u64 rd64(const u8 *p) { u64 v; memcpy(&v, p, 8); return v; }

static std::vector<u8> lz_unpack(const std::vector<u8> &raw) {
    if (raw.size() < 8) return raw;
    size_t off = 0;
    if (raw[0] == 0x13) off = 4;
    const u8 *src = raw.data() + off;
    size_t n = raw.size() - off;
    u8 kind = src[0];
    if (kind != 0x10 && kind != 0x11) return raw;
    size_t len = src[1] | (size_t(src[2]) << 8) | (size_t(src[3]) << 16);
    size_t at = 4;
    if (len == 0) {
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
            if (at >= n) break;
            u32 b0 = src[at];
            size_t count = 0, disp = 0;
            if (kind == 0x10) {
                count = (b0 >> 4) + 3;
                disp = ((b0 & 0xF) << 8 | src[at + 1]) + 1;
                at += 2;
            } else {
                u32 top = b0 >> 4;
                if (top == 0) {
                    u32 b1 = src[at + 1], b2 = src[at + 2];
                    count = ((b0 & 0xF) << 4 | (b1 >> 4)) + 0x11;
                    disp = ((b1 & 0xF) << 8 | b2) + 1;
                    at += 3;
                } else if (top == 1) {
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
            for (size_t k = 0; k < count && out.size() < len; k++) out.push_back(out[out.size() - disp]);
        }
    }
    return out;
}

static inline u32 morton8(u32 x, u32 y) {
    static constexpr u8 xl[8] = {0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15};
    static constexpr u8 yl[8] = {0x00, 0x02, 0x08, 0x0a, 0x20, 0x22, 0x28, 0x2a};
    return xl[x & 7] + yl[y & 7];
}

// Decodes PICA200 A4 sheet in memory order (y=0 is top of glyph sheet).
static std::vector<u8> decode_a4_topdown(const u8 *src, u32 w, u32 h) {
    std::vector<u8> img((size_t)w * h, 0);
    const u32 tw = w / 8, th = h / 8;
    for (u32 ty = 0; ty < th; ty++) {
        for (u32 tx = 0; tx < tw; tx++) {
            const u8 *tile = src + (ty * tw + tx) * 32;
            for (u32 y = 0; y < 8; y++) {
                u8 *row = img.data() + (ty * 8 + y) * w + tx * 8;
                for (u32 x = 0; x < 8; x++) {
                    u32 m = morton8(x, y);
                    u32 nib = (m & 1) ? (tile[m / 2] >> 4) : (tile[m / 2] & 15);
                    row[x] = (u8)(nib * 17);
                }
            }
        }
    }
    return img;
}

struct RomfsFile {
    std::string path;
    u64 offset;
    u64 size;
};

static std::vector<RomfsFile> list_romfs_fonts(FILE *f) {
    u8 hdr[0x28];
    fseek(f, 0, SEEK_SET);
    fread(hdr, 1, 0x28, f);
    u32 dir_meta_off = rd32(hdr + 12), dir_meta_len = rd32(hdr + 16);
    u32 file_meta_off = rd32(hdr + 28), file_meta_len = rd32(hdr + 32);
    u32 data_off = rd32(hdr + 36);

    std::vector<u8> dir_meta(dir_meta_len), file_meta(file_meta_len);
    fseek(f, dir_meta_off, SEEK_SET);
    fread(dir_meta.data(), 1, dir_meta_len, f);
    fseek(f, file_meta_off, SEEK_SET);
    fread(file_meta.data(), 1, file_meta_len, f);

    std::vector<RomfsFile> out;
    auto utf16_to_utf8 = [](const u8 *p, u32 bytes) -> std::string {
        NSString *s = [[NSString alloc] initWithBytes:p length:bytes encoding:NSUTF16LittleEndianStringEncoding];
        return s ? std::string(s.UTF8String) : std::string();
    };
    auto walk = [&](auto &self, u32 off, const std::string &prefix) -> u32 {
        u32 sibling = rd32(dir_meta.data() + off + 4);
        u32 child = rd32(dir_meta.data() + off + 8);
        u32 fchild = rd32(dir_meta.data() + off + 12);
        u32 nlen = rd32(dir_meta.data() + off + 20);
        std::string name = utf16_to_utf8(dir_meta.data() + off + 24, nlen);
        std::string cur = name.empty() ? prefix : (prefix + "/" + name);
        for (u32 foff = fchild; foff != 0xFFFFFFFF;) {
            u32 fsib = rd32(file_meta.data() + foff + 4);
            u64 fdata_off = rd64(file_meta.data() + foff + 8);
            u64 fdata_len = rd64(file_meta.data() + foff + 16);
            u32 fnlen = rd32(file_meta.data() + foff + 28);
            std::string fname = utf16_to_utf8(file_meta.data() + foff + 32, fnlen);
            std::string fpath = cur + "/" + fname;
            if (fpath.rfind("/fonts/", 0) == 0 && fname.find(".bfnt.lz") != std::string::npos) {
                out.push_back({fpath, data_off + fdata_off, fdata_len});
            }
            foff = fsib;
        }
        for (u32 coff = child; coff != 0xFFFFFFFF;) coff = self(self, coff, cur);
        return sibling;
    };
    walk(walk, 0, "");
    return out;
}

struct GlyphEntry {
    u16 code, sheet, x, y;
    u8 w, h;
    s8 left, top, adv;
};

struct FontStyle {
    NSString *primary;
    NSString *cjkFallback;
    CGFloat pxSize;
    CGFloat strokeWidth;  // negative = fill + stroke in CoreText
    CGFloat baseAdjust;   // 4x pixel adjustment added to top*4 for baseline from cell top
    CGFloat gamma;        // < 1.0 slightly firms up antialiased alpha edges
};

// Binary format for fast runtime loading in metal.mm:
//   magic[4] = "HDTX"
//   u32 version = 1
//   u32 base_w, base_h, fmt, scale (4), levels (3), channels (1 = A8Unorm, 4 = RGBA8Unorm)
//   u32 raw_bytes, comp_bytes (COMPRESSION_LZFSE)
//   followed by LZFSE-compressed concatenated mipmap levels (level 0: 4x, level 1: 2x, level 2: 1x)
struct HdTexHeader {
    char magic[4];
    u32 version;
    u32 base_w, base_h, fmt, scale, levels, channels;
    u32 raw_bytes, comp_bytes;
};

static void save_png_gray(const std::string &path, u32 w, u32 h, const u8 *data) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, data, (size_t)w * h, nullptr);
    CGImageRef img = CGImageCreate(w, h, 8, 8, w, cs, kCGBitmapByteOrderDefault, prov, nullptr, false, kCGRenderingIntentDefault);
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
    if (dst) {
        CGImageDestinationAddImage(dst, img, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    CGImageRelease(img);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
}

// Smoothly upscales a 1x bitmap glyph (used only for box-drawing U+2500..U+257F or missing rare symbols)
static void upscale_bitmap_glyph(const u8 *srcSheet, u32 sw, const GlyphEntry &g, u8 *dstSheet, u32 dw, u32 scale) {
    const u32 gw4 = g.w * scale, gh4 = g.h * scale;
    auto sample = [&](int x, int y) -> float {
        x = std::clamp(x, 0, (int)g.w - 1);
        y = std::clamp(y, 0, (int)g.h - 1);
        return srcSheet[(g.y + y) * sw + (g.x + x)] / 255.0f;
    };
    const bool box_draw = (g.code >= 0x2500 && g.code <= 0x257F);
    for (u32 y4 = 0; y4 < gh4; y4++) {
        for (u32 x4 = 0; x4 < gw4; x4++) {
            float v = 0.0f;
            if (box_draw) {
                // Crisp nearest-with-aa for rectilinear box-drawing lines so corners join seamlessly
                v = sample(x4 / scale, y4 / scale);
            } else {
                float fx = (x4 + 0.5f) / scale - 0.5f;
                float fy = (y4 + 0.5f) / scale - 0.5f;
                int ix = (int)std::floor(fx), iy = (int)std::floor(fy);
                float tx = fx - ix, ty = fy - iy;
                float a00 = sample(ix, iy), a10 = sample(ix + 1, iy);
                float a01 = sample(ix, iy + 1), a11 = sample(ix + 1, iy + 1);
                float b = (a00 * (1 - tx) + a10 * tx) * (1 - ty) + (a01 * (1 - tx) + a11 * tx) * ty;
                // Smoothstep contour sharpening around 0.45
                float t = std::clamp((b - 0.30f) / 0.35f, 0.0f, 1.0f);
                v = t * t * (3.0f - 2.0f * t);
            }
            dstSheet[(g.y * scale + y4) * dw + (g.x * scale + x4)] = (u8)std::lround(v * 255.0f);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <romfs.bin> <out_hdtextures_dir> [preview_dir]\n", argv[0]);
        return 1;
    }
    const std::string romfs_path = argv[1];
    const std::string out_dir = argv[2];
    const std::string preview_dir = argc >= 4 ? argv[3] : "";
    std::filesystem::create_directories(out_dir);
    if (!preview_dir.empty()) std::filesystem::create_directories(preview_dir);

    FILE *rf = fopen(romfs_path.c_str(), "rb");
    if (!rf) {
        fprintf(stderr, "Cannot open %s\n", romfs_path.c_str());
        return 1;
    }

    @autoreleasepool {
        auto font_files = list_romfs_fonts(rf);
        printf("Found %zu BFNT font archives in RomFS\n", font_files.size());

        constexpr u32 SCALE = 4;
        constexpr int PAD_W = 192, PAD_H = 192;
        constexpr int ORIGIN_X = 48, ORIGIN_Y = 48; // top-down scratch pad reference

        CGColorSpaceRef grayCS = CGColorSpaceCreateDeviceGray();
        std::vector<u8> scratch(PAD_W * PAD_H, 0);
        CGContextRef padCtx = CGBitmapContextCreate(scratch.data(), PAD_W, PAD_H, 8, PAD_W, grayCS, kCGImageAlphaNone);
        CGContextSetAllowsAntialiasing(padCtx, true);
        CGContextSetShouldAntialias(padCtx, true);
        CGContextSetAllowsFontSmoothing(padCtx, false);
        CGContextSetShouldSmoothFonts(padCtx, false);
        CGContextSetAllowsFontSubpixelPositioning(padCtx, true);
        CGContextSetShouldSubpixelPositionFonts(padCtx, true);

        CGColorRef whiteCol = CGColorGetConstantColor(kCGColorWhite);

        for (const auto &ff : font_files) {
            std::string stem = std::filesystem::path(ff.path).filename().string();
            stem = stem.substr(0, stem.find('.'));

            FontStyle style;
            if (stem == "System") {
                // Semi-bold Mincho matching Intelligent Systems' Japanese Kakusei typography
                style = {@"HiraMinProN-W6", @"HiraMinProN-W6", 51.0, -1.6, -1.5, 0.86};
            } else if (stem == "UI_L") {
                style = {@"HelveticaNeue-CondensedBold", @"HiraginoSans-W8", 68.0, -0.8, -1.0, 0.85};
            } else if (stem == "UI_M") {
                style = {@"HelveticaNeue-CondensedBold", @"HiraginoSans-W8", 38.0, -1.0, -0.5, 0.85};
            } else if (stem == "UI_S") {
                style = {@"HelveticaNeue-CondensedBold", @"HiraginoSans-W8", 31.0, -1.0, -0.5, 0.85};
            } else {
                // Debug
                style = {@"HiraginoSans-W6", @"HiraginoSans-W6", 38.0, -0.6, -1.0, 0.88};
            }

            std::vector<u8> comp(ff.size);
            fseek(rf, (long)ff.offset, SEEK_SET);
            fread(comp.data(), 1, ff.size, rf);
            std::vector<u8> dec = lz_unpack(comp);
            if (dec.size() < 0x30) continue;

            const u32 w = rd16(dec.data() + 0x10), h = rd16(dec.data() + 0x12);
            const u32 count = rd16(dec.data() + 0x22);
            const u32 sheets_at = rd32(dec.data() + 0x24);
            const u32 sheet_bytes = w * h / 2;
            const u32 num_sheets = (u32)((dec.size() - sheets_at) / sheet_bytes);

            std::vector<GlyphEntry> glyphs(count);
            for (u32 i = 0; i < count; i++) {
                const u8 *e = dec.data() + 0x30 + i * 16;
                glyphs[i] = {rd16(e), rd16(e + 2), rd16(e + 4), rd16(e + 6),
                             e[8], e[9], (s8)e[10], (s8)e[11], (s8)e[12]};
            }

            CTFontRef primaryFont = CTFontCreateWithName((__bridge CFStringRef)style.primary, style.pxSize, nullptr);
            CTFontRef cjkFont = CTFontCreateWithName((__bridge CFStringRef)style.cjkFallback, style.pxSize, nullptr);

            std::vector<std::vector<u8>> orig_sheets(num_sheets);
            std::vector<std::vector<u8>> hd_sheets(num_sheets);
            std::vector<u64> sheet_hashes(num_sheets);
            const u32 W4 = w * SCALE, H4 = h * SCALE;

            for (u32 s = 0; s < num_sheets; s++) {
                const u8 *raw_s = dec.data() + sheets_at + s * sheet_bytes;
                sheet_hashes[s] = hash_bytes(raw_s, sheet_bytes);
                orig_sheets[s] = decode_a4_topdown(raw_s, w, h);
                hd_sheets[s].assign((size_t)W4 * H4, 0);
            }

            u32 n_vector = 0, n_fallback = 0, n_box = 0, n_blank = 0;

            for (const GlyphEntry &g : glyphs) {
                if (g.sheet >= num_sheets || g.w == 0 || g.h == 0) continue;
                const std::vector<u8> &orig = orig_sheets[g.sheet];
                std::vector<u8> &hd = hd_sheets[g.sheet];

                // Measure original 1x ink bounds inside (g.x, g.y, g.w, g.h)
                int ox0 = g.w, oy0 = g.h, ox1 = -1, oy1 = -1;
                double sum_x = 0, sum_y = 0, sum_w = 0;
                for (int yy = 0; yy < g.h; yy++) {
                    for (int xx = 0; xx < g.w; xx++) {
                        u8 a = orig[(g.y + yy) * w + (g.x + xx)];
                        if (a >= 16) {
                            ox0 = std::min(ox0, xx);
                            oy0 = std::min(oy0, yy);
                            ox1 = std::max(ox1, xx + 1);
                            oy1 = std::max(oy1, yy + 1);
                            sum_x += (xx + 0.5) * a;
                            sum_y += (yy + 0.5) * a;
                            sum_w += a;
                        }
                    }
                }
                if (ox1 < 0 || g.code == 0x20 || g.code == 0x3000) {
                    n_blank++;
                    continue;
                }

                // Rectilinear box-drawing characters (U+2500..U+257F) must touch cell boundaries cleanly
                if (g.code >= 0x2500 && g.code <= 0x257F) {
                    upscale_bitmap_glyph(orig.data(), w, g, hd.data(), W4, SCALE);
                    n_box++;
                    continue;
                }

                UniChar uc = g.code;
                NSString *chStr = [NSString stringWithCharacters:&uc length:1];
                CGGlyph cg = 0;
                CTFontRef useFont = nullptr;
                if (CTFontGetGlyphsForCharacters(primaryFont, &uc, &cg, 1) && cg != 0) {
                    useFont = (CTFontRef)CFRetain(primaryFont);
                } else if (CTFontGetGlyphsForCharacters(cjkFont, &uc, &cg, 1) && cg != 0) {
                    useFont = (CTFontRef)CFRetain(cjkFont);
                    n_fallback++;
                } else {
                    CTFontRef fb = CTFontCreateForString(cjkFont, (__bridge CFStringRef)chStr, CFRangeMake(0, 1));
                    if (fb && CTFontGetGlyphsForCharacters(fb, &uc, &cg, 1) && cg != 0) {
                        useFont = fb;
                        n_fallback++;
                    } else {
                        if (fb) CFRelease(fb);
                    }
                }

                if (!useFont) {
                    upscale_bitmap_glyph(orig.data(), w, g, hd.data(), W4, SCALE);
                    continue;
                }

                // Clear scratch pad
                memset(scratch.data(), 0, scratch.size());

                // Measure CoreText typographic advance & optical bounds
                CGRect bbox = CTFontGetBoundingRectsForGlyphs(useFont, kCTFontOrientationHorizontal, &cg, nullptr, 1);
                double adv = CTFontGetAdvancesForGlyphs(useFont, kCTFontOrientationHorizontal, &cg, nullptr, 1);

                const int gw4 = g.w * SCALE;
                const int gh4 = g.h * SCALE;

                // Determine horizontal & vertical scale if glyph ink would exceed the 4x cell
                double avail_w = std::max(4.0, (double)gw4 - 2.0);
                double avail_h = std::max(4.0, (double)gh4 - 2.0);
                double sx = bbox.size.width > avail_w ? (avail_w / bbox.size.width) : 1.0;
                double sy = bbox.size.height > avail_h ? (avail_h / bbox.size.height) : 1.0;
                double s_uni = std::min(sx, sy);
                // Kana: as wide as the original's ink (the vector face's kana are narrower than the game's, which left
                // gaps inside words such as ファル コンナイト); at most 30% wider, never past the cell
                double s_x = 1.0;
                if ((g.code >= 0x3041 && g.code <= 0x30FA) && bbox.size.width > 0) {
                    const double want = (ox1 - ox0) * SCALE * 0.94, have = bbox.size.width * s_uni;
                    if (have < want) s_x = std::min({want / have, 1.3, avail_w / have});
                    s_x = std::max(s_x, 1.0);
                }

                // Target horizontal ink center matches original 1x glyph's ink centroid (preserves exact JP punctuation,
                // brackets 「」, proportional Latin, and monospaced digit alignment!)
                double orig_cx4 = (sum_w > 0) ? (sum_x / sum_w) * SCALE : (gw4 * 0.5);
                double ct_ink_cx = (bbox.origin.x + bbox.size.width * 0.5) * s_uni * s_x;
                double pen_x_in_cell = orig_cx4 - ct_ink_cx;

                // Target baseline from top of cell: g.top * SCALE + style.baseAdjust
                double base_from_top = g.top * SCALE + style.baseAdjust;

                // In CGBitmapContext, y=0 is at the bottom of the scratch pad!
                // Let cell top map to CG y = (PAD_H - ORIGIN_Y), so cell [0..gh4] maps to CG y [(PAD_H - ORIGIN_Y - gh4) .. (PAD_H - ORIGIN_Y)].
                double cell_top_cg = PAD_H - ORIGIN_Y;
                double pen_x_cg = ORIGIN_X + pen_x_in_cell;
                double pen_y_cg = cell_top_cg - base_from_top;

                NSDictionary *attrs = @{
                    (id)kCTFontAttributeName : (__bridge id)useFont,
                    (id)kCTForegroundColorAttributeName : (__bridge id)whiteCol,
                    (id)kCTStrokeColorAttributeName : (__bridge id)whiteCol,
                    (id)kCTStrokeWidthAttributeName : @(style.strokeWidth),
                };
                NSAttributedString *as = [[NSAttributedString alloc] initWithString:chStr attributes:attrs];
                CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);

                CGContextSaveGState(padCtx);
                CGContextTranslateCTM(padCtx, pen_x_cg, pen_y_cg);
                if (s_uni < 0.999 || s_x > 1.001) CGContextScaleCTM(padCtx, s_uni * s_x, s_uni);
                CGContextSetTextPosition(padCtx, 0, 0);
                CTLineDraw(line, padCtx);
                CGContextRestoreGState(padCtx);

                CFRelease(line);
                CFRelease(useFont);
                (void)adv;

                // Note: CGBitmapContext row 0 in memory (`scratch[0 .. PAD_W-1]`) IS the TOP row of the bitmap
                // (CG's y-up origin is at row PAD_H - 1)! So `cell_top` in `scratch` row index is `ORIGIN_Y`!
                int vx0 = PAD_W, vy0 = PAD_H, vx1 = -1, vy1 = -1;
                for (int py = 0; py < PAD_H; py++) {
                    for (int px = 0; px < PAD_W; px++) {
                        if (scratch[py * PAD_W + px] > 4) {
                            vx0 = std::min(vx0, px);
                            vy0 = std::min(vy0, py);
                            vx1 = std::max(vx1, px + 1);
                            vy1 = std::max(vy1, py + 1);
                        }
                    }
                }
                if (vx1 < 0) {
                    upscale_bitmap_glyph(orig.data(), w, g, hd.data(), W4, SCALE);
                    continue;
                }
                int centroid_dx = 0;

                // Cell bounds in scratch top-down coordinates:
                // X: [ORIGIN_X .. ORIGIN_X + gw4), Y: [ORIGIN_Y .. ORIGIN_Y + gh4)
                // Nudge ONLY if ink spilled outside [ORIGIN_X + 1 .. ORIGIN_X + gw4 - 1] or [ORIGIN_Y + 1 .. ORIGIN_Y + gh4 - 1]
                // (e.g. tightly-cropped punctuation like 。, 、, ー), keeping normal Kanji/Kana/Latin on exact baseline!
                int min_x = ORIGIN_X + (gw4 >= 6 ? 1 : 0);
                int max_x = ORIGIN_X + gw4 - (gw4 >= 6 ? 1 : 0);
                int min_y = ORIGIN_Y + (gh4 >= 6 ? 1 : 0);
                int max_y = ORIGIN_Y + gh4 - (gh4 >= 6 ? 1 : 0);

                // Horizontal placement: the rendered glyph's ink centroid on the original's (both weighted the same
                // way; matching CoreText's box centre to the original's ink centroid shifted lopsided kana such as
                // コ and ル by up to a pixel, which read as gaps inside words)
                {
                    double rs = 0, rw = 0;
                    for (int py = vy0; py < vy1; py++)
                        for (int px = vx0; px < vx1; px++) {
                            const u8 a = scratch[py * PAD_W + px];
                            if (a >= 16 * SCALE / 4) { rs += (px + 0.5) * a; rw += a; }
                        }
                    if (rw > 0 && sum_w > 0) {
                        const int dx = (int)std::lround(ORIGIN_X + orig_cx4 - rs / rw);
                        vx0 += dx; vx1 += dx;
                        centroid_dx = dx;
                    }
                }
                int shift_x = 0, shift_y = 0;
                if (vx1 - vx0 <= max_x - min_x) {
                    if (vx0 < min_x) shift_x = min_x - vx0;
                    else if (vx1 > max_x) shift_x = max_x - vx1;
                } else {
                    shift_x = (ORIGIN_X + gw4 / 2) - (vx0 + vx1) / 2;
                }
                if (vy1 - vy0 <= max_y - min_y) {
                    if (vy0 < min_y) shift_y = min_y - vy0;
                    else if (vy1 > max_y) shift_y = max_y - vy1;
                } else {
                    shift_y = (ORIGIN_Y + gh4 / 2) - (vy0 + vy1) / 2;
                }

                for (int cy = 0; cy < gh4; cy++) {
                    int sy_pad = ORIGIN_Y + cy - shift_y;
                    if (sy_pad < 0 || sy_pad >= PAD_H) continue;
                    for (int cx = 0; cx < gw4; cx++) {
                        int sx_pad = ORIGIN_X + cx - shift_x - centroid_dx;
                        if (sx_pad < 0 || sx_pad >= PAD_W) continue;
                        u8 raw_a = scratch[sy_pad * PAD_W + sx_pad];
                        if (!raw_a) continue;
                        float nf = std::pow(raw_a / 255.0f, (float)style.gamma);
                        u8 out_a = (u8)std::clamp((int)std::lround(nf * 255.0f), 0, 255);
                        u8 &dst_px = hd[(g.y * SCALE + cy) * W4 + (g.x * SCALE + cx)];
                        if (out_a > dst_px) dst_px = out_a;
                    }
                }
                n_vector++;
            }

            CFRelease(primaryFont);
            CFRelease(cjkFont);

            // Export optional visual preview crop of sheet 0 before Y-flip
            if (!preview_dir.empty() && !hd_sheets.empty()) {
                u32 pw = std::min(W4, 1200u), ph = std::min(H4, 900u);
                std::vector<u8> crop((size_t)pw * ph);
                for (u32 yy = 0; yy < ph; yy++) memcpy(&crop[(size_t)yy * pw], &hd_sheets[0][(size_t)yy * W4], pw);
                save_png_gray(preview_dir + "/" + stem + "_hd_crop.png", pw, ph, crop.data());
            }

            // Flip Y (matching texture_decode in runtime/gpu/texture.cpp:112), generate 3 mip levels (4x, 2x, 1x),
            // compress with LZFSE, and write .hdtex
            for (u32 s = 0; s < num_sheets; s++) {
                std::vector<u8> lv0((size_t)W4 * H4);
                for (u32 yy = 0; yy < H4; yy++) {
                    memcpy(&lv0[(size_t)(H4 - 1 - yy) * W4], &hd_sheets[s][(size_t)yy * W4], W4);
                }
                auto downsample2x = [](const std::vector<u8> &src, u32 sw, u32 sh) {
                    u32 dw = sw / 2, dh = sh / 2;
                    std::vector<u8> dst((size_t)dw * dh);
                    for (u32 y = 0; y < dh; y++) {
                        const u8 *r0 = &src[(size_t)(y * 2) * sw];
                        const u8 *r1 = &src[(size_t)(y * 2 + 1) * sw];
                        u8 *out = &dst[(size_t)y * dw];
                        for (u32 x = 0; x < dw; x++) {
                            u32 sum = r0[x * 2] + r0[x * 2 + 1] + r1[x * 2] + r1[x * 2 + 1];
                            out[x] = (u8)((sum + 2) >> 2);
                        }
                    }
                    return dst;
                };
                std::vector<u8> lv1 = downsample2x(lv0, W4, H4);
                std::vector<u8> lv2 = downsample2x(lv1, W4 / 2, H4 / 2);

                std::vector<u8> raw_mips;
                raw_mips.reserve(lv0.size() + lv1.size() + lv2.size());
                raw_mips.insert(raw_mips.end(), lv0.begin(), lv0.end());
                raw_mips.insert(raw_mips.end(), lv1.begin(), lv1.end());
                raw_mips.insert(raw_mips.end(), lv2.begin(), lv2.end());

                std::vector<u8> comp_buf(raw_mips.size() + 65536);
                size_t comp_sz = compression_encode_buffer(comp_buf.data(), comp_buf.size(),
                                                           raw_mips.data(), raw_mips.size(),
                                                           nullptr, COMPRESSION_LZFSE);
                if (comp_sz == 0) {
                    fprintf(stderr, "LZFSE compression failed for %s sheet %u\n", stem.c_str(), s);
                    return 1;
                }

                char fname[128];
                snprintf(fname, sizeof fname, "tex_%ux%u_11_%016llx.hdtex",
                         w, h, (unsigned long long)sheet_hashes[s]);
                std::string out_path = out_dir + "/" + fname;

                HdTexHeader hdr{};
                memcpy(hdr.magic, "HDTX", 4);
                hdr.version = 1;
                hdr.base_w = w;
                hdr.base_h = h;
                hdr.fmt = 11; // PICA A4
                hdr.scale = SCALE;
                hdr.levels = 3;
                hdr.channels = 1; // A8Unorm
                hdr.raw_bytes = (u32)raw_mips.size();
                hdr.comp_bytes = (u32)comp_sz;

                FILE *of = fopen(out_path.c_str(), "wb");
                if (!of) {
                    fprintf(stderr, "Cannot write %s\n", out_path.c_str());
                    return 1;
                }
                fwrite(&hdr, 1, sizeof hdr, of);
                fwrite(comp_buf.data(), 1, comp_sz, of);
                fclose(of);

                printf("  [%s sheet %u] -> %s (%.1f KB LZFSE from %.1f MB, vector=%u fb=%u box=%u blank=%u)\n",
                       stem.c_str(), s, fname, comp_sz / 1024.0, raw_mips.size() / (1024.0 * 1024.0),
                       n_vector, n_fallback, n_box, n_blank);
            }
        }

        CGContextRelease(padCtx);
        CGColorSpaceRelease(grayCS);
    }

    fclose(rf);
    return 0;
}
