#!/usr/bin/env python3
"""Extract a 3DS DLC (.cia, TitleID 0004008c...) into <gamedir>/dlc/:
  manifest.json     {title_id, version, contents: [{id, index, flags, size, present}]}
  <index>.romfs     each DLC content's IVFC-stripped Level-3 RomFS image

Supports both decrypted DLC CIAs and TitleKey-encrypted CIAs (using boot9.bin / aes_keys.txt / seeddb.bin,
looked for next to the CIA, in the current folder, in nathsou-3dsrecomp/, and in Azahar/Citra/Lime3DS sysdata).

Usage:
  python3 tools/extract_dlc.py <dlc.cia> <gamedir> [--boot9 <file>] [--keys <file>] [--seeddb <file>]
"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctrcrypto


def al64(n):
    return (n + 63) & ~63


def extract_dlc(cia_path, gamedir, boot9=None, keyfile=None, seeddb=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    found = ctrcrypto.find_key_files(os.path.dirname(os.path.abspath(cia_path)), root)
    keys = ctrcrypto.Keys(
        boot9=boot9 or found.get('boot9.bin'),
        keyfile=keyfile or found.get('aes_keys.txt'),
        seeddb=seeddb or found.get('seeddb.bin'),
    )
    with open(cia_path, 'rb') as f:
        hdr = f.read(0x20)
        hdr_size, _, _, cert_size, tik_size, tmd_size, meta_size, content_size = struct.unpack_from('<IHHIIIIQ', hdr)
        tik_off = al64(hdr_size) + al64(cert_size)
        tmd_off = tik_off + al64(tik_size)
        content_off = tmd_off + al64(tmd_size)

        f.seek(tik_off)
        tik_raw = f.read(tik_size)
        tik = tik_raw[ctrcrypto._sig_size(tik_raw):]

        f.seek(tmd_off)
        tmd_raw = f.read(tmd_size)
        tmd = tmd_raw[ctrcrypto._sig_size(tmd_raw):]

        title_id = struct.unpack_from('>Q', tmd, 0x4C)[0]
        version = struct.unpack_from('>H', tmd, 0x9C)[0]
        count = struct.unpack_from('>H', tmd, 0x9E)[0]
        if (title_id >> 32) != 0x0004008C:
            sys.exit('CIA %016x is not a DLC title (expected 0004008c...)' % title_id)

        chunks = [struct.unpack_from('>IHHQ', tmd, 0xC4 + 64 * 36 + 0x30 * i) for i in range(count)]
        any_enc = any(ctype & 1 for _, _, ctype, _ in chunks)
        title_key = None
        if any_enc:
            common = tik[0xB1]
            if common not in keys.common:
                sys.exit(
                    "DLC CIA is encrypted (ticket common key %d): add slot0x3DKeyX=<hex> (or boot9.bin) and "
                    "common%d=<hex> to aes_keys.txt, or decrypt the .cia on your 3DS via GodMode9." % (common, common)
                )
            kek = ctrcrypto.normal_key(keys.key_x(0x3D, "the CIA's title key"), keys.common[common])
            title_key = ctrcrypto.cbc_decrypt(kek, tik[0x9C:0xA4] + bytes(8), tik[0x7F:0x8F])

        out_dlc = os.path.join(gamedir, 'dlc')
        os.makedirs(out_dlc, exist_ok=True)

        manifest = {
            'title_id': '%016x' % title_id,
            'version': version,
            'contents': [],
        }
        cur_off = content_off
        file_end = content_off + content_size
        extracted = 0
        for cid, index, ctype, size in chunks:
            present = cur_off + size <= file_end
            has_romfs = False
            if present:
                src = ctrcrypto.FileSlice(f, cur_off, size)
                cur_off += size
                if ctype & 1:
                    src = ctrcrypto.CbcContent(src, title_key, index)
                nh = src.pread(0, 0x200)
                if nh[0x100:0x104] != b'NCCH':
                    sys.exit('DLC content %d: bad NCCH magic (wrong keys or corrupted CIA)' % index)
                if not (nh[0x18F] & 4):
                    src = ctrcrypto.NcchContent(src, keys)
                    nh = src.pread(0, 0x200)
                romfs_off, romfs_sz = struct.unpack_from('<II', nh, 0x1B0)
                romfs_off *= 0x200
                romfs_sz *= 0x200
                if romfs_sz > 0:
                    raw = src.pread(romfs_off, romfs_sz)
                    l3_off = 0x1000 if raw[:4] == b'IVFC' else 0
                    with open(os.path.join(out_dlc, '%d.romfs' % index), 'wb') as outf:
                        outf.write(raw[l3_off:])
                    has_romfs = True
                    extracted += 1
            manifest['contents'].append({
                'id': cid,
                'index': index,
                'flags': ctype & ~1,
                'size': size,
                'present': has_romfs,
            })

        with open(os.path.join(out_dlc, 'manifest.json'), 'w') as mf:
            json.dump(manifest, mf, indent=2)
        print('Extracted DLC %016x v%d: %d/%d contents into %s' % (title_id, version, extracted, count, out_dlc))


def main():
    argv = sys.argv[1:]
    opts = {}
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] in ('--boot9', '--keys', '--seeddb') and i + 1 < len(argv):
            opts[argv[i]] = argv[i + 1]
            i += 2
        else:
            pos.append(argv[i])
            i += 1
    if len(pos) < 2:
        print(__doc__)
        sys.exit(1)
    extract_dlc(pos[0], pos[1], boot9=opts.get('--boot9'), keyfile=opts.get('--keys'), seeddb=opts.get('--seeddb'))


if __name__ == '__main__':
    main()
