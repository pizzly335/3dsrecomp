#!/usr/bin/env python3
"""Apply an IPS patch (e.g. a community 60 fps patch for code.bin) to a file, in place, keeping a backup.
usage: tools/apply_ips.py <file> <patch.ips> [--backup <path>]
After patching a game's code.bin: tools/regen.sh <gamedir> <name> (code put past the text segment's size, in its
last page, is picked up: tools/recomp/image.py), then any game-specific post-generation step
(tools/awakening_postgen.py), then rebuild, and copy the patched code.bin into the app bundle."""
import shutil, sys

path, ips = sys.argv[1], sys.argv[2]
backup = sys.argv[sys.argv.index('--backup') + 1] if '--backup' in sys.argv else path + '.orig'
d = open(ips, 'rb').read()
if d[:5] != b'PATCH':
    sys.exit('not an IPS patch')
data = bytearray(open(path, 'rb').read())
p, n = 5, 0
while d[p:p + 3] != b'EOF':
    off, size = int.from_bytes(d[p:p + 3], 'big'), int.from_bytes(d[p + 3:p + 5], 'big')
    p += 5
    if size == 0:  # run-length record
        run = bytes([d[p + 2]]) * int.from_bytes(d[p:p + 2], 'big')
        p += 3
    else:
        run = d[p:p + size]
        p += size
    if off + len(run) > len(data):
        data.extend(bytes(off + len(run) - len(data)))
    data[off:off + len(run)] = run
    n += 1
shutil.copy2(path, backup)
open(path, 'wb').write(data)
print(f'applied {n} records to {path} (original: {backup})')
