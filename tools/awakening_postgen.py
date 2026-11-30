#!/usr/bin/env python3
"""Re-apply Fire Emblem Awakening's hand edits to the generated C after tools/regen.sh:
the anti-ghosting switch at 0x1c8404 (runtime/awakening.cpp g_awk_antighost; "Battle glow: Off").
usage: tools/awakening_postgen.py [generated/awakening]"""
import glob, re, sys

gen = sys.argv[1] if len(sys.argv) > 1 else 'generated/awakening'
done = False
for f in glob.glob(gen + '/code_*.c'):
    s = open(f).read()
    m = re.search(r'\{ u32 a = 0; \(void\)a; u32 b = 0x4u; u32 res = b; r1 = res; \} /\* 1c8404: mov r1, r0, #0x4 \*/', s)
    if not m:
        continue
    s = s.replace(m.group(0), '{ u32 a = 0; (void)a; u32 b = g_awk_antighost ? 0x2u : 0x4u; u32 res = b; r1 = res; } '
                                '/* 1c8404: mov r1, r0, #0x4 (anti-ghosting: #0x2, runtime/awakening.cpp) */')
    if 'extern int g_awk_antighost;' not in s:
        s = s.replace('#include "cpu.h"\n', '#include "cpu.h"\nextern int g_awk_antighost;  /* Fire Emblem Awakening '
                      'anti-ghosting switch (runtime/awakening.cpp) */\n', 1)
    open(f, 'w').write(s)
    print('anti-ghosting switch applied in', f)
    done = True
if not done:
    sys.exit('0x1c8404 not found (already applied, or the code changed)')
