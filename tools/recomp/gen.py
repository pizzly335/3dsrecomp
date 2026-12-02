"""Function discovery and C emission for a 3DS ARM11 program.

Each guest function becomes `void f_XXXXXXXX(CPU *c, u32 entry)`. entry 0 starts at the function's address;
entry k > 0 resumes at the k-th return site (the instruction after a call) so the dispatcher can continue a guest
call chain whose host frames were unwound. Guest registers live in C locals inside a function and in the CPU struct
across calls: before a call the locals assigned since they were last loaded are stored to it, and all are loaded back
after it. Direct calls are C calls followed by a check that the callee returned where expected; tail branches and
indirect jumps are `musttail` calls.
"""
import io
import os
import re
import struct
from collections import defaultdict

from . import arm
from . import thumb
from .ins import B, CALL, ICALL, JMP, SVC, UDF, OP
from . import flags
from . import rtti


def fname(key):
    return ('t_%08x' if key & 1 else 'f_%08x') % (key & ~1)


class Analyzer:
    def __init__(self, image, log=print):
        self.img = image
        self.ctx = arm.Ctx(image.ro_read)
        self.cache = {}
        self.log = log
        self.funcs = {}          # key (addr | thumb) -> True
        self.hosted = {}         # key -> the function holding that code, which other code enters there (entries())
        self.rejected = set()
        self.rel_tables = set()
        self.pc_rel_ptrs = set()
        self.base_tables = set()  # tables of offsets from their own start to code (hand-written call tables)
        self.extra = set()

    def decode(self, addr, th):
        k = addr | th
        i = self.cache.get(k)
        if i is None:
            if not self.img.in_text(addr):
                return None
            if th:
                hw = self.img.read16(addr)
                hw2 = self.img.read16(addr + 2)
                if hw is None:
                    return None
                i = thumb.decode(addr, hw, hw2 if hw2 is not None else 0, self.ctx)
                self.fixup_thumb(i, hw)
            else:
                if addr & 3:
                    return None
                w = self.img.read32(addr)
                if w is None:
                    return None
                i = arm.decode(addr, w, self.ctx)
                self.fixup_arm(i)
            self.cache[k] = i
        return i

    def fixup_thumb(self, i, hw):
        # `pop {..., rX}` then `bx rX`: Thumb's return through the popped lr (Thumb-1 code cannot pop pc and switch to
        # ARM). Returning is right for any `bx` (a caller whose return site does not match returns too, until the
        # dispatcher continues at pc); here it is the common case, and much cheaper than dispatching.
        if (hw & 0xFF87) == 0x4700 and i.kind == JMP and not i.ret:
            rm = (hw >> 3) & 15
            a = i.addr - 2
            prev = self.img.read16(a)
            while prev is not None and (prev & 0xFF80) == 0xB000:  # add sp, #n (a varargs function's pushed arguments)
                a -= 2
                prev = self.img.read16(a)
            if rm < 8 and prev is not None and (prev & 0xFF00) == 0xBC00 and (prev >> rm) & 1:
                i.ret = True
        # `ldr rX, [pc, #n]` then `add rX, pc`: a pc-relative pointer (a function, or the base of a table of
        # self-relative offsets such as an init array when the two are adjacent)
        if (hw & 0xFF78) == 0x4478 and not hw & 0x80:
            rx = hw & 7
            for back in range(1, 7):
                pa = i.addr - 2 * back
                p = self.img.read16(pa)
                if p is None:
                    break
                if (p & 0xFF00) == (0x4800 | (rx << 8)):
                    lit = self.img.ro_read(((pa + 4) & ~3) + (p & 0xFF) * 4)
                    if lit is not None:
                        v = (i.addr + 4 + lit) & 0xFFFFFFFF
                        self.pc_rel_ptrs.add(v)
                        if back == 1:
                            self.rel_tables.add(v)
                    break
                if (p & 7) == rx and (p >> 11) not in (0x1D, 0x1E, 0x1F) and (p & 0xF800) != 0x6000 and (p & 0xF800) != 0x9000:
                    break  # (rough) another 16-bit instruction writing rX: give up

    def fixup_arm(self, i):
        img = self.img
        if i.kind in (CALL, B) and not img.in_text(i.target & ~1):
            i.kind = UDF
            i.note = 'branch outside text'
            return
        if i.kind == CALL and not i.target & 1:
            # RVCT helpers taking an inline argument word after the BL: `ldr rX, [lr], #4` on entry
            f = img.read32(i.target)
            if f is not None and (f & 0x0FFF0FFF) == 0x049E0004 and (f >> 28) == 14:
                i.link = i.addr + 8
                i.size = 8
                i.note += ' (inline arg)'
        if i.kind == JMP and not i.ret:
            # `mov lr, pc` / `add lr, pc, #n` then a write to pc: an indirect call. An `add lr, lr, #n` after it
            # reaches further (Mario Kart 7's video decoder returns past the code that follows the call)
            link = None
            further = 0
            for back in (1, 2, 3, 4):
                pa = i.addr - 4 * back
                p = img.read32(pa)
                if p is None:
                    break
                if p == 0xE1A0E00F:
                    link = pa + 8 + further
                    break
                if (p & 0xFFFFF000) == 0xE28FE000:
                    link = pa + 8 + arm.ror(p & 0xFF, ((p >> 8) & 15) * 2) + further
                    break
                if (p & 0xFFFFF000) == 0xE28EE000:
                    further += arm.ror(p & 0xFF, ((p >> 8) & 15) * 2)
                    continue
                if (p >> 24) & 15 == 10 and p >> 28 != 14:
                    continue  # a conditional branch (not taken to get here; it may go to code returning to lr)
                if (p >> 12) & 15 in (14, 15) or (p >> 25) & 7 in (4, 5):
                    break  # writes lr/pc or is a branch / ldm: stop looking
            if link is not None and link > i.addr:
                i.kind = ICALL
                i.link = link
                i.size = link - i.addr
                i.note += ' (call via lr)'
        if i.kind in (JMP, ICALL) and (i.word & 0x0FF0FFF0) == 0x0080F000 and i.word >> 28 == 14:
            # `sub rB, pc, #n` (or add), `ldr rA, [rB, rX, lsl #2]`, `add pc, rA, rB`: a table of offsets from its
            # own start (hand-written code: Kid Icarus: Uprising's video decoder calls its pieces this way)
            base = None
            for ra, rb in (((i.word >> 16) & 15, i.word & 15), (i.word & 15, (i.word >> 16) & 15)):  # (either order)
                base = self.offset_table_base(i.addr, ra, rb)
                if base is not None:
                    self.base_tables.add(base)
                    break
        if i.kind == OP and (i.word & 0x0FEF0000) == 0x008F0000 and (i.word & 0xFF0) == 0:
            # `add rX, pc, rY` with rY loaded from a literal shortly before: a pc-relative code/data pointer
            ry = i.word & 15
            for back in (1, 2, 3, 4):
                p = img.read32(i.addr - 4 * back)
                if p is None:
                    break
                if (p & 0x0FFFF000) == (0x059F0000 | (ry << 12)):
                    lit = img.ro_read(i.addr - 4 * back + 8 + (p & 0xFFF))
                    if lit is not None:
                        self.pc_rel_ptrs.add((i.addr + 8 + lit) & 0xFFFFFFFF)
                    break
                if (p >> 12) & 15 == ry:
                    break
        if i.kind == OP and (i.word & 0x0FFF0FF0) == 0x008F0000 and (i.word >> 28) == 14:
            # `add rX, pc, rX` after `ldr rX, [pc, #n]`: a pc-relative table base (RVCT init arrays)
            rx = (i.word >> 12) & 15
            if (i.word >> 16) & 15 == 15 and i.word & 15 == rx:
                p = img.read32(i.addr - 4)
                if p is not None and (p & 0x0FFFF000) == (0x059F0000 | (rx << 12)):
                    lit = img.ro_read(i.addr - 4 + 8 + (p & 0xFFF))
                    if lit is not None:
                        self.rel_tables.add((i.addr + 8 + lit) & 0xFFFFFFFF)

    def adr_target(self, i):
        """The address an ARM `add/sub rX, pc, #imm` makes, with a second `add/sub rX, rX, #imm` right after it
        (hand-written code reaching further than one immediate: Kid Icarus: Uprising's video decoder)."""
        def imm(w):
            return arm.ror(w & 0xFF, ((w >> 8) & 15) * 2)
        sign = 1 if (i.word >> 21) & 15 == 4 else -1
        v = i.addr + 8 + sign * imm(i.word)
        rx = (i.word >> 12) & 15
        n = self.img.read32(i.addr + 4)
        if n is not None and n >> 28 == 14 and (n & 0x0FFFF000) in (0x02800000 | rx << 16 | rx << 12,
                                                                 0x02400000 | rx << 16 | rx << 12):
            v += (1 if (n >> 21) & 15 == 4 else -1) * imm(n)
        return v & 0xFFFFFFFF

    def offset_table_base(self, a, ra, rb):
        """Before `add pc, rA, rB` at a: `ldr rA, [rB, rX, lsl #2]` (or `[rB, rX]`, the index already scaled) after
        `sub rB, pc, #n` (or add): the table's start. What comes between may be conditional and use rA as a scratch
        register before the load (Mario Kart 7's video decoder picks its entry with addge/addne)."""
        img = self.img
        loaded = False
        for back in range(1, 12):
            pa = a - 4 * back
            p = img.read32(pa)
            if p is None:
                return None
            always = p >> 28 == 14
            if (not loaded and always and (p & 0x0FFFF070) == (0x07900000 | (rb << 16) | (ra << 12))
                    and (p >> 7) & 31 in (0, 2)):
                loaded = True
                continue
            if loaded and always and (p & 0x0FFFF000) in (0x024F0000 | (rb << 12), 0x028F0000 | (rb << 12)):
                imm = arm.ror(p & 0xFF, ((p >> 8) & 15) * 2)
                return (pa + 8 - imm if (p >> 21) & 15 == 2 else pa + 8 + imm) & 0xFFFFFFFF
            rd = (p >> 12) & 15
            if rd in (rb, 15) or (rd == ra and not loaded) or (p >> 25) & 7 in (4, 5):
                return None
        return None

    # ------------------------------------------------------------ jump tables
    def jump_table(self, i, th):
        """Targets of a recognised switch (list of keys), or None."""
        if th:
            return self.thumb_table(i)
        w = i.word
        a = i.addr
        kind = None
        if (w & 0x0FFFFFF0) == 0x079FF100:
            kind = 'ldr'
        elif (w & 0x0FFFFFF0) == 0x008FF100:
            kind = 'add'
        if kind is None:
            return None
        rm = w & 15
        if kind == 'add':
            t = self.byte_table(a, rm)
            if t is not None:
                return t
        n = None
        for back in range(1, 6):
            p = self.img.read32(a - 4 * back)
            if p is None:
                break
            if (p & 0x0FFFF000) == (0x03500000 | (rm << 16)):
                imm = arm.ror(p & 0xFF, ((p >> 8) & 15) * 2)
                if i.cond == 3:
                    n = imm
                elif i.cond == 9:
                    n = imm + 1
                break
        targets = []
        lim = n if n is not None else 1024
        for k in range(lim):
            if kind == 'ldr':
                t = self.img.read32(a + 8 + 4 * k)
                if t is None or not self.img.in_text(t & ~1):
                    if n is None:
                        break
                    return None
                targets.append(t if t & 1 else t & ~3)
            else:
                t = a + 8 + 4 * k
                targets.append(t)
                if n is None:
                    # unbounded: a run of unconditional branches, the last case may be inline code
                    e = self.img.read32(t)
                    if e is None or (e >> 24) != 0xEA:
                        break
        return targets if targets else None

    def thumb_table(self, i):
        """RVCT's Thumb switch on a table of byte (or halfword) offsets right after the jump:
            cmp rI, #n ; bhs default ; movs rX, rI ; add rX, pc ; ldrb rX, [rX, #k] ; adds rX, rX, rX ; add pc, rX
        (the halfword form indexes with `lsls rX, rI, #1` and loads with ldrh; the index can be in rX already, or the
        table's address made with `adr` and indexed by the load)."""
        img = self.img
        a = i.addr
        hw = img.read16(a)
        if hw is None or (hw & 0xFF87) != 0x4487:
            return None
        rx = (hw >> 3) & 15
        if rx > 7:
            return None
        h = [img.read16(a - 2 * k) for k in range(1, 5)]
        if None in h:
            return None
        if h[0] not in (0x1800 | rx << 6 | rx << 3 | rx, 0x0040 | rx << 3 | rx):  # adds rX, rX, rX / lsls rX, rX, #1
            return None
        if (h[1] & 0xFE3F) == (0x5C00 | rx << 3 | rx) and (h[2] & 0xFF00) == (0xA000 | rx << 8):
            # armcc's other form: `adr rX, table ; ldrb rX, [rX, rI] ; adds rX, rX, rX ; add pc, rX` (Star Fox 64 3D)
            return self.thumb_table_targets(a, (h[1] >> 6) & 7, 6, ((a - 6 + 4) & ~3) + (h[2] & 0xFF) * 4, 1)
        if (h[1] & 0xF83F) == (0x7800 | rx << 3 | rx):
            size, k = 1, (h[1] >> 6) & 31
        elif (h[1] & 0xF83F) == (0x8800 | rx << 3 | rx):
            size, k = 2, ((h[1] >> 6) & 31) * 2
        else:
            return None
        if h[2] != (0x4478 | rx):  # add rX, pc
            return None
        if size == 1 and (h[3] & 0xFFC7) == rx:  # movs rX, rI
            ri, seq = (h[3] >> 3) & 7, 8
        elif size == 2 and (h[3] & 0xFFC7) == (0x0040 | rx):  # lsls rX, rI, #1
            ri, seq = (h[3] >> 3) & 7, 8
        elif size == 1:  # the index in rX already (`cmp rX, #n ; bhs default ; add rX, pc ; ...`: Star Fox 64 3D)
            ri, seq = rx, 6
        else:
            return None
        return self.thumb_table_targets(a, ri, seq, a - 2 + k, size)  # rX = idx + (address of `add rX, pc`) + 4

    def thumb_table_targets(self, a, ri, seq, tbase, size):
        """The targets of a Thumb switch jumping with `add pc, rX` at a, its `seq` bytes of table lookup before it,
        indexed by rI into the table at tbase (of byte or halfword offsets / 2 from a + 4), its size from a
        `cmp rI, #n` + `bhs` to the default case before the lookup."""
        img = self.img
        n = None
        for back in range(seq // 2 + 1, seq // 2 + 10):
            p = img.read16(a - 2 * back)
            if p is None:
                break
            if (p & 0xFF00) == (0x2800 | ri << 8):  # cmp rI, #n
                # the bhs/bcs to the default case (possibly a few instructions later)
                for f in range(a - 2 * back + 2, a - seq, 2):
                    q = img.read16(f)
                    if q is not None and (q & 0xFF00) == 0xD200:
                        n = p & 0xFF
                        break
                break
        if not n:
            return None
        targets = []
        for idx in range(n):
            if size == 1:
                s = img.seg_of(tbase + idx)
                if s is None:
                    return None
                v = s.data[tbase + idx - s.addr]
            else:
                v = img.read16(tbase + 2 * idx)
                if v is None:
                    return None
            t = a + 4 + 2 * v
            if not img.in_text(t):
                return None
            targets.append(t | 1)
        return targets

    @staticmethod
    def is_trap(i):
        """The permanently undefined instruction compilers emit for __builtin_trap (GCC: `udf #0`, 0xE7F000F0):
        a deliberate stop inside real code, not a sign that the bytes are data."""
        if i.thumb:
            return (i.word & 0xFF00) == 0xDE00
        return (i.word & 0xFFF000F0) == 0xE7F000F0

    def writes(self, a, r):
        """Does the ARM instruction at a (possibly) write register r?"""
        i = self.decode(a, 0)
        if i is None or i.kind not in (OP,):
            return i is None or (i.kind in (CALL, ICALL, SVC) and r in (0, 1, 2, 3, 12))
        pat = re.compile(r'\br%d\s*=(?!=)' % r)
        return any(pat.search(line) for line in i.code)

    def byte_table(self, a, rm):
        """GCC's compressed switch: `ldr[s]b rm, [rb, rx]` then `add pc, pc, rm, lsl #2`, the byte table at a
        literal-pool address in rb, its size from an earlier `cmp rx, #n` + `bhi`/`bcs` to the default case."""
        img = self.img
        p = img.read32(a - 4)
        if p is None or p >> 28 != 14 or (p >> 12) & 15 != rm:
            return None
        if (p & 0x0FF00FF0) == 0x07D00000:
            signed = False
        elif (p & 0x0FF00FF0) == 0x019000D0:
            signed = True
        else:
            return None
        rb, rx = (p >> 16) & 15, p & 15
        n = base = None
        for back in range(2, 40):
            q = a - 4 * back
            w = img.read32(q)
            if w is None:
                return None
            if n is None and (w & 0x0FFFF000) == (0x03500000 | (rx << 16)) and w >> 28 == 14:
                imm = arm.ror(w & 0xFF, ((w >> 8) & 15) * 2)
                for f in range(q + 4, a - 4, 4):
                    b = self.decode(f, 0)
                    if b is not None and b.kind == B and b.cond in (2, 8):
                        n = imm + 1 if b.cond == 8 else imm
                        break
                if n is None:
                    return None
            elif n is None and self.writes(q, rx):
                return None
            if base is None and self.writes(q, rb):
                if (w & 0x0FFFF000) != (0x059F0000 | (rb << 12)) or w >> 28 != 14:
                    return None
                base = img.ro_read(q + 8 + (w & 0xFFF))
                if base is None:
                    return None
            if n is not None and base is not None:
                break
        if n is None or base is None or not 0 < n <= 1024:
            return None
        targets = []
        for k in range(n):
            s = img.seg_of(base + k)
            if s is None:
                return None
            v = s.data[base + k - s.addr]
            if signed and v >= 0x80:
                v -= 0x100
            t = a + 8 + 4 * v
            if not img.in_text(t):
                return None
            targets.append(t)
        return targets

    # ------------------------------------------------------------ exploration
    def external(self, t, f):
        """Is the code at key t outside function f: another function, or code another function holds (hosted)? A
        branch there leaves f (a tail call)."""
        if t in self.funcs:
            return t != f
        h = self.hosted.get(t)
        return h is not None and h != f

    def explore(self, entry, limit=None):
        """Instructions reachable from entry without crossing calls. Returns (insts dict, ok)."""
        th = entry & 1
        start = entry & ~1
        insts = {}
        work = [start]
        ok = True
        while work:
            a = work.pop()
            if a in insts:
                continue
            i = self.decode(a, th)
            if i is None:
                ok = False
                continue
            insts[a] = i
            if limit and len(insts) > limit:
                return insts, ok
            if i.kind == UDF and not self.is_trap(i):
                ok = False
            if i.kind == B:
                tk = i.target
                if not self.external(tk | th, entry):
                    work.append(tk)
            if i.kind == JMP and i.jt is None:
                i.jt = self.jump_table(i, th)
            if i.kind == JMP and i.jt:
                for t in i.jt:
                    if (t & 1) == th and t not in insts:
                        work.append(t & ~1)
            if i.falls_through:
                nxt = a + i.size
                if self.external(nxt | th, entry):
                    continue  # tail call into the next function
                work.append(nxt)
        return insts, ok

    def gap_candidates(self):
        """Code addresses suggested by the parts of .text no function covers: pointers into .text stored there
        (tables), and function prologues right after a function's last instruction."""
        img = self.img
        cov = set()
        lits = set()
        for k in self.funcs:
            insts, _ = self.explore(k)
            if k & 1:
                continue
            cov |= set(insts)
            for i in insts.values():
                if i.reads_pc_lit is not None:
                    lits.add(i.reads_pc_lit & ~3)
        out = set()
        for text in img.texts:
            self.gap_scan(text, cov, lits, out)
        return out

    def gap_scan(self, text, cov, lits, out):
        img = self.img
        prev_end = False
        for off in range(0, text.size, 4):
            a = text.addr + off
            if a in cov:
                i = self.cache.get(a)
                prev_end = i is not None and not i.falls_through and i.kind != 'b'
                continue
            w = img.read32(a)
            if a in lits:
                prev_end = True
                continue
            if w is not None and img.in_text(w) and not w & 3:
                out.add(w)
            # push {..., lr} / stmdb sp!, {..., lr} after the end of a function
            if prev_end and w is not None and (w & 0xFFFF4000) == 0xE92D4000:
                out.add(a)
            prev_end = False

    def saves_lr(self, key):
        """Whether the code at key starts by saving lr, after at most a few register moves: push {..., lr} (ARM stmdb
        sp!, {..., lr} or str lr, [sp, #-4]!, Thumb push {..., lr}). Compilers save lr only at a function's entry."""
        th = key & 1
        a = key & ~1
        for _ in range(4):
            i = self.decode(a, th)
            if i is None or i.cond != 14:
                return False
            if th:
                return (i.word & 0xFF00) == 0xB500
            w = i.word
            if (w & 0xFFFF4000) == 0xE92D4000 or w == 0xE52DE004:
                return True
            # mov rd, rm (no shift, no flags) with rd not sp, lr or pc
            if (w & 0xFFF00FF0) != 0xE1A00000 or ((w >> 12) & 15) >= 13:
                return False
            a += 4
        return False

    def plausible_entry(self, key):
        th = key & 1
        a = key & ~1
        if not self.img.in_text(a) or (not th and a & 3):
            return False
        i = self.decode(a, th)
        if i is None or i.kind == UDF or i.cond != 14:
            return False
        _, ok = self.explore(key, limit=20000)
        return ok

    def discover(self):
        img = self.img
        queue = [img.entry]
        self.funcs[img.entry] = True
        for e in img.extra_entries:  # CRO OnLoad / OnExit / OnUnresolved
            if self.decode(e & ~1, e & 1) is not None:
                self.funcs[e] = True
                queue.append(e)
        candidates = set()
        # pointers in data/rodata into text
        for s in img.segments:
            if s in img.texts:
                continue
            d = s.data
            for off in range(0, len(d) - 3, 4):
                v = struct.unpack_from('<I', d, off)[0]
                if img.in_text(v & ~1):
                    candidates.add(v)
        done = set()
        gap_done = False
        gaps = set()
        lit_candidates = set()
        rounds = 0
        while True:
            rounds += 1
            while queue:
                f = queue.pop()
                if f in done:
                    continue
                done.add(f)
                insts, _ = self.explore(f)
                for i in insts.values():
                    if i.kind == B:
                        # a branch to code that saves lr is a tail call to a function of its own (not code of this
                        # one): otherwise each function branching there would get a copy of it
                        t = i.target | (f & 1)
                        if t not in self.funcs and i.target != f & ~1 and self.saves_lr(t):
                            self.funcs[t] = True
                            queue.append(t)
                    if i.kind == CALL:
                        t = i.target
                        if t not in self.funcs:
                            if self.decode(t & ~1, t & 1) is None:
                                continue
                            self.funcs[t] = True
                            queue.append(t)
                    if i.reads_pc_lit is not None:
                        v = img.read32(i.reads_pc_lit)
                        if v is not None and img.in_text(v & ~1):
                            lit_candidates.add(v)
                    if i.kind == OP and not i.thumb and (i.word & 0x0FFF0000) in (0x028F0000, 0x024F0000):  # ADR (add/sub rX, pc, #imm)
                        v = self.adr_target(i)
                        if img.in_text(v & ~1):
                            lit_candidates.add(v)
            for v in self.pc_rel_ptrs:
                if img.in_text(v & ~1):
                    lit_candidates.add(v)
            for t in sorted(self.rel_tables):
                k = 0
                while True:
                    w = img.read32(t + 4 * k)
                    if w is None:
                        break
                    f = (t + 4 * k + w) & 0xFFFFFFFF
                    if not img.in_text(f & ~1) or (f & 3 and not f & 1):
                        break
                    lit_candidates.add(f)
                    k += 1
            for t in sorted(self.base_tables):
                for k in range(256):
                    w = img.read32(t + 4 * k)
                    if w is None or w & 3 or 0x10000 <= w < 0x100000000 - 0x10000:
                        break  # (small offsets to ARM code, forward or back; the code after the table ends it)
                    if img.in_text((t + w) & 0xFFFFFFFF):
                        lit_candidates.add((t + w) & 0xFFFFFFFF)
            added = 0
            for v in sorted(self.extra):
                if v not in self.funcs:
                    self.funcs[v] = True
                    queue.append(v)
                    added += 1
            for v in sorted(candidates | lit_candidates):
                if v in self.funcs or v in self.rejected:
                    continue
                if self.plausible_entry(v):
                    self.funcs[v] = True
                    queue.append(v)
                    added += 1
                else:
                    self.rejected.add(v)
            self.log('discovery round %d: %d functions (+%d from pointers)' % (rounds, len(self.funcs), added))
            if not queue and not gap_done:
                gap_done = True
                g = self.gap_candidates()
                for v in sorted(g):
                    if v in self.funcs or v in self.rejected:
                        continue
                    if self.plausible_entry(v):
                        self.funcs[v] = True
                        queue.append(v)
                        gaps.add(v)
                    else:
                        self.rejected.add(v)
                self.log('gap filling: +%d functions' % len(queue))
            if not queue:
                break
        # the functions code can reach through a pointer: their addresses appear as values (data, literal pools, adr,
        # relative tables), or something outside the program enters them (the entry point, the CRO header entries)
        # (and those listed as extra, found by the runtime, and the gap-filled ones, which no known code calls)
        self.pointed = set(candidates) | set(lit_candidates) | {img.entry} | set(img.extra_entries) | set(self.extra) | gaps
        # functions found later may cut earlier explorations: re-explore everything with final boundaries
        return sorted(self.funcs)

    def host_case_labels(self, keep=()):
        """Functions that are case labels of another function's switch become entries of that function (hosted):
        discovery takes them for functions when their addresses appear as values (the words of an `ldr pc, [pc, rX,
        lsl #2]` table, a table of states in data), and each then holds a copy of everything its switch reaches
        (Tomodachi Life: 150 copies of one 29 KB state machine). A label's host is the function around it whose jump
        table reaches it; code elsewhere enters it with the host's entry for it (entry_points()). keep: functions
        that stay functions (the runtime hooks them). Returns the functions left."""
        reached = defaultdict(set)  # label -> the functions whose jump tables reach it
        for f in self.funcs:
            insts, _ = self.explore(f)
            for i in insts.values():
                if i.kind == JMP and i.jt:
                    for t in i.jt:
                        if (t & 1) == (f & 1) and t != f and t in self.funcs and t not in keep:
                            reached[t].add(f)
        fixed = {self.img.entry} | set(self.img.extra_entries)
        labels = set(reached) - fixed
        while True:
            # the host: the closest function before the label that reaches it and stays a function, else the host of
            # a label that reaches it
            host = {}
            for s in sorted(labels):
                hs = [f for f in reached[s] if f not in labels]
                if hs:
                    below = [f for f in hs if f < s]
                    host[s] = max(below) if below else min(hs)
            changed = True
            while changed:
                changed = False
                for s in sorted(labels - set(host)):
                    h = next((host[f] for f in sorted(reached[s]) if f in host), None)
                    if h is not None:
                        host[s] = h
                        changed = True
            left = sorted(labels - set(host))
            if not left:
                break
            labels.discard(left[0])  # labels reaching one another, no function around them: the first stays one
        for s in labels:
            del self.funcs[s]
            self.hosted[s] = host[s]
        self.check_hosted(set(labels))
        self.log('case labels hosted by the function of their switch: %d (in %d functions)' % (
            len(self.hosted), len(set(self.hosted.values()))))
        return sorted(self.funcs)

    def host_shared_code(self, min_size=64, rounds=8):
        """Code several functions reach (each branches into it: Tomodachi Life's state machine, entered from every
        function that starts one of its states) belongs to one of them, the one reaching the most code; the others
        enter it with a tail call to its entry there (hosted) instead of each holding a copy. A function whose
        copies of others' code are smaller than min_size instructions keeps them (a few shared instructions run
        faster in place than through an entry). Returns the functions."""
        before = len(self.hosted)
        for _ in range(rounds):
            ex = {f: self.explore(f)[0] for f in self.funcs}
            cover = defaultdict(list)
            for f, insts in ex.items():
                for a in insts:
                    cover[(a, f & 1)].append(f)
            owner = {k: max(fs, key=lambda f: (len(ex[f]), -f)) for k, fs in cover.items() if len(fs) > 1}
            added = 0
            for f, insts in ex.items():
                th = f & 1
                if sum(1 for a in insts if owner.get((a, th), f) != f) < min_size:
                    continue
                for a, i in insts.items():
                    if owner.get((a, th), f) != f:
                        continue
                    succ = []
                    if i.kind == B and not self.external(i.target | th, f):
                        succ.append(i.target)
                    if i.kind == JMP and i.jt:
                        succ += [t & ~1 for t in i.jt if (t & 1) == th]
                    if i.falls_through:
                        succ.append(a + i.size)
                    for t in succ:
                        o = owner.get((t, th), f)
                        if t in insts and o != f and (t | th) not in self.hosted and (t | th) not in self.funcs:
                            self.hosted[t | th] = o
                            added += 1
            if not added:
                break
        self.check_hosted(set())
        self.log('shared code entered in the function holding it: %d entries' % (len(self.hosted) - before))
        return sorted(self.funcs)

    def check_hosted(self, functions):
        """Drops the hosted labels whose function no longer reaches them (its boundaries changed with the others'),
        until none is left: those in `functions` (functions before) become functions again, the others code of
        whatever reaches them."""
        while True:
            by_host = defaultdict(list)
            for s, h in self.hosted.items():
                by_host[h].append(s)
            lost = []
            for h, ss in by_host.items():
                insts, _ = self.explore(h)
                lost += [s for s in ss if (s & ~1) not in insts]
            if not lost:
                return
            for s in lost:
                del self.hosted[s]
                if s in functions:
                    self.funcs[s] = True


def write_if_changed(path, text):
    """Writes text to path unless the file already holds exactly that (its date then stays, and so do the build's
    objects)."""
    try:
        with open(path) as f:
            if f.read() == text:
                return False
    except OSError:
        pass
    with open(path, 'w') as f:
        f.write(text)
    return True


# A function's locals, in the order they are declared, loaded and stored: guest registers, flags, VFP registers.
# Sets of them are bit masks (bit i: LOCALS[i]).
LOCALS = ['r%d' % i for i in range(16)] + ['nf', 'zf', 'cf', 'vf', 'qf', 'ge', 'fpsr'] + ['S%d' % i for i in range(32)]
_BIT = {v: 1 << i for i, v in enumerate(LOCALS)}
_FLAGS = _BIT['nf'] | _BIT['zf'] | _BIT['cf'] | _BIT['vf']
_WRITES = re.compile(r'\b(r\d+|S\d+|nf|zf|cf|vf|qf|ge|fpsr) = |\bDSET\((S\d+), (S\d+),|&(qf|ge)\b')


def written(code):
    """The locals an instruction's C assigns."""
    mask = 0
    for m in _WRITES.finditer(' '.join(code)):
        for g in m.groups():
            if g:
                mask |= _BIT[g]
    return mask


def cpu_field(v):
    """Where the CPU struct keeps a local."""
    if v[0] == 'r':
        return 'c->r[%s]' % v[1:]
    if v[0] == 'S':
        return 'c->s[%s]' % v[1:]
    return 'c->fpscr' if v == 'fpsr' else 'c->' + v


def unsaved(insts, th, start, external, code):
    """The locals that may differ from the CPU struct: {addr: mask} once the instruction's own code has run (what its
    store to the struct must write), and {addr: mask} as it falls through to the next one. Locals are loaded from the
    struct on entry and after every call (SI), so only what was assigned since then is to be stored: the struct's
    other fields already hold the locals' values. code(addr): the C emitted for the instruction."""
    wr = {a: written(code(a)) for a in insts}
    succ = {}
    for a, i in insts.items():
        s = []
        if i.kind == B and not external(i.target | th):
            s.append(i.target)
        if i.kind == JMP and i.jt:
            s += [t & ~1 for t in i.jt if (t & 1) == th and (t & ~1) in insts]
        if i.falls_through and (a + i.size) in insts:
            s.append(a + i.size)
        succ[a] = s
    before = dict.fromkeys(insts, 0)

    def flow(a):
        i = insts[a]
        if i.kind in (CALL, ICALL, SVC, UDF):  # (reloaded after it: all saved, unless its condition skipped it)
            return 0 if i.cond == 14 else before[a]
        return before[a] | wr[a]
    work = sorted(insts, reverse=True)  # (in address order: most code runs forward)
    while work:
        a = work.pop()
        after = flow(a)
        for b in succ[a]:
            if after & ~before[b]:
                before[b] |= after
                work.append(b)
    return {a: before[a] | wr[a] for a in insts}, {a: flow(a) for a in insts}


class Emitter:
    def __init__(self, an, outdir):
        self.an = an
        self.outdir = outdir
        self.entries = []  # (key, fname, entry index)
        self.stats = defaultdict(int)
        self.undefined = []
        self.flag_opt = True
        self.flag_returning = set()
        self.flag_reading_entries = set()
        self.override = {}
        self.dispatched = set()     # --dispatched: functions whose calls go through the dispatcher
        self.verify_stores = False  # --verify-stores
        self.explored = {}          # explore()
        self.live = {}              # a function's flag liveness, where find_flag_returning computed it
        self.locals = []            # of the function being emitted
        self.unsaved = {}           # ... see unsaved()
        self.points = {}            # entry_points()
        self.flive = None           # the flag liveness of the function being emitted (None: every flag kept)
        self.emitted = set()        # (address, thumb) of the instructions emitted
        self.hosted_k = {}          # hosted label -> its entry index, as the full build made it (for --lazy)
        self.hosted_in = defaultdict(list)  # function -> the labels it holds
        for t, h in an.hosted.items():
            self.hosted_in[h].append(t)

    def explore(self, key):
        """A function's instructions (discovery is over: they no longer change)."""
        insts = self.explored.get(key)
        if insts is None:
            insts = self.explored[key] = self.an.explore(key)[0]
        return insts

    def entry_points(self, key):
        """Where a function is entered besides its start ({address: entry index}, from 1): the code other functions
        enter (Analyzer.hosted), the return sites of its calls (to go on with a call chain whose host frames were
        unwound), the instructions after its SVCs and the heads of its loops (a savestate restarts a thread that
        stopped in an SVC or gave way at a loop's backward branch there: every local is in the CPU struct then, as
        across a call; a loop head already takes the locals reloaded after rt_preempt)."""
        pts = self.points.get(key)
        if pts is None:
            insts = self.explore(key)
            th = key & 1
            sites = {a + i.size for a, i in insts.items()
                     if i.kind in (CALL, ICALL, SVC) and i.falls_through and (a + i.size) in insts}
            sites |= {i.target for a, i in insts.items()
                      if i.kind == B and i.target <= a and i.target in insts and
                      (i.target | th) not in self.dispatched and not self.an.external(i.target | th, key)}
            sites |= {h & ~1 for h in self.hosted_in.get(key, ())}
            pts = self.points[key] = {a: k for k, a in enumerate(sorted(sites), 1)}
        return pts

    def call(self, t):
        """The C call entering the code at key t: its function, or the function holding it."""
        h = self.an.hosted.get(t)
        if h is None:
            return '%s(c, 0)' % fname(t)
        k = self.hosted_k.get(t) or self.entry_points(h)[t & ~1]
        return '%s(c, %d)' % (fname(h), k)

    def save(self, mask):
        """C storing these locals (a mask) to the CPU struct."""
        names = [v for v in self.locals if mask & _BIT[v]]
        s = ' '.join('%s = %s;' % (cpu_field(v), v) for v in names)
        if self.verify_stores and len(names) < len(self.locals):  # the locals left out must be in the struct already
            s += ' if (%s) __builtin_trap();' % ' || '.join('%s != %s' % (
                ('F2U(%s)' % v, 'F2U(%s)' % cpu_field(v)) if v[0] == 'S' else (v, cpu_field(v)))
                for v in self.locals if not mask & _BIT[v])
        return s

    def emit_function(self, key):
        an = self.an
        th = key & 1
        start = key & ~1
        insts = self.explore(key)
        addrs = sorted(insts)
        self.override = {}
        ext = lambda t: an.external(t, key)
        self.flive = None
        if self.flag_opt:
            lo = self.live.get(key)
            if lo is None:
                lo = flags.liveness(insts, th, start, ext, key in self.flag_returning, self.flag_reading_entries)
            if not self.verify_stores:
                self.flive = lo
            for a, i in insts.items():
                c = flags.strip_dead(i, lo[a])
                if c is not None:
                    self.override[a] = c
                    self.stats['flag_strips'] += 1
        labels = set([start])
        for a in addrs:
            i = insts[a]
            if i.kind == B and not ext(i.target | th):
                labels.add(i.target)
            if i.kind == JMP and i.jt:
                for t in i.jt:
                    if (t & 1) == th:
                        labels.add(t & ~1)
        points = self.entry_points(key)
        labels |= set(points)
        regs = set()
        vregs = set()
        uses_flags = False
        uses_q = uses_ge = uses_fpsr = False
        for i in insts.values():
            regs |= i.regs()
            vregs |= i.vregs()
            txt = ' '.join(i.code)
            if i.cond != 14 or any(f in txt for f in ('nf', 'zf', 'cf', 'vf')):
                uses_flags = True
            if 'qf' in txt:
                uses_q = True
            if 'ge' in txt.replace('ge(', ''):
                uses_ge = True
            if 'fpsr' in txt:
                uses_fpsr = True
        regs.discard(15)
        regs = sorted(regs)
        vregs = sorted(vregs)
        fn = fname(key)
        out = []
        self.locals = ['r%d' % r for r in regs] + (['nf', 'zf', 'cf', 'vf'] if uses_flags else []) + \
            (['qf'] if uses_q else []) + (['ge'] if uses_ge else []) + (['fpsr'] if uses_fpsr else []) + \
            ['S%d' % v for v in vregs]
        self.unsaved, unsaved_after = unsaved(insts, th, start, ext, lambda a: self.override.get(a, insts[a].code))
        out.append('void %s(CPU *c, u32 entry) {' % fn)
        decl = []
        if regs:
            decl.append('u32 ' + ', '.join('r%d = c->r[%d]' % (r, r) for r in regs) + ';')
        if uses_flags:
            decl.append('u32 nf = c->nf, zf = c->zf, cf = c->cf, vf = c->vf;')
        if uses_q:
            decl.append('u32 qf = c->qf;')
        if uses_ge:
            decl.append('u32 ge = c->ge;')
        if uses_fpsr:
            decl.append('u32 fpsr = c->fpscr;')
        if vregs:
            decl.append('float ' + ', '.join('S%d = c->s[%d]' % (v, v) for v in vregs) + ';')
        decl.append('u32 tpc = 0; u8 *const M = MEMBASE; (void)M; (void)tpc;')
        out += ['  ' + d for d in decl]
        out.append('#define SI() do { %s } while (0)' % ' '.join('%s = %s;' % (v, cpu_field(v)) for v in self.locals))
        if points:
            out.append('  switch (entry) {')
            for a, k in sorted(points.items(), key=lambda p: p[1]):
                out.append('  case %d: goto L_%x;' % (k, a))
                self.entries.append(((a | th), fn, k))
            out.append('  default: break;\n  }')
        self.entries.append((key, fn, 0))
        if addrs and addrs[0] != start:
            out.append('  goto L_%x;' % start)
        prev_falls = None
        for a in addrs:
            i = insts[a]
            if prev_falls is not None and prev_falls != a:
                out.append('  goto L_%x;' % prev_falls)
            if a in labels:
                out.append('L_%x:' % a)
            out.append(self.emit_ins(i, key, insts))
            prev_falls = None
            if i.falls_through:
                nxt = a + i.size
                if nxt in insts:
                    prev_falls = nxt
                else:
                    # a tail call into the following function
                    out.append('  %s __attribute__((musttail)) return %s;' % (self.save(self.leaving(a, unsaved_after[a])) or ';',
                                                                              self.call(nxt | th)))
                    self.stats['fallthrough_tail'] += 1
        if prev_falls is not None:
            out.append('  goto L_%x;' % prev_falls)
        out.append('#undef SI\n}')
        self.stats['functions'] += 1
        self.stats['instructions'] += len(insts)
        self.emitted.update((a, th) for a in insts)
        return '\n'.join(out)

    def leaving(self, a, mask, live=None):
        """The locals to store where the code leaves the function at a (a call, a return, a tail call): no flag
        the code it goes to does not read (flag liveness: none for a call, AAPCS; at an exit, the flags of a
        flag-returning function or of an entry that reads them first)."""
        if self.flive is None:
            return mask
        if live is None:
            live = self.flive[a]
        return mask & ~(_FLAGS & ~sum(_BIT[f] for f in live))

    def emit_ins(self, i, key, insts):
        th = key & 1
        an = self.an
        so = ''
        if i.kind != OP:
            m = self.unsaved[i.addr]
            if i.kind in (CALL, ICALL):
                m = self.leaving(i.addr, m, ())
            elif i.kind == JMP or (i.kind == B and (an.external(i.target | th, key) or (i.target | th) in self.dispatched)):
                m = self.leaving(i.addr, m)
            so = self.save(m)
        body = []
        body += self.override.get(i.addr, i.code)
        if i.kind == OP:
            pass
        elif i.kind == B:
            t = i.target
            if (t | th) in self.dispatched:
                body.append('c->pc = 0x%xu; %s __attribute__((musttail)) return rt_dispatch(c, 0);' % (t | th, so))
            elif an.external(t | th, key):
                body.append('%s __attribute__((musttail)) return %s;' % (so or ';', self.call(t | th)))
            elif t <= i.addr:
                # a loop: give way if an interrupt readied a higher-priority thread (a busy wait for that
                # thread would otherwise never end; the 3DS kernel preempts)
                body.append('if (__builtin_expect(rt_preempt_flag, 0)) { %s c->pc = 0x%xu; rt_preempt(c); SI(); } '
                            'goto L_%x;' % (so, t | th, t))
                self.stats['loop_checks'] += 1
            else:
                body.append('goto L_%x;' % t)
        elif i.kind == CALL and ((i.target not in an.funcs and i.target not in an.hosted) or i.target in self.dispatched):
            # a call to something discovery rejected (outside the code, or code reached only from data that
            # was decoded as instructions): go through the dispatcher, which reports it if it is ever reached.
            # Also calls to the functions the runtime hooks (--dispatched).
            body.append('%s c->pc = 0x%xu; rt_dispatch(c, 0); SI(); if (__builtin_expect(c->pc != 0x%xu, 0)) return;' % (
                so, i.target, i.link | th))
        elif i.kind == CALL:
            body.append('%s %s; SI(); if (__builtin_expect(c->pc != 0x%xu, 0)) return;' % (
                so, self.call(i.target), i.link | th))
        elif i.kind == ICALL:
            # (the site's own cache of its target: cpu.h, GuestIC)
            body.append('%s c->pc = tpc; { static GuestIC ic; if (IC_HIT(ic, tpc)) ic.fn(c, ic.entry); '
                        'else { rt_ic = &ic; rt_dispatch_ic(c, 0); } } SI(); '
                        'if (__builtin_expect(c->pc != 0x%xu, 0)) return;' % (so, i.link | th))
        elif i.kind == JMP:
            if i.jt:
                cases = ' '.join('case 0x%xu: goto L_%x;' % (t, t & ~1) for t in sorted(set(i.jt)) if (t & 1) == th)
                body.append('switch (tpc) { %s default: break; }' % cases)
                self.stats['jump_tables'] += 1
            if i.ret:
                body.append('c->pc = tpc; %s return;' % so)
            else:
                body.append('c->pc = tpc; %s { static GuestIC ic; if (IC_HIT(ic, tpc)) __attribute__((musttail)) '
                            'return ic.fn(c, ic.entry); rt_ic = &ic; } __attribute__((musttail)) '
                            'return rt_dispatch_ic(c, 0);' % so)
                self.stats['indirect_jumps'] += 1
        elif i.kind == SVC:
            body.append('%s c->pc = 0x%xu; rt_svc(c, 0x%x); SI();' % (so, i.addr + i.size, i.imm))
        elif i.kind == UDF:
            body.append('%s rt_undefined(c, 0x%xu, 0x%xu); SI();' % (so, i.addr | th, i.word))
            self.undefined.append((i.addr, i.word, i.note))
        s = ' '.join(body)
        cc = i.cond_c
        note = i.note.replace('*/', '')
        if cc:
            return '  if (%s) { %s } /* %x: %s */' % (cc, s, i.addr, note)
        return '  %s /* %x: %s */' % (s, i.addr, note)

    def find_flag_returning(self, keys):
        an = self.an
        fr = set()
        tails = {}
        for k in keys:
            th = k & 1
            insts = self.explore(k)
            for i in insts.values():
                if i.kind == CALL:
                    seq = []
                    a = i.link
                    for _ in range(4):
                        n = an.decode(a, th)
                        seq.append(n)
                        if n is None:
                            break
                        a += n.size
                    if flags.reads_flags_first(seq):
                        fr.add(an.hosted.get(i.target, i.target))  # (code a function holds: that function)
                # (a function's tail calls, and the functions holding the code it goes on to: when it returns flags,
                # so does that code)
                if i.kind == B and an.external(i.target | th, k):
                    tails.setdefault(k, set()).add(an.hosted.get(i.target | th, i.target | th))
                if i.falls_through and (i.addr + i.size) not in insts:
                    tails.setdefault(k, set()).add(an.hosted.get((i.addr + i.size) | th, (i.addr + i.size) | th))
        changed = True
        while changed:
            changed = False
            for f in list(fr):
                for t in tails.get(f, ()):
                    if t not in fr:
                        fr.add(t)
                        changed = True
        self.flag_returning = fr
        # entries that read flags before setting them are mid-function code split off as a function: jumps and
        # fall-throughs into them keep those flags. Which flags an entry reads comes from its own liveness, which
        # depends on the entries it goes on to: iterated until nothing changes (a few instructions' look-ahead
        # missed a compare whose branch came later, e.g. after a run of VFP instructions)
        # Code another function holds (hosted) is entered in the middle: it may read any flag
        fre = {t: flags.ALL for t in an.hosted}
        into = defaultdict(set)  # entry -> functions that jump or fall through into it
        work = []
        for k in keys:
            th = k & 1
            insts = self.explore(k)
            for a, i in insts.items():
                if i.kind == B and (i.target | th) in an.funcs and i.target != (k & ~1):
                    into[i.target | th].add(k)
                if i.falls_through and (a + i.size) not in insts:
                    into[(a + i.size) | th].add(k)
            work.append(k)
        queued = set(work)
        while work:
            k = work.pop()
            queued.discard(k)
            insts = self.explore(k)
            first = insts.get(k & ~1)
            if first is None:
                continue
            # (a function is queued again whenever an entry it goes on to reads more flags: its last pass is final)
            lo = self.live[k] = flags.liveness(insts, k & 1, k & ~1, lambda t, k=k: an.external(t, k), k in fr, fre)
            li = frozenset(flags.live_in(first, lo[k & ~1])) | fre.get(k, frozenset())
            if li and li != fre.get(k):
                fre[k] = li
                for p in into.get(k, ()):
                    if p not in queued:
                        queued.add(p)
                        work.append(p)
        self.flag_reading_entries = fre
        print('flag-returning functions: %d, entries reading flags: %d' % (len(fr), len(fre)))

    def run(self, keys):
        if self.flag_opt:
            self.find_flag_returning(keys)
        os.makedirs(self.outdir, exist_ok=True)
        # One file per 64 KiB of guest addresses (code_<address >> 16>.c): a function found later lands in its own
        # bucket's file instead of shifting every file after it, and files are written only when their contents
        # change, so a regeneration rebuilds only what it changed.
        # A block holding more than 3 MB of C is cut into 4 KiB blocks (code_<address >> 16>_<4 KiB block>.c), and a
        # 4 KiB block still over that into one file per function (Tomodachi Life: 600 functions of 600 KB each in
        # 64 KiB): the cuts depend only on the addresses and sizes there, so the rest stays as it is.
        LIMIT = 3_000_000
        files = []
        blocks = {}
        for k in keys:
            blocks.setdefault(k >> 16, []).append((k, self.emit_function(k)))
        buckets = {}
        for b, fns in blocks.items():
            if sum(len(src) for _, src in fns) <= LIMIT:
                buckets['%05x' % b] = [src for _, src in fns]
                continue
            sub = {}
            for k, src in fns:
                sub.setdefault((k >> 12) & 15, []).append((k, src))
            for q, sfns in sub.items():
                if sum(len(src) for _, src in sfns) <= LIMIT:
                    buckets['%05x_%x' % (b, q)] = [src for _, src in sfns]
                else:
                    for k, src in sfns:
                        buckets['%05x_%x_%03x' % (b, q, k & 0xFFF)] = [src]
        # Each file declares only the functions it calls (guest.h, which lists them all, changes whenever one is
        # found and is left to table.c and lazily recompiled code).
        known = set(fname(k) for k in keys)
        wanted = set()
        for b in sorted(buckets):
            name = 'code_%s.c' % b
            wanted.add(name)
            path = os.path.join(self.outdir, name)
            body = '\n\n'.join(buckets[b])
            used = sorted(set(re.findall(r'\b[ft]_[0-9a-f]{8}\b', body)) & known)
            head = '#include "cpu.h"\n\n' + ''.join('void %s(CPU *c, u32 entry);\n' % n for n in used)
            write_if_changed(path, head + '\n' + body + '\n')
            files.append(path)
        for f in os.listdir(self.outdir):
            if f.startswith('code_') and f.endswith('.c') and f not in wanted:
                os.remove(os.path.join(self.outdir, f))
        f = io.StringIO()
        f.write('#pragma once\n#include "cpu.h"\n\n')
        for k in keys:
            f.write('void %s(CPU *c, u32 entry);\n' % fname(k))
        write_if_changed(os.path.join(self.outdir, 'guest.h'), f.getvalue())
        ents = sorted(set(self.entries))  # a resume site shared by several functions: the same pick every run
        seen = set()
        f = io.StringIO()
        f.write('#include "guest.h"\n\nconst GuestEntry guest_entries[] = {\n')
        cnt = 0
        for addr, fn, k in ents:
            if addr in seen:
                continue
            seen.add(addr)
            f.write('  {0x%xu, %s, %d},\n' % (addr, fn, k))
            cnt += 1
        f.write('};\nconst u32 guest_entry_count = %d;\n' % cnt)
        cros = self.an.img.cros
        if cros:
            # the slots the runtime's ldr:ro moves each CRO module's code to (tools/recomp/cro.py)
            f.write('\nconst GuestCro guest_cros[] = {\n')
            for m in cros.mods:
                f.write('  {"%s", 0x%xu, 0x%xu},\n' % (m.name, m.base, m.slot_size()))
            f.write('};\nconst u32 guest_cro_count = %d;\n' % len(cros.mods))
        # classes by name, for profiles that find addresses through RTTI (tools/recomp/rtti.py)
        cls = sorted(rtti.classes(self.an.img).items())
        if cls:
            f.write('\nconst GuestClass guest_classes[] = {\n')
            for name, vptr in cls:
                f.write('  {"%s", 0x%xu},\n' % (name, vptr))
            f.write('};\nconst u32 guest_class_count = %d;\n' % len(cls))
        write_if_changed(os.path.join(self.outdir, 'table.c'), f.getvalue())
        files.append(os.path.join(self.outdir, 'table.c'))
        return files


def main():
    import argparse
    from .image import Image
    ap = argparse.ArgumentParser()
    ap.add_argument('gamedir')
    ap.add_argument('outdir')
    ap.add_argument('--extra', action='append', default=[], help='file listing extra function addresses')
    ap.add_argument('--lazy', help='only emit the function at this address (and new functions it calls)')
    ap.add_argument('--lazy-out', help='C file for --lazy')
    ap.add_argument('--dispatched', help='file listing functions whose calls go through the dispatcher, where the '
                    'runtime can hook them (rt_add_dispatch_hook)')
    ap.add_argument('--verify-stores', action='store_true',
                    help='debugging: trap where a local left out of a store to the CPU struct differs from it')
    args = ap.parse_args()
    if args.lazy:
        return lazy(args)
    img = Image(args.gamedir)
    an = Analyzer(img)
    for path in args.extra:
        if os.path.exists(path):
            for line in open(path):
                line = line.split('#')[0].strip()
                if line:
                    an.extra.add(int(line, 16))
    keys = an.discover()
    dispatched = read_addresses(args.dispatched)
    keys = an.host_case_labels(keep=dispatched)
    keys = an.host_shared_code()
    em = Emitter(an, args.outdir)
    em.verify_stores = args.verify_stores
    em.dispatched = dispatched
    for a in sorted(em.dispatched - set(keys)):
        print('warning: %x (--dispatched) is not a function' % a)
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, 'dispatched.txt'), 'w') as f:  # (for --lazy)
        for a in sorted(em.dispatched):
            f.write('%x\n' % a)
    files = em.run(keys)
    with open(os.path.join(args.outdir, 'funcs.txt'), 'w') as f:
        for k in keys:
            f.write('%x\n' % k)
    with open(os.path.join(args.outdir, 'hosted.txt'), 'w') as f:  # (label, its function, entry: for --lazy)
        for t, h in sorted(an.hosted.items()):
            f.write('%x %x %d\n' % (t, h, em.entry_points(h)[t & ~1]))
    # the others are reached only by direct calls and branches of the program's code (every caller is known)
    with open(os.path.join(args.outdir, 'pointed.txt'), 'w') as f:
        for k in keys:
            if k in an.pointed:
                f.write('%x\n' % k)
    em.stats['instructions_unique'] = len(em.emitted)
    print('functions: %d, entries: %d, files: %d' % (len(keys), len(em.entries), len(files)))
    for k, v in sorted(em.stats.items()):
        print('  %s: %d' % (k, v))
    if em.undefined:
        from collections import Counter
        cnt = Counter(n for _, _, n in em.undefined)
        print('undefined instructions in reachable code: %d' % len(em.undefined))
        for k, v in cnt.most_common(30):
            print('   %5d %s' % (v, k))


def read_addresses(path):
    """The hex addresses a file lists, one per line ('#' starts a comment); none if there is no file."""
    out = set()
    if path and os.path.exists(path):
        for line in open(path):
            line = line.split('#')[0].strip()
            if line:
                out.add(int(line, 16))
    return out


def lazy(args):
    """Emits one C file with a function the full build lacks, for the runtime to load as a dylib."""
    from .image import Image
    img = Image(args.gamedir)
    an = Analyzer(img, log=lambda *a: None)
    known = set()
    for line in open(os.path.join(args.outdir, 'funcs.txt')):
        known.add(int(line, 16))
    for k in known:
        an.funcs[k] = True
    hosted_k = {}
    path = os.path.join(args.outdir, 'hosted.txt')
    if os.path.exists(path):
        for line in open(path):
            t, h, k = line.split()
            an.hosted[int(t, 16)] = int(h, 16)
            hosted_k[int(t, 16)] = int(k)
    root = int(args.lazy, 16)
    an.hosted.pop(root, None)
    new = []
    queue = [root]
    an.funcs[root] = True
    while queue:
        f = queue.pop()
        new.append(f)
        insts, _ = an.explore(f)
        for i in insts.values():
            if i.kind == CALL and i.target not in an.funcs and i.target not in an.hosted and \
                    an.decode(i.target & ~1, i.target & 1):
                an.funcs[i.target] = True
                queue.append(i.target)
    em = Emitter(an, args.outdir)
    em.hosted_k = hosted_k
    em.flag_opt = False
    em.dispatched = read_addresses(os.path.join(args.outdir, 'dispatched.txt'))
    srcs = [em.emit_function(k) for k in new]
    with open(args.lazy_out, 'w') as f:
        f.write('#include "guest.h"\n\n')
        for k in new:
            f.write('void %s(CPU *c, u32 entry);\n' % fname(k))
        f.write('\n'.join(srcs))
        ents = sorted(set(em.entries), key=lambda e: e[0])
        f.write('\nconst GuestEntry guest_lazy_entries[] = {\n')
        for addr, fn, k in ents:
            f.write('  {0x%xu, %s, %d},\n' % (addr, fn, k))
        f.write('};\nconst u32 guest_lazy_count = %d;\n' % len(ents))
    print('lazy: %d functions from %x' % (len(new), root))


if __name__ == '__main__':
    main()
