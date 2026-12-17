"""The upscaler networks cut in three, for running their matrix work on the NPU: <key>.npu_in.spv, <key>.npu_mid.spv (and .npu_mid.qcom.spv) and <key>.npu_out.spv,
for every compute module that has the translator's HMMA helper and the shape below. gfx_vk_npu.inc runs them in place of the network. spv_android.py cuts each network it
translates (parts, from the module before it lowers the helper), so the parts are in the build's shaders and their pack; this command cuts a build translated before that,
whose modules still have the helper, beside spv_hmma.py's rewritten modules (the overlay, gfx_vk_draw.inc over_init). A module translated since has no helper left, so
it is cut only by translation (the install's run of this found none in a fresh build, 2026-12-15: no NPU parts at all).

The shape, found in the module, not assumed (agl's NDSR networks, Ocarina of Time's fa3033d05c0a41d6 first): every call of the HMMA helper lies in one straight run of
the entry function between two workgroup barriers (the middle). After the last call the run may hold selection constructs (if-blocks) whose conditions do not depend on
a call: the six-stage networks crop each patch's 16x16 result to 12x12 that way, a lane storing its upper rows or right columns only where they are wanted. No loop,
switch, kill or return, and nothing conditional among the calls. The middle stores into one workgroup array (the tile: uints, N of them) and nothing else outside its
own registers, and it loads nothing from the tile: the network's input is what the tile holds at the barrier before the middle, read into registers after the barrier
before that one (B0), with no store to the tile between B0 and the middle. Its tile stores of values that depend on a call are its result (the middle stores); a store of
a value that does not (the six-stage networks keep an output coordinate in the tile's scratch words past the luma) is the output stage's, scheduled into the run, and
stays in npu_out as it is. Values the code after the middle reads from the middle (its registers, its SSA values) must not depend on a call: those are the output
stage's coordinates; one that does stops the cut.

The buffers hold frames, not tiles (the frame layout): the NPU compiles a convolution over a picture, where it tiles the work itself, and refused the tiles as a batch
(QNN keeps a batch whole: 1020 tiles wanted 33 MB of the HTP's 8 MB of TCM). Each shape of cut has its geometry in SHAPES, keyed by the tile's words, the invocations,
the HMMA calls, the middle stores and the rows between workgroups (the constant the entry function multiplies gl_WorkGroupID.y by, group_step_y): where the tile's luma
lies (rows of in_pitch words, in_words of each read, in_rows of them; tiles in_step_y rows and in_step_x words apart in the scene, every overlapping word equal) and where
the middle leaves its result (rows of out_pitch words, out_words of each its output; blocks out_step_y rows and out_step_x words apart), and the network the NPU builds
(stages, the patches' stride in pixels, each patch's output block). With G groups across:
  dump word FRAME_BASE + (in_step_y gy + r) * (in_step_x G + in_words - in_step_x) + in_step_x gx + c   tile word in_pitch r + c, r < in_rows, c < in_words
  res  word FRAME_BASE + (out_step_y gy + r) * out_step_x G + out_step_x gx + c                     tile word out_pitch r + c, c < out_words
Words of a tile outside those go to word 0 (a word nothing reads). Overlapping tiles write the same values, so their order does not matter. A cut of another shape is
not written (its geometry unknown). The shapes, read from the networks' code (decompiled, the HMMA calls' operands named: W<byte> a weight word, L+<byte> a word of the
luma tile, D<call> an earlier result):
- fa3033d05c0a41d6 (4/3; Ocarina of Time 1440x810): three stages, 16x16 patches 6 pixels apart, 8x8 out (stage 3 takes 8 rows of A and one 16x8 B: its output is
  transposed). Luma 34 rows of 36 words, 29 read, tiles 24 rows and 24 words apart; result 32 rows of 44 words, 32 its, blocks 32 rows and 32 words apart (measured from a
  saved frame, DM_VK_NPU_SAVE).
- The six-stage networks (8df148d58b7cbe8e 1.2: 900 to 1080 rows; aad7ea7e5c02f41d 3/2: 720, 768; b106afba1a18faa9 12/7: 630, 672; 04135bb812a0d66e 2: 540, 576;
  7c511cc23ff85d14 12/5: 480; each network's second size dispatched with 43 x 24 workgroups, its first with 40 x 23: the groups follow the scene's size):
  each stage two branches of
  (A X^T) B with ReLU between, every matrix 16x16, weights at 2048 s + 0 / 1024 (A) and + 512 / 1536 (B, two 16x8 halves), 3072 words in all. Each warp takes one
  column of four patches (lane base: row G of the tile, column 2T + warp x stride), each workgroup 4 x 4 of them; each patch's 16x16 result cropped to its top-left
  12x12 and stored as it is (row G, columns 2T, 2T + 8; rows + 8 where G < 4, columns + 8 where T < 2), 26 words a row, blocks of 12 rows and 6 words a patch,
  48 rows and 24 words a workgroup. The luma: 2x2 texture gathers, rows of in_pitch words, the tile in_rows square, groups 4 x stride apart. b106afba1a18faa9's
  stride is odd (7): its gathers fill a 38-row square, of which the patches read 37 rows and 37 halves (the last word's second half is the next tile's, equal);
  its lane bases are rows 7 i (+ 8) at 80 bytes a row (constants 560, 640, 1120, 1200, ... 2320), so its pitch is 20 words as 04135bb812a0d66e's and aad7ea7e5c02f41d's.
  7c511cc23ff85d14's stride is odd too (5): its gathers fill a 32-row square, of which the patches read 31 rows and 31 halves, 16 words (a power of two: its code
  divides by shifting, where the others multiply by minus their words); its lane bases are rows 5 i (+ 8) at 80 bytes (400, 640, 800, 1040, ... 1840): pitch 20.
- npu_in: the network up to the middle, then each workgroup's tile copied into the dump (set 1 binding 0); its image stores removed, so the rest is dead code
  (spirv-opt). With specialization constant 1 (SpecId 901) true, each workgroup also copies the network's read-only storage buffer (its weights) to wts[i] (set 1
  binding 2), up to 4096 words: the NPU's network is built from them.
- npu_mid: the middle alone, on the GPU: the tile loaded from the dump after B0 (a barrier after it), the middle as the network runs it, and the tile after the
  middle stored into res (set 1 binding 1); its image stores removed. HMMA lowered as spv_hmma.py does, both forms. The GPU's stand-in for the NPU and its check:
  npu_in, npu_mid and npu_out together are the network, bit for bit.
- npu_out: the network as it is, with each value the middle stores into the tile taken from res at the store's own tile word instead: its matrix work is then dead
  code, which spirv-opt removes.

Set 0 stays the network's own, so the host binds the network's descriptor set and its own set 1 beside it. <key>.npu.json beside them holds what the host sizes its
buffers and the NPU's graph by: tile_words (N), local_size, hmma_calls, middle_stores, layout "frame", frame_base, the luma frame's rows per group row and extra rows
(in_step, in_extra: 24, 10 for fa3033d05c0a41d6) and halves per group across and extra (in_x, in_x_extra: 48, 10), the result frame's rows and halves per group
(out_step 32, out_x 64), the tile's row pitches in halves (in_pitch 72, out_pitch 88: the selftest reads saved tiles by them), and the network: stages (3 or 6),
stride (pixels between patches: 6), block (each patch's output rows and columns: 8), transposed (1: the block holds the last stage's result transposed).

    python3 dm/android/tools/spv_npu_split.py <spv dir> <out dir> [--spirv-val <path>] [--only KEY] [--keys-from DIR]
--keys-from: only the keys with a <key>.spv in DIR (spv_hmma.py's overlay: the modules that have the HMMA helper), so the pack does not read every module of <spv dir>
again (it is I/O: 9 minutes for Ocarina of Time's 6 s of work from a USB disk). Each module written must pass spirv-val; one that does not is left out and named. Exit 1
when any failed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bn_spv as B  # noqa: E402
import spv_android  # noqa: E402
import spv_hmma  # noqa: E402
import spirv_lib  # noqa: E402

OP_CONTROL_BARRIER, OP_FUNCTION_CALL, OP_ARRAY_LENGTH = 224, 57, 68
OP_IADD, OP_ISUB, OP_IMUL, OP_SPEC_CONSTANT_FALSE = 128, 130, 132, 49
OP_UDIV, OP_UMOD, OP_SELECT, OP_ULESS_THAN, OP_LOGICAL_AND = 134, 137, 169, 176, 167
FRAME_BASE = 64                     # the frames start at word 64 (256 bytes): word 0 takes the tile words outside them
# The cuts whose frame geometry is known (the docstring: how each was read), keyed by (tile words, invocations, HMMA calls, middle stores, rows between workgroups).
# in_*: the luma (tile rows, words a tile row, words read a row, rows / words between tiles); out_*: the result (words a tile row, words used a row, rows / words between
# blocks); the network: stages, the patches' stride in pixels, each patch's output block, and whether the block holds the last stage's result transposed (its row
# the result's column: npu_rt.c)
SHAPES = {
    (1408, 128, 176, 8, 24): dict(in_rows=34, in_pitch=36, in_words=29, in_step_y=24, in_step_x=24, out_pitch=44, out_words=32, out_rows=32, out_step_y=32, out_step_x=32,
                                  stages=3, stride=6, block=8, transposed=1),     # fa3033d05c0a41d6 (4/3)
    (1672, 128, 192, 16, 40): dict(in_rows=46, in_pitch=28, in_words=23, in_step_y=40, in_step_x=20, out_pitch=26, out_words=24, out_rows=48, out_step_y=48, out_step_x=24,
                                   stages=6, stride=10, block=12, transposed=0),  # 8df148d58b7cbe8e (1.2)
    (1632, 128, 186, 16, 32): dict(in_rows=40, in_pitch=20, in_words=20, in_step_y=32, in_step_x=16, out_pitch=26, out_words=24, out_rows=48, out_step_y=48, out_step_x=24,
                                   stages=6, stride=8, block=12, transposed=0),   # aad7ea7e5c02f41d (3/2; overlapping patches share their stage-1 slabs: 186 calls, not 192)
    (1632, 128, 192, 16, 24): dict(in_rows=34, in_pitch=20, in_words=17, in_step_y=24, in_step_x=12, out_pitch=26, out_words=24, out_rows=48, out_step_y=48, out_step_x=24,
                                   stages=6, stride=6, block=12, transposed=0),   # 04135bb812a0d66e (2)
    (1632, 128, 192, 16, 28): dict(in_rows=37, in_pitch=20, in_words=19, in_step_y=28, in_step_x=14, out_pitch=26, out_words=24, out_rows=48, out_step_y=48, out_step_x=24,
                                   stages=6, stride=7, block=12, transposed=0),   # b106afba1a18faa9 (12/7)
    (1248, 128, 192, 16, 20): dict(in_rows=31, in_pitch=20, in_words=16, in_step_y=20, in_step_x=10, out_pitch=26, out_words=24, out_rows=48, out_step_y=48, out_step_x=24,
                                   stages=6, stride=5, block=12, transposed=0),   # 7c511cc23ff85d14 (12/5; its tile 1248 words, the result's 48 rows of 26 alone)
}
OP_EXT_INST = 12
CTL = {246, 247, 248, 249, 250, 251, 252, 253, 254, 255}   # loop / selection merge, label, branches, switch, kill, returns, unreachable
SELECTION = {247, 248, 249, 250}                           # selection merge, label, branch, conditional branch: an if-block's
OP_SELECTION_MERGE, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_EXTRACT, OP_UCONVERT, OP_SCONVERT, OP_FUNCTION_PARAMETER = 247, 250, 81, 113, 114, 55
OP_SHIFT_LEFT, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F = 196, 111, 112
OP_MEMBER_DECORATE = 72
DEC_OFFSET, DEC_NON_WRITABLE = 35, 24
BI_NUM_WORKGROUPS, BI_WORKGROUP_ID, BI_LOCAL_ID = 24, 26, 27
SPEC_WEIGHTS = 901
WEIGHT_WORDS = 4096
OPT = ['-O', '--preserve-bindings', '--preserve-interface', '--target-env=vulkan1.1']


class NoCut(Exception):
    pass


class Invalid(NoCut):   # a part spirv-val refused: a fault of the cut, not a module of another shape
    pass


def op(x): return x[0] & 0xffff


def ins(o, *w): return [(1 + len(w)) << 16 | o, *w]


def find_cut(m):
    """The middle: (B0, B1, B2) instruction indices of the barriers, the tile variable and its length, the middle's tile stores (indices), the calls"""
    hfid = next((i for i, n in m.names.items() if n == spv_hmma.NAME.decode()), None)
    if hfid is None: raise NoCut('no HMMA helper')
    a, b = m.function_range(m.entry_function())
    calls = [k for k in range(a, b) if op(m.ins[k]) == OP_FUNCTION_CALL and m.ins[k][3] == hfid]
    if not calls: raise NoCut('the helper is not called from the entry function')
    others = [k for k, x in enumerate(m.ins) if op(x) == OP_FUNCTION_CALL and x[3] == hfid and not a <= k < b]
    if others: raise NoCut('the helper is called outside the entry function')
    bars = [k for k in range(a, b) if op(m.ins[k]) == OP_CONTROL_BARRIER]
    before = [k for k in bars if k < calls[0]]; after = [k for k in bars if k > calls[-1]]
    if len(before) < 2 or not after: raise NoCut('no barrier pair around the calls with one before it')
    b0, b1, b2 = before[-2], before[-1], after[0]
    if any(b1 < k < b2 for k in bars): raise NoCut('a barrier among the calls')
    conds, open_ = [], []   # the conditions of the middle's selection constructs (they must not depend on a call, below); the merge labels of those open
    callset = set(calls)
    for k in range(b0, b2):
        o = op(m.ins[k])
        if k in callset and open_: raise NoCut('a call inside a selection construct (instruction %d)' % k)
        if o not in CTL: continue
        if k < b1 or o not in SELECTION: raise NoCut('a branch or label between the barriers (instruction %d)' % k)
        if o == OP_SELECTION_MERGE: open_.append(m.ins[k][1])
        elif o == OP_BRANCH_CONDITIONAL: conds.append(m.ins[k][1])
        elif o == B.OP_LABEL and open_ and m.ins[k][1] == open_[-1]: open_.pop()
    if open_: raise NoCut('a selection construct across the barrier after the calls')
    # the access chains of the module: pointer → base variable, indices
    chain = {x[2]: (x[3], x[4:]) for x in m.ins if op(x) in (B.OP_ACCESS_CHAIN, B.OP_IN_BOUNDS_ACCESS_CHAIN)}
    wg = {v for v, (ptr, sc) in m.vars.items() if sc == 4}   # Workgroup
    fvars = {v for v, (ptr, sc) in m.vars.items() if sc == B.SC_FUNCTION}
    tile_stores, tiles = [], set()
    for k in range(b1 + 1, b2):
        x = m.ins[k]
        if op(x) == B.OP_STORE:
            p = x[1]
            if p in fvars: continue
            base = chain.get(p, (p, None))[0]
            if base not in wg: raise NoCut('the middle stores outside the workgroup memory and its registers')
            tiles.add(base); tile_stores.append(k)
        elif op(x) == B.OP_LOAD and chain.get(x[3], (x[3], None))[0] in wg: raise NoCut('the middle loads workgroup memory')
        elif op(x) in (B.OP_IMAGE_WRITE,) or 227 <= op(x) <= 242: raise NoCut('the middle writes an image or an atomic')
    if len(tiles) != 1: raise NoCut('the middle stores into %d workgroup arrays' % len(tiles))
    tile = tiles.pop()
    for k in range(b0 + 1, b1):
        x = m.ins[k]
        if op(x) == B.OP_STORE and chain.get(x[1], (x[1], None))[0] == tile: raise NoCut('a store to the tile between the barriers before the middle')
    arr = m.pointee(m.vars[tile][0])[1]
    if m.op(arr) != B.OP_TYPE_ARRAY or m.int_type(m.types[arr][2]) != (32, 0): raise NoCut('the tile is not an array of 32-bit uints')
    n = m.consts[m.types[arr][3]][1][0]
    # what crosses the cut: the middle's values (direct, or through its registers) read after it must not depend on a call
    callres = {m.ins[k][2] for k in calls}
    outs = helper_outputs(m, hfid)   # the helper's parameters it stores through: a call writes those registers
    deps, last = {}, {}
    for k in range(b1 + 1, b2):
        x = m.ins[k]; o = op(x)
        if o == B.OP_STORE: last[x[1]] = x[2]; continue
        if o == OP_FUNCTION_CALL and x[3] == hfid:
            for i in outs: last[x[4 + i]] = x[2]
        r = B.defined_id(x)
        if r is None and len(x) > 2 and o not in (OP_CONTROL_BARRIER,): r = x[2]
        if r is None: continue
        srcs = [last.get(x[3], None)] if o == B.OP_LOAD else list(x[3:])
        deps[r] = [s for s in srcs if s is not None]
    memo = {}
    def tainted(v):
        if v in memo: return memo[v]
        memo[v] = False
        r = v in callres or any(tainted(s) for s in deps.get(v, ()))
        memo[v] = r; return r
    if any(tainted(c) for c in conds): raise NoCut('a branch after the calls depends on a call')
    kept = [k for k in tile_stores if not tainted(m.ins[k][2])]   # the output stage's own stores (a coordinate): they stay where they are
    tile_stores = [k for k in tile_stores if tainted(m.ins[k][2])]
    if not tile_stores: raise NoCut('the middle stores no value of its calls into the tile')
    for k in tile_stores:   # a store's index is one word: tile[i]
        ix = chain.get(m.ins[k][1], (None, None))[1]
        if not ix or len(ix) != 1: raise NoCut('a tile store not through one index')
    a2, b2_ = m.function_range(m.entry_function())
    seen = set()
    for k in range(b2 + 1, b2_):
        x = m.ins[k]
        if op(x) == B.OP_STORE and x[1] in last and x[1] not in seen: seen.add(x[1])   # overwritten before any read: not carried
        if op(x) == B.OP_LOAD and x[3] in last and x[3] not in seen:
            seen.add(x[3])
            if tainted(last[x[3]]): raise NoCut('a register the middle writes from a call is read after it')
        for v in x[1:]:
            if v in deps and tainted(v): raise NoCut('a value of the middle that depends on a call is used after it')
    return dict(b0=b0, b1=b1, b2=b2, tile=tile, n=n, stores=tile_stores, kept=len(kept), calls=len(calls), step_y=group_step_y(m, a, b))


def helper_outputs(m, fid):
    """The indices of the parameters function fid stores through (directly or through an access chain)"""
    a, b = m.function_range(fid)
    params = [x[2] for x in m.ins[a:b] if op(x) == OP_FUNCTION_PARAMETER]
    base = {p: p for p in params}
    for x in m.ins[a:b]:
        if op(x) in (B.OP_ACCESS_CHAIN, B.OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] in base: base[x[2]] = base[x[3]]
    written = {base[x[1]] for x in m.ins[a:b] if op(x) == B.OP_STORE and x[1] in base}
    return [i for i, p in enumerate(params) if p in written]


def group_step_y(m, a, b):
    """The rows between workgroups: the coefficient of gl_WorkGroupID.y in the first integer the entry function (instructions a to b) converts to a float (the
    luma's first texture coordinate, 24 gy + 2 r - 5 in fa3033d05c0a41d6), followed through loads, its own variables, conversions, multiplications and shifts by
    constants, sums and differences; None without one"""
    var, mem = m.builtin_var(B.SC_INPUT, BI_WORKGROUP_ID)
    if var is None or mem is not None: return None
    k_of = lambda v: m.consts[v][1][0] if v in m.consts and len(m.consts[v][1]) == 1 else None
    coef, whole = {}, set()
    for k in range(a, b):
        x = m.ins[k]; o = op(x)
        if o == B.OP_LOAD and x[3] == var: whole.add(x[2])
        elif o in (B.OP_ACCESS_CHAIN, B.OP_IN_BOUNDS_ACCESS_CHAIN) and x[3] == var and len(x) == 5 and k_of(x[4]) == 1: coef[('p', x[2])] = 1
        elif o == B.OP_LOAD and x[3] in coef: coef[x[2]] = coef[x[3]]
        elif o == B.OP_LOAD and ('p', x[3]) in coef: coef[x[2]] = 1
        elif o == OP_COMPOSITE_EXTRACT and x[3] in whole and x[4:] == [1]: coef[x[2]] = 1
        elif o == B.OP_STORE:
            if x[2] in coef: coef[x[1]] = coef[x[2]]
            else: coef.pop(x[1], None)
        elif o in (B.OP_BITCAST, OP_UCONVERT, OP_SCONVERT, B.OP_COPY_OBJECT) and x[3] in coef: coef[x[2]] = coef[x[3]]
        elif o == OP_IMUL and (x[3] in coef) != (x[4] in coef):
            c, v = (x[4], x[3]) if x[3] in coef else (x[3], x[4])
            if k_of(c) is not None: coef[x[2]] = coef[v] * k_of(c)
        elif o == OP_SHIFT_LEFT and x[3] in coef and k_of(x[4]) is not None: coef[x[2]] = coef[x[3]] << k_of(x[4])
        elif o in (OP_IADD, OP_ISUB) and (x[3] in coef or x[4] in coef):
            coef[x[2]] = coef.get(x[3], 0) + (1 if o == OP_IADD else -1) * coef.get(x[4], 0)
        elif o in (OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F) and coef.get(x[3]): return coef[x[3]]
    return None


class Gen:
    """New declarations and the instructions inserted into the entry function"""
    def __init__(self, m):
        self.m = m
        self.u32 = m.add_type(B.OP_TYPE_INT, 32, 0)
        self.v3 = m.add_type(B.OP_TYPE_VECTOR, self.u32, 3)
        self.ls = next(md[1] for md in m.modes if md[0] == 17)   # LocalSize x (y, z must be 1)
        if [md[2:4] for md in m.modes if md[0] == 17][0] != [1, 1]: raise NoCut('the workgroup is not one row')
        self.ptr_u_in = m.add_type(B.OP_TYPE_POINTER, B.SC_INPUT, self.u32)
        self.wid = self.builtin(BI_WORKGROUP_ID); self.nwg = self.builtin(BI_NUM_WORKGROUPS); self.lid = self.builtin(BI_LOCAL_ID)
        self.code = []

    def builtin(self, bi):
        m = self.m
        v, mem = m.builtin_var(B.SC_INPUT, bi)
        if v is not None and mem is None: return v
        ptr = m.add_type(B.OP_TYPE_POINTER, B.SC_INPUT, self.v3)
        v = m.new_id(); m._insert_decl(ins(B.OP_VARIABLE, ptr, v, B.SC_INPUT))
        m.vars[v] = (ptr, B.SC_INPUT)
        self.decorate(v, B.DEC_BUILTIN, bi)
        e = m.entry; k = m.ins.index(e); e2 = [((len(e) + 1) << 16) | (e[0] & 0xffff), *e[1:], v]; m.ins[k] = e2; m.entry = e2
        return v

    def decorate(self, target, *w):
        m = self.m
        at = next(k for k, x in enumerate(m.ins) if 19 <= op(x) <= 39 or op(x) in (B.OP_CONSTANT, B.OP_VARIABLE))
        m.ins.insert(at, ins(B.OP_DECORATE, target, *w))

    def buffer(self, binding, writable=True):   # a new BufferBlock { uint[] } in set 1 (a struct of its own, so the network's NonWritable decorations stay off it)
        m = self.m
        rt = m.add_type(B.OP_TYPE_RUNTIME_ARRAY, self.u32)
        if not any(op(x) == B.OP_DECORATE and x[1] == rt and x[2] == 6 for x in m.ins): self.decorate(rt, 6, 4)   # ArrayStride 4
        st = m.new_id(); m._insert_decl(ins(B.OP_TYPE_STRUCT, st, rt)); m.types[st] = ins(B.OP_TYPE_STRUCT, st, rt)
        self.decorate(st, B.DEC_BUFFER_BLOCK)
        at = next(k for k, x in enumerate(m.ins) if 19 <= op(x) <= 39 or op(x) in (B.OP_CONSTANT, B.OP_VARIABLE))
        m.ins.insert(at, ins(OP_MEMBER_DECORATE, st, 0, DEC_OFFSET, 0))
        if not writable: m.ins.insert(at, ins(OP_MEMBER_DECORATE, st, 0, DEC_NON_WRITABLE))
        ptr = m.new_id(); m._insert_decl(ins(B.OP_TYPE_POINTER, ptr, B.SC_UNIFORM, st)); m.types[ptr] = ins(B.OP_TYPE_POINTER, ptr, B.SC_UNIFORM, st)
        v = m.new_id(); m._insert_decl(ins(B.OP_VARIABLE, ptr, v, B.SC_UNIFORM)); m.vars[v] = (ptr, B.SC_UNIFORM)
        self.decorate(v, B.DEC_SET, 1); self.decorate(v, B.DEC_BINDING, binding)
        return v

    def c(self, v): return self.m.add_const(self.u32, v)

    def emit(self, o, ty, *w):   # an instruction with a result: its id
        r = self.m.new_id(); self.code.append(ins(o, ty, r, *w)); return r

    def comp(self, var, i):   # component i of a uvec3 builtin
        p = self.emit(B.OP_ACCESS_CHAIN, self.ptr_u_in, var, self.c(i)); return self.emit(B.OP_LOAD, self.u32, p)

    def group(self):   # y * groups across + x
        return self.emit(OP_IADD, self.u32, self.emit(OP_IMUL, self.u32, self.comp(self.wid, 1), self.comp(self.nwg, 0)), self.comp(self.wid, 0))

    def ptr(self, sc):
        return self.m.add_type(B.OP_TYPE_POINTER, sc, self.u32)

    def u(self, o, a, b): return self.emit(o, self.u32, a, b)

    def frame_index(self, i, pitch, words, rows, step_y, step_x, width):   # the frame word of tile word i (FRAME_BASE + ...), or 0 outside the tile's part
        r, c = self.u(OP_UDIV, i, self.c(pitch)), self.u(OP_UMOD, i, self.c(pitch))
        gx, gy = self.comp(self.wid, 0), self.comp(self.wid, 1)
        row = self.u(OP_IADD, self.u(OP_IMUL, gy, self.c(step_y)), r)
        col = self.u(OP_IADD, self.u(OP_IMUL, gx, self.c(step_x)), c)
        at = self.u(OP_IADD, self.c(FRAME_BASE), self.u(OP_IADD, self.u(OP_IMUL, row, width), col))
        b = self.m.add_type(B.OP_TYPE_BOOL)
        inside = self.emit(OP_ULESS_THAN, b, c, self.c(words))
        if rows is not None: inside = self.emit(OP_LOGICAL_AND, b, inside, self.emit(OP_ULESS_THAN, b, r, self.c(rows)))
        return self.emit(OP_SELECT, self.u32, inside, at, self.c(0))

    def in_index(self, i, s):   # the luma frame: in_step_x G + in_words - in_step_x words a row (fa3033d05c0a41d6: 24 G + 5)
        w = self.u(OP_IADD, self.u(OP_IMUL, self.comp(self.nwg, 0), self.c(s['in_step_x'])), self.c(s['in_words'] - s['in_step_x']))
        return self.frame_index(i, s['in_pitch'], s['in_words'], s['in_rows'], s['in_step_y'], s['in_step_x'], w)

    def out_index(self, i, s):   # the result frame: out_step_x G words a row (fa3033d05c0a41d6: 32 G)
        w = self.u(OP_IMUL, self.comp(self.nwg, 0), self.c(s['out_step_x']))
        return self.frame_index(i, s['out_pitch'], s['out_words'], s['out_rows'], s['out_step_y'], s['out_step_x'], w)

    def buf_at(self, buf, index):
        return self.emit(B.OP_ACCESS_CHAIN, self.ptr(B.SC_UNIFORM), buf, self.c(0), index)

    def copy(self, n, src, dst):   # word i of src to word i of dst for i = lid, lid + ls, ... < n: src / dst are functions index → pointer. Past n (a tile that is not a
        # whole number of rows of the workgroup) an invocation copies word n - 1 again: the same value to the same place
        lid = self.comp(self.lid, 0)
        for j in range(-(-n // self.ls)):
            i = self.emit(OP_IADD, self.u32, lid, self.c(j * self.ls)) if j else lid
            if (j + 1) * self.ls > n: i = self.emit(OP_EXT_INST, self.u32, self.glsl(), 38, i, self.c(n - 1))   # UMin
            v = self.emit(B.OP_LOAD, self.u32, src(i)); self.code.append(ins(B.OP_STORE, dst(i), v))

    def glsl(self):
        g = next((x[1] for x in self.m.ins if op(x) == B.OP_EXT_INST_IMPORT), None)
        if g is None: raise NoCut('no GLSL.std.450 import')
        return g

    def insert(self, at):   # the code so far into the entry function before instruction index at
        self.m.ins[at:at] = self.code; n = len(self.code); self.code = []; return n


def undef_calls(m):   # each call of the HMMA helper an undefined value of its type (the helper's scratch array is its own: nothing else reads what it stores)
    hfid = next(i for i, n in m.names.items() if n == spv_hmma.NAME.decode())
    m.ins = [ins(1, x[1], x[2]) if op(x) == OP_FUNCTION_CALL and x[3] == hfid else x for x in m.ins]


def strip_image_writes(m):
    m.ins = [x for x in m.ins if op(x) != B.OP_IMAGE_WRITE]


def build(data, which):
    """which: 'in', 'mid', 'out' → the module's bytes (before spirv-opt); raises NoCut"""
    m = B.Module(data); cut = find_cut(m)
    stores = [m.ins[k] for k in cut['stores']]   # the instructions themselves: their indices move as declarations go in
    b0x, b1x, b2x = (m.ins[cut[k]] for k in ('b0', 'b1', 'b2'))
    g = Gen(m); cut['ls'] = g.ls
    tile, n = cut['tile'], cut['n']
    shape = (n, g.ls, cut['calls'], len(cut['stores']), cut['step_y'])
    if shape not in SHAPES: raise NoCut('a cut of shape %s (tile words, invocations, HMMA calls, middle stores, rows between workgroups): its frame geometry is unknown' % (shape,))
    sh = cut['shape'] = SHAPES[shape]
    tptr = g.ptr(4)
    tile_at = lambda i: g.emit(B.OP_ACCESS_CHAIN, tptr, tile, i)
    # the insert points move as code goes in: found again by identity
    at = lambda x: next(k for k, y in enumerate(m.ins) if y is x)
    if which == 'in':
        dump = g.buffer(0)
        g.copy(n, tile_at, lambda i: g.buf_at(dump, g.in_index(i, sh)))
        # the weights, when specialization constant 901 is true: every word of the network's read-only storage buffer up to WEIGHT_WORDS, by every workgroup alike
        res = [(v, ptr) for v, (ptr, sc) in m.vars.items() if sc == B.SC_UNIFORM and B.DEC_BUFFER_BLOCK in m.decos.get(m.pointee(ptr)[1], {})]
        ro = [v for v, _ in res if v != dump]
        if len(ro) != 1: raise NoCut('the network has %d storage buffers, not one' % len(ro))
        wts = g.buffer(2)
        sel = 247; lbl = B.OP_LABEL; br, brc = 249, 250
        spec = m.new_id(); m._insert_decl(ins(OP_SPEC_CONSTANT_FALSE, m.add_type(B.OP_TYPE_BOOL), spec)); g.decorate(spec, B.DEC_SPEC_ID, SPEC_WEIGHTS)
        lt, lm, dead = m.new_id(), m.new_id(), m.new_id()
        g.code.append(ins(sel, lm, 0)); g.code.append(ins(brc, spec, lt, lm)); g.code.append(ins(lbl, lt))
        lid = g.comp(g.lid, 0)
        length = g.emit(OP_ARRAY_LENGTH, g.u32, ro[0], 0)
        glsl = next((x[1] for x in m.ins if op(x) == B.OP_EXT_INST_IMPORT), None)
        if glsl is None: raise NoCut('no GLSL.std.450 import')
        cnt = g.emit(OP_EXT_INST, g.u32, glsl, 38, length, g.c(WEIGHT_WORDS))   # UMin(length, WEIGHT_WORDS)
        last = g.emit(OP_ISUB, g.u32, g.emit(OP_EXT_INST, g.u32, glsl, 41, cnt, g.c(1)), g.c(1))   # UMax(count, 1) - 1: the last word copied
        for j in range(WEIGHT_WORDS // g.ls):   # word min(i, count - 1): past the buffer's end the copy repeats its last word, where nothing reads
            i = g.emit(OP_IADD, g.u32, lid, g.c(j * g.ls)) if j else lid
            ii = g.emit(OP_EXT_INST, g.u32, glsl, 38, i, last)
            v = g.emit(B.OP_LOAD, g.u32, g.emit(B.OP_ACCESS_CHAIN, g.ptr(B.SC_UNIFORM), ro[0], g.c(0), ii))
            g.code.append(ins(B.OP_STORE, g.buf_at(wts, i), v))
        g.code.append(ins(br, lm)); g.code.append(ins(lbl, lm))
        # then the shader ends: the rest of its block (the middle and on) becomes a block nothing reaches, which spirv-opt drops with all that follows it
        g.code.append(ins(B.OP_RETURN)); g.code.append(ins(lbl, dead))
        g.insert(at(b1x))
        undef_calls(m)
        strip_image_writes(m)
    elif which == 'mid':
        dump, res = g.buffer(0, writable=False), g.buffer(1)
        g.copy(n, lambda i: g.buf_at(dump, g.in_index(i, sh)), tile_at)   # (words outside the luma frame read word 0: the middle reads none of them)
        g.code.append(list(b0x))   # the barrier again, after the tile is loaded
        g.insert(at(b0x) + 1)
        g.copy(n, tile_at, lambda i: g.buf_at(res, g.out_index(i, sh)))   # (the barrier after the middle has made its stores visible)
        g.insert(at(b2x) + 1)
        strip_image_writes(m)
    else:
        res = g.buffer(1, writable=False)
        chain = {x[2]: x for x in m.ins if op(x) in (B.OP_ACCESS_CHAIN, B.OP_IN_BOUNDS_ACCESS_CHAIN)}
        tyof = {x[2]: x[1] for x in m.ins if len(x) > 2 and not 19 <= op(x) <= 39 and op(x) not in (B.OP_DECORATE, OP_MEMBER_DECORATE, B.OP_NAME, B.OP_STORE, B.OP_ENTRY_POINT, B.OP_EXECUTION_MODE)}
        for s in stores:
            idx = chain[s[1]][4]
            if tyof.get(idx) != g.u32: idx = g.emit(B.OP_BITCAST, g.u32, idx)   # (a bitcast between equal types is not allowed)
            v = g.emit(B.OP_LOAD, g.u32, g.buf_at(res, g.out_index(idx, sh)))
            k = at(s); g.insert(k); s[2] = v
        undef_calls(m)   # the matrix work, now dead: its helper's barriers and scratch stores would keep it otherwise
    m.index()
    return m.data(), cut


def opt(data):
    exe = spv_android.spirv_opt()
    if not exe: raise NoCut('spirv-opt not found')
    if exe == spirv_lib.IN_PROCESS: out, err = spirv_lib.opt(OPT, data)
    else:
        r = subprocess.run([exe, *OPT, '-', '-o', '-'], input=data, capture_output=True, timeout=600)
        out, err = (None if r.returncode else r.stdout), r.stderr.decode(errors='replace')
    if not out or out[:4] != data[:4]: raise NoCut('spirv-opt failed: ' + err[:300])
    return out


def forms(data):
    """[(suffix, module bytes)] for a network module; raises NoCut"""
    out = []
    raw_in, cut = build(data, 'in'); out.append(('npu_in', opt(raw_in)))
    raw_out, _ = build(data, 'out'); out.append(('npu_out', opt(raw_out)))
    raw_mid, _ = build(data, 'mid')
    for suf, quad in (('npu_mid', False), ('npu_mid.qcom', True)):
        low, nl = spv_hmma.rewrite(raw_mid, quad)
        out.append((suf, opt(low if low else raw_mid)))
    return out, cut


def facts(cut):   # <key>.npu.json's values (the docstring above)
    sh = cut['shape']
    return {'tile_words': cut['n'], 'local_size': cut['ls'], 'hmma_calls': cut['calls'], 'middle_stores': len(cut['stores']), 'layout': 'frame', 'frame_base': FRAME_BASE,
            'in_step': sh['in_step_y'], 'in_extra': sh['in_rows'] - sh['in_step_y'], 'in_x': 2 * sh['in_step_x'], 'in_x_extra': 2 * (sh['in_words'] - sh['in_step_x']),
            'out_step': sh['out_step_y'], 'out_x': 2 * sh['out_step_x'], 'in_pitch': 2 * sh['in_pitch'], 'out_pitch': 2 * sh['out_pitch'],
            'stages': sh['stages'], 'stride': sh['stride'], 'block': sh['block'], 'transposed': sh['transposed']}


def parts(data, val, tmp):
    """A network module's files: {'.npu_in.spv': bytes, ..., '.npu.json': bytes}, with its line; NoCut when it is not a network of a known shape, Invalid when a part
    fails spirv-val (val: its path; tmp: a folder for the module it checks)"""
    fs, cut = forms(data)
    for suf, mod in fs:
        ok, err = spv_hmma.valid(val, mod, tmp)
        if not ok: raise Invalid(f'{suf}.spv: spirv-val failed: {err}')
    files = {f'.{suf}.spv': mod for suf, mod in fs}; files['.npu.json'] = (json.dumps(facts(cut)) + '\n').encode()
    sh = cut['shape']
    return files, (f'cut ({cut["calls"]} HMMA calls; tile {cut["n"]} words; {len(cut["stores"])} stores from the middle, {cut["kept"]} of its own kept; '
                   f'{sh["stages"]} stages, patches {sh["stride"]} apart, {sh["block"]}x{sh["block"]} out): ' + ', '.join(f'{s} {len(d) // 4} words' for s, d in fs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('spv'); ap.add_argument('out'); ap.add_argument('--spirv-val', default=spv_android.spirv_val()); ap.add_argument('--only'); ap.add_argument('--keys-from')
    a = ap.parse_args(argv)
    if not a.spirv_val: sys.exit('spirv-val not found: give --spirv-val')
    src, out = Path(a.spv), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        paths = sorted(src / f'{k.stem}.spv' for k in Path(a.keys_from).glob('*.spv') if len(k.stem) == 16) if a.keys_from else sorted(src.glob('*.spv'))
        for p in paths:
            if len(p.stem) != 16 or (a.only and p.stem != a.only) or not p.is_file(): continue
            data = p.read_bytes()
            if spv_hmma.NAME not in data: continue
            try: files, line = parts(data, a.spirv_val, tmp)
            except Invalid as e: bad += 1; print(f'{p.stem}.{e}, left out'); continue
            except NoCut as e: print(f'{p.stem}: not cut: {e}'); continue
            for suf, b in files.items(): (out / f'{p.stem}{suf}').write_bytes(b)
            done += 1; print(f'{p.stem}: {line}')
    print(f'{done} networks cut into {out}; {bad} modules failed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
