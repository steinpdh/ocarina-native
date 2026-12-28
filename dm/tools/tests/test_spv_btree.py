"""dm/android/spv_btree.h (every shuffle of a compute module as a broadcast of each lane and a tree of selects, or some of a kernel's reads so and the others by ballots), built for the PC and run on modules assembled with the
NDK's spirv-as; spirv-val checks each result and a small interpreter that the selects pick the lane the index names. Skipped without the NDK.
With DM_SPV_DIR=<a game's packed spv folder>, also over the compute modules there after spv_wide (the Adreno 830's stages), spv_bcall and spv_bcast, as the host runs
them; DM_SPV_KEYS=<keys> names them (the profile's DM_SPV_BTREE when not set)."""
import ctypes
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spv_readonly import NDK, HOST, EXE, REPO   # noqa: E402
from test_spv_bcast import ADRENO_830, ops   # noqa: E402


def profile_entries():   # the kernels the profile names → their masks of reads by broadcasts, None: all of them
    e = [k for l in (REPO / 'dm/games/0400486024DEC000/android_defaults.txt').read_text().splitlines() if l.startswith('DM_SPV_BTREE=') for k in l.split('=')[1].split(',')]
    return [(k.split(':')[0], int(k.split(':')[1], 16) if ':' in k else None) for k in e]
def profile_keys(): return [k for k, _ in profile_entries()]


def module(size=64, typ='uint', helper=False, ballot=False, calls=1, boolean=True):   # value and index from the buffer; the shuffle in the entry point or in a function it calls
    shuffle = f'%r = OpGroupNonUniformShuffle %{typ} %u3 %v %i\n'
    fn = f'%help = OpFunction %{typ} None %fnh\n%v = OpFunctionParameter %{typ}\n%i = OpFunctionParameter %uint\n%hl = OpLabel\n{shuffle}OpReturnValue %r\nOpFunctionEnd\n' if helper else ''
    body = ''.join(f'%r{j} = OpFunctionCall %{typ} %help %mv %mi\n' for j in range(calls)) if helper else shuffle.replace('%v ', '%mv ').replace(' %i\n', ' %mi\n')
    return f'''OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffle
{'OpCapability GroupNonUniformBallot' if ballot else ''}
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize {size} 1 1
OpDecorate %rta ArrayStride 4
OpMemberDecorate %B 0 Offset 0
OpDecorate %B Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fnv = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v2 = OpTypeVector %uint 2
{'%bool = OpTypeBool' if boolean else ''}
%fnh = OpTypeFunction %{typ} %{typ} %uint
%u0 = OpConstant %uint 0
%u1 = OpConstant %uint 1
%u2 = OpConstant %uint 2
%u3 = OpConstant %uint 3
%rta = OpTypeRuntimeArray %uint
%B = OpTypeStruct %rta
%pB = OpTypePointer StorageBuffer %B
%pu = OpTypePointer StorageBuffer %uint
%buf = OpVariable %pB StorageBuffer
{fn}%main = OpFunction %void None %fnv
%l = OpLabel
%pv = OpAccessChain %pu %buf %u0 %u0
%rv = OpLoad %uint %pv
{f'%mv = OpBitcast %float %rv' if typ == 'float' else '%mv = OpCompositeConstruct %v2 %rv %rv' if typ == 'v2' else '%mv = OpCopyObject %uint %rv'}
%pi = OpAccessChain %pu %buf %u0 %u1
%mi = OpLoad %uint %pi
{body}OpReturn
OpFunctionEnd
'''


@unittest.skipIf(NDK is None, 'no Android NDK')
class SpvBtree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST; cls.spv_as, cls.spv_val = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}'
        cls.bin = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        src = cls.tmp / 'b.c'
        export = '__declspec(dllexport)' if os.name == 'nt' else '__attribute__((visibility("default")))'
        src.write_text('#include "spv_wide.h"\n#include "spv_bcall.h"\n#include "spv_bcast.h"\n#include "spv_btree.h"\n'
                       f'{export} size_t scratch(uint32_t bound) {{ return SPV_BTREE_SCRATCH(bound); }}\n'
                       f'{export} size_t room(size_t sites) {{ return SPV_BTREE_ROOM(sites); }}\n'
                       f'{export} size_t count(const uint32_t *w, size_t n, uint32_t *s, size_t *sites) {{ return spv_btree_count(w, n, s, sites); }}\n'
                       f'{export} size_t btree(const uint32_t *w, size_t n, const uint32_t *s, uint32_t *o, size_t cap, size_t sites) {{ return spv_btree(w, n, s, o, cap, sites, 0); }}\n'
                       f'{export} size_t roomm(size_t sites) {{ return SPV_BTREE_ROOM_MIXED(sites); }}\n'
                       f'{export} size_t twins(const uint32_t *w, size_t n, const uint32_t *s, uint32_t *map, uint32_t *o, size_t cap, uint64_t mask, int *calls) {{ return spv_btree_twins(w, n, s, map, o, cap, mask, calls); }}\n'
                       f'{export} size_t mixed(const uint32_t *w, size_t n, const uint32_t *s, uint32_t *o, size_t cap, size_t sites, uint32_t was) {{ return spv_btree(w, n, s, o, cap, sites, was); }}\n'
                       f'{export} size_t wide(const uint32_t *w, size_t n, uint32_t sg, uint32_t *s, uint32_t *o, size_t cap, size_t *need, int *what) '
                       f'{{ return spv_wide(w, n, sg, s, o, cap, need, what); }}\n'
                       f'{export} uint32_t wanted(const uint32_t *w, size_t n, uint32_t sg) {{ return spv_wide_wanted(w, n, sg); }}\n'
                       f'{export} size_t croom(const uint32_t *w, size_t n) {{ return n + SPV_BCALL_EXTRA + SPV_BCALL_SITE * spv_bcall_count(w, n); }}\n'
                       f'{export} size_t bcall(const uint32_t *w, size_t n, uint32_t *s, uint32_t *o, size_t cap, int *sites, int *left) {{ return spv_bcall(w, n, s, o, cap, sites, left); }}\n'
                       f'{export} size_t bcount(const uint32_t *w, size_t n, uint32_t *s, size_t *need) {{ return spv_bcast_count(w, n, s, need); }}\n'
                       f'{export} size_t bcast(const uint32_t *w, size_t n, uint32_t *s, uint32_t *o, size_t cap, int *sites, int *why) {{ return spv_bcast(w, n, s, o, cap, sites, why); }}\n')
        if os.name == 'nt':   # no C library: a DLL linked by lld alone
            subprocess.run([cls.bin / 'clang.exe', '--target=x86_64-pc-windows-msvc', '-ffreestanding', '-nostdlib', '-O1', '-Wall', '-Werror', '-I', REPO / 'dm/android', '-c', src,
                            '-o', cls.tmp / 'b.obj'], check=True)
            subprocess.run([cls.bin / 'ld.lld.exe', '-flavor', 'link', '-dll', '-noentry', f'-out:{cls.tmp / "b.dll"}', str(cls.tmp / 'b.obj')], check=True,
                           env=dict(os.environ, MSYS_NO_PATHCONV='1'))
            cls.lib = ctypes.CDLL(str(cls.tmp / 'b.dll'))
        else:
            cc = ['xcrun', 'clang'] if sys.platform == 'darwin' else [shutil.which('clang') or cls.bin / 'clang']
            subprocess.run([*cc, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', src, '-o', cls.tmp / 'b.so'], check=True)
            cls.lib = ctypes.CDLL(str(cls.tmp / 'b.so'))
        for f in ('scratch', 'room', 'roomm', 'count', 'btree', 'twins', 'mixed', 'wide', 'croom', 'bcall', 'bcount', 'bcast'): getattr(cls.lib, f).restype = ctypes.c_size_t
        cls.lib.scratch.argtypes = [ctypes.c_uint32]; cls.lib.room.argtypes = cls.lib.roomm.argtypes = [ctypes.c_size_t]

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def asm(self, text, name):
        (self.tmp / f'{name}.spvasm').write_text(text)
        subprocess.run([self.spv_as, '--target-env', 'vulkan1.1', self.tmp / f'{name}.spvasm', '-o', self.tmp / f'{name}.spv'], check=True)
        data = (self.tmp / f'{name}.spv').read_bytes(); self.valid(data, name + '_in'); return data

    def valid(self, data, name, env='vulkan1.1'):
        (self.tmp / f'{name}.out.spv').write_bytes(data)
        r = subprocess.run([self.spv_val, '--target-env', env, self.tmp / f'{name}.out.spv'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def run_on(self, data):   # → (the rewritten module or None, its shuffles, the reads through them)
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); ns = self.lib.scratch(w[3]) if data[:4] == b'\x03\x02\x23\x07' else 0
        s = (ctypes.c_uint32 * (ns + 64))(*[0x5a5a5a5a] * (ns + 64)); sites = ctypes.c_size_t(); reads = self.lib.count(w, ctypes.c_size_t(n), s, ctypes.byref(sites))
        cap = n + self.lib.room(sites.value); o = (ctypes.c_uint32 * (cap + 64))(*[0xa5a5a5a5] * (cap + 64))
        k = self.lib.btree(w, ctypes.c_size_t(n), s, o, ctypes.c_size_t(cap), sites) if sites.value else 0
        self.assertEqual(list(o[cap:]), [0xa5a5a5a5] * 64, 'written past the words it asked for'); self.assertEqual(list(s[ns:]), [0x5a5a5a5a] * 64, 'scratch written past its end')
        return (bytes(o)[:4 * k] if k else None), sites.value, reads

    def run_mixed(self, data, mask):   # as the host: the functions doubled, then both forms → (the module or None, the calls it counted)
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); ns = self.lib.scratch(w[3]); Z = ctypes.c_size_t
        s = (ctypes.c_uint32 * (ns + 64))(*[0x5a5a5a5a] * (ns + 64)); sites = Z(); self.lib.count(w, Z(n), s, ctypes.byref(sites)); m = (ctypes.c_uint32 * (w[3] + 64))(*[0x5a5a5a5a] * (w[3] + 64))
        d = (ctypes.c_uint32 * (2 * n + 64))(*[0xa5a5a5a5] * (2 * n + 64)); calls = ctypes.c_int(); k = self.lib.twins(w, Z(n), s, m, d, Z(2 * n), ctypes.c_uint64(mask), ctypes.byref(calls))
        self.assertEqual(list(d[2 * n:]), [0xa5a5a5a5] * 64); self.assertEqual(list(m[w[3]:]), [0x5a5a5a5a] * 64)
        if not k: return None, calls.value
        self.valid(bytes(d)[:4 * k], 'twins', env='vulkan1.3'); s = (ctypes.c_uint32 * self.lib.scratch(d[3]))(); self.lib.count(d, Z(k), s, ctypes.byref(sites)); cap = k + self.lib.roomm(sites.value)
        o = (ctypes.c_uint32 * (cap + 64))(*[0xa5a5a5a5] * (cap + 64)); k = self.lib.mixed(d, Z(k), s, o, Z(cap), sites, ctypes.c_uint32(w[3])); self.assertTrue(k)
        self.assertEqual(list(o[cap:]), [0xa5a5a5a5] * 64, 'written past the words it asked for'); return bytes(o)[:4 * k], calls.value

    def lanes(self, data, values, index):   # the entry point's straight-line code on every lane at once, its loads the values and then the index → each call's results, and its broadcasts
        M = 0xffffffff; N = len(values); fns, glob, cur, ent = {}, {}, None, None
        for op, x in ops(data):
            if op == 15: ent = x[2]
            elif op == 43: glob[x[2]] = [x[3]] * N
            if op == 54: cur = fns[x[2]] = []
            if cur is not None: cur.append((op, x))
        loads = [values, index]; out = []
        def call(f, args):
            v = dict(glob); it = iter(args); nb = 0
            for op, x in fns[f]:
                g = lambda i: v[x[i]]   # noqa: B023
                if op == 55: v[x[2]] = next(it)
                elif op == 61: v[x[2]] = loads.pop(0)
                elif op in (83, 124): v[x[2]] = g(3)
                elif op == 57: v[x[2]], b = call(x[3], [v[a] for a in x[4:]]); out.append((v[x[2]], b))
                elif op == 337: v[x[2]] = [g(4)[g(5)[0]]] * N; nb += 1
                elif op == 339: b = [sum(g(4)[l] << (l - 32 * q) for l in range(32 * q, min(N, 32 * q + 32))) for q in range(4)]; v[x[2]] = [b] * N
                elif op == 81: v[x[2]] = [c[x[4]] for c in g(3)]
                elif op == 199: v[x[2]] = [a & b for a, b in zip(g(3), g(4))]
                elif op == 197: v[x[2]] = [a | b for a, b in zip(g(3), g(4))]
                elif op == 132: v[x[2]] = [a * b & M for a, b in zip(g(3), g(4))]
                elif op == 194: v[x[2]] = [a >> b for a, b in zip(g(3), g(4))]
                elif op == 171: v[x[2]] = [a != b for a, b in zip(g(3), g(4))]
                elif op == 169: v[x[2]] = [b if a else c for a, b, c in zip(g(3), g(4), g(5))]
                elif op == 254: return v[x[1]], nb
            return None, nb
        call(ent, []); return out

    def test_some_reads_by_ballots(self):   # the calls of the mask by broadcasts, the others by ballots: the value of the lane each names either way
        for size, n in ((64, 64), (32, 32)):
            for typ in ('uint', 'float'):
                data = self.asm(module(size, typ, helper=True, calls=5), f'x{size}{typ}'); out, calls = self.run_mixed(data, 0b01010); assert out is not None; self.assertEqual(calls, 5)
                self.valid(out, f'x{size}{typ}'); self.assertFalse([op for op, x in ops(out) if op == 345])
                vals = [(0x9e3779b9 * (l + 1)) & 0xffffffff for l in range(n)]; idx = [(l * 7 + 3) % n for l in range(n)]; got = self.lanes(out, vals, idx)
                self.assertEqual([r for r, _ in got], [[vals[i] for i in idx]] * 5); self.assertEqual([b for _, b in got], [0, n, 0, n, 0])

    def test_a_function_it_cannot_double(self):   # one with control flow or a literal among its operands: left as it is
        t = module(helper=True, calls=2).replace('OpReturnValue %r', '%c2 = OpCompositeConstruct %v2 %r %r\n%e = OpCompositeExtract %uint %c2 1\nOpReturnValue %e')
        self.assertEqual(self.run_mixed(self.asm(t, 'lit'), 1)[0], None)

    def picks(self, data, result, index_id, index):   # which lane's broadcast the id result holds when index_id is index
        v = {index_id: index}
        for op, x in ops(data):
            if op == 43: v[x[2]] = x[3]
            elif op == 337: v[x[2]] = ('lane', v[x[5]], x[4])   # OpGroupNonUniformBroadcast
            elif op == 199 and x[3] in v and x[4] in v: v[x[2]] = v[x[3]] & v[x[4]]
            elif op == 171 and x[3] in v and x[4] in v: v[x[2]] = v[x[3]] != v[x[4]]
            elif op == 169 and x[3] in v: v[x[2]] = v[x[4]] if v[x[3]] else v[x[5]]
        return v[result]

    def test_every_lane(self):   # the lane the index names, for a whole subgroup and for a workgroup that fills half of one
        for size, lanes in ((64, 64), (96, 64), (32, 32), (8, 32)):
            for typ in ('uint', 'float'):
                data = self.asm(module(size, typ), f'm{size}{typ}'); out, sites, reads = self.run_on(data); assert out is not None; self.assertEqual((sites, reads), (1, 1))
                self.valid(out, f'm{size}{typ}'); sh = next(x for op, x in ops(data) if op == 345)
                self.assertFalse([op for op, x in ops(out) if op == 345]); self.assertEqual(sum(op == 337 for op, x in ops(out)), lanes)
                for lane in range(lanes): self.assertEqual(self.picks(out, sh[2], sh[5], lane), ('lane', lane, sh[4]))
                self.assertEqual(self.run_on(out)[0], None)

    def test_reads(self):   # a function's shuffle counts once for each call
        out, sites, reads = self.run_on(self.asm(module(helper=True, calls=7), 'h')); assert out is not None; self.assertEqual((sites, reads), (1, 7)); self.valid(out, 'h')

    def test_declarations(self):   # the capability and the bool type only where the module has none
        for ballot in (False, True):
            for boolean in (False, True):
                out = self.run_on(self.asm(module(ballot=ballot, boolean=boolean), f'd{ballot}{boolean}'))[0]; assert out is not None; self.valid(out, f'd{ballot}{boolean}')
                self.assertEqual((sum(op == 17 and x[1] == 64 for op, x in ops(out)), sum(op == 20 for op, x in ops(out))), (1, 1))

    def test_vectors_stay(self): self.assertEqual(self.run_on(self.asm(module(typ='v2'), 'v'))[:2], (None, 0))

    def test_profile(self):   # keys the host can find: 16 hex digits each, once; a mask names at least one read
        k = profile_keys(); self.assertTrue(k); self.assertEqual(len(k), len(set(k))); self.assertNotIn(0, [m for _, m in profile_entries()])
        for x in k: self.assertRegex(x, '^[0-9a-f]{16}$')

    def test_not_a_module(self): self.assertIsNone(self.run_on(b'\x00' * 40)[0])

    @unittest.skipUnless(os.environ.get('DM_SPV_DIR'), 'DM_SPV_DIR not set')
    def test_game_modules(self):
        keys = (os.environ.get('DM_SPV_KEYS') or ','.join(profile_keys())).replace(',', ' ').split(); d = Path(os.environ['DM_SPV_DIR']); files = [d / f'{k}.spv' for k in keys]; self.assertTrue(files)
        got = []; lib = self.lib; Z = ctypes.c_size_t
        for f in files:
            data = f.read_bytes()
            if not any(op == 15 and x[1] == 5 for op, x in ops(data)[:64]): continue   # compute modules only
            n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); s = (ctypes.c_uint32 * (2 * w[3]))(); need = Z(); what = ctypes.c_int()
            lib.wide(w, Z(n), ADRENO_830, s, None, Z(0), ctypes.byref(need), ctypes.byref(what))
            if not need.value: continue
            o = (ctypes.c_uint32 * need.value)(); k = lib.wide(w, Z(n), ADRENO_830, s, o, need, ctypes.byref(need), ctypes.byref(what))
            if not k: continue
            a, b = ctypes.c_int(), ctypes.c_int(); cap = lib.croom(o, Z(k)); s = (ctypes.c_uint32 * (6 * o[3] + 80))(); c = (ctypes.c_uint32 * cap)(); kc = lib.bcall(o, Z(k), s, c, Z(cap), ctypes.byref(a), ctypes.byref(b))
            if kc: o, k = c, kc
            s = (ctypes.c_uint32 * (2 * o[3] + 80))()
            if lib.bcount(o, Z(k), s, ctypes.byref(need)):
                c = (ctypes.c_uint32 * need.value)(); kc = lib.bcast(o, Z(k), s, c, need, ctypes.byref(a), ctypes.byref(b))
                if kc: o, k = c, kc
            s = (ctypes.c_uint32 * lib.scratch(o[3]))(); sites = Z(); reads = lib.count(o, Z(k), s, ctypes.byref(sites))
            if not reads: continue
            got.append((reads, f.name[:16])); out = self.run_on(bytes(o)[:4 * k])[0]; assert out is not None; self.valid(out, f.name[:16], env='vulkan1.3')
            mask = dict(profile_entries()).get(f.name[:16])
            if mask is not None: mx, calls = self.run_mixed(bytes(o)[:4 * k], mask); assert mx is not None; self.assertGreaterEqual(calls, mask.bit_length()); self.valid(mx, f.name[:16] + 'x', env='vulkan1.3')
        got.sort(reverse=True); self.assertEqual(len(got), len(files)); print('reads of a run-time lane:', ' '.join(f'{k}:{r}' for r, k in got))


if __name__ == '__main__':
    unittest.main()
