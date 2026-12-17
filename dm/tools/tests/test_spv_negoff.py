"""dm/android/spv_negoff.h (a word address (x << k) >> k whose sum x holds a constant negative in 32-k bits, 0x3fffffff for -1, rebuilt with that constant as its negative
32-bit value, for Qualcomm's compiler, which drops the wrap), built for the PC and run on modules assembled with the NDK's spirv-as; spirv-val checks each result, and a
guard after the words it was given checks that it writes no further. Skipped without the NDK.
With DM_SPV_DIR=<a game's packed spv folder>, also run over every module there: each rewritten one must pass spirv-val and keep no such constant under a pair."""
import ctypes
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spv_readonly import NDK, HOST, EXE, REPO   # noqa: E402

GUARD = 0xa5a5a5a5

HEAD = '''OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %ra ArrayStride 4
OpMemberDecorate %ob 0 Offset 0
OpDecorate %ob Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%v3u = OpTypeVector %u32 3
%pv3u = OpTypePointer Input %v3u
%ra = OpTypeRuntimeArray %u32
%ob = OpTypeStruct %ra
%pob = OpTypePointer StorageBuffer %ob
%psu = OpTypePointer StorageBuffer %u32
%gid = OpVariable %pv3u Input
%buf = OpVariable %pob StorageBuffer
%u0 = OpConstant %u32 0
%i2 = OpConstant %i32 2
%u2 = OpConstant %u32 2
%u3 = OpConstant %u32 3
%i7 = OpConstant %i32 7
%k3fff = OpConstant %i32 1073741823
%main = OpFunction %void None %fn
%l = OpLabel
%g = OpLoad %v3u %gid
%gx = OpCompositeExtract %u32 %g 0
%gy = OpCompositeExtract %u32 %g 1
%start = OpBitcast %i32 %gx
%i = OpBitcast %i32 %gy
'''
TAIL = '''%p = OpAccessChain %psu %buf %u0 %idx
%v = OpLoad %u32 %p
%q = OpAccessChain %psu %buf %u0 %gx
OpStore %q %v
OpReturn
OpFunctionEnd
'''
# Ocarina of Time's light list read: int(uint(((start + 0x3fffffff) + i) + base) << 2) >> 2), the sum also stored (its other use keeps the constant)
CLUSTER = HEAD + '''%a = OpIAdd %i32 %start %k3fff
%b = OpIAdd %i32 %a %i
%c = OpIAdd %i32 %b %start
%cu = OpBitcast %u32 %c
%s = OpShiftLeftLogical %u32 %cu %u2
%r = OpShiftRightLogical %u32 %s %u2
%idx = OpBitcast %i32 %r
%q2 = OpAccessChain %psu %buf %u0 %gy
OpStore %q2 %cu
''' + TAIL
# constants already as they are in 30 bits, a pair of other shift amounts, a left shift no right shift pairs: as they are
OTHER = HEAD + '''%a = OpIAdd %i32 %start %i7
%s = OpShiftLeftLogical %i32 %a %i2
%r = OpShiftRightLogical %i32 %s %i2
%b = OpIAdd %i32 %r %k3fff
%s2 = OpShiftLeftLogical %i32 %b %i2
%r2 = OpShiftRightLogical %i32 %s2 %u3
%c = OpIAdd %i32 %r2 %k3fff
%s3 = OpShiftLeftLogical %i32 %c %i2
%idx = OpBitcast %u32 %s3
''' + TAIL


def sext(v, k):
    m = 0xffffffff >> k; lo = v & m
    return (lo | ~m) & 0xffffffff if lo >> (31 - k) & 1 else lo


@unittest.skipUnless(NDK, 'the NDK is not installed')
@unittest.skipIf(os.name == 'nt', 'built with the system clang')
class SpvNegoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST
        cls.spv_as, cls.spv_val, cls.spv_dis = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}', tools / f'spirv-dis{EXE}'
        src = cls.tmp / 'x.c'
        src.write_text('#include "spv_negoff.h"\n__attribute__((visibility("default"))) size_t run(const uint32_t *w, size_t n, void *s, uint32_t *o, size_t cap, size_t *need, int *ns) '
                       '{ return spv_negoff(w, n, s, o, cap, need, ns); }\n')
        cc = ['xcrun', 'clang'] if sys.platform == 'darwin' else [shutil.which('clang') or str(NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin' / 'clang')]
        subprocess.run([*cc, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', src, '-o', cls.tmp / 'x.so'],
                       check=True)
        cls.lib = ctypes.CDLL(str(cls.tmp / 'x.so'))
        cls.lib.run.restype = ctypes.c_size_t
        cls.lib.run.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                                ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_int)]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def asm(self, text, name):
        p = self.tmp / f'{name}.spvasm'; p.write_text(text)
        subprocess.run([self.spv_as, '--target-env', 'vulkan1.1', p, '-o', self.tmp / f'{name}.spv'], check=True)
        return (self.tmp / f'{name}.spv').read_bytes()

    def valid(self, data, name):
        p = self.tmp / f'{name}.out.spv'; p.write_bytes(data)
        r = subprocess.run([self.spv_val, '--target-env', 'vulkan1.1', p], capture_output=True, text=True)
        return r.returncode == 0, r.stderr

    def dis(self, data, name):
        p = self.tmp / f'{name}.d.spv'; p.write_bytes(data)
        return subprocess.run([self.spv_dis, '--raw-id', p], capture_output=True, text=True, check=True).stdout

    def negoff(self, data, short=0):   # → (the rewritten module or None, the shifts whose sums were rebuilt); short: words short of what it asks for
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data)
        s = ctypes.create_string_buffer(43 * w[3] + 16); need = ctypes.c_size_t(); ns = ctypes.c_int()
        self.lib.run(w, n, s, None, 0, ctypes.byref(need), ctypes.byref(ns))
        if not need.value: return None, 0
        cap = need.value - short
        o = (ctypes.c_uint32 * (cap + 64))(*[GUARD] * (cap + 64))
        k = self.lib.run(w, n, s, o, cap, None, ctypes.byref(ns))
        self.assertTrue(all(o[i] == GUARD for i in range(cap, cap + 64)))   # nothing past what it was given
        self.assertLessEqual(k, cap)
        return (bytes(o)[:4 * k] if k else None), ns.value

    def test_the_light_list_read_takes_minus_one(self):
        out, ns = self.negoff(self.asm(CLUSTER, 'cluster'))
        self.assertEqual(ns, 1)
        ok, err = self.valid(out, 'cluster'); self.assertTrue(ok, err)
        d = self.dis(out, 'cluster')
        i32 = re.search(r'(%\d+) = OpTypeInt 32 1\n', d).group(1)
        m1 = re.search(rf'(%\d+) = OpConstant {i32} -1\n', d).group(1)
        self.assertEqual(d.count(' 1073741823\n'), 1)   # the game's constant stays, for the sum's other use
        self.assertEqual(d.count('OpIAdd'), 6)   # the three adds, and the three rebuilt
        add = re.search(rf'(%\d+) = OpIAdd {i32} %\d+ {m1}\n', d).group(1)
        self.assertRegex(d, rf'= OpIAdd {i32} {add} %\d+\n')
        shl = re.search(r'= OpShiftLeftLogical %\d+ (%\d+) %\d+\n', d).group(1)
        self.assertRegex(d, rf'{shl} = OpBitcast %\d+ %\d+\n')
        store = re.findall(r'OpStore %\d+ (%\d+)\n', d)
        self.assertNotIn(shl, store)   # the stored sum is the original one

    def test_other_shapes_are_left_as_they_are(self):
        out, ns = self.negoff(self.asm(OTHER, 'other'))
        self.assertIsNone(out); self.assertEqual(ns, 0)

    def test_short_output_writes_nothing(self):
        out, _ = self.negoff(self.asm(CLUSTER, 'short'), short=1)
        self.assertIsNone(out)

    def test_value_is_the_same(self):   # the identity the rewrite rests on: a left shift by k keeps the low 32-k bits, which a sum takes from its terms' low bits
        rnd = random.Random(7)
        for k in range(1, 32):
            for _ in range(200):
                x, y, c = rnd.getrandbits(32), rnd.getrandbits(32), rnd.getrandbits(32)
                a = ((x + c + y) << k & 0xffffffff) >> k
                self.assertEqual(a, ((x + sext(c, k) + y) << k & 0xffffffff) >> k)
        self.assertEqual(sext(0x3fffffff, 2), 0xffffffff)
        self.assertEqual(sext(0x40000005, 2), 5)

    @unittest.skipUnless(os.environ.get('DM_SPV_DIR'), 'DM_SPV_DIR not set')
    def test_a_games_modules(self):
        d = Path(os.environ['DM_SPV_DIR']); n = done = 0
        for p in sorted(d.glob('*.spv'))[:int(os.environ.get('DM_SPV_MAX', '100000'))]:
            data = p.read_bytes(); out, ns = self.negoff(data)
            if not out: continue
            n += 1; done += ns
            ok, err = self.valid(out, p.stem); self.assertTrue(ok, f'{p.name}: {err}')
            again, _ = self.negoff(out); self.assertIsNone(again, p.name)   # nothing left to rewrite
        print(f'{n} modules, {done} sums')


if __name__ == '__main__':
    unittest.main()
