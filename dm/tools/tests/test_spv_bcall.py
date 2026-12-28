"""dm/android/spv_bcall.h (a call of the translator's shuffle helper with a lane known at the call as two broadcasts), built for the PC and run on modules assembled
with the NDK's spirv-as; spirv-val checks each result. Skipped without the NDK.
With DM_SPV_DIR=<a game's packed spv folder>, also over every compute module there after spv_wide (the Adreno 830's stages), as the host runs them; DM_SPV_KEYS=<keys>
keeps it to those."""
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

# The translator's helper after spv_wide: (value, lane, mask, valid flag) → the value of lane k of the warp, k from the lane and the mask, the flag -1 or 0
HELPER = '''%help = OpFunction %int None %fnh
%a0 = OpFunctionParameter %pfi
%a1 = OpFunctionParameter %pfi
%a2 = OpFunctionParameter %pfi
%a3 = OpFunctionParameter %pfi
%hl = OpLabel
%v0 = OpVariable %pfi Function
%v1 = OpVariable %pfu Function
%v2 = OpVariable %pff Function
%h1 = OpLoad %int %a2
%h2 = OpBitwiseAnd %int %h1 %i31
OpStore %v0 %h2
%h3 = OpShiftRightLogical %int %h1 %i8
%h4 = OpBitcast %uint %h3
OpStore %v1 %h4
%h5 = OpLoad %uint %v1
%h6 = OpBitcast %int %h5
%h7 = OpBitwiseAnd %int %h6 %i31
%h8 = OpLoad %uint %lane
%h9 = OpBitwiseAnd %uint %h8 %u31
%ha = OpBitcast %float %h9
%hb = OpBitcast %int %ha
%hc = OpBitwiseAnd %int %hb %h7
%hd = OpNot %int %h7
%he = OpLoad %int %v0
%hf = OpBitwiseAnd %int %he %hd
%hg = OpBitwiseOr %int %hf %hc
%hh = OpLoad %int %a1
%hi = OpBitwiseAnd %int %hh %hd
%hj = OpBitwiseOr %int %hi %hc
%hk = OpBitcast %uint %hj
%hm = OpBitcast %uint %hg
%hn = OpULessThanEqual %bool %hk %hm
%ho = OpSelect %int %hn %im1 %i0
OpStore %a3 %ho
%hp = OpLoad %int %a0
%hq = OpBitcast %float %hp
%hr = OpLoad %uint %lane
%hs = OpBitwiseAnd %uint %hr %m
%ht = OpBitwiseOr %uint %hk %hs
%hu = OpGroupNonUniformShuffle %float %u3 %hq %ht
OpStore %v2 %hu
%hv = OpLoad %float %v2
%hw = OpBitcast %int %hv
%hx = OpLoad %int %a0
%hy = OpSelect %int %hn %hw %hx
OpReturnValue %hy
OpFunctionEnd
'''


def call(j, lane, mask='%i31', between=''):   # call j: the value, the lane and the mask stored, then the helper; what it returns and its flag summed
    return f'''OpStore %x0 %iv
OpStore %x1 {lane}
OpStore %x2 {mask}
{between}%r{j} = OpFunctionCall %int %help %x0 %x1 %x2 %x3
%g{j} = OpLoad %int %x3
%t{j} = OpIAdd %int %r{j} %g{j}
%o{j} = OpBitcast %uint %t{j}
%p{j} = OpAccessChain %pu %buf %i0 %u{j}
OpStore %p{j} %o{j}
'''


def module(calls, helper=HELPER):
    return '''OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %lane
OpExecutionMode %main LocalSize 64 1 1
OpName %help "help"
OpName %x3 "x3"
''' + ''.join(f'OpName %r{j} "r{j}"\n' for j in range(8) if f'%r{j} = ' in calls) + '''OpDecorate %lane BuiltIn SubgroupLocalInvocationId
OpDecorate %rta ArrayStride 4
OpMemberDecorate %B 0 Offset 0
OpDecorate %B Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fnv = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%float = OpTypeFloat 32
%bool = OpTypeBool
%pfi = OpTypePointer Function %int
%pfu = OpTypePointer Function %uint
%pff = OpTypePointer Function %float
%fnh = OpTypeFunction %int %pfi %pfi %pfi %pfi
''' + ''.join(f'%u{k} = OpConstant %uint {k}\n' for k in (0, 1, 2, 3, 4, 5, 6, 7, 31)) + ''.join(f'%i{k} = OpConstant %int {k}\n' for k in (0, 5, 8, 9, 17, 31, 40, 7967)) + '''%im1 = OpConstant %int -1
%m = OpConstant %uint 4294967264
%pin = OpTypePointer Input %uint
%lane = OpVariable %pin Input
%rta = OpTypeRuntimeArray %uint
%B = OpTypeStruct %rta
%pB = OpTypePointer StorageBuffer %B
%pu = OpTypePointer StorageBuffer %uint
%buf = OpVariable %pB StorageBuffer
''' + helper + '''%main = OpFunction %void None %fnv
%l = OpLabel
%x0 = OpVariable %pfi Function
%x1 = OpVariable %pfi Function
%x2 = OpVariable %pfi Function
%x3 = OpVariable %pfi Function
%ld = OpLoad %uint %lane
%iv = OpBitcast %int %ld
''' + calls + '''OpReturn
OpFunctionEnd
'''


@unittest.skipIf(NDK is None, 'no Android NDK')
class SpvBcall(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST; cls.spv_as, cls.spv_val, cls.spv_dis = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}', tools / f'spirv-dis{EXE}'
        cls.bin = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        src = cls.tmp / 'b.c'
        export = '__declspec(dllexport)' if os.name == 'nt' else '__attribute__((visibility("default")))'
        src.write_text('#include "spv_wide.h"\n#include "spv_bcall.h"\n'
                       f'{export} size_t room(const uint32_t *w, size_t n) {{ return n + SPV_BCALL_EXTRA + SPV_BCALL_SITE * spv_bcall_count(w, n); }}\n'
                       f'{export} size_t scratch(uint32_t bound) {{ return SPV_BCALL_SCRATCH(bound); }}\n'
                       f'{export} size_t bcall(const uint32_t *w, size_t n, uint32_t *s, uint32_t *o, size_t cap, int *sites, int *left) {{ return spv_bcall(w, n, s, o, cap, sites, left); }}\n'
                       f'{export} size_t wide(const uint32_t *w, size_t n, uint32_t sg, uint32_t *s, uint32_t *o, size_t cap, size_t *need, int *what) '
                       f'{{ return spv_wide(w, n, sg, s, o, cap, need, what); }}\n'
                       f'{export} uint32_t wanted(const uint32_t *w, size_t n, uint32_t sg) {{ return spv_wide_wanted(w, n, sg); }}\n')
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
        for f in ('room', 'scratch', 'bcall', 'wide'): getattr(cls.lib, f).restype = ctypes.c_size_t
        cls.lib.scratch.argtypes = [ctypes.c_uint32]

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

    def dis(self, data, name):
        (self.tmp / f'{name}.d.spv').write_bytes(data)
        return [l.strip() for l in subprocess.run([self.spv_dis, '--no-header', self.tmp / f'{name}.d.spv'], capture_output=True, text=True, check=True).stdout.splitlines()]

    def run_on(self, data):   # → (the rewritten module or None, calls taken, helper calls left)
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); cap = self.lib.room(w, ctypes.c_size_t(n)); ns = self.lib.scratch(w[3])
        s = (ctypes.c_uint32 * (ns + 64))(*[0x5a5a5a5a] * (ns + 64)); o = (ctypes.c_uint32 * (cap + 64))(*[0xa5a5a5a5] * (cap + 64)); sites, left = ctypes.c_int(-1), ctypes.c_int(-1)
        k = self.lib.bcall(w, ctypes.c_size_t(n), s, o, ctypes.c_size_t(cap), ctypes.byref(sites), ctypes.byref(left))
        self.assertEqual(list(o[cap:]), [0xa5a5a5a5] * 64, 'written past the words it asked for'); self.assertEqual(list(s[ns:]), [0x5a5a5a5a] * 64, 'scratch written past its end')
        return (bytes(o)[:4 * k] if k else None), sites.value, left.value

    def test_fixed_lanes(self):   # lanes 5, 0 and 17 at the call; one the invocation works out stays a call
        out, sites, left = self.run_on(self.asm(module(call(0, '%i5') + call(1, '%i0') + call(2, '%iv') + call(3, '%i17')), 'm'))
        assert out is not None; self.assertEqual((sites, left), (3, 1)); self.valid(out, 'm')
        d = self.dis(out, 'm'); consts = {l.split(' = ')[0]: int(l.split()[-1]) for l in d if ' = OpConstant %' in l and '%float' not in l}
        self.assertEqual([consts[l.split()[-1]] for l in d if 'OpGroupNonUniformBroadcast' in l], [5, 37, 0, 32, 17, 49])   # lane k, then 32 + k, in the calls' order
        self.assertEqual([l.split(' = ')[0] for l in d if 'OpFunctionCall' in l], ['%r2'])
        self.assertEqual({l.split(' = ')[0] for l in d if ' = OpSelect ' in l and l.startswith('%r')}, {'%r0', '%r1', '%r3'})   # the results keep their ids
        self.assertEqual([consts[l.split()[-1]] for l in d if l.startswith('OpStore %x3 ')], [-1] * 3)   # each a valid lane
        self.assertIn('OpCapability GroupNonUniformBallot', d)
        i = next(j for j, l in enumerate(d) if l.startswith('%r0 = ')); w = d[i - 6:i]   # the second broadcast where the warp's first lane is not 0
        self.assertIn('OpINotEqual', w[5]); self.assertEqual(d[i].split()[-2:], [w[4].split(' = ')[0], w[3].split(' = ')[0]])
        self.assertIsNone(self.run_on(out)[0])

    def test_masks(self):   # a mask whose bits 8-12 keep the lane's own is no fixed lane; a lane over the mask's last gives the value itself; both stay
        out, sites, left = self.run_on(self.asm(module(call(0, '%i5', '%i7967') + call(1, '%i9', '%i8') + call(2, '%i5', '%i8')), 'mask'))
        assert out is not None; self.assertEqual((sites, left), (1, 2)); self.valid(out, 'mask')
        self.assertEqual([l.split(' = ')[0] for l in self.dis(out, 'mask') if 'OpFunctionCall' in l], ['%r0', '%r1'])

    def test_lane_over_31(self):
        out, sites, left = self.run_on(self.asm(module(call(0, '%i40')), 'l40')); self.assertIsNone(out); self.assertEqual(sites, 0)

    def test_what_a_block_or_a_call_changes(self):   # what a variable holds is known within a block, and not past a call that takes it
        out, sites, left = self.run_on(self.asm(module(call(0, '%i5', between='OpBranch %n1\n%n1 = OpLabel\n')), 'blk')); self.assertIsNone(out)
        again = '%r1 = OpFunctionCall %int %help %x0 %x1 %x2 %x1\nOpStore %x2 %i31\n'   # its flag into the lane's variable
        out, sites, left = self.run_on(self.asm(module(call(0, '%iv', between=again)), 'chg')); self.assertIsNone(out)
        out, sites, left = self.run_on(self.asm(module(call(0, '%i5', between=again)), 'chg2'))   # that first call is taken; the lane it leaves (-1) is not one the second may take
        assert out is not None; self.assertEqual((sites, left), (1, 1)); self.valid(out, 'chg2')

    def test_other_helpers(self):   # a lane by the invocation's own (SHFL's other modes), a flag read back, two shuffles: calls
        for name, a, b in (('xor', '%hi = OpBitwiseAnd %int %hh %hd', '%hz = OpBitwiseXor %int %hh %hb\n%hi = OpBitwiseAnd %int %hz %hd'),
                           ('flag', '%hy = OpSelect %int %hn %hw %hx', '%hz = OpLoad %int %a3\n%hy = OpSelect %int %hn %hz %hx'),
                           ('two', '%hw = OpBitcast %int %hv', '%hz = OpGroupNonUniformShuffle %float %u3 %hq %ht\n%hw = OpBitcast %int %hz')):
            self.assertEqual(HELPER.count(a), 1); out, sites, left = self.run_on(self.asm(module(call(0, '%i5'), HELPER.replace(a, b)), name)); self.assertIsNone(out, name)

    def test_not_a_module(self): self.assertIsNone(self.run_on(b'\x00' * 40)[0])

    @unittest.skipUnless(os.environ.get('DM_SPV_DIR'), 'DM_SPV_DIR not set')
    def test_game_modules(self):
        keys = os.environ.get('DM_SPV_KEYS', '').replace(',', ' ').split()
        files = sorted(f for f in Path(os.environ['DM_SPV_DIR']).glob('*.spv') if not f.name.endswith(('.z.spv', '.pvs.spv')) and (not keys or f.name[:16] in keys)); self.assertTrue(files)
        changed = total = stay = 0
        for i, f in enumerate(files):
            data = f.read_bytes()
            if not any(op == 15 and x[1] == 5 for op, x in ops(data)[:64]): continue   # compute modules only
            n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); s = (ctypes.c_uint32 * (2 * w[3]))(); need = ctypes.c_size_t(); what = ctypes.c_int()
            self.lib.wide(w, n, ADRENO_830, s, None, 0, ctypes.byref(need), ctypes.byref(what))
            if not need.value: continue
            o = (ctypes.c_uint32 * need.value)(); k = self.lib.wide(w, n, ADRENO_830, s, o, need.value, ctypes.byref(need), ctypes.byref(what))
            if not k: continue
            out, sites, left = self.run_on(bytes(o)[:4 * k])
            if out is None: continue
            changed += 1; total += sites; stay += left; self.valid(out, f'g{i}', env='vulkan1.3')
        print(f'{changed} compute modules changed, {total} helper calls as broadcasts, {stay} left')


if __name__ == '__main__':
    unittest.main()
