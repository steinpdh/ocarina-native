"""dm/android/spv_bcast.h (a shuffle from a fixed lane of the invocation's own 32-lane warp as two broadcasts on 64-lane subgroups), built for the PC and run on
modules assembled with the NDK's spirv-as; spirv-val checks each result. Skipped without the NDK.
With DM_SPV_DIR=<a game's packed spv folder>, also over every compute module there after spv_wide (the Adreno 830's stages), as the host runs them: each result must
pass spirv-val and keep no shuffle of the form."""
import ctypes
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spv_readonly import NDK, HOST, EXE, REPO   # noqa: E402

FORM, NONE = 1, 2   # spv_bcast.h's reasons
ADRENO_830 = 0x30   # subgroupSupportedStages: fragment and compute (test_spv_wide.py)

# A compute shader in spv_wide's form: shuffles of lane k | (lane & ~31). Three of the form (a float from lane 3, an int from lane 0 by an int constant, the AND's
# operands the other way round), one from a lane the invocation works out (left), one of a vector (left)
MOD = '''OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %lane
OpExecutionMode %main LocalSize 64 1 1
OpName %main "main"
OpName %s1 "s1"
OpName %s2 "s2"
OpName %s3 "s3"
OpName %s4 "s4"
OpName %s5 "s5"
OpDecorate %lane BuiltIn SubgroupLocalInvocationId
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
%v2float = OpTypeVector %float 2
%u0 = OpConstant %uint 0
%u3 = OpConstant %uint 3
%u7 = OpConstant %uint 7
%i0 = OpConstant %int 0
%i9 = OpConstant %int 9
%m = OpConstant %uint 4294967264
%f1 = OpConstant %float 1
%pin = OpTypePointer Input %uint
%lane = OpVariable %pin Input
%rta = OpTypeRuntimeArray %uint
%B = OpTypeStruct %rta
%pB = OpTypePointer StorageBuffer %B
%pu = OpTypePointer StorageBuffer %uint
%buf = OpVariable %pB StorageBuffer
%main = OpFunction %void None %fnv
%l = OpLabel
%ld = OpLoad %uint %lane
%fv = OpConvertUToF %float %ld
%iv = OpBitcast %int %ld
%l1 = OpLoad %uint %lane
%h1 = OpBitwiseAnd %uint %l1 %m
%x1 = OpBitwiseOr %uint %u3 %h1
%s1 = OpGroupNonUniformShuffle %float %u3 %fv %x1
%l2 = OpLoad %uint %lane
%h2 = OpBitwiseAnd %uint %m %l2
%x2 = OpBitwiseOr %uint %h2 %u0
%s2 = OpGroupNonUniformShuffle %int %u3 %iv %x2
%l3 = OpLoad %uint %lane
%h3 = OpBitwiseAnd %uint %l3 %m
%x3 = OpBitwiseOr %uint %h3 %i9
%s3 = OpGroupNonUniformShuffle %uint %u3 %ld %x3
%x4 = OpBitwiseXor %uint %ld %u7
%s4 = OpGroupNonUniformShuffle %float %u3 %fv %x4
%vv = OpCompositeConstruct %v2float %fv %f1
%s5 = OpGroupNonUniformShuffle %v2float %u3 %vv %x1
%c1 = OpBitcast %uint %s1
%c2 = OpBitcast %uint %s2
%c4 = OpBitcast %uint %s4
%e5 = OpCompositeExtract %float %s5 0
%c5 = OpBitcast %uint %e5
%a = OpIAdd %uint %c1 %c2
%b = OpIAdd %uint %a %s3
%c = OpIAdd %uint %b %c4
%d = OpIAdd %uint %c %c5
%p = OpAccessChain %pu %buf %i0 %ld
OpStore %p %d
OpReturn
OpFunctionEnd
'''


# For the device: three workgroups of 64; invocation i holds hash(i + 1) (t_bcast.c's) and stores what it read from lanes 0, 3, 17 and 31 of its warp at words 4i..4i + 3
DEV_CS = '''OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %lane
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %lane BuiltIn SubgroupLocalInvocationId
OpDecorate %rta ArrayStride 4
OpMemberDecorate %B 0 Offset 0
OpDecorate %B Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fnv = OpTypeFunction %void
%uint = OpTypeInt 32 0
%v3uint = OpTypeVector %uint 3
%u0 = OpConstant %uint 0
%u1 = OpConstant %uint 1
%u2 = OpConstant %uint 2
%u3 = OpConstant %uint 3
%u4 = OpConstant %uint 4
%u12 = OpConstant %uint 12
%u15 = OpConstant %uint 15
%u17 = OpConstant %uint 17
%u31 = OpConstant %uint 31
%ha = OpConstant %uint 2654435761
%hb = OpConstant %uint 739982445
%m = OpConstant %uint 4294967264
%pin3 = OpTypePointer Input %v3uint
%pin = OpTypePointer Input %uint
%gid = OpVariable %pin3 Input
%lane = OpVariable %pin Input
%rta = OpTypeRuntimeArray %uint
%B = OpTypeStruct %rta
%pB = OpTypePointer StorageBuffer %B
%pu = OpTypePointer StorageBuffer %uint
%buf = OpVariable %pB StorageBuffer
%main = OpFunction %void None %fnv
%l = OpLabel
%g = OpLoad %v3uint %gid
%i = OpCompositeExtract %uint %g 0
%x = OpIAdd %uint %i %u1
%h1 = OpIMul %uint %x %ha
%s1 = OpShiftRightLogical %uint %h1 %u15
%h2 = OpBitwiseXor %uint %h1 %s1
%h3 = OpIMul %uint %h2 %hb
%s3 = OpShiftRightLogical %uint %h3 %u12
%v = OpBitwiseXor %uint %h3 %s3
%o = OpIMul %uint %i %u4
''' + ''.join(f'''%l{j} = OpLoad %uint %lane
%a{j} = OpBitwiseAnd %uint %l{j} %m
%x{j} = OpBitwiseOr %uint %u{k} %a{j}
%r{j} = OpGroupNonUniformShuffle %uint %u3 %v %x{j}
%w{j} = OpIAdd %uint %o %u{j}
%p{j} = OpAccessChain %pu %buf %u0 %w{j}
OpStore %p{j} %r{j}
''' for j, k in enumerate((0, 3, 17, 31))) + '''OpReturn
OpFunctionEnd
'''


def ops(data):   # [(opcode, words)] of a module
    w = struct.unpack(f'<{len(data) // 4}I', data); i, out = 5, []
    while i < len(w): n = w[i] >> 16; out.append((w[i] & 0xffff, w[i:i + n])); i += n
    return out


@unittest.skipIf(NDK is None, 'no Android NDK')
class SpvBcast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST; cls.spv_as, cls.spv_val, cls.spv_dis = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}', tools / f'spirv-dis{EXE}'
        cls.bin = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        src = cls.tmp / 'b.c'
        export = '__declspec(dllexport)' if os.name == 'nt' else '__attribute__((visibility("default")))'
        src.write_text('#include "spv_wide.h"\n#include "spv_bcast.h"\n'
                       f'{export} size_t count(const uint32_t *w, size_t n, uint32_t *sc, size_t *need) {{ return spv_bcast_count(w, n, sc, need); }}\n'
                       f'{export} size_t bcast(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int *sites, int *why) {{ return spv_bcast(w, n, sc, o, cap, sites, why); }}\n'
                       f'{export} size_t scratch(uint32_t bound) {{ return SPV_BCAST_SCRATCH(bound); }}\n'
                       f'{export} size_t wide(const uint32_t *w, size_t n, uint32_t sg, uint32_t *s, uint32_t *o, size_t cap, size_t *need, int *what) '
                       f'{{ return spv_wide(w, n, sg, s, o, cap, need, what); }}\n'
                       f'{export} uint32_t wanted(const uint32_t *w, size_t n, uint32_t sg) {{ return spv_wide_wanted(w, n, sg); }}\n')
        env = dict(os.environ, MSYS_NO_PATHCONV='1')
        if os.name == 'nt':   # no C library: a DLL linked by lld alone
            subprocess.run([cls.bin / 'clang.exe', '--target=x86_64-pc-windows-msvc', '-ffreestanding', '-nostdlib', '-O1', '-Wall', '-Werror', '-I', REPO / 'dm/android', '-c', src,
                            '-o', cls.tmp / 'b.obj'], check=True)
            subprocess.run([cls.bin / 'ld.lld.exe', '-flavor', 'link', '-dll', '-noentry', f'-out:{cls.tmp / "b.dll"}', str(cls.tmp / 'b.obj')], check=True, env=env)
            cls.lib = ctypes.CDLL(str(cls.tmp / 'b.dll'))
        else:   # the system's clang, as test_spv_limits.py explains
            cc = ['xcrun', 'clang'] if sys.platform == 'darwin' else [shutil.which('clang') or cls.bin / 'clang']
            subprocess.run([*cc, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', src, '-o', cls.tmp / 'b.so'], check=True)
            cls.lib = ctypes.CDLL(str(cls.tmp / 'b.so'))
        for f in ('count', 'bcast', 'scratch', 'wide'): getattr(cls.lib, f).restype = ctypes.c_size_t
        cls.lib.scratch.argtypes = [ctypes.c_uint32]

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def asm(self, text, name):
        (self.tmp / f'{name}.spvasm').write_text(text)
        subprocess.run([self.spv_as, '--target-env', 'vulkan1.1', self.tmp / f'{name}.spvasm', '-o', self.tmp / f'{name}.spv'], check=True)
        return (self.tmp / f'{name}.spv').read_bytes()

    def valid(self, data, name, env='vulkan1.1'):
        (self.tmp / f'{name}.out.spv').write_bytes(data)
        r = subprocess.run([self.spv_val, '--target-env', env, self.tmp / f'{name}.out.spv'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def dis(self, data, name):
        (self.tmp / f'{name}.d.spv').write_bytes(data)
        return [l.strip() for l in subprocess.run([self.spv_dis, '--no-header', self.tmp / f'{name}.d.spv'], capture_output=True, text=True, check=True).stdout.splitlines()]

    def run_on(self, data):   # → (the rewritten module or None, shuffles rewritten, why)
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data)
        sc = (ctypes.c_uint32 * self.lib.scratch(struct.unpack_from('<I', data, 12)[0]))(); need = ctypes.c_size_t()
        ns = self.lib.count(w, ctypes.c_size_t(n), sc, ctypes.byref(need))
        cap = need.value or n; o = (ctypes.c_uint32 * (cap + 64))(*[0xa5a5a5a5] * (cap + 64))
        sites, why = ctypes.c_int(-1), ctypes.c_int(-1)
        k = self.lib.bcast(w, ctypes.c_size_t(n), sc, o, ctypes.c_size_t(cap), ctypes.byref(sites), ctypes.byref(why))
        self.assertEqual(list(o[cap:]), [0xa5a5a5a5] * 64, 'written past the words it asked for')
        if k: self.assertEqual(sites.value, ns)
        return (bytes(o)[:4 * k] if k else None), sites.value, why.value

    def test_fixed_lanes(self):
        data = self.asm(MOD, 'm'); self.valid(data, 'in')
        out, sites, why = self.run_on(data)
        self.assertIsNotNone(out, why); assert out is not None
        self.assertEqual(sites, 3); self.valid(out, 'm')
        d = self.dis(out, 'm'); sel = {l.split(' = ')[0]: l for l in d if ' = OpSelect ' in l}
        self.assertEqual(set(sel), {'%s1', '%s2', '%s3'})   # the results keep their ids
        self.assertTrue(any(l.startswith('%s4 = OpGroupNonUniformShuffle') for l in d))   # a lane worked out: left
        self.assertTrue(any(l.startswith('%s5 = OpGroupNonUniformShuffle') for l in d))   # a vector: left
        self.assertIn('OpCapability GroupNonUniformBallot', d)
        bc = [l for l in d if 'OpGroupNonUniformBroadcast' in l]; self.assertEqual(len(bc), 6)
        consts = {l.split(' = ')[0]: l.split()[-1] for l in d if ' = OpConstant %uint ' in l}
        lanes = sorted(int(consts[l.split()[-1]]) for l in bc)
        self.assertEqual(lanes, [0, 3, 9, 32, 35, 41])   # each from lane k and 32 + k, by unsigned constants
        again, s2, why2 = self.run_on(out)
        self.assertIsNone(again); self.assertEqual((s2, why2), (0, NONE))

    def test_no_lane_variable(self):   # the same index from another variable: not a lane of its own warp
        text = MOD.replace('OpDecorate %lane BuiltIn SubgroupLocalInvocationId\n', '')
        out, sites, why = self.run_on(self.asm(text, 'nolane'))
        self.assertIsNone(out); self.assertEqual((sites, why), (0, NONE))

    def test_lane_32_left(self):   # a constant of 32 or more is no lane of the warp
        text = MOD.replace('%u3 = OpConstant %uint 3\n', '%u3 = OpConstant %uint 3\n%u40 = OpConstant %uint 40\n').replace('%x1 = OpBitwiseOr %uint %u3 %h1', '%x1 = OpBitwiseOr %uint %u40 %h1')
        out, sites, why = self.run_on(self.asm(text, 'l40'))
        self.assertIsNotNone(out, why); self.assertEqual(sites, 2)

    def test_not_a_module(self):
        out, sites, why = self.run_on(b'\x00' * 40)
        self.assertIsNone(out); self.assertEqual(why, FORM)

    @unittest.skipUnless(os.environ.get('DM_TEST_SERIAL'), 'DM_TEST_SERIAL not set')
    def test_on_a_device(self):   # t_bcast.c: the shuffles as written and as broadcasts read the lanes they name
        serial = os.environ['DM_TEST_SERIAL']
        adb = shutil.which('adb') or str(Path(os.environ.get('ANDROID_HOME', '')) / 'platform-tools' / f'adb{EXE}')
        exe = self.tmp / 't_bcast'
        cc = self.bin / ('aarch64-linux-android29-clang' + ('.cmd' if os.name == 'nt' else ''))
        subprocess.run([cc, '-O1', '-Wall', '-Werror', REPO / 'dm/android/tests/t_bcast.c', '-lvulkan', '-o', exe], check=True)
        data = self.asm(DEV_CS, 'dev'); self.valid(data, 'dev_in')
        out, sites, why = self.run_on(data); self.assertEqual(sites, 4, why); assert out is not None; self.valid(out, 'dev_out')
        (self.tmp / 'cs_in.spv').write_bytes(data); (self.tmp / 'cs_out.spv').write_bytes(out)
        d = '/data/local/tmp/dm_bcast'
        subprocess.run([adb, '-s', serial, 'shell', 'mkdir', '-p', d], check=True)
        for f in (exe, self.tmp / 'cs_in.spv', self.tmp / 'cs_out.spv'): subprocess.run([adb, '-s', serial, 'push', f, d], check=True, capture_output=True)
        try:
            for cs in ('cs_in.spv', 'cs_out.spv'):
                r = subprocess.run([adb, '-s', serial, 'shell', f'cd {d} && chmod 755 t_bcast && ./t_bcast {cs}; echo "exit $?"'], capture_output=True, text=True)
                print(cs, r.stdout.strip())
                m = re.search(r'subgroup size (\d+)', r.stdout); assert m, r.stdout
                if int(m.group(1)) == 64: self.assertIn('exit 0', r.stdout, cs)
        finally: subprocess.run([adb, '-s', serial, 'shell', 'rm', '-rf', d], capture_output=True)

    @unittest.skipUnless(os.environ.get('DM_SPV_DIR'), 'DM_SPV_DIR not set')
    def test_game_modules(self):   # every compute module of a packed spv folder, after spv_wide as the Adreno 830 runs it
        files = sorted(f for f in Path(os.environ['DM_SPV_DIR']).glob('*.spv') if not f.name.endswith(('.z.spv', '.pvs.spv'))); self.assertTrue(files)
        changed = total = 0
        for i, f in enumerate(files):
            data = f.read_bytes()
            if not any(op == 15 and x[1] == 5 for op, x in ops(data)[:64]): continue   # compute modules only
            n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); s = (ctypes.c_uint32 * (2 * w[3]))(); need = ctypes.c_size_t(); what = ctypes.c_int()
            self.lib.wide(w, n, ADRENO_830, s, None, 0, ctypes.byref(need), ctypes.byref(what))
            if not need.value: continue
            o = (ctypes.c_uint32 * need.value)(); k = self.lib.wide(w, n, ADRENO_830, s, o, need.value, ctypes.byref(need), ctypes.byref(what))
            if not k: continue
            wide = bytes(o)[:4 * k]
            out, sites, why = self.run_on(wide)
            if out is None: self.assertEqual(why, NONE, f.name); continue
            changed += 1; total += sites
            self.valid(out, f'g{i}', env='vulkan1.3')
        print(f'{changed} compute modules changed, {total} shuffles as broadcasts')


if __name__ == '__main__':
    unittest.main()
