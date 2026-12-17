"""dm/android/spv_shlds.h (a compute module's subgroup shuffles through workgroup memory, for Turnip, whose compiler makes each shuffle a loop of rotates, with control
barriers, and for Qualcomm's driver, whose compiler returns other lanes' values in large kernels, with memory barriers alone), built for the PC and run on modules
assembled with the NDK's spirv-as and glslc; spirv-val checks each result, and a guard after the words it was given checks that it writes no further. Skipped
without the NDK.
With DM_SPV_DIR=<a game's spv folder>, also run over every module there: each rewritten one must pass spirv-val and keep no 32-bit scalar shuffle.
With DM_TEST_SERIAL=<adb serial>, dm/android/tests/t_shx.c is built for Android and run on that device with test_spv_shx's compute shader of eight kinds of shuffle,
as compiled and as rewritten here in both forms: all must read the right lanes."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spv_readonly import NDK, HOST, EXE, REPO   # noqa: E402
from test_spv_wide import FS, ADRENO_830, DONE   # noqa: E402
from test_spv_xor import COMPUTE   # noqa: E402
from test_spv_shx import SELFTEST_GLSL   # noqa: E402

RUNS_GLSL = '''#version 450
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 0) buffer R { uint r[]; };
void main() {
    uint gid = gl_GlobalInvocationID.x, v = gid * 7u + 3u;
    r[gid * 4u] = subgroupShuffle(v, 1u);
    r[gid * 4u + 1u] = subgroupShuffle(v, 2u);
    v = v + 5u;
    r[gid * 4u + 2u] = subgroupShuffle(v, 3u);
    if (gid > 7u) r[gid * 4u + 3u] = subgroupShuffle(v, 4u);
}
'''
# Two shuffles of loads of one Function variable with a store through an access chain of it (no indices) between them: not one run. The same with the store
# to another variable: one run
ALIAS = '''OpCapability Shader
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %ra ArrayStride 4
OpMemberDecorate %ob 0 Offset 0
OpDecorate %ob Block
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%v3u = OpTypeVector %u32 3
%pv3u = OpTypePointer Input %v3u
%pfu = OpTypePointer Function %u32
%ra = OpTypeRuntimeArray %u32
%ob = OpTypeStruct %ra
%pob = OpTypePointer StorageBuffer %ob
%psu = OpTypePointer StorageBuffer %u32
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c2 = OpConstant %u32 2
%c3 = OpConstant %u32 3
%c9 = OpConstant %u32 9
%gid = OpVariable %pv3u Input
%out = OpVariable %pob StorageBuffer
%main = OpFunction %void None %fn
%e = OpLabel
%v = OpVariable %pfu Function
%o = OpVariable %pfu Function
%g3 = OpLoad %v3u %gid
%g = OpCompositeExtract %u32 %g3 0
OpStore %v %g
OpStore %o %g
%a = OpLoad %u32 %v
%sa = OpGroupNonUniformShuffle %u32 %c3 %a %c1
%al = OpAccessChain %pfu WHICH
OpStore %al %c9
%b = OpLoad %u32 %v
%sb = OpGroupNonUniformShuffle %u32 %c3 %b %c2
%x = OpIAdd %u32 %sa %sb
%po = OpAccessChain %psu %out %c0 %g
OpStore %po %x
OpReturn
OpFunctionEnd
'''
GUARD = 0xa5a5a5a5
SITE, EXTRA = 60, 80   # SPV_SHLDS_SITE, SPV_SHLDS_EXTRA
NOT_CS, NO_SIZE, SHARED, ROOM = 1, 2, 4, 5
CONTROL, MEMORY = 0, 1   # SPV_SHLDS_CONTROL, SPV_SHLDS_MEMORY
SHARED_830 = 32768   # maxComputeSharedMemorySize, Qualcomm's driver on the Adreno 830 (Turnip's: 65536)

# Shuffles in a helper function, one of a vector (left as it is), with Workgroup memory of its own and no SubgroupId or SubgroupSize built-in, under SPIR-V 1.4
# (so the entry point's interface must name the added array too)
HELPER = '''OpCapability Shader
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %lane %gid %out %wg
OpExecutionMode %main LocalSize 32 2 1
OpDecorate %lane BuiltIn SubgroupLocalInvocationId
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %ra ArrayStride 4
OpMemberDecorate %ob 0 Offset 0
OpDecorate %ob Block
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%f32 = OpTypeFloat 32
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%v2f = OpTypeVector %f32 2
%v3u = OpTypeVector %u32 3
%pu = OpTypePointer Input %u32
%pv3u = OpTypePointer Input %v3u
%hft = OpTypeFunction %i32 %i32 %u32
%ra = OpTypeRuntimeArray %i32
%ob = OpTypeStruct %ra
%pob = OpTypePointer StorageBuffer %ob
%psi = OpTypePointer StorageBuffer %i32
%u256 = OpConstant %u32 256
%wa = OpTypeArray %u32 %u256
%pwa = OpTypePointer Workgroup %wa
%pwu = OpTypePointer Workgroup %u32
%lane = OpVariable %pu Input
%gid = OpVariable %pv3u Input
%out = OpVariable %pob StorageBuffer
%wg = OpVariable %pwa Workgroup
%scope = OpConstant %u32 3
%u0 = OpConstant %u32 0
%u1 = OpConstant %u32 1
%help = OpFunction %i32 None %hft
%hv = OpFunctionParameter %i32
%hi = OpFunctionParameter %u32
%hl = OpLabel
%hs = OpGroupNonUniformShuffle %i32 %scope %hv %hi
OpReturnValue %hs
OpFunctionEnd
%main = OpFunction %void None %fn
%ml = OpLabel
%g = OpLoad %v3u %gid
%gx = OpCompositeExtract %u32 %g 0
%gi = OpBitcast %i32 %gx
%ln = OpLoad %u32 %lane
%src = OpBitwiseXor %u32 %ln %u1
%a = OpFunctionCall %i32 %help %gi %src
%b = OpFunctionCall %i32 %help %a %u0
%wp = OpAccessChain %pwu %wg %gx
OpStore %wp %gx
%gf = OpConvertUToF %f32 %gx
%vv = OpCompositeConstruct %v2f %gf %gf
%vs = OpGroupNonUniformShuffle %v2f %scope %vv %u0
%sx = OpCompositeExtract %f32 %vs 0
%si = OpConvertFToS %i32 %sx
%sum = OpIAdd %i32 %b %si
%p = OpAccessChain %psi %out %u0 %gx
OpStore %p %sum
OpReturn
OpFunctionEnd
'''


@unittest.skipUnless(NDK, 'the NDK is not installed')
class SpvShlds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST
        cls.spv_as, cls.spv_val, cls.spv_dis, cls.glslc = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}', tools / f'spirv-dis{EXE}', tools / f'glslc{EXE}'
        cls.bin = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        src = cls.tmp / 'x.c'
        export = '__declspec(dllexport)' if os.name == 'nt' else '__attribute__((visibility("default")))'
        src.write_text(f'#include "spv_shlds.h"\n#include "spv_wide.h"\n'
                       f'{export} size_t run(const uint32_t *w, size_t n, uint32_t mx, int bar, uint32_t *s, uint32_t *o, size_t cap, int *ns, int *why) '
                       f'{{ return spv_shlds(w, n, mx, bar, s, o, cap, ns, why); }}\n'
                       f'{export} int count(const uint32_t *w, size_t n) {{ return spv_shlds_count(w, n); }}\n'
                       f'{export} uint32_t wgb(const uint32_t *w, size_t n, uint32_t *s) {{ return spv_wg_bytes(w, n, s); }}\n'
                       f'{export} size_t wide(const uint32_t *w, size_t n, uint32_t sg, uint32_t *s, uint32_t *o, size_t cap, size_t *need, int *what) '
                       f'{{ return spv_wide(w, n, sg, s, o, cap, need, what); }}\n'
                       f'{export} uint32_t wide_wanted(const uint32_t *w, size_t n, uint32_t sg) {{ return spv_wide_wanted(w, n, sg); }}\n')
        env = dict(os.environ, MSYS_NO_PATHCONV='1')
        if os.name == 'nt':   # no C library: a DLL linked by lld alone, as test_spv_wide
            subprocess.run([cls.bin / 'clang.exe', '--target=x86_64-pc-windows-msvc', '-ffreestanding', '-nostdlib', '-O1', '-Wall', '-Werror', '-I', REPO / 'dm/android', '-c', src,
                            '-o', cls.tmp / 'x.obj'], check=True)
            subprocess.run([cls.bin / 'ld.lld.exe', '-flavor', 'link', '-dll', '-noentry', f'-out:{cls.tmp / "x.dll"}', str(cls.tmp / 'x.obj')], check=True, env=env)
            cls.lib = ctypes.CDLL(str(cls.tmp / 'x.dll'))
        else:
            cc = ['xcrun', 'clang'] if sys.platform == 'darwin' else [shutil.which('clang') or cls.bin / 'clang']
            subprocess.run([*cc, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', src, '-o', cls.tmp / 'x.so'], check=True)
            cls.lib = ctypes.CDLL(str(cls.tmp / 'x.so'))
        P = ctypes.POINTER(ctypes.c_uint32)
        cls.lib.run.restype = ctypes.c_size_t; cls.lib.wide.restype = ctypes.c_size_t
        cls.lib.run.argtypes = [P, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int, P, P, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        cls.lib.count.argtypes = [P, ctypes.c_size_t]
        cls.lib.wgb.restype = ctypes.c_uint32; cls.lib.wgb.argtypes = [P, ctypes.c_size_t, P]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def asm(self, text, name, env='vulkan1.1'):
        p = self.tmp / f'{name}.spvasm'; p.write_text(text)
        subprocess.run([self.spv_as, '--target-env', env, p, '-o', self.tmp / f'{name}.spv'], check=True)
        return (self.tmp / f'{name}.spv').read_bytes()

    def valid(self, data, name):
        p = self.tmp / f'{name}.out.spv'; p.write_bytes(data)
        env = 'vulkan1.2' if int.from_bytes(data[4:8], 'little') >= 0x10400 else 'vulkan1.1'
        r = subprocess.run([self.spv_val, '--target-env', env, p], capture_output=True, text=True)
        return r.returncode == 0, r.stderr

    def dis(self, data, name):
        p = self.tmp / f'{name}.d.spv'; p.write_bytes(data)
        return subprocess.run([self.spv_dis, '--raw-id', p], capture_output=True, text=True, check=True).stdout

    def lds(self, data, shared_max=SHARED_830, extra=0, bar=CONTROL):   # → (the rewritten module or None, the shuffles rewritten, why); extra: words short of what it needs
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data)
        sh = self.lib.count(w, n); cap = n + EXTRA + SITE * sh - extra
        o = (ctypes.c_uint32 * (max(cap, 0) + 64))(*[GUARD] * (max(cap, 0) + 64)); s = (ctypes.c_uint32 * max(3 * w[3], 1))()
        ns, why = ctypes.c_int(), ctypes.c_int()
        k = self.lib.run(w, n, shared_max, bar, s, o, max(cap, 0), ctypes.byref(ns), ctypes.byref(why))
        self.assertTrue(all(o[i] == GUARD for i in range(max(cap, 0), max(cap, 0) + 64)))   # nothing past what it was given
        self.assertLessEqual(k, max(cap, 0))
        return (bytes(o)[:4 * k] if k else None), ns.value, why.value

    def check(self, data, name, want, bar=CONTROL, runs=None):   # rewritten, valid, `want` shuffles through the array in `runs` runs (each shuffle its own when not
        # given), two barriers a run of the kind asked for: a run's later shuffles of the same value only load
        runs = want if runs is None else runs
        out, ns, why = self.lds(data, bar=bar)
        assert out is not None, why
        self.assertEqual(ns, want)
        ok, err = self.valid(out, name); self.assertTrue(ok, err)
        d, d0 = self.dis(out, name), self.dis(data, name + '0')
        added, other = ('OpMemoryBarrier', 'OpControlBarrier') if bar == MEMORY else ('OpControlBarrier', 'OpMemoryBarrier')
        self.assertEqual(d.count(added), 2 * runs + d0.count(added))
        self.assertEqual(d.count(other), d0.count(other))
        self.assertGreaterEqual(int.from_bytes(out[12:16], 'little'), int.from_bytes(data[12:16], 'little') + 9 * runs + 3 * (ns - runs))
        return d

    def test_glsl_shuffles(self):   # glslc's eight shuffles (uniform control flow, 128 invocations): every one through the array
        g = self.tmp / 'st.comp'; g.write_text(SELFTEST_GLSL)
        subprocess.run([self.glslc, '--target-env=vulkan1.1', g, '-o', self.tmp / 'st.spv'], check=True)
        d = self.check((self.tmp / 'st.spv').read_bytes(), 'st', 8, runs=1)   # eight of one variable's value, loaded before each: one run
        self.assertNotIn('OpGroupNonUniformShuffle ', d)
        self.assertIn('BuiltIn SubgroupId', d); self.assertIn('BuiltIn SubgroupSize', d)

    def test_translator_helper(self):   # test_spv_xor's helper through Function variables, as the translator writes it
        d = self.check(self.asm(COMPUTE, 'tr'), 'tr', self.dis(self.asm(COMPUTE, 'tr0'), 'tr1').count('OpGroupNonUniformShuffle '))
        self.assertNotIn('OpGroupNonUniformShuffle ', d)

    def test_memory_barriers(self):   # Qualcomm's form: the same exchange with OpMemoryBarrier Subgroup, AcquireRelease | WorkgroupMemory alone
        g = self.tmp / 'stm.comp'; g.write_text(SELFTEST_GLSL)
        subprocess.run([self.glslc, '--target-env=vulkan1.1', g, '-o', self.tmp / 'stm.spv'], check=True)
        d = self.check((self.tmp / 'stm.spv').read_bytes(), 'stm', 8, bar=MEMORY, runs=1)
        self.assertNotIn('OpGroupNonUniformShuffle ', d)
        self.assertNotIn('OpControlBarrier', d)
        self.assertIn('BuiltIn LocalInvocationIndex', d)   # slots by the invocation's index, the row's base that less the lane
        d = self.check(self.asm(HELPER, 'hm', env='spv1.4'), 'hm', 1, bar=MEMORY)
        self.assertEqual(d.count('OpGroupNonUniformShuffle '), 1)   # the vector one
        self.assertNotIn('BuiltIn SubgroupId', d); self.assertNotIn('BuiltIn SubgroupSize', d)
        ep = next(x for x in d.split('\n') if 'OpEntryPoint' in x)
        self.assertEqual(len(ep.split()), 4 + 4 + 2)   # main's four, then LocalInvocationIndex and the array

    def test_runs(self):   # a store to the variable, and a branch, end a run: shuffles 1-2 one run, 3 and 4 their own; a value of another id joins only by its variable
        g = self.tmp / 'run.comp'; g.write_text(RUNS_GLSL)
        subprocess.run([self.glslc, '--target-env=vulkan1.1', g, '-o', self.tmp / 'run.spv'], check=True)
        for bar in (CONTROL, MEMORY):
            self.check((self.tmp / 'run.spv').read_bytes(), f'run{bar}', 4, bar=bar, runs=3)

    def test_alias(self):   # a store through an alias of the variable ends the run; one to another variable does not
        self.check(self.asm(ALIAS.replace('WHICH', '%v'), 'al1'), 'al1', 2, bar=MEMORY, runs=2)
        self.check(self.asm(ALIAS.replace('WHICH', '%o'), 'al2'), 'al2', 2, bar=MEMORY, runs=1)   # through an alias of another variable: %v is unchanged, one run
        self.check(self.asm(ALIAS.replace('%al = OpAccessChain %pfu WHICH\nOpStore %al %c9', 'OpStore %o %c9'), 'al3'), 'al3', 2, bar=MEMORY, runs=1)

    def test_helper_vector_and_spv14(self):   # a helper called twice, a vector shuffle left, the module's own array, SPIR-V 1.4's interface
        data = self.asm(HELPER, 'h', env='spv1.4')
        d = self.check(data, 'h', 1)
        self.assertEqual(d.count('OpGroupNonUniformShuffle '), 1)   # the vector one
        ep = next(x for x in d.split('\n') if 'OpEntryPoint' in x)
        self.assertEqual(len(ep.split()), 4 + 4 + 3)   # main's four, then SubgroupId, SubgroupSize and the array

    def test_after_spv_wide(self):   # the replay runs it on spv_wide's output (the index | the lane's warp base)
        n = len(data := self.asm(COMPUTE, 'w')) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data)
        s = (ctypes.c_uint32 * (2 * w[3]))(); need = ctypes.c_size_t(); what = ctypes.c_int()
        self.lib.wide(w, n, ADRENO_830, s, None, 0, ctypes.byref(need), ctypes.byref(what))
        o = (ctypes.c_uint32 * need.value)(); k = self.lib.wide(w, n, ADRENO_830, s, o, need.value, ctypes.byref(need), ctypes.byref(what))
        self.assertEqual(what.value, DONE)
        wided = bytes(o)[:4 * k]
        self.assertNotIn('OpGroupNonUniformShuffle ', self.check(wided, 'w', self.dis(wided, 'w0').count('OpGroupNonUniformShuffle ')))

    def test_workgroup_bytes(self):   # spv_wg_bytes, which spv_tgspill's check takes for the forms it does not move: the module's own 1 KB, then 1 KB more after the rewrite (64 invocations: 128 slots)
        def wgb(data):
            n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); s = (ctypes.c_uint32 * w[3])(); return self.lib.wgb(w, n, s)
        data = self.asm(HELPER, 'wb', env='spv1.4'); self.assertEqual(wgb(data), 1024)
        out, _, _ = self.lds(data); assert out is not None; self.assertEqual(wgb(out), 1024 + 4 * 128)
        self.assertEqual(wgb(self.asm(FS, 'wbfs')), 0)

    def test_left_as_it_is(self):
        out, ns, why = self.lds(self.asm(FS, 'fs')); self.assertIsNone(out); self.assertEqual(why, NOT_CS)   # a fragment shader: no workgroup memory
        out, ns, why = self.lds(self.asm(COMPUTE, 'big'), shared_max=64); self.assertIsNone(out); self.assertEqual(why, SHARED)   # no room under the limit
        out, ns, why = self.lds(self.asm(HELPER, 'own', env='spv1.4'), shared_max=1024 + 256); self.assertIsNone(out); self.assertEqual(why, SHARED)   # its own 1 KB counts
        out, ns, why = self.lds(self.asm(COMPUTE, 'short'), extra=1); self.assertIsNone(out); self.assertEqual(why, ROOM)   # one word short
        noshuffle = COMPUTE.replace('%sh = OpGroupNonUniformShuffle %f32 %scope %v1 %t1', '%sh = OpCopyObject %f32 %v1')
        out, ns, why = self.lds(self.asm(noshuffle, 'none')); self.assertIsNone(out); self.assertEqual(ns, 0)
        sized = COMPUTE.replace('OpExecutionMode %main LocalSize 64 1 1\n', '')
        out, ns, why = self.lds(self.asm(sized, 'nosize')); self.assertIsNone(out); self.assertEqual(why, NO_SIZE)
        self.assertEqual(self.lib.count((ctypes.c_uint32 * 4)(0, 0, 0, 0), 4), 0)   # no module

    def test_a_games_modules(self):   # DM_SPV_DIR: each rewritten module passes spirv-val and keeps no 32-bit scalar shuffle
        d = os.environ.get('DM_SPV_DIR')
        if not d: self.skipTest('DM_SPV_DIR is not set')
        n = done = sites = bad = 0; whys = {}
        for p in sorted(Path(d).glob('*.spv')):
            data = p.read_bytes()
            if len(data) % 4 or len(data) < 20 or data[:4] != b'\x03\x02\x23\x07': continue
            n += 1
            w = (ctypes.c_uint32 * (len(data) // 4)).from_buffer_copy(data)
            if not self.lib.count(w, len(w)): continue
            out, ns, why = self.lds(data, shared_max=65536)
            if not out: whys[why] = whys.get(why, 0) + 1; continue
            done += 1; sites += ns
            for form in (out, self.lds(data, shared_max=65536, bar=MEMORY)[0]):
                ok, err = self.valid(form, 'corpus')
                if not ok: bad += 1; print(p.name, err[:300])
        print(f'{n} modules, {done} rewritten ({sites} shuffles), left by reason {whys}, {bad} invalid')
        self.assertEqual(bad, 0)

    @unittest.skipUnless(os.environ.get('DM_TEST_SERIAL'), 'DM_TEST_SERIAL not set')
    def test_lanes_on_a_device(self):
        serial = os.environ['DM_TEST_SERIAL']
        adb = shutil.which('adb') or str(Path(os.environ.get('ANDROID_HOME', '')) / 'platform-tools' / f'adb{EXE}')
        exe = self.tmp / 't_shx'
        cc = self.bin / ('aarch64-linux-android29-clang' + ('.cmd' if os.name == 'nt' else ''))
        subprocess.run([cc, '-O1', '-Wall', '-Werror', REPO / 'dm/android/tests/t_shx.c', '-lvulkan', '-o', exe], check=True)
        g = self.tmp / 'st.comp'; g.write_text(SELFTEST_GLSL)
        subprocess.run([self.glslc, '--target-env=vulkan1.1', g, '-o', self.tmp / 'st.spv'], check=True)
        out, ns, _ = self.lds((self.tmp / 'st.spv').read_bytes()); assert out is not None; self.assertEqual(ns, 8)
        (self.tmp / 'stl.spv').write_bytes(out)
        out, ns, _ = self.lds((self.tmp / 'st.spv').read_bytes(), bar=MEMORY); assert out is not None; self.assertEqual(ns, 8)
        (self.tmp / 'stm.spv').write_bytes(out)
        d = '/data/local/tmp/dm_shlds'
        subprocess.run([adb, '-s', serial, 'shell', 'mkdir', '-p', d], check=True)
        for f in (exe, self.tmp / 'st.spv', self.tmp / 'stl.spv', self.tmp / 'stm.spv'): subprocess.run([adb, '-s', serial, 'push', f, d], check=True, capture_output=True)
        def on_device(cs):
            r = subprocess.run([adb, '-s', serial, 'shell', f'cd {d} && chmod 755 t_shx && ./t_shx {cs}; echo "exit $?"'], capture_output=True, text=True)
            print(r.stdout.strip()); return r.stdout.strip()
        compiled, rewritten, memory = on_device('st.spv'), on_device('stl.spv'), on_device('stm.spv')
        subprocess.run([adb, '-s', serial, 'shell', 'rm', '-r', d], capture_output=True)
        self.assertTrue(rewritten.endswith('exit 0'), rewritten)
        self.assertTrue(memory.endswith('exit 0'), memory)
        self.assertTrue(compiled.endswith('exit 0'), compiled)


if __name__ == '__main__':
    unittest.main()
