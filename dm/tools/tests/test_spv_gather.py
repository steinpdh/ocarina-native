"""dm/android/spv_gather.h (gathers made at the centre of the footprint Maxwell's rounding picks: Ocarina of Time's ambient occlusion gathers depth at texel centres,
and the Adreno 830 took the footprint before them in some columns), built for the PC and run on modules assembled with the NDK's spirv-as; spirv-val checks each
result. Skipped without the NDK. With DM_SPV_DIR=<a game's spv folder>, also run over every module there that gathers (each rewritten module must pass spirv-val)."""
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

# A compute shader as the translator writes agl's ambient occlusion (990c4f533a4ebd0d): a sampler2D gathered at (x + 0.5) / size, no ImageQuery capability and no
# GLSL import; then a cube gathered and a 2D image sampled, both left as they are
CS = '''OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid
OpExecutionMode %main LocalSize 16 32 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %t1 DescriptorSet 0
OpDecorate %t1 Binding 1
OpDecorate %tc DescriptorSet 0
OpDecorate %tc Binding 2
OpDecorate %o DescriptorSet 0
OpDecorate %o Binding 3
OpDecorate %ob Block
OpMemberDecorate %ob 0 Offset 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%v2 = OpTypeVector %float 2
%v3 = OpTypeVector %float 3
%v4 = OpTypeVector %float 4
%v3u = OpTypeVector %uint 3
%i2 = OpTypeImage %float 2D 0 0 0 1 Unknown
%s2 = OpTypeSampledImage %i2
%ic = OpTypeImage %float Cube 0 0 0 1 Unknown
%sc = OpTypeSampledImage %ic
%ps2 = OpTypePointer UniformConstant %s2
%psc = OpTypePointer UniformConstant %sc
%t1 = OpVariable %ps2 UniformConstant
%tc = OpVariable %psc UniformConstant
%ob = OpTypeStruct %v4
%pob = OpTypePointer StorageBuffer %ob
%o = OpVariable %pob StorageBuffer
%pv4 = OpTypePointer StorageBuffer %v4
%pin = OpTypePointer Input %v3u
%gid = OpVariable %pin Input
%u0 = OpConstant %uint 0
%half = OpConstant %float 0.5
%tex = OpConstant %float 0.0016750418
%zero = OpConstant %float 0
%main = OpFunction %void None %fn
%l = OpLabel
%g = OpLoad %v3u %gid
%gx = OpCompositeExtract %uint %g 0
%gy = OpCompositeExtract %uint %g 1
%fx = OpConvertUToF %float %gx
%fy = OpConvertUToF %float %gy
%cx = OpFAdd %float %fx %half
%cy = OpFAdd %float %fy %half
%ux = OpFMul %float %cx %tex
%uy = OpFMul %float %cy %tex
%uv = OpCompositeConstruct %v2 %ux %uy
%a = OpLoad %s2 %t1
%r = OpImageGather %v4 %a %uv %u0
%c = OpLoad %sc %tc
%d = OpCompositeConstruct %v3 %ux %uy %half
%rc = OpImageGather %v4 %c %d %u0
%rs = OpImageSampleExplicitLod %v4 %a %uv Lod %zero
%s1 = OpFAdd %v4 %r %rc
%s = OpFAdd %v4 %s1 %rs
%p = OpAccessChain %pv4 %o %u0
OpStore %p %s
OpReturn
OpFunctionEnd
'''
# a fragment shader's PCF: a shadow sampler2DArray compared with OpImageDrefGather and a constant offset, the module with ImageQuery and GLSL already
FS = '''OpCapability Shader
OpCapability ImageQuery
OpCapability ImageGatherExtended
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %uv %o0
OpExecutionMode %main OriginUpperLeft
OpDecorate %uv Location 0
OpDecorate %o0 Location 0
OpDecorate %t3 DescriptorSet 1
OpDecorate %t3 Binding 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%int = OpTypeInt 32 1
%v2i = OpTypeVector %int 2
%v3 = OpTypeVector %float 3
%v4 = OpTypeVector %float 4
%id = OpTypeImage %float 2D 1 1 0 1 Unknown
%sd = OpTypeSampledImage %id
%psd = OpTypePointer UniformConstant %sd
%t3 = OpVariable %psd UniformConstant
%pin = OpTypePointer Input %v4
%pout = OpTypePointer Output %v4
%uv = OpVariable %pin Input
%o0 = OpVariable %pout Output
%i1 = OpConstant %int 1
%i0 = OpConstant %int 0
%off = OpConstantComposite %v2i %i1 %i0
%main = OpFunction %void None %fn
%l = OpLabel
%c4 = OpLoad %v4 %uv
%c = OpVectorShuffle %v3 %c4 %c4 0 1 2
%dr = OpCompositeExtract %float %c4 3
%a = OpLoad %sd %t3
%r = OpImageDrefGather %v4 %a %c %dr ConstOffset %off
%x = OpCompositeExtract %float %r 0
%v = OpCompositeConstruct %v4 %x %x %x %x
OpStore %o0 %v
OpReturn
OpFunctionEnd
'''


def words(data): return struct.unpack('<%dI' % (len(data) // 4), data)


def ops(data):   # [(opcode, operands)]
    w = words(data); i = 5; out = []
    while i < len(w):
        n = w[i] >> 16; out.append((w[i] & 0xffff, w[i + 1:i + n])); i += max(n, 1)
    return out


@unittest.skipIf(NDK is None, 'no Android NDK')
class SpvGather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST; cls.spv_as, cls.spv_val = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}'
        cls.bin = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        src = cls.tmp / 'g.c'
        export = '__declspec(dllexport)' if os.name == 'nt' else '__attribute__((visibility("default")))'
        src.write_text(f'#include "spv_gather.h"\n{export} size_t run(const uint32_t *w, size_t n, uint32_t *o, size_t cap, size_t *need, int *sites) '
                       f'{{ return spv_gather(w, n, o, cap, need, sites); }}\n')
        env = dict(os.environ, MSYS_NO_PATHCONV='1')
        if os.name == 'nt':   # no C library: a DLL linked by lld alone
            subprocess.run([cls.bin / 'clang.exe', '--target=x86_64-pc-windows-msvc', '-ffreestanding', '-nostdlib', '-O1', '-Wall', '-Werror', '-I', REPO / 'dm/android', '-c', src,
                            '-o', cls.tmp / 'g.obj'], check=True)
            subprocess.run([cls.bin / 'ld.lld.exe', '-flavor', 'link', '-dll', '-noentry', f'-out:{cls.tmp / "g.dll"}', str(cls.tmp / 'g.obj')], check=True, env=env)
            cls.lib = ctypes.CDLL(str(cls.tmp / 'g.dll'))
        else:   # the system's clang, as test_spv_limits.py explains
            cc = ['xcrun', 'clang'] if sys.platform == 'darwin' else [shutil.which('clang') or cls.bin / 'clang']
            subprocess.run([*cc, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', src, '-o', cls.tmp / 'g.so'], check=True)
            cls.lib = ctypes.CDLL(str(cls.tmp / 'g.so'))
        cls.lib.run.restype = ctypes.c_size_t

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def asm(self, text, name):
        (self.tmp / f'{name}.spvasm').write_text(text)
        subprocess.run([self.spv_as, '--target-env', 'vulkan1.1', self.tmp / f'{name}.spvasm', '-o', self.tmp / f'{name}.spv'], check=True)
        return (self.tmp / f'{name}.spv').read_bytes()

    def valid(self, data, name):
        (self.tmp / f'{name}.out.spv').write_bytes(data)
        r = subprocess.run([self.spv_val, '--target-env', 'vulkan1.1', self.tmp / f'{name}.out.spv'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def run_on(self, data):   # → (the rewritten module or None, gathers rewritten)
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data)
        need = ctypes.c_size_t(0); sites = ctypes.c_int(0)
        self.lib.run(w, n, None, 0, ctypes.byref(need), ctypes.byref(sites))
        if not need.value: return None, 0
        o = (ctypes.c_uint32 * need.value)(); k = self.lib.run(w, n, o, need.value, None, None)
        self.assertTrue(0 < k <= need.value)
        return bytes(o)[:4 * k], sites.value

    def test_a_2d_gather_at_a_texel_centre_is_made_at_its_footprints_centre(self):
        src = self.asm(CS, 'cs'); out, sites = self.run_on(src); self.assertIsNotNone(out); assert out is not None
        self.assertEqual(sites, 1)   # the cube's gather is not counted
        self.valid(out, 'cs'); o = ops(out)
        self.assertIn((17, (50,)), o)   # OpCapability ImageQuery added
        self.assertTrue(any(op == 11 for op, _ in o))   # and the GLSL import
        g = [x for op, x in o if op == 96]; self.assertEqual(len(g), 2)
        q = [x for op, x in o if op == 103]; self.assertEqual(len(q), 1)   # one OpImageQuerySizeLod: level 0 of the 2D image
        div = [x for op, x in o if op == 136]; self.assertEqual(len(div), 1)
        self.assertEqual(g[0][3], div[0][1])   # the 2D gather's position is the footprint's centre
        self.assertEqual([x for op, x in o if op == 12 and x[3] == 8].__len__(), 1)   # one Floor
        nudge = [x for op, x in o if op == 43 and len(x) == 3 and x[2] == 0x3eff0000]; self.assertEqual(len(nudge), 1)   # 0.5 - 1/512
        src_g = [x for op, x in ops(src) if op == 96]
        self.assertEqual(g[1][3], src_g[1][3])   # the cube's gather keeps its position
        self.assertEqual(len([x for op, x in o if op == 88]), 1)   # the sample is left as it is

    def test_an_array_dref_gather_keeps_its_layer_and_offset(self):
        out, sites = self.run_on(self.asm(FS, 'fs')); self.assertIsNotNone(out); assert out is not None
        self.assertEqual(sites, 1); self.valid(out, 'fs'); o = ops(out)
        self.assertEqual(len([x for op, x in o if op == 17 and x == (50,)]), 1)   # ImageQuery was there: not added again
        g = [x for op, x in o if op == 97]; self.assertEqual(len(g), 1)
        self.assertEqual(len(g[0]), 7); self.assertEqual(g[0][5], 0x8)   # type, id, image, position, dref, ConstOffset, the offset
        sh = [x for op, x in o if op == 79 and x[1] == g[0][3]]; self.assertEqual(len(sh), 1)   # the position: the centre and the layer
        self.assertEqual(list(sh[0][4:]), [0, 1, 4])
        q = [x for op, x in o if op == 103]; self.assertEqual(len(q), 1)
        vec = {x[0]: x for op, x in o if op == 23}   # OpTypeVector: result, component type, count
        self.assertEqual(vec[q[0][0]][2], 3)   # the array's size query: width, height and layers

    def test_a_module_without_gathers_is_left(self):
        text = CS.replace('%r = OpImageGather %v4 %a %uv %u0', '%r = OpImageSampleExplicitLod %v4 %a %uv Lod %zero').replace('%rc = OpImageGather %v4 %c %d %u0', '%rc = OpImageSampleExplicitLod %v4 %c %d Lod %zero')
        out, sites = self.run_on(self.asm(text, 'none')); self.assertIsNone(out); self.assertEqual(sites, 0)

    def test_every_gathering_module_of_a_game(self):
        d = os.environ.get('DM_SPV_DIR')
        if not d: self.skipTest('DM_SPV_DIR not set')
        done = 0
        for p in sorted(Path(d).glob('*.spv')):
            data = p.read_bytes()
            if len(data) < 20 or b'\x60\x00' not in data and b'\x61\x00' not in data: continue
            out, sites = self.run_on(data)
            if out is None: continue
            r = subprocess.run([self.spv_val, '--target-env', 'vulkan1.1', p], capture_output=True)
            if r.returncode: continue   # invalid as translated already (Ocarina of Time: 6c5b3f1486aadefd, d17eefaff4f0bc23): spv_gather is not what makes it so
            with self.subTest(module=p.name): self.valid(out, p.stem)
            done += 1
        self.assertGreater(done, 0)


if __name__ == '__main__':
    unittest.main()
