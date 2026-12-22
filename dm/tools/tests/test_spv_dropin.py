"""dm/android/spv_dropin.h (a fragment shader's inputs that no earlier stage of its pipeline writes read as (0,0,0,1), as on the hardware: Ocarina of Time's cut
plants threw no leaves on Android, as the leaf pieces' depth pass multiplies its mask's alpha with w of a location its vertex shader does not write, and that
read 0), built for the PC and run on modules assembled with the NDK's spirv-as; spirv-val checks each result. Skipped without the NDK, and on Windows (the pass
allocates, and the tests' Windows build links no C library).
With DM_SPV_DIR=<a game's packed spv folder>, also run over every fragment module there with all its inputs dropped (each rewritten module must pass spirv-val)."""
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
from test_spv_vsinit import words, ops   # noqa: E402

# A fragment shader with an input of each shape the pass meets: i0 a vec4 its vertex shader writes; i16 a vec4 (read whole and by component), i2 a vec3,
# i3 a float, i4 an ivec4 and ia an array of two vec4 (read through access chains)
FS = '''OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %i0 %i16 %i2 %i3 %i4 %ia %c0
OpExecutionMode %main OriginUpperLeft
OpName %i0 "i0"
OpName %i16 "i16"
OpName %i2 "i2"
OpName %i3 "i3"
OpName %i4 "i4"
OpName %ia "ia"
OpName %c0 "c0"
OpDecorate %i0 Location 0
OpDecorate %i16 Location 16
OpDecorate %i2 Location 2
OpDecorate %i3 Location 3
OpDecorate %i4 Location 4
OpDecorate %i4 Flat
OpDecorate %ia Location 5
OpDecorate %c0 Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%int = OpTypeInt 32 1
%uint = OpTypeInt 32 0
%v4 = OpTypeVector %float 4
%v3 = OpTypeVector %float 3
%iv4 = OpTypeVector %int 4
%u1 = OpConstant %uint 1
%u2 = OpConstant %uint 2
%u3 = OpConstant %uint 3
%a2 = OpTypeArray %v4 %u2
%pi4 = OpTypePointer Input %v4
%pi3 = OpTypePointer Input %v3
%pif = OpTypePointer Input %float
%pii = OpTypePointer Input %iv4
%pia = OpTypePointer Input %a2
%po = OpTypePointer Output %v4
%i0 = OpVariable %pi4 Input
%i16 = OpVariable %pi4 Input
%i2 = OpVariable %pi3 Input
%i3 = OpVariable %pif Input
%i4 = OpVariable %pii Input
%ia = OpVariable %pia Input
%c0 = OpVariable %po Output
%main = OpFunction %void None %fn
%l = OpLabel
%a = OpLoad %v4 %i0
%b = OpLoad %v4 %i16
%pw = OpAccessChain %pif %i16 %u3
%w = OpLoad %float %pw
%c = OpLoad %v3 %i2
%d = OpLoad %float %i3
%e = OpLoad %iv4 %i4
%pe = OpAccessChain %pi4 %ia %u1
%f = OpLoad %v4 %pe
%pew = OpAccessChain %pif %ia %u1 %u3
%g = OpLoad %float %pew
%s = OpFAdd %v4 %a %b
%s2 = OpFAdd %v4 %s %f
%s3 = OpVectorTimesScalar %v4 %s2 %w
%s4 = OpVectorTimesScalar %v4 %s3 %g
OpStore %c0 %s4
OpReturn
OpFunctionEnd
'''
ONE = 0x3f800000   # 1.0f


@unittest.skipIf(NDK is None or os.name == 'nt', 'no Android NDK, or Windows')
class SpvDropin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST; cls.spv_as, cls.spv_val = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}'
        src = cls.tmp / 'd.c'
        src.write_text('#include "spv_dropin.h"\n__attribute__((visibility("default"))) size_t run(const uint32_t *w, size_t n, uint32_t miss, uint32_t *o, size_t cap) {\n'
                       '    size_t on = 0; uint32_t *r = spv_drop_inputs(w, n, miss, &on); if (!r) return 0;\n'
                       '    if (on > cap) { free(r); return (size_t)-1; }\n    memcpy(o, r, on * 4); free(r); return on; }\n')
        cc = ['xcrun', 'clang'] if sys.platform == 'darwin' else [shutil.which('clang') or NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin' / 'clang']
        subprocess.run([*cc, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', src, '-o', cls.tmp / 'd.so'], check=True)
        cls.lib = ctypes.CDLL(str(cls.tmp / 'd.so')); cls.lib.run.restype = ctypes.c_size_t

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

    def run_on(self, data, miss):   # → the rewritten module or None
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); cap = n + 4096; o = (ctypes.c_uint32 * cap)()
        k = self.lib.run(w, n, ctypes.c_uint32(miss), o, cap); self.assertNotEqual(k, ctypes.c_size_t(-1).value)
        return bytes(o)[:4 * k] if k else None

    @staticmethod
    def look(data):   # → ({name: id}, {variable id: (storage class, initializer id or None)}, value(id) of a constant, the entry point's interface ids, ids with a Location)
        o = ops(data); names = {}; var = {}; const = {}; iface = (); located = set()
        for op, x in o:
            if op == 5: names[bytes(b for v in x[1:] for b in v.to_bytes(4, 'little')).split(b'\0')[0].decode()] = x[0]
            elif op == 59: var[x[1]] = (x[2], x[3] if len(x) > 3 else None)
            elif op in (43, 44, 46): const[x[1]] = (op, x[2:])
            elif op == 71 and x[1] == 30: located.add(x[0])
            elif op == 15:
                i = 2
                while all(b for b in x[i].to_bytes(4, 'little')): i += 1
                iface = x[i + 1:]
        def value(i):
            op, a = const[i]
            return a[0] if op == 43 else 'null' if op == 46 else tuple(value(c) for c in a)
        return names, var, value, iface, located

    def test_missing_inputs_become_private_and_read_0001(self):
        data = self.asm(FS, 'fs'); out = self.run_on(data, 1 << 16 | 1 << 2 | 1 << 3 | 1 << 4 | 1 << 5); self.assertIsNotNone(out); assert out is not None
        self.valid(out, 'fs')
        names, var, value, iface, located = self.look(out)
        self.assertEqual(var[names['i0']], (1, None))   # written by the vertex shader: an Input as before
        self.assertEqual({k: var[names[k]][0] for k in ('i16', 'i2', 'i3', 'i4', 'ia')}, dict.fromkeys(('i16', 'i2', 'i3', 'i4', 'ia'), 6))   # Private
        self.assertEqual(value(var[names['i16']][1]), (0, 0, 0, ONE))   # a vec4: (0,0,0,1)
        self.assertEqual(value(var[names['i2']][1]), (0, 0, 0))   # a vec3: as far as it is wide
        self.assertEqual(value(var[names['i3']][1]), 'null')   # a scalar: its location's first component
        self.assertEqual(value(var[names['i4']][1]), (0, 0, 0, ONE))   # an ivec4: the same bits
        self.assertEqual(value(var[names['ia']][1]), ((0, 0, 0, ONE),) * 2)   # an array: every element
        self.assertEqual(set(iface), {names['i0'], names['c0']})   # the entry point's interface names the inputs and outputs left
        self.assertEqual(located, {names['i0'], names['c0']})   # and only they keep a Location
        tys = {x[0]: x[1:] for op, x in ops(out) if op == 32}   # OpTypePointer id → (storage class, pointee)
        chains = [x for op, x in ops(out) if op == 65]
        self.assertEqual(len(chains), 3)
        for c in chains: self.assertEqual(tys[c[0]][0], 6)   # access chains into them give Private pointers

    def test_only_the_locations_asked_for(self):
        data = self.asm(FS, 'one'); out = self.run_on(data, 1 << 16); self.assertIsNotNone(out); assert out is not None
        self.valid(out, 'one')
        names, var, value, iface, _ = self.look(out)
        self.assertEqual(value(var[names['i16']][1]), (0, 0, 0, ONE))
        self.assertEqual({k: var[names[k]] for k in ('i0', 'i2', 'i3', 'i4', 'ia')}, dict.fromkeys(('i0', 'i2', 'i3', 'i4', 'ia'), (1, None)))
        self.assertEqual(set(iface), {names[k] for k in ('i0', 'i2', 'i3', 'i4', 'ia', 'c0')})

    def test_no_input_at_the_locations_leaves_the_module(self):
        data = self.asm(FS, 'none'); self.assertIsNone(self.run_on(data, 1 << 7 | 1 << 31))

    def test_not_spirv_is_left(self):
        self.assertIsNone(self.run_on(b'\0' * 64, 1))

    @unittest.skipUnless(os.environ.get('DM_SPV_DIR'), 'DM_SPV_DIR (a game\'s packed spv folder) not set')
    def test_a_games_shaders(self):   # each fragment module with every input dropped must pass spirv-val
        d = Path(os.environ['DM_SPV_DIR']); n = 0
        for f in sorted(d.glob('*.spv')):
            data = f.read_bytes()
            if len(data) < 20 or not any(op == 15 and x[0] == 4 for op, x in ops(data)): continue
            out = self.run_on(data, 0xffffffff)
            if out is None: continue
            self.valid(out, f.stem); n += 1
        print(f'{n} fragment modules rewritten and valid')


if __name__ == '__main__':
    unittest.main()
