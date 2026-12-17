"""dm/android/spv_bzero.h (NVIDIA's blend rule, a zero source factor gives zero even for NaN, rewritten into the fragment shader), built for the PC
and run on modules assembled with the NDK's spirv-as; spirv-val checks every result. Skipped without the NDK.

The cases: a float vec4 output gets a wrapper entry point that calls the shader (its own returns untouched) and one specialization constant per
covered location, SpecId 0x4200 + L; an integer output, a built-in and a second blend source (Index) are left out; a module without bool or signed
int gets them; a module that already uses one of our SpecIds is refused; a SPIR-V 1.4 module still validates; and the rewrite composes with
spv_alpha.h's wrapper after it. With DM_SPV_DIR=<a game's packed spv folder>, also run over that game's fragment shaders: each transformed module
must pass spirv-val.
"""
import ctypes
import json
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
from test_spv_alpha import BASIC, INT_COLOUR, NO_BOOL_INT, opcodes, entry_function   # noqa: E402

SHIM = '''#include <stdint.h>
#include <stddef.h>
#include "spv_bzero.h"
#include "spv_alpha.h"
size_t run(const uint32_t *w, size_t n, uint32_t *o, size_t cap, uint32_t *locs) { return spv_bzero(w, n, o, cap, locs); }
size_t run_alpha(const uint32_t *w, size_t n, uint32_t *o, size_t cap, uint32_t *afn) { return spv_alpha(w, n, o, cap, afn); }
size_t extra(void) { return SPV_BZ_EXTRA; }
'''

# Two float colours (locations 0 and 2), an integer one at 1, a second blend source at 3 (Index 1) and a built-in depth
MANY = '''OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %c0 %c1 %c2 %c3 %dep
OpExecutionMode %main OriginUpperLeft
OpExecutionMode %main DepthReplacing
OpDecorate %c0 Location 0
OpDecorate %c1 Location 1
OpDecorate %c2 Location 2
OpDecorate %c3 Location 0
OpDecorate %c3 Index 1
OpDecorate %dep BuiltIn FragDepth
%void = OpTypeVoid
%fn = OpTypeFunction %void
%f32 = OpTypeFloat 32
%v4 = OpTypeVector %f32 4
%u32 = OpTypeInt 32 0
%v4u = OpTypeVector %u32 4
%pout = OpTypePointer Output %v4
%poutu = OpTypePointer Output %v4u
%pf = OpTypePointer Output %f32
%c0 = OpVariable %pout Output
%c1 = OpVariable %poutu Output
%c2 = OpVariable %pout Output
%c3 = OpVariable %pout Output
%dep = OpVariable %pf Output
%z = OpConstant %f32 0
%u0 = OpConstant %u32 0
%main = OpFunction %void None %fn
%l = OpLabel
%v = OpCompositeConstruct %v4 %z %z %z %z
%vu = OpCompositeConstruct %v4u %u0 %u0 %u0 %u0
OpStore %c0 %v
OpStore %c1 %vu
OpStore %c2 %v
OpStore %c3 %v
OpStore %dep %z
OpReturn
OpFunctionEnd
'''

OURS_TAKEN = BASIC.replace('%bool = OpTypeBool', '%bool = OpTypeBool\n%i32 = OpTypeInt 32 1\n%sc = OpSpecConstant %i32 1').replace(
    'OpDecorate %in Location 1', 'OpDecorate %in Location 1\nOpDecorate %sc SpecId 16896')


@unittest.skipUnless(NDK, 'the NDK is not installed')
class SpvBzero(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp(prefix='spv_bzero_'))
        tools = NDK / 'shader-tools' / HOST
        cls.spv_as, cls.spv_val = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}'
        cc = shutil.which('cc') or shutil.which('clang')
        if not cc or not cls.spv_as.exists() or not cls.spv_val.exists():
            raise unittest.SkipTest('spirv-as, spirv-val or a C compiler is missing')
        src, so = cls.tmp / 'shim.c', cls.tmp / ('shim.so' if os.name != 'nt' else 'shim.dll')
        src.write_text(SHIM)
        subprocess.run([cc, '-O1', '-shared', '-fPIC', f'-I{REPO / "dm/android"}', str(src), '-o', str(so)], check=True, capture_output=True)
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.run.restype = cls.lib.run_alpha.restype = cls.lib.extra.restype = ctypes.c_size_t

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def assemble(self, text, env='vulkan1.1'):
        src, out = self.tmp / 'in.spvasm', self.tmp / 'in.spv'
        src.write_text(text)
        subprocess.run([str(self.spv_as), '--target-env', env, str(src), '-o', str(out)], check=True, capture_output=True)
        return out.read_bytes()

    def transform(self, data, fn='run', extra=None):
        w = (ctypes.c_uint32 * (len(data) // 4)).from_buffer_copy(data)
        o = (ctypes.c_uint32 * (len(data) // 4 + (extra if extra is not None else self.lib.extra())))()
        r = ctypes.c_uint32(0)
        n = getattr(self.lib, fn)(w, len(data) // 4, o, len(o), ctypes.byref(r))
        return (b''.join(struct.pack('<I', o[i]) for i in range(n)) if n else b''), r.value

    def validate(self, data, env='vulkan1.1'):
        p = self.tmp / 'out.spv'
        p.write_bytes(data)
        r = subprocess.run([str(self.spv_val), '--target-env', env, str(p)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def spec_ids(self, data):
        return sorted(ins[3] for op, ins in opcodes(data) if op == 71 and ins[2] == 1)

    def test_a_float_colour_is_wrapped_and_keeps_its_returns(self):
        src = self.assemble(BASIC)
        out, locs = self.transform(src)
        self.assertTrue(out)
        self.validate(out)
        self.assertEqual(locs, 1)
        self.assertNotEqual(entry_function(out), entry_function(src), 'a new entry point wraps the shader')
        before = [ins for op, ins in opcodes(src) if op == 253]
        after = [ins for op, ins in opcodes(out) if op == 253]
        self.assertEqual(len(after), len(before) + 1, "the shader's own returns are untouched (only the wrapper adds one)")
        self.assertEqual(self.spec_ids(out), [0x4200])

    def test_only_float_colours_without_index_or_builtin_are_covered(self):
        out, locs = self.transform(self.assemble(MANY))
        self.assertTrue(out)
        self.validate(out)
        self.assertEqual(locs, 0b101, 'locations 0 and 2: not the integer colour, the second source or the depth')
        self.assertEqual(self.spec_ids(out), [0x4200, 0x4202])
        modes = [ins for op, ins in opcodes(out) if op == 16]
        self.assertTrue(all(ins[1] == entry_function(out) for ins in modes), 'the execution modes move to the wrapper')

    def test_an_integer_colour_alone_is_left_alone(self):
        self.assertEqual(self.transform(self.assemble(INT_COLOUR)), (b'', 0))

    def test_a_shader_without_bool_or_int_gets_them(self):
        out, _ = self.transform(self.assemble(NO_BOOL_INT))
        self.assertTrue(out)
        self.validate(out)

    def test_a_module_with_one_of_our_specids_is_refused(self):
        self.assertEqual(self.transform(self.assemble(OURS_TAKEN)), (b'', 0))

    def test_too_small_an_output_is_refused(self):
        self.assertEqual(self.transform(self.assemble(BASIC), extra=8), (b'', 0))

    def test_a_spirv_1_4_module(self):
        out, _ = self.transform(self.assemble(BASIC, 'spv1.4'))
        self.assertTrue(out)
        self.validate(out, 'vulkan1.2')

    def test_the_alpha_test_wraps_it_after(self):   # lm_code: spv_bzero, then spv_alpha
        out, _ = self.transform(self.assemble(BASIC))
        both, afn = self.transform(out, 'run_alpha', 256)
        self.assertTrue(both and afn)
        self.validate(both)
        self.assertEqual(self.spec_ids(both), [0, 0x4200])

    def test_a_games_shaders(self):   # DM_SPV_DIR: every transformed fragment shader must pass spirv-val
        d = os.environ.get('DM_SPV_DIR')
        if not d:
            self.skipTest('DM_SPV_DIR is not set')
        n = bad = 0
        for f in sorted(Path(d).glob('*.res.json')):
            try:
                r = json.loads(f.read_text(encoding='utf-8'))
            except ValueError:
                continue
            if r.get('stage') != 'ps':
                continue
            spv = f.with_name(f.name[:-9] + '.spv').read_bytes()
            out, _ = self.transform(spv)
            if not out:
                continue
            n += 1
            try:
                self.validate(out)
            except AssertionError:
                bad += 1
                if bad <= 3:
                    print(f'transformed module fails spirv-val: {f.name}', file=sys.stderr)
            if n >= 200:
                break
        self.assertGreater(n, 0)
        self.assertEqual(bad, 0)


if __name__ == '__main__':
    unittest.main()
