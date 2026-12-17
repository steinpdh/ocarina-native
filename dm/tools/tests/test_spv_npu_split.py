"""dm/android/tools/spv_npu_split.py (the upscaler networks cut in three for the NPU): the rows between workgroups read from a shader as the coefficient of
gl_WorkGroupID.y in its first integer converted to a float, through its own variables (a register overwritten by another value no longer carries it), and the
parameters a helper writes through.
Translation's cut (spv_android.py npu_cut): what it records for each outcome, and spirv-val found in the NDK when it is not on PATH.
With DM_SPV_DIR=<a game's spv folder> (one translated before the helper was lowered at translation): every module there with the HMMA helper is cut or says why,
each cut has a known shape, and its parts pass spirv-val (Ocarina of Time: fa3033d05c0a41d6, 8df148d58b7cbe8e, aad7ea7e5c02f41d, b106afba1a18faa9, 04135bb812a0d66e,
7c511cc23ff85d14 and d8fffc05afaaa981 cut); and translation's cut gives the same files as the install's."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'dm/android/tools'))
import bn_spv  # noqa: E402
import spv_hmma  # noqa: E402
import spv_npu_split as S  # noqa: E402
import spv_android  # noqa: E402

AS, VAL = shutil.which('spirv-as'), shutil.which('spirv-val')

# a compute shader whose luma row is ((wg.y * 4) * 6 + 2 r) - 5 through a register that is reused for another value before the multiplication of a second use,
# and a function that writes its second parameter
SRC = '''
               OpCapability Shader
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %wg
               OpExecutionMode %main LocalSize 128 1 1
               OpDecorate %wg BuiltIn WorkgroupId
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %float = OpTypeFloat 32
     %v3uint = OpTypeVector %uint 3
    %p_in_v3 = OpTypePointer Input %v3uint
     %p_in_u = OpTypePointer Input %uint
     %p_f_i = OpTypePointer Function %int
         %wg = OpVariable %p_in_v3 Input
      %u_one = OpConstant %uint 1
      %i_two = OpConstant %int 2
     %i_four = OpConstant %int 4
      %i_six = OpConstant %int 6
     %i_five = OpConstant %int 5
     %i_nine = OpConstant %int 9
     %fn_ptr = OpTypeFunction %void %p_f_i %p_f_i
      %write = OpFunction %void None %fn_ptr
         %pa = OpFunctionParameter %p_f_i
         %pb = OpFunctionParameter %p_f_i
         %wl = OpLabel
         %va = OpLoad %int %pa
               OpStore %pb %va
               OpReturn
               OpFunctionEnd
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %reg = OpVariable %p_f_i Function
        %out = OpVariable %p_f_i Function
         %py = OpAccessChain %p_in_u %wg %u_one
          %y = OpLoad %uint %py
         %yi = OpBitcast %int %y
               OpStore %reg %yi
         %r1 = OpLoad %int %reg
         %y4 = OpIMul %int %r1 %i_four
               OpStore %reg %i_nine
         %r2 = OpLoad %int %reg
        %r22 = OpIMul %int %r2 %i_two
        %y24 = OpIMul %int %y4 %i_six
        %sum = OpIAdd %int %y24 %r22
        %row = OpISub %int %sum %i_five
          %f = OpConvertSToF %float %row
         %nc = OpFunctionCall %void %write %reg %out
               OpReturn
               OpFunctionEnd
'''


@unittest.skipUnless(AS, 'needs spirv-as')
class Small(unittest.TestCase):
    def module(self, src):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'm.spvasm'; p.write_text(src)
            subprocess.run([AS, '--target-env', 'vulkan1.1', str(p), '-o', str(p.with_suffix('.spv'))], check=True)
            return bn_spv.Module(p.with_suffix('.spv').read_bytes())

    def test_rows_between_workgroups(self):
        m = self.module(SRC)
        a, b = m.function_range(m.entry_function())
        self.assertEqual(S.group_step_y(m, a, b), 24)

    def test_no_workgroup_row(self):   # the same shader with the row not converted to a float: no step
        m = self.module(SRC.replace('          %f = OpConvertSToF %float %row\n', ''))
        a, b = m.function_range(m.entry_function())
        self.assertIsNone(S.group_step_y(m, a, b))

    def test_helper_outputs(self):
        m = self.module(SRC)
        fid = next(x[2] for x in m.ins if x[0] & 0xffff == 54)   # the first function: write
        self.assertEqual(S.helper_outputs(m, fid), [1])


class Translation(unittest.TestCase):   # spv_android.py npu_cut, with spv_npu_split.parts standing in
    def cut(self, parts=None, val='spirv-val'):
        files, res = {'.spv': b'lowered'}, {}
        with mock.patch.object(spv_android, 'spirv_val', return_value=val), mock.patch.object(S, 'parts', side_effect=parts), \
                mock.patch.object(spv_android, 'qsize_fix', side_effect=lambda d: (d, 0)):
            lines = spv_android.npu_cut('fa3033d05c0a41d6', b'module', files, res)
        return files, res, lines

    def test_a_network_gets_its_parts_and_npu_cut(self):
        files, res, lines = self.cut(lambda d, v, t: ({'.npu_in.spv': d, '.npu.json': b'{}'}, 'cut (176 HMMA calls)'))
        self.assertEqual((files, res['npu'], lines), ({'.spv': b'lowered', '.npu_in.spv': b'module', '.npu.json': b'{}'}, 'cut', ['fa3033d05c0a41d6: cut (176 HMMA calls)']))

    def test_another_shape_says_why(self):   # recorded: spv_build.py does not translate it again
        files, res, lines = self.cut(S.NoCut('no barrier pair around the calls'))
        self.assertEqual((files, res['npu']), ({'.spv': b'lowered'}, 'not cut: no barrier pair around the calls')); self.assertNotIn('[RED]', lines[0])

    def test_a_part_spirv_val_refuses_is_a_red_line(self):
        files, res, lines = self.cut(S.Invalid('npu_out.spv: spirv-val failed: x'))
        self.assertEqual(files, {'.spv': b'lowered'}); self.assertTrue(res['npu'].startswith('left out: ')); self.assertTrue(lines[0].startswith('[RED] fa3033d05c0a41d6.npu_out.spv'))

    def test_without_spirv_val_no_parts_and_tried_again(self):   # no npu in res.json: the next build translates it again
        files, res, lines = self.cut(AssertionError('not called'), val=None)
        self.assertEqual((files, res), ({'.spv': b'lowered'}, {})); self.assertIn('[RED]', lines[0])

    def test_spirv_val_from_the_ndk(self):   # what a Mac without Homebrew's SPIRV-Tools has: the NDK's shader-tools
        def val(**env):
            spv_android.spirv_tool.cache_clear()   # (kept for the process: the post-pass asks for every shader)
            with mock.patch.dict(os.environ, env): os.environ.pop('SPIRV_VAL', None); return spv_android.spirv_val()
        self.addCleanup(spv_android.spirv_tool.cache_clear)
        with tempfile.TemporaryDirectory() as t:
            exe = Path(t, 'ndk', 'shader-tools', 'darwin-x86_64', 'spirv-val'); exe.parent.mkdir(parents=True); exe.write_text('')
            self.assertEqual(val(PATH=t, ANDROID_NDK_HOME=str(Path(t, 'ndk'))), str(exe))
            self.assertEqual(val(PATH=t, ANDROID_NDK_HOME='', ANDROID_HOME=str(Path(t, 'sdk'))), None)
            Path(t, 'sdk').mkdir(); os.symlink(Path(t, 'ndk'), Path(t, 'sdk', 'ndk-27')); Path(t, 'sdk', 'ndk').mkdir(); os.symlink(Path(t, 'ndk'), Path(t, 'sdk', 'ndk', '27.1'))
            self.assertEqual(val(PATH=t, ANDROID_NDK_HOME='', ANDROID_HOME=str(Path(t, 'sdk'))), str(Path(t, 'sdk', 'ndk', '27.1', 'shader-tools', 'darwin-x86_64', 'spirv-val')))


@unittest.skipUnless(VAL and os.environ.get('DM_SPV_DIR'), 'needs spirv-val and DM_SPV_DIR')
class Networks(unittest.TestCase):
    def test_every_network(self):
        mods = [p for p in sorted(Path(os.environ['DM_SPV_DIR']).glob('*.spv')) if len(p.stem) == 16 and spv_hmma.NAME in p.read_bytes()]
        self.assertTrue(mods)
        cut = {}
        with tempfile.TemporaryDirectory() as tmp:
            for p in mods:
                with self.subTest(p.stem):
                    try: fs, c = S.forms(p.read_bytes())
                    except S.NoCut as e: print(f'{p.stem}: not cut: {e}'); continue
                    self.assertIn(c['shape'], S.SHAPES.values())
                    for suf, mod in fs:
                        ok, err = spv_hmma.valid(VAL, mod, tmp); self.assertTrue(ok, f'{suf}: {err}')
                    cut[p.stem] = c['shape']
        print(f'{len(mods)} modules with the helper, {len(cut)} cut: ' + ', '.join(f'{k} ({v["stages"]} stages, stride {v["stride"]})' for k, v in sorted(cut.items())))
        self.assertTrue(cut)

    def test_translation_cuts_as_the_install_does(self):   # npu_cut on the module before lowering = spv_npu_split.py on the build's <key>.spv, byte for byte
        mods = [p for p in sorted(Path(os.environ['DM_SPV_DIR']).glob('*.spv')) if len(p.stem) == 16 and spv_hmma.NAME in p.read_bytes()]
        n = 0
        with tempfile.TemporaryDirectory() as tmp:
            for p in mods:
                data = p.read_bytes()
                try: want, _ = S.parts(data, VAL, tmp)
                except S.NoCut: want = {}
                files, res = {}, {}; spv_android.npu_cut(p.stem, data, files, res)
                with self.subTest(p.stem): self.assertEqual(files, want); self.assertEqual(res['npu'] == 'cut', bool(want))
                n += bool(want)
        self.assertTrue(n)


if __name__ == '__main__':
    unittest.main()
