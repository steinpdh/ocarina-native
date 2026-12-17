"""dm/android/tools/spv_hmma.py (the upscaler networks' HMMA helper lowered at its call sites, BananaNative's hmma_lds vendored in dm/android/tools/bn_spv.py) on this
translator's helper: its 18-parameter form (lane, base, A0-A3, B0, B1, C0, C1, seven unused, D1) is taken, a form whose extra parameters the body uses is refused, and every
rewritten module passes spirv-val with no call of the helper left, in both forms: the common one (A and B through workgroup memory) and Qualcomm's driver's (<key>.qcom.spv,
A by quad broadcasts), which has the same FMAs and 16 quad broadcasts for each tile of A it gathers.
With DM_SPV_DIR=<a game's spv folder>: every module there with the helper (Ocarina of Time: 61, 14,804 calls)."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'dm/android/tools'))
import bn_spv  # noqa: E402
import spv_hmma  # noqa: E402

VAL = shutil.which('spirv-val')


@unittest.skipUnless(VAL and os.environ.get('DM_SPV_DIR'), 'needs spirv-val and DM_SPV_DIR')
class SpvHmma(unittest.TestCase):
    def modules(self):
        return [p for p in sorted(Path(os.environ['DM_SPV_DIR']).glob('*.spv')) if len(p.stem) == 16 and spv_hmma.NAME in p.read_bytes()]

    def test_every_helper_module(self):
        mods = self.modules(); self.assertTrue(mods)
        calls = 0
        with tempfile.TemporaryDirectory() as tmp:
            for p in mods:
                with self.subTest(p.stem):
                    m = bn_spv.Module(p.read_bytes()); h = bn_spv.hmma_helper(m)
                    assert h is not None; self.assertEqual(h['nargs'], 18); self.assertEqual(h['d1'], 17)
                    new, n = spv_hmma.rewrite(p.read_bytes())
                    assert new is not None; self.assertGreater(n, 0); calls += n
                    ok, err = spv_hmma.valid(VAL, new, tmp); self.assertTrue(ok, err)
                    m2 = bn_spv.Module(new)
                    self.assertTrue(any(x[0] & 0xffff == 4 and bn_spv.string_at(x, 1)[0] == spv_hmma.MARK for x in m2.ins))   # the marker spv_shlds.h reads
                    self.assertIsNone(bn_spv.functions_named(m2).get(bn_spv.HMMA_NAME))   # the helper is gone
                    q, nq = spv_hmma.rewrite(p.read_bytes(), quad=True)
                    assert q is not None; self.assertEqual(nq, n)
                    ok, err = spv_hmma.valid(VAL, q, tmp); self.assertTrue(ok, err)
                    m3 = bn_spv.Module(q)
                    fma = lambda mm: sum(1 for x in mm.ins if x[0] & 0xffff == 12 and x[4] == bn_spv.GLSL_FMA)   # OpExtInst Fma
                    self.assertEqual(fma(m3), fma(m2))
                    nb = sum(1 for x in m3.ins if x[0] & 0xffff == bn_spv.OP_GROUP_NON_UNIFORM_QUAD_BROADCAST)
                    self.assertTrue(nb and nb % 16 == 0, nb)
                    self.assertIsNone(bn_spv.functions_named(m3).get(bn_spv.HMMA_NAME))
        print(f'{len(mods)} modules, {calls} calls lowered')

    def test_extra_parameter_used_is_refused(self):   # a helper whose seventh extra parameter the body reads is not the translator's shape: left as it is
        p = self.modules()[0]; m = bn_spv.Module(p.read_bytes()); fid = bn_spv.functions_named(m)[bn_spv.HMMA_NAME]
        a, e = m.function_range(fid)
        params = [x for x in m.ins[a + 1:e] if x[0] & 0xffff == bn_spv.OP_FUNCTION_PARAMETER]
        i32 = m.ins[a][1]
        k = next(i for i in range(a, e) if m.ins[i][0] & 0xffff == bn_spv.OP_LABEL)
        m.ins.insert(k + 1 + sum(1 for x in m.ins[k + 1:e] if x[0] & 0xffff == bn_spv.OP_VARIABLE), [4 << 16 | 61, i32, m.new_id(), params[12][2]])   # OpLoad of parameter 12
        m.index()
        self.assertIsNone(bn_spv.hmma_helper(m))


if __name__ == '__main__':
    unittest.main()
