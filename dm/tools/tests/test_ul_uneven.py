"""The unlocked pacer's evenness rule (dm/gfx/nvn/ul_uneven.h), built for the PC: a hold with one in eight of its pictures late over five seconds is given up, an even one and a
short disturbance are not, and the hold comes back only when the frames fit it with room to spare. And where hle_nvn.c asks it. Skipped without a C compiler."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rec_desc import compiler   # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SRC = r'''
#include "ul_uneven.h"
#define EXPORT __attribute__((visibility("default")))
static ue_state S;
EXPORT void reset(void) { memset(&S, 0, sizeof S); }
EXPORT int picture(int hold, double shown, double ns) { return ue_picture(&S, hold, shown, ns); }
EXPORT int may(int to, double cost) { return ue_may(&S, to, cost); }
EXPORT void restart(void) { ue_restart(&S); }
EXPORT void forget(void) { ue_forget(&S); }
EXPORT int late(void) { return S.nlate; }
'''
NS = 8.282e6   # the Odin 3's refresh


@unittest.skipIf(not compiler(), 'no C compiler')
class Uneven(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp()); src = cls.tmp / 'u.c'; src.write_text(SRC, encoding='utf-8')
        subprocess.run([*compiler(), '-shared', '-fPIC', '-O1', '-Wall', '-Wno-unused-function', '-I', REPO / 'dm/gfx/nvn', src, '-o', cls.tmp / 'u.so'], check=True)
        L = cls.L = ctypes.CDLL(str(cls.tmp / 'u.so')); L.picture.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double]; L.may.argtypes = [ctypes.c_int, ctypes.c_double]

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self): self.L.reset()

    def run_for(self, seconds, hold, every, ns=NS):   # every: one picture in that many is a refresh late (0: none) -> the second it was given up at, or None
        t = 0.0; i = 0
        while t < seconds * 1e9:
            i += 1; shown = hold + (1 if every and i % every == 0 else 0); t += shown * ns
            if self.L.picture(hold, float(shown), ns): return t / 1e9
        return None

    def test_a_quarter_late_is_given_up(self):   # Kakariko with 512.891.17: 23 to 27 %
        t = self.run_for(20, 2, 4); self.assertIsNotNone(t); self.assertLess(t, 6.8); self.assertGreater(t, 4.9)

    def test_one_in_five_is_given_up_soon(self):   # Zora's Fountain there: 18.5 %
        t = self.run_for(20, 2, 5); self.assertIsNotNone(t); self.assertLess(t, 6.8)

    def test_even_enough_is_kept(self):
        for hold, every in ((2, 0), (2, 50), (2, 10), (3, 12), (4, 9)):   # the phone's own driver: 1 to 3 % in most places
            with self.subTest(hold=hold, every=every): self.L.reset(); self.assertIsNone(self.run_for(60, hold, every))

    def test_a_short_disturbance_is_kept(self):
        self.assertIsNone(self.run_for(10, 2, 0)); self.assertIsNone(self.run_for(0.9, 2, 1)); self.assertIsNone(self.run_for(10, 2, 0)); self.assertEqual(self.L.late(), 0)   # and forgotten once past

    def test_a_rough_second_wherever_it_falls(self):   # and two of them, four seconds apart
        for lead in (0.0, 0.7, 2.0, 4.3, 5.5):
            with self.subTest(lead=lead): self.L.reset(); self.run_for(lead, 2, 0); self.assertIsNone(self.run_for(1.1, 2, 1)); self.assertIsNone(self.run_for(3.0, 2, 0)); self.assertIsNone(self.run_for(0.5, 2, 1)); self.assertIsNone(self.run_for(9, 2, 0))

    def test_comes_back_with_room(self):
        self.assertEqual(self.L.may(2, 1.99), 1); self.run_for(20, 2, 4)
        self.assertEqual([self.L.may(2, 2.0), self.L.may(2, 1.83), self.L.may(2, 1.78), self.L.may(3, 2.9), self.L.may(1, 0.95)], [0, 0, 1, 1, 0])
        self.L.forget(); self.assertEqual(self.L.may(2, 1.99), 1)

    def test_a_new_hold_starts_afresh(self):
        self.assertIsNone(self.run_for(4, 2, 2)); self.assertIsNone(self.run_for(4, 3, 2)); self.assertIsNone(self.run_for(4, 2, 2)); self.L.restart(); self.assertIsNone(self.run_for(4, 2, 2))

    def test_reports_from_before(self):   # the first pictures after a new hold were shown under the old one
        self.run_for(3, 3, 0); self.assertIsNone(self.run_for(0.14, 2, 1)); self.assertEqual(self.L.late(), 0)

    def test_fast_screens(self):   # 240 Hz, hold 1: more pictures than are kept; and an unknown time on screen counts for nothing
        self.assertIsNotNone(self.run_for(20, 1, 3, 1e9 / 240)); self.L.reset(); self.assertEqual(self.L.picture(2, 0.0, NS), 0)

    def test_asked_where_the_hold_shortens(self):
        s = (REPO / 'dm/gfx/nvn/hle_nvn.c').read_text(encoding='utf-8'); i = s.index('static void ul_tick(int c)'); f = s[i:s.index('\n}\n', i)]
        self.assertEqual(f.count('ue_may('), 3); self.assertEqual(f.count('ue_picture('), 1); self.assertIn('if (ue_on && (fix || shown * v >= 1e9)) ue_forget(&ue);', f); self.assertIn('front_pictures_shown(us, 16)', f)


if __name__ == '__main__':
    unittest.main()
