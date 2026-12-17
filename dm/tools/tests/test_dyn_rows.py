"""dm/gfx/nvn/dyn_rows.h (the Dynamic 3D resolution's rule: DM_RENDER_ROWS=dynamic, hle_nvn.c dyn_tick), built for the PC with the system's clang and driven through ctypes over
Ocarina of Time's eight handheld levels (810 to 480 rows) at a 30 fps hold of a 120 Hz screen (4 refreshes), each frame's GPU time at the top clock from a model: a part that
does not depend on the size plus one that grows with the pixels, with some noise and a slow frame now and then. POSIX only: skipped on Windows, and without a C compiler."""
import ctypes
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
CC = ['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else [shutil.which('clang') or shutil.which('cc') or '']
LEVELS = [810, 768, 720, 672, 630, 576, 540, 480]
HOLD = 4   # 30 fps on a 120 Hz screen
SRC = '''#include "dyn_rows.h"
#define X __attribute__((visibility("default")))
static dr_state s;
X void r_init(const int *rows, int n, int at) { dr_init(&s, rows, n, at); }
X int r_frame(double g, double shown, int hold, unsigned long long now) { return dr_frame(&s, g, shown, hold, now); }
X int r_changes(void) { return s.changes; }
X int r_undone(void) { return s.undone; }
X int r_level_of(int rows) { return dr_level_of(&s, rows); }
'''


@unittest.skipIf(os.name == 'nt' or not CC[0], 'needs a POSIX C compiler')
class DynRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        src, lib = Path(cls.tmp.name) / 'r.c', Path(cls.tmp.name) / 'r.so'
        src.write_text(SRC)
        subprocess.run(CC + ['-O1', '-shared', '-fPIC', '-I', str(REPO / 'dm/gfx/nvn'), '-o', str(lib), str(src)], check=True)
        cls.lib = ctypes.CDLL(str(lib))
        cls.lib.r_frame.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_ulonglong]

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def run_scene(self, cost, seconds, at=0, t0=0.0, fps=30, hitch_every=0):
        """cost(rows) -> the GPU's time a frame at the top clock, refreshes; frames at fps for seconds -> (the levels' rows each frame, the time after)"""
        lib, rng, out, t = self.lib, random.Random(7), [], t0
        if at is not None: lib.r_init((ctypes.c_int * len(LEVELS))(*LEVELS), len(LEVELS), at)
        rows = LEVELS[at or 0] if at is not None else None
        at_now = at or 0
        for i in range(int(seconds * fps)):
            t += 1.0 / fps
            g = cost(LEVELS[at_now]) * (1 + rng.uniform(-0.04, 0.04))
            shown = HOLD * 4.0 if hitch_every and i % hitch_every == hitch_every - 1 else HOLD
            at_now = lib.r_frame(g, shown, HOLD, int(t * 1e9))
            out.append(LEVELS[at_now])
        return out, t

    def test_fits_at_the_top(self):
        # the frame fits at 810 rows with room to spare: no change at all
        rows, _ = self.run_scene(lambda r: 2.0 + 0.8 * (r / 810) ** 2, 120)
        self.assertEqual(set(rows), {810})
        self.assertEqual(self.lib.r_changes(), 0)

    def test_heavy_scene_settles(self):
        # 810 rows take 4.3 refreshes at the top clock, 540 3.4: down to the largest level whose 90th percentile (the cost and its noise) is under the hold, and it stays
        cost = lambda r: 2.6 + 1.7 * (r / 810) ** 2
        fit = max(l for l in LEVELS if cost(l) * 1.04 <= HOLD)
        rows, _ = self.run_scene(cost, 240)
        late = rows[len(rows) // 3:]
        self.assertEqual(rows[-1], fit)
        self.assertGreater(late.count(fit) / len(late), 0.9)
        self.assertLess(self.lib.r_changes(), 12)

    def test_lighter_scene_climbs_back(self):
        heavy = lambda r: 2.6 + 1.7 * (r / 810) ** 2
        rows, t = self.run_scene(heavy, 60)
        self.assertLess(rows[-1], 810)
        rows, _ = self.run_scene(lambda r: 1.8 + 0.9 * (r / 810) ** 2, 60, at=None, t0=t)
        self.assertEqual(rows[-1], 810)

    def test_failed_level_waits(self):
        # 768 rows over the hold, 720 under the fit with room by the rows' ratio: the climb to 768 fails, and 768 is tried again only after its wait, doubled each time
        cost = lambda r: 3.2 if r <= 720 else 4.2
        rows, _ = self.run_scene(cost, 400, at=2)
        tries = sum(1 for a, b in zip(rows, rows[1:]) if a == 720 and b == 768)
        self.assertGreaterEqual(tries, 2)
        self.assertLessEqual(tries, 5)   # 20, 40, 80, 160, 160 s waits in 400 s: at most 5
        self.assertGreater(rows.count(720) / len(rows), 0.9)

    def test_a_size_that_frees_nothing_is_undone(self):
        # over the hold at every level by the same time (what holds the frame is not the size): one step down, back up after a window, and down again only after
        # a wait that doubles; nearly all the time at 810
        rows, _ = self.run_scene(lambda r: 4.3 + 0.05 * (r / 810), 400)
        downs = sum(1 for a, b in zip(rows, rows[1:]) if b < a)
        self.assertGreaterEqual(downs, 2)
        self.assertLessEqual(downs, 5)
        self.assertEqual(min(rows), 768)
        self.assertGreater(rows.count(810) / len(rows), 0.9)

    def test_hitches_restart_the_window(self):
        # a slow frame every 20 (a load's hitch) never lets a window fill: nothing is decided on such frames
        rows, _ = self.run_scene(lambda r: 4.5, 60, hitch_every=20)
        self.assertEqual(set(rows), {810})

    def test_level_of(self):
        self.lib.r_init((ctypes.c_int * len(LEVELS))(*LEVELS), len(LEVELS), 0)
        self.assertEqual([self.lib.r_level_of(r) for r in (960, 810, 780, 700, 480, 300)], [0, 0, 1, 2, 7, 7])


if __name__ == '__main__':
    unittest.main()
