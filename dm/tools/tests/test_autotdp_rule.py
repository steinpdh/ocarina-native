"""dm/android/autotdp_rule.h (AutoTDP's rule: DM_AUTOTDP, the Android launcher's CPU/GPU AutoTDP for AYN devices), built for the PC with the system's clang and driven through
ctypes with the Odin 3 Portal's clock tables (Adreno 830: 14 levels, 160-1,100 MHz; Oryon M 384-3,532 MHz with a 1,997 MHz floor, Oryon L 1,018-4,320 MHz) and a model of a
frame: the GPU's time scales with 1/clock, the slower CPU stage's with 1/cap, and the pacer holds the fewest 8.33 ms refreshes (at least two: 60 fps) that fit the slowest
stage with a tenth of a refresh to spare. POSIX only: skipped on Windows, and without a C compiler."""
import ctypes
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
CC = ['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else [shutil.which('clang') or shutil.which('cc') or '']
GPU = [1100, 1050, 967, 900, 832, 734, 660, 607, 525, 443, 389, 342, 222, 160]   # KGSL's order: level 0 the fastest
PERF = [384000, 556800, 748800, 960000, 1152000, 1363200, 1555200, 1785600, 1996800, 2227200, 2400000, 2745600, 2918400, 3072000, 3321600, 3532800]
PRIME = [1017600, 1209600, 1401600, 1689600, 1958400, 2246400, 2438400, 2649600, 2841600, 3072000, 3283200, 3513600, 3801600, 4089600, 4204800, 4320000]
SRC = '''#include "autotdp_rule.h"
#include "ul_hold_min.h"
#define X __attribute__((visibility("default")))
static tr_state s;
X void r_init(const unsigned *mhz, int ng, const unsigned *a, int na, int alo, const unsigned *b, int nb, int blo) {
    memset(&s, 0, sizeof s); s.ng = ng; memcpy(s.mhz, mhz, (size_t)ng * sizeof *mhz); s.gtop = 0; s.gbot = ng - 1; s.ncl = 2;
    s.cl[0].nf = na; memcpy(s.cl[0].khz, a, (size_t)na * sizeof *a); s.cl[0].lo = alo; s.cl[0].hi = na - 1;
    s.cl[1].nf = nb; memcpy(s.cl[1].khz, b, (size_t)nb * sizeof *b); s.cl[1].lo = blo; s.cl[1].hi = nb - 1;
    tr_start(&s);
}
X int r_step(int n, float hold, float faster, float gpu90, float cpu90, float gmhz, int thermal, float headroom) {
    tr_win w = {n, hold, faster, gpu90, cpu90, gmhz, thermal, headroom}; return tr_step(&s, &w);
}
X void r_hr_warm(float v) { s.hr_warm = v; tr_start(&s); }
X void r_restart(void) { tr_start(&s); }
X int r_heat(void) { return s.heat; }
X int r_fhold(void) { return s.fhold; }
X float r_try_ms(void) { return s.try_ms; }
X int r_own(int k, int i) { return tr_own(&s, k, i); }
X int r_lift(void) { return tr_lift(&s); }
X int r_gf(void) { return s.gf; }
X int r_gc(void) { return s.gc; }
X int r_cap(int k) { return s.cap[k]; }
X int r_trying(void) { return s.trying; }
X int r_cool(void) { return s.cool; }
X unsigned r_count(int i) { unsigned c[] = {s.tries, s.backs, s.wins, s.fails, s.settles}; return c[i]; }
X float r_settle(void) { return s.settle_ms; }
X float r_hold_min(void) { return tr_hold_min(&s); }
X float r_lock(void) { return s.lock_ms; }
X float r_lock_hr(void) { return s.lock_hr; }
X unsigned r_lock_d(void) { return s.lock_d; }
X int u_hold_min(int h, int hmin, int kmax, int *set) { return ul_hold_min(h, hmin, kmax, set); }
X float r_q(float *v, int n, float q) { return tr_q(v, n, q); }
'''
R = 8.333   # the Odin 3's refresh, ms


@unittest.skipIf(os.name == 'nt' or not CC[-1], 'a C compiler needed')
class AutoTdpRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / 'r.c').write_text(SRC)
        subprocess.run([*CC, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', '-I', REPO / 'dm/gfx/nvn', cls.tmp / 'r.c', '-o', cls.tmp / 'r.so'], check=True)
        L = cls.lib = ctypes.CDLL(str(cls.tmp / 'r.so'))
        L.r_step.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float]
        L.r_hr_warm.argtypes = [ctypes.c_float]
        L.r_q.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float]; L.r_q.restype = ctypes.c_float
        L.r_count.restype = L.r_lock_d.restype = ctypes.c_uint
        L.r_settle.restype = L.r_hold_min.restype = L.r_try_ms.restype = L.r_lock.restype = L.r_lock_hr.restype = ctypes.c_float
        L.u_hold_min.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        a = (ctypes.c_uint * 16)(*PERF); b = (ctypes.c_uint * 16)(*PRIME); g = (ctypes.c_uint * 14)(*GPU)
        lo_a = PERF.index(1996800)   # the floor found on the Odin 3 (pservice's), above 55 % of 3,532 MHz
        lo_b = next(i for i, f in enumerate(PRIME) if f * 100 >= PRIME[-1] * 55)
        self.lib.r_init(g, 14, a, 16, lo_a, b, 16, lo_b)
        self.lo = (lo_a, lo_b)

    def step(self, hold, faster, gpu, cpu, mhz, thermal=0, n=30, headroom=-1): return self.lib.r_step(n, hold, faster, gpu, cpu, mhz, thermal, headroom)

    def test_quantile(self):
        v = (ctypes.c_float * 10)(*[9, 1, 8, 2, 7, 3, 6, 4, 5, 10])
        self.assertEqual(self.lib.r_q(v, 10, 0.5), 6); self.assertEqual(self.lib.r_q(v, 10, 0.9), 10)

    def test_nothing_without_frames(self):
        self.assertEqual(self.step(0, 0, 0, 0, 0), 0); self.assertEqual(self.step(33.3, 0, 10, 10, 900, n=3), 0)
        self.assertEqual((self.lib.r_gf(), self.lib.r_gc()), (13, 0))

    def test_gpu_bound_at_a_low_clock_gets_its_floor(self):
        # the Deku Tree before its fix: 51 ms of GPU work at 443 MHz, held 7 refreshes; at the top clock it would fit 6 (the next shorter hold): tried at once, the floor
        # at what fits 80 % of it, no ceiling (the GPU is the slower stage)
        self.assertEqual(self.step(7 * R, 6 * R, 51, 20, 443), 1)
        self.assertTrue(self.lib.r_trying())
        self.assertEqual(GPU[self.lib.r_gf()], min(m for m in GPU if m >= 51 * 443 / (6 * R * 0.80)))
        self.assertEqual(self.lib.r_gc(), 0)

    def test_room_lowers_the_gpu_a_level_a_window(self):
        # 33.3 ms holds (30 fps), the GPU done in 15 ms at 900 MHz, the CPU the slower stage (24.5 ms: within 25 by less than the pacer's tenth of a refresh) and no
        # shorter hold within reach: a level under the governor's clock with a ceiling a level above, then a level a window down to the slowest that still fits 75 %
        # (15 ms·900 at 607 MHz: 22 ms of 25), and no further
        self.step(4 * R, 3 * R, 15, 24.5, 900)
        self.assertEqual((GPU[self.lib.r_gf()], GPU[self.lib.r_gc()]), (832, 900))
        for _ in range(12):
            mhz = (GPU[self.lib.r_gf()] + GPU[self.lib.r_gc()]) / 2; self.step(4 * R, 3 * R, 15 * 900 / mhz, 24.5, mhz)
        self.assertEqual((GPU[self.lib.r_gf()], GPU[self.lib.r_gc()]), (607, 660))

    def test_no_ceiling_while_the_gpu_is_the_slower_stage(self):
        # as stock: the governor may take a GPU-bound frame to the top, and the pacer to a shorter hold
        self.step(5 * R, 4 * R, 30, 14, 900)
        self.assertEqual(self.lib.r_gc(), 0)
        self.step(5 * R, 4 * R, 28, 30, 900)   # the CPU now the slower stage, but the GPU close behind it: still none
        self.assertEqual(self.lib.r_gc(), 0)

    def test_near_late_the_gpu_is_raised_at_once(self):
        self.step(4 * R, 3 * R, 15, 24.5, 900); gf = self.lib.r_gf()
        self.step(4 * R, 3 * R, 24, 24.5, GPU[gf])   # heavier, 72 % of the hold and level with the CPU: the floor stays, the ceiling goes (it could cost frame rate)
        self.assertEqual((self.lib.r_gf(), self.lib.r_gc()), (gf, 0))
        self.step(4 * R, 3 * R, 31, 24.5, GPU[gf])   # 93 %: straight to the level that fits 80 %, no ceiling
        self.assertEqual(GPU[self.lib.r_gf()], min(m for m in GPU if m >= 31 * GPU[gf] / (4 * R * 0.80)))
        self.assertEqual(self.lib.r_gc(), 0)

    def test_cpu_caps_come_down_while_the_gpu_is_the_limit(self):
        caps = []
        for _ in range(30):
            c = [PERF[self.lib.r_cap(0)], PRIME[self.lib.r_cap(1)]]
            cpu = 10 * PRIME[-1] / c[1]   # the slower CPU stage: 10 ms at the prime cluster's top
            self.step(5 * R, 4 * R, 38, cpu, 1100, thermal=1)
            caps.append((self.lib.r_cap(0), self.lib.r_cap(1)))
        self.assertEqual(caps[0], (15 - 1, 15 - 1))   # a step a window
        self.assertEqual(caps[-1][0], self.lo[0])     # down to the floor found
        final = 10 * PRIME[-1] / PRIME[caps[-1][1]]
        self.assertLessEqual(final, 5 * R * 0.80)     # the CPU stage still fits its share
        self.assertGreater(10 * PRIME[-1] / PRIME[caps[-1][1] - 1], 5 * R * 0.75) if caps[-1][1] > self.lo[1] else None

    def test_cpu_near_its_share_takes_every_cap_back(self):
        for _ in range(10): self.step(5 * R, 4 * R, 38, 10, 1100)
        self.assertLess(self.lib.r_cap(1), 15)
        self.step(5 * R, 4 * R, 38, 5 * R * 0.95, 1100)
        self.assertEqual((self.lib.r_cap(0), self.lib.r_cap(1)), (15, 15))

    def test_no_try_when_warm_and_a_failed_try_cools_down(self):
        self.step(7 * R, 6 * R, 51, 20, 443, thermal=2); self.assertFalse(self.lib.r_trying())
        self.step(7 * R, 6 * R, 51, 20, 443, thermal=1); self.assertFalse(self.lib.r_trying())   # warming: a shorter hold now brings SEVERE sooner
        self.step(7 * R, 6 * R, 51, 20, 443, thermal=0); self.assertTrue(self.lib.r_trying())
        for _ in range(3): self.step(7 * R, 6 * R, 45, 20, 607)   # the pacer never got there (memory-bound: the clock did not help)
        self.assertFalse(self.lib.r_trying()); self.assertEqual(self.lib.r_count(3), 1); self.assertEqual(self.lib.r_cool(), 4)
        for _ in range(4): self.step(7 * R, 6 * R, 45, 20, 607)
        self.assertTrue(self.lib.r_trying())   # tried again after the cooldown, which doubles on the next failure
        for _ in range(3): self.step(7 * R, 6 * R, 45, 20, 607)
        self.assertEqual(self.lib.r_cool(), 8)

    def test_a_load_from_the_title_is_not_tried_back(self):
        # the title at 60 fps (hold 2) with nothing lowered, then a load at hold 6: the device's own clocks did that, no try back to 16.7 ms
        self.step(2 * R, 0, 1.3, 18.4, 160)
        self.assertEqual((self.lib.r_gf(), self.lib.r_gc()), (13, 0))
        self.step(6 * R, 5 * R, 82.6, 110.1, 389)
        self.assertEqual(self.lib.r_count(1), 0)
        self.assertFalse(self.lib.r_trying())
        # with a ceiling held, a jump to three times the hold is a load too
        self.step(2 * R, 0, 1.3, 9, 900); self.assertGreater(self.lib.r_gc(), 0)
        self.step(6 * R, 5 * R, 82.6, 30, 389); self.assertEqual(self.lib.r_count(1), 0)

    def test_a_hold_that_went_up_under_lowered_clocks_is_tried_again(self):
        self.step(4 * R, 3 * R, 15, 24.5, 900); self.assertGreater(self.lib.r_gf(), 0)
        self.step(5 * R, 4 * R, 30, 24.5, 607)   # three late frames stepped the pacer up
        self.assertTrue(self.lib.r_trying()); self.assertEqual(self.lib.r_count(1), 1)

    def loop(self, gpu_ms, cpu_ms, windows=60, hold=5, gov=900.0):
        # gpu_ms(MHz) and cpu_ms(prime cap kHz): a scene. The pacer (hle_nvn.c ul_tick): up to what the cost needs once frames are late, down only once the cost fits the
        # shorter hold with a tenth of a refresh to spare. → each window's hold, and the last window's GPU MHz and prime cap
        holds = []
        for _ in range(windows):
            gf, gc = self.lib.r_gf(), self.lib.r_gc()
            mhz = gov if (gf, gc) == (13, 0) else (GPU[gf] + GPU[gc]) / 2   # on its own (no range set), the governor gives gov; else between the floor and the ceiling
            g, c = gpu_ms(mhz), cpu_ms(PRIME[self.lib.r_cap(1)])
            cost = max(g, c) / R
            if cost > hold + 0.1: hold = math.ceil(cost - 0.1)
            elif cost + 0.1 <= hold - 1: hold = max(2, math.ceil(cost + 0.1))
            holds.append(hold)
            self.step(hold * R, (hold - 1) * R if hold > 2 else 0, g, c, mhz)
        return holds, mhz, PRIME[self.lib.r_cap(1)]

    def test_closed_loop_memory_bound_gpu(self):
        # the save scene's shape: 34.5 ms of GPU at 900 MHz, of which only 4.5 scale with the clock (1.1 GHz was no faster in the device's runs), 14 ms on the prime cluster,
        # held 5 refreshes (24 fps). 4 refreshes look within reach at the top clock under the 1/clock model: tried, failed, tried again ever more seldom. Never a late
        # window, never a longer hold than the governor alone gives, the caps down
        holds, mhz, cap = self.loop(lambda f: 30 + 4.5 * 900 / f, lambda k: 14 * PRIME[-1] / k, windows=240)
        self.assertEqual(holds, [5] * len(holds))
        self.assertLessEqual(self.lib.r_count(0), 8)   # the cooldown doubling to two minutes
        self.assertLess(cap, PRIME[-1])

    def test_a_failed_try_puts_the_clocks_back(self):
        # 31 ms at 600 MHz, 4 refreshes held: 3 refreshes look within reach at the top clock under the 1/clock model, but only 4 of the 31 ms follow the clock
        holds, mhz, cap = self.loop(lambda f: 27 + 4 * 600 / f, lambda k: 12 * PRIME[-1] / k, windows=240, hold=4, gov=600.0)
        self.assertEqual(holds, [4] * len(holds))
        self.assertGreaterEqual(self.lib.r_count(3), 1)
        self.assertLessEqual(self.lib.r_count(0), 8)   # the cooldown doubling to two minutes

    def test_closed_loop_reaches_a_shorter_hold_within_reach(self):
        # 45 ms of GPU at the 600 MHz the governor gives it, held 6 refreshes (20 fps): 4 refreshes (30 fps) once the GPU runs at 1.0 GHz or more; 3 are out of reach
        holds, mhz, cap = self.loop(lambda f: 45 * 600 / f, lambda k: 14 * PRIME[-1] / k, hold=6, gov=600.0)
        self.assertEqual(holds[-20:], [4] * 20)
        self.assertGreater(mhz, 900)
        self.assertGreaterEqual(self.lib.r_count(2), 1)   # a try won

    def test_a_swinging_hold_settles_at_the_longer_one(self):
        # 40 and 30 fps in turn (the GPU at 23.8 ms at 1.1 GHz fits 25 ms holds only just): after three changes the hold settles at 33.3 ms, the pacer's shortest hold
        # set to it, the GPU's floor fitted to it, and no try while settled
        for i in range(4):
            h = 3 if i % 2 == 0 else 4
            self.step(h * R, (h - 1) * R, 23.8, 15, 1100)
        self.assertAlmostEqual(self.lib.r_settle(), 4 * R, places=2)
        self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        tries = self.lib.r_count(0)
        mhz = 1100.0
        for _ in range(10):
            self.step(4 * R, 3 * R, 23.8 * 1100 / mhz, 15, mhz); mhz = float(GPU[self.lib.r_gf()])
        self.assertEqual(self.lib.r_count(0), tries)
        self.assertLess(GPU[self.lib.r_gf()], 1100)                          # the clocks follow the settled hold: less than the shorter one took
        self.assertLessEqual(23.8 * 1100 / GPU[self.lib.r_gf()], 4 * R * 0.80)

    def test_the_pacers_minimum_of_0_changes_nothing(self):
        # ul_hold_min.h, as hle_nvn.c ul_tick applies AutoTDP's dm_fps_hold_min after its kmax clamp
        f = ctypes.c_int()
        for kmax in (2, 6, 12):
            for h in range(1, kmax + 1):
                self.assertEqual(self.lib.u_hold_min(h, 0, kmax, ctypes.byref(f)), h); self.assertEqual(f.value, 0)
                self.assertEqual(self.lib.u_hold_min(h, h, kmax, ctypes.byref(f)), h); self.assertEqual(f.value, 0)
        self.assertEqual(self.lib.u_hold_min(3, 4, 12, ctypes.byref(f)), 4); self.assertEqual(f.value, 1)
        self.assertEqual(self.lib.u_hold_min(3, 20, 12, ctypes.byref(f)), 12); self.assertEqual(f.value, 1)   # never past kmax
        self.assertEqual(self.lib.u_hold_min(5, 4, 12, ctypes.byref(f)), 5); self.assertEqual(f.value, 0)     # a longer hold stays

    def test_a_load_does_not_settle(self):
        # Lake Hylia's arrival on the Odin 3: the title at 40 fps, then the load's holds 100, 66.7, 50, 33.3 ms. Its jumps are a scene's, not a swing: the pacer's
        # minimum stays none (it was set to 100 ms, 10 fps, for the whole run)
        for _ in range(3): self.step(3 * R, 2 * R, 9, 11, 160)
        for h, g in ((12, 48), (8, 50), (6, 41), (4, 30), (12, 47), (8, 50), (6, 40), (4, 30)):
            self.step(h * R, (h - 1) * R, g, 30, 800)
        self.assertEqual(self.lib.r_hold_min(), 0)

    def test_a_settle_ends_when_the_scene_gets_clearly_lighter(self):
        for i in range(4):
            h = 3 if i % 2 == 0 else 4
            self.step(h * R, (h - 1) * R, 23.8, 15, 1100)
        self.assertGreater(self.lib.r_hold_min(), 0)
        self.step(4 * R, 3 * R, 8, 9, 1100)   # a menu: 16.7 ms would do at the top clocks
        self.assertEqual(self.lib.r_hold_min(), 0)

    def test_warm_settles_a_hold_shorter_than_30_fps(self):
        self.step(3 * R, 2 * R, 23.8, 15, 1100, thermal=0); self.assertEqual(self.lib.r_settle(), 0)
        self.step(3 * R, 2 * R, 23.8, 15, 1100, thermal=1)
        self.assertAlmostEqual(self.lib.r_settle(), 4 * R, places=2)
        self.step(4 * R, 3 * R, 27, 15, 967, thermal=1); self.assertAlmostEqual(self.lib.r_settle(), 4 * R, places=2)   # kept while warm

    def test_a_warm_settle_is_not_ended_by_a_light_scene(self):
        # Lake Hylia's start on stock (thermal 1, a light scene at 60 fps): settled at 30 fps once, and kept so while warm. A light scene ended it each window and it came
        # back the next: 60 and 30 fps a second each for 45 s
        self.step(2 * R, R, 6.8, 9.9, 160, thermal=1)
        self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        for _ in range(10):
            self.step(4 * R, 3 * R, 6.9, 13.2, 160, thermal=1)
            self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        self.step(4 * R, 3 * R, 6.9, 13.2, 160, thermal=0)   # cool again: a light scene ends it
        self.assertEqual(self.lib.r_hold_min(), 0)

    def test_a_rising_headroom_forecast_acts_before_the_status(self):
        # Android's 10 s forecast rises while its status still reads 0 (none): from the MODERATE threshold (0.85 where the device gives none) the phone counts as warm,
        # which keeps the 40 fps scene (no settle) but the CPU's warm share; from 0.95 the warm settle at 30 fps, still before the status changes. Falling, the settle
        # stays while the warm settle's own time runs
        for hr in (0.40, 0.60, 0.80):
            self.step(3 * R, 2 * R, 23.8, 15, 1100, headroom=hr); self.assertEqual((self.lib.r_heat(), self.lib.r_settle()), (0, 0))
        for hr in (0.86, 0.90, 0.94):
            self.step(3 * R, 2 * R, 23.8, 15, 1100, headroom=hr); self.assertEqual((self.lib.r_heat(), self.lib.r_settle()), (1, 0))
        self.step(3 * R, 2 * R, 23.8, 15, 1100, headroom=0.96)
        self.assertEqual(self.lib.r_heat(), 2); self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        self.step(4 * R, 3 * R, 27, 15, 967, headroom=1.02); self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        self.step(4 * R, 3 * R, 27, 15, 967, headroom=0.70); self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)

    def test_a_warm_forecast_stops_tries_with_hysteresis(self):
        # a scene a shorter hold would fit at the top clocks (as in test_no_try_when_warm...): no try while the forecast says warm, nor on its way back down until it
        # is TR_HR_HYST under the threshold; the device's own MODERATE threshold (0.70 here) counts where it gives one
        self.lib.r_hr_warm(0.70)
        self.step(7 * R, 6 * R, 51, 20, 443, headroom=0.72); self.assertFalse(self.lib.r_trying()); self.assertEqual(self.lib.r_heat(), 1)
        self.step(7 * R, 6 * R, 51, 20, 443, headroom=0.66); self.assertFalse(self.lib.r_trying()); self.assertEqual(self.lib.r_heat(), 1)
        self.step(7 * R, 6 * R, 51, 20, 443, headroom=0.64); self.assertTrue(self.lib.r_trying()); self.assertEqual(self.lib.r_heat(), 0)
        self.step(7 * R, 6 * R, 51, 20, 443, headroom=0.96)   # SEVERE forecast within 10 s: the try fails at once and its clocks go back
        self.assertFalse(self.lib.r_trying()); self.assertEqual(self.lib.r_count(3), 1)

    def test_a_low_forecast_does_not_override_the_status(self):
        # the status is the hottest sensor's, the forecast the skin's: LIGHT with a cool skin forecast still settles at 30 fps and makes no try; no forecast (−1) is the
        # status alone
        self.step(3 * R, 2 * R, 23.8, 15, 1100, thermal=1, headroom=0.30)
        self.assertEqual(self.lib.r_heat(), 2); self.assertAlmostEqual(self.lib.r_settle(), 4 * R, places=2)
        self.setUp()
        self.step(7 * R, 6 * R, 51, 20, 443, thermal=1, headroom=0.30); self.assertFalse(self.lib.r_trying())
        self.step(7 * R, 6 * R, 51, 20, 443, thermal=0, headroom=-1); self.assertTrue(self.lib.r_trying())

    def test_no_floor_where_the_governor_reads_the_top(self):
        # Lake Hylia on ffdbdf66: the GPU 31.9 ms of a 33.3 ms hold at 1.1 GHz, the governor at the top in every sample. A floor there only kept the top voltage through
        # the GPU's idle gaps (0.5 W more, the same frames): none
        for _ in range(20):
            self.step(4 * R, 3 * R, 31.9, 27, 1100)
            self.assertEqual((self.lib.r_gf(), self.lib.r_gc()), (13, 0))

    def test_a_floor_where_the_governor_falls_short_is_held_then_released(self):
        lake = lambda mhz: self.step(4 * R, 3 * R, 31.9 * 1100 / mhz, 27, mhz)
        lake(986)   # the governor short of the top (a load's end): the floor at the top at once, held
        self.assertEqual(self.lib.r_gf(), 0); self.assertEqual(self.lib.r_fhold(), 30)
        for _ in range(29): lake(1100)
        self.assertEqual(self.lib.r_gf(), 0)   # held
        down = []
        for _ in range(13): lake(1100); down.append(self.lib.r_gf())
        self.assertEqual(down, list(range(1, 14)))   # the governor kept the top: a level a window, back to the device's own
        lake(986); self.assertEqual((self.lib.r_gf(), self.lib.r_fhold()), (0, 30))   # the hold short again after a full release
        for _ in range(30): lake(1100)
        self.assertEqual(self.lib.r_gf(), 1)
        lake(1050)   # on the way down the governor stays at the floor's clock, short of the need: up at once, held twice as long
        self.assertEqual((self.lib.r_gf(), self.lib.r_fhold()), (0, 60))

    def test_the_deku_trees_30_fps_trap_is_tried_at_40(self):
        # the Deku Tree (chain 7) out of its load at 33.3 ms: the governor holds the GPU at 967 MHz, where its 90th percentile, 26.6 ms, doesn't fit 25 and the pacer stays
        # at 30 fps. At the top clock 23.4 ms: within 25 by more than the pacer's tenth of a refresh, so tried (85 % of 25 kept it at 30), the floor at the top; the pacer
        # there, the try won
        self.step(4 * R, 3 * R, 26.6, 17, 967)
        self.assertTrue(self.lib.r_trying()); self.assertAlmostEqual(self.lib.r_try_ms(), 3 * R, places=2); self.assertEqual(self.lib.r_gf(), 0)
        self.step(3 * R, 2 * R, 23.4, 17, 1100)
        self.assertFalse(self.lib.r_trying()); self.assertEqual(self.lib.r_count(2), 1)
        self.setUp()
        self.step(4 * R, 3 * R, 28, 17, 967)   # 24.6 ms at the top: the pacer would not step down (24.6 + 0.8 > 25), no try
        self.assertFalse(self.lib.r_trying())

    def test_a_load_ends_a_title_settle_but_not_the_warm_one(self):
        # the title's 16.7 / 25 ms holds (60 fps at the cap, 40) swing and settle at 25 ms; the load that follows (100 ms) is a scene change and ends it: the Deku Tree's
        # load otherwise came out under a settle that blocked tries for a minute. The warm settle at 30 fps' is the heat's and stays
        for hold, faster in ((2, 0), (3, 2), (2, 0), (3, 2)): self.step(hold * R, faster * R, 3, 16.5, 342)
        self.assertAlmostEqual(self.lib.r_settle(), 3 * R, places=2)
        self.step(12 * R, 11 * R, 40, 300, 1100)
        self.assertEqual((self.lib.r_settle(), self.lib.r_hold_min()), (0, 0))
        self.setUp()
        self.step(3 * R, 2 * R, 23.8, 15, 1100, thermal=1); self.assertAlmostEqual(self.lib.r_settle(), 4 * R, places=2)
        self.step(12 * R, 11 * R, 40, 300, 1100, thermal=1); self.assertAlmostEqual(self.lib.r_settle(), 4 * R, places=2)

    # the Deku Tree on stock (b07496a3): at 40 fps the GPU 24 ms at 1.1 GHz, at 30 fps 26.6 ms at the governor's 967 MHz (23.4 ms at the top: tried at 25 when nothing holds it)
    def deku40(self, hr, thermal=0): return self.step(3 * R, 2 * R, 24.0, 15.9, 1100, thermal=thermal, headroom=hr)
    def deku30(self, hr, thermal=0): return self.step(4 * R, 3 * R, 26.6, 17.0, 967, thermal=thermal, headroom=hr)
    def load(self, hr=-1): return self.step(12 * R, 11 * R, 40, 300, 1100, headroom=hr)

    def test_heat_after_a_short_run_holds_30_fps_until_the_scene_changes(self):
        # 25 ms from a forecast of 0.63 to LIGHT at 0.94 in 200 windows: at that rate the forecast would have to fall to 0.02 for 25 ms to last 600 windows, which it
        # doesn't at 30 fps. The warm settle's time over, the hold stays at 30 fps' and nothing is tried (it went back to 25 ms 100 s after LIGHT, and LIGHT came back
        # sooner); the next scene (a load) is tried again
        for i in range(200): self.deku40(0.63 + 0.31 * i / 200)
        self.deku40(0.94, thermal=1)
        self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2); self.assertAlmostEqual(self.lib.r_lock(), 4 * R, places=2)
        self.assertEqual(self.lib.r_lock_d(), 201); self.assertAlmostEqual(self.lib.r_lock_hr(), 0.94 - 0.31 * 600 / 201, places=2)
        for i in range(35): self.deku30(0.94 - 0.09 * i / 35, thermal=1)
        tries = self.lib.r_count(0)
        for i in range(600):
            self.deku30(max(0.80, 0.85 - i * 0.0005))
            self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        self.assertEqual(self.lib.r_settle(), 0)                 # the warm settle is over: the heat's hold alone
        self.assertEqual(self.lib.r_count(0), tries)
        self.load(0.75); self.assertEqual((self.lib.r_lock(), self.lib.r_hold_min()), (0, 0))
        self.deku30(0.75); self.assertTrue(self.lib.r_trying())

    def test_heat_after_a_long_run_holds_30_fps_until_cool_enough(self):
        # 1,200 windows from 0.40 to 0.94: 600 windows need a start at 0.67 at that rate. Not tried on the way down until there, then tried
        for i in range(1200): self.deku40(0.40 + 0.54 * i / 1200)
        self.deku40(0.94, thermal=1)
        self.assertAlmostEqual(self.lib.r_lock_hr(), 0.94 - 0.54 * 600 / 1201, places=2)
        for i in range(30): self.deku30(0.94 - 0.09 * i / 30, thermal=1)
        tries = self.lib.r_count(0)
        for i in range(300): self.deku30(0.85 - 0.15 * i / 300)
        self.assertEqual(self.lib.r_count(0), tries); self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        self.deku30(0.66)
        self.assertEqual(self.lib.r_lock(), 0); self.assertTrue(self.lib.r_trying())

    def test_heat_without_a_forecast_holds_until_the_scene_changes(self):
        for _ in range(100): self.deku40(-1)
        self.deku40(-1, thermal=1); self.assertAlmostEqual(self.lib.r_lock(), 4 * R, places=2)
        for _ in range(30): self.deku30(-1, thermal=1)
        tries = self.lib.r_count(0)
        for _ in range(300): self.deku30(-1)
        self.assertEqual(self.lib.r_count(0), tries); self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)
        self.load(); self.deku30(-1); self.assertTrue(self.lib.r_trying())

    def test_a_run_that_lasted_keeps_the_warm_settles_own_time_without_a_forecast(self):
        for _ in range(600): self.deku40(-1)
        self.deku40(-1, thermal=1); self.assertEqual(self.lib.r_lock(), 0)
        for _ in range(5): self.deku30(-1, thermal=1)
        tries = self.lib.r_count(0)
        for _ in range(61): self.deku30(-1)
        self.assertGreater(self.lib.r_count(0), tries)

    def test_a_light_scene_does_not_end_the_heats_hold(self):
        for _ in range(100): self.deku40(-1)
        self.deku40(-1, thermal=1)
        for _ in range(70): self.deku30(-1)   # the warm settle's own time over
        self.assertEqual(self.lib.r_settle(), 0)
        self.step(4 * R, 3 * R, 8, 9, 1100)   # 16.7 ms would do at the top clocks
        self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2); self.assertFalse(self.lib.r_trying())

    def test_a_run_starts_again_after_a_minute_at_30_fps(self):
        # 40 fps, a minute at 30 (the phone cools there), 40 again: the rate is the second run's
        for _ in range(100): self.deku40(0.50)
        for _ in range(60): self.deku30(0.50)
        for i in range(100): self.deku40(0.60 + 0.30 * i / 100)
        self.deku40(0.94, thermal=1)
        self.assertEqual(self.lib.r_lock_d(), 101)
        # a heat that comes while the phone was already warm (the run began at LIGHT) learns nothing: the warm settle's own time
        self.setUp()
        self.deku40(0.94, thermal=1); self.assertEqual(self.lib.r_lock(), 0)

    # a 20-minute play session with AutoTDP on stock clocks (2026-12-01): it stuttered more than without
    def test_a_30_24_fps_swing_settles_at_30_not_24(self):
        for i in range(4):
            h = 4 if i % 2 == 0 else 5
            self.step(h * R, (h - 1) * R, 33.0, 18, 1100)
        self.assertAlmostEqual(self.lib.r_settle(), 4 * R, places=2); self.assertAlmostEqual(self.lib.r_hold_min(), 4 * R, places=2)

    def test_no_try_back_to_40_out_of_reach_at_the_top_clocks(self):
        # caps lowered in a GPU-bound 30 fps scene, then the hold back up from 25 to 33.3 ms with the GPU at 1.1 GHz already taking 28 ms: 25 is out of reach, no try
        for _ in range(8): self.step(4 * R, 3 * R, 28, 12, 1100)
        self.assertLess(self.lib.r_cap(1), len(PRIME) - 1)
        self.step(3 * R, 2 * R, 23, 12, 1100); self.step(4 * R, 3 * R, 28.1, 12, 1100)
        self.assertFalse(self.lib.r_trying())
        self.setUp()   # the same with a GPU the governor left at 915 MHz (21 ms there, 17.5 at the top): tried
        for _ in range(8): self.step(4 * R, 3 * R, 21, 12, 915)
        self.step(3 * R, 2 * R, 21, 12, 915); self.step(4 * R, 3 * R, 21, 12, 915)
        self.assertTrue(self.lib.r_trying()); self.assertAlmostEqual(self.lib.r_try_ms(), 3 * R, places=2)

    def test_a_failed_trys_cooldown_outlasts_a_put_back(self):
        self.step(7 * R, 6 * R, 51, 20, 443); self.assertTrue(self.lib.r_trying())
        for _ in range(3): self.step(7 * R, 6 * R, 45, 20, 607)
        self.assertEqual(self.lib.r_cool(), 4)
        self.lib.r_restart()   # a load's put-back (no frames for 1.5 s)
        self.assertEqual(self.lib.r_cool(), 4); self.step(7 * R, 6 * R, 45, 20, 607); self.assertFalse(self.lib.r_trying())

    def test_clocks_fit_30_fps_at_24(self):
        # at 41.7 ms (24 fps) with the GPU at 30 ms on the governor's 900 MHz: the floor is what 30 fps needs (30 ms·900 in 80 % of 33.3), not what 41.7 would allow
        self.step(5 * R, 4 * R, 30, 15, 900)
        self.assertGreaterEqual(GPU[self.lib.r_gf()], 30 * 900 / (4 * R * 0.80))

    def test_caps_never_above_the_clusters_own(self):
        # the firmware's own caps on the Odin 3 in Standard, 2.23 / 3.51 GHz: the rule's top from there. The CPU about to be late takes the caps there, not to the
        # hardware's 3.53 / 4.32 GHz (on Lake Hylia that took the hottest core from 90 to 99 °C), and a later read of the released top doesn't raise it again
        own = (PERF.index(2227200), PRIME.index(3513600))
        self.assertEqual(self.lib.r_own(0, own[0]), 1); self.assertEqual(self.lib.r_own(1, own[1]), 1)
        self.assertEqual((self.lib.r_cap(0), self.lib.r_cap(1)), own)
        for _ in range(8): self.step(5 * R, 4 * R, 10, 18, 900)   # GPU-bound: the caps come down
        self.assertLess(self.lib.r_cap(1), own[1])
        self.step(4 * R, 3 * R, 20, 32, 900)                       # the CPU about to be late
        self.assertEqual((self.lib.r_cap(0), self.lib.r_cap(1)), own)
        self.assertEqual(self.lib.r_own(0, len(PERF) - 1), 0)      # the put-back's release, read before the firmware's own write
        for _ in range(4): self.step(4 * R, 3 * R, 20, 32, 900)
        self.assertEqual((self.lib.r_cap(0), self.lib.r_cap(1)), own)

    def test_a_late_frame_lifts_the_ceiling_and_the_caps(self):
        # the title screen of Lake Hylia's route: 1.3 ms of GPU at 160 MHz and the CPU well within 16.7 ms: a ceiling a level above the slowest and the caps lowered. The load
        # that follows runs late: the lift takes the ceiling to the top level and the caps to the clusters' own at once (the floor stays)
        own = (PERF.index(2227200), PRIME.index(3513600)); self.lib.r_own(0, own[0]); self.lib.r_own(1, own[1])
        mhz = 1040.0   # the governor's clock at the start; then the floor's, a level a window down (on the phone: 1040 MHz to a 160-222 MHz range in 13 windows; the
        for _ in range(20): self.step(2 * R, 0, 1.3, 6.5, mhz); mhz = float(GPU[self.lib.r_gf()])   # title's 1.3 ms of GPU did not follow the clock; 60 fps, none shorter)
        self.assertGreater(self.lib.r_gc(), 0); self.assertLess(self.lib.r_cap(1), own[1])
        gf = self.lib.r_gf()
        self.assertEqual(self.lib.r_lift(), 1)
        self.assertEqual((self.lib.r_gc(), self.lib.r_gf()), (0, gf))
        self.assertEqual((self.lib.r_cap(0), self.lib.r_cap(1)), own)
        self.assertEqual(self.lib.r_lift(), 0)   # nothing more to lift

    def test_severe_keeps_the_cpus_room(self):
        # Lake Hylia on the game's threads' placement, at SEVERE: the GPU at 31 ms of a 33.3 ms hold at 1.1 GHz, the CPU stage at 25 ms at the performance cores' own
        # 2.23 GHz. The cap stays: at 2.0 GHz the CPU stage (28 ms) stood beside the GPU near the hold and the hold changed twice as often as without AutoTDP
        own = (PERF.index(2227200), PRIME.index(3513600)); self.lib.r_own(0, own[0]); self.lib.r_own(1, own[1])
        for _ in range(30): self.step(4 * R, 0, 31, 25, 1100, thermal=2)
        self.assertEqual(self.lib.r_cap(0), own[0])

    def test_closed_loop_a_clock_that_moves_plays_steady_at_30(self):
        # the phone's thermal limit moves the GPU's top between 1.1 GHz and 850 MHz every 5 windows (a floor can't pass it): on its own the pacer swings between 40 and
        # 30 fps at every move (23 changes in 120 windows). With the rule: settled at 30 fps after two swings, steady for its settle; when it ends (60 windows) the shorter
        # hold comes back and swings, and the next settle is twice as long
        holds, hold = [], 3
        for i in range(240):
            gc = self.lib.r_gc()
            limit = 1100.0 if (i // 5) % 2 == 0 else 850.0
            mhz = min(limit, GPU[gc])   # GPU-bound: the governor at the highest it may
            g = 23.8 * 1100 / mhz; c = 15.0
            cost = max(g, c) / R
            if cost > hold + 0.1: hold = math.ceil(cost - 0.1)
            elif cost + 0.1 <= hold - 1: hold = max(2, math.ceil(cost + 0.1))
            hold = max(hold, round(self.lib.r_hold_min() / R))   # AutoTDP's shortest hold (dm_fps_hold_min)
            holds.append(hold)
            self.step(hold * R, (hold - 1) * R, g, c, mhz)
        changes = sum(1 for a, b in zip(holds, holds[1:]) if a != b)
        self.assertEqual(holds[20:75], [4] * 55)
        self.assertLessEqual(changes, 8)   # against 47 on its own
        self.assertGreaterEqual(self.lib.r_count(4), 2)


if __name__ == '__main__':
    unittest.main()
