"""dm/android/rumble_rule.h (game vibration on Android's Vibrator, haptics_android.c), built for the PC with the system's clang and driven through ctypes by a
model of haptics_android.c's worker: the game's levels arrive at their times, and the rule is polled when it asks (an onset, a hit) and at its own deadlines.
The streams: a steady texture, Ocarina of Time's bursts as the Odin 3's vibrator service recorded them (2026-12-16: a value every 10 ms, 0.02-0.08, then 70 ms of
nothing), hits, ramps and noise. POSIX only: skipped on Windows, and without a C compiler."""
import ctypes
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
QUIET, HOLD = 30, 20   # rumble_rule.h RR_QUIET_NS, RR_HOLD_NS (ms)
CC = ['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else [shutil.which('clang') or shutil.which('cc') or '']
SRC = '''#include <string.h>
#include "rumble_rule.h"
#define X __attribute__((visibility("default")))
/* the worker's model: inputs at their times (ms), the rule polled when rr_input asks and at rr_poll's deadline; every change recorded (ms, level) */
X int sim(const double *t_in, const float *lv_in, int n, double end_ms, double *t_out, float *lv_out, int max) {
    rr_state r; memset(&r, 0, sizeof r); int k = 0, j = 0, wake = 0; uint64_t next = 0;
    for (uint64_t now = 1000000; now <= (uint64_t)(end_ms * 1e6); now += 100000) {
        while (j < n && (uint64_t)(t_in[j] * 1e6 + 0.5) <= now) { if (rr_input(&r, lv_in[j], now)) wake = 1; j++; }
        if (wake || (next && now >= next)) {
            float out; int ch = rr_poll(&r, now, &out, &next); wake = 0;
            if (ch && k < max) { t_out[k] = now / 1e6; lv_out[k] = out; k++; }
        }
    }
    return k;
}
'''


@unittest.skipIf(os.name == 'nt' or not CC[-1], 'a C compiler needed')
class RumbleRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / 'r.c').write_text(SRC)
        subprocess.run([*CC, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', cls.tmp / 'r.c', '-o', cls.tmp / 'r.so'], check=True)
        cls.lib = ctypes.CDLL(str(cls.tmp / 'r.so'))
        cls.lib.sim.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_double,
                                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.c_int]

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_stream(self, stream, end):
        """stream: [(ms, level)] → [(ms, level)] of the motor's changes"""
        n = len(stream)
        t = (ctypes.c_double * max(n, 1))(*[s[0] for s in stream]); v = (ctypes.c_float * max(n, 1))(*[s[1] for s in stream])
        to = (ctypes.c_double * 4096)(); lo = (ctypes.c_float * 4096)()
        k = self.lib.sim(t, v, n, end, to, lo, 4096)
        return [(round(to[i], 1), lo[i]) for i in range(k)]

    def test_onset_plays_at_once(self):
        out = self.run_stream([(10, 0.3)], 100)
        self.assertEqual(out[0][0], 10.0); self.assertAlmostEqual(out[0][1], 0.3, places=5)

    def test_a_texture_is_one_vibration(self):
        # 0.08 and 0.12 by turns, a value every 10 ms for a second (the old sink made 100 vibrations of it): one level, then the stop
        stream = [(10 + 10 * i, 0.08 if i % 2 else 0.12) for i in range(100)] + [(1010, 0)]
        out = self.run_stream(stream, 1200)
        self.assertLessEqual(len(out), 3, out)
        self.assertEqual(out[-1][1], 0); self.assertLessEqual(out[-1][0], 1010 + QUIET + 0.15)

    def test_ocarina_bursts(self):
        # the Odin 3's record of Ocarina of Time's rumble: five or six values 10 ms apart, then 70 ms of nothing, again and again
        burst = [0.02, 0.06, 0.05, 0.05, 0.08, 0.04]; stream = []; t = 10
        for _ in range(8):
            for v in burst: stream.append((t, v)); t += 10
            stream.append((t, 0)); t += 70
        out = self.run_stream(stream, t + 200)
        self.assertLessEqual(len(out), 8 * 3, out)   # an onset, at most a hit, a stop: each burst is felt as one
        for (t0, lv), (t1, _) in zip(out, out[1:]):
            if lv > 0: self.assertGreaterEqual(t1 - t0, HOLD - 0.05, out)   # no vibration shorter than the actuator's build-up
        self.assertEqual(sum(1 for _, lv in out if lv == 0), 8)

    def test_stop_after_quiet(self):
        stream = [(10 + 10 * i, 0.3) for i in range(10)] + [(110, 0)]
        out = self.run_stream(stream, 400)
        self.assertEqual(out[-1][1], 0); self.assertGreaterEqual(out[-1][0], 110 + QUIET - 0.05); self.assertLessEqual(out[-1][0], 110 + QUIET + 0.15)

    def test_a_stop_is_one_change(self):
        # the rumble check (front_android.c): full level for half a second, then 0. On the Odin 3 the window stepped down to 0.69 for 9 ms before the stop
        out = self.run_stream([(10, 1.0), (510, 0)], 700)
        self.assertEqual(len(out), 2, out)
        self.assertEqual(out[1][1], 0); self.assertLessEqual(out[1][0], 510 + QUIET + 0.15)

    def test_short_gaps_do_not_stop(self):
        # 0.2 for 10 ms, nothing for 10 ms: a texture, played as its power (0.14), never stopped in the middle
        stream = []
        for i in range(25): stream += [(10 + 20 * i, 0.2), (20 + 20 * i, 0)]
        out = self.run_stream(stream, 700)
        inside = [c for c in out if c[0] < 500]
        self.assertTrue(all(lv > 0 for _, lv in inside), out)
        self.assertLessEqual(len(inside), 2, out)
        self.assertAlmostEqual(inside[-1][1], 0.2 / math.sqrt(2), delta=0.02)

    def test_a_hit_over_a_texture(self):
        stream = [(10 + 10 * i, 0.1) for i in range(20)] + [(213, 0.6)] + [(220 + 10 * i, 0.6) for i in range(5)]
        out = self.run_stream(stream, 300)
        hit = [c for c in out if abs(c[1] - 0.6) < 1e-5]
        self.assertTrue(hit, out); self.assertLessEqual(hit[0][0] - 213, 0.15)

    def test_a_slow_ramp_moves_in_steps(self):
        stream = [(10 + 10 * i, 0.1 + 0.4 * i / 99) for i in range(100)]
        out = self.run_stream(stream, 1100)
        self.assertLessEqual(len(out), 7, out)
        self.assertGreater(out[-1][1], 0.35)

    def test_noise_is_rate_bound(self):
        rnd = random.Random(7)
        stream = [(5 + 5 * i, rnd.uniform(0.02, 1)) for i in range(400)]
        out = self.run_stream(stream, 2100)
        gaps = [b[0] - a[0] for a, b in zip(out, out[1:]) if a[1] > 0]
        self.assertGreaterEqual(min(gaps), HOLD - 0.05, out)
        self.assertLessEqual(len(out), 2000 / HOLD + 2)

    def test_nan_and_tiny_levels_are_silence(self):
        self.assertEqual(self.run_stream([(10, float('nan')), (20, 0.01)], 100), [])

    def test_gain_above_one_is_clamped(self):
        out = self.run_stream([(10, 3.0)], 50)
        self.assertEqual(out[0][1], 1.0)


if __name__ == '__main__':
    unittest.main()
