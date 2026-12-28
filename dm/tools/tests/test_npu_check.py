"""dm/android/npu_check.h (does a phone's NPU calculate correctly: a network of the upscaler's shape on random weights against its exact result), built for the PC with the
system's clang and driven through ctypes: the exact result against the same sums in Python, a moved picture's results in their moved places, what fails an NPU and what
does not, and the verdict's file. Skipped without a C compiler."""
import ctypes
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
CC = ['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else [shutil.which('clang') or shutil.which('cc') or '']
SRC = '''#include "npu_check.h"
#define X __attribute__((visibility("default")))
static _Float16 k1[65536], k2[65536], k3[16384], pic[NPU_CK_W * NPU_CK_H], in[NPU_CK_IW * NPU_CK_IH], out[NPU_CK_N]; static float ref[NPU_CK_N]; static npu_ck_res q;
X int t_start(void) {   // kernels of any values of the size the upscaler's come to
    uint64_t s = 7; for (int i = 0; i < 65536; i++) k1[i] = (_Float16)((npu_ck_unit(&s) - 0.5f) * 0.4f), k2[i] = (_Float16)((npu_ck_unit(&s) - 0.5f) * 0.4f);
    for (int i = 0; i < 16384; i++) k3[i] = (_Float16)((npu_ck_unit(&s) - 0.5f) * 0.1f);
    npu_ck_picture(pic); return npu_ck_reference(k1, k2, k3, pic, ref); }
X float t_k(int n, int i) { return (float)(n == 1 ? k1 : n == 2 ? k2 : k3)[i]; }
X void t_place(int i, int *a, int *b) { npu_ck_place(i, a, b); npu_ck_input(pic, *a, *b, in); }
X float t_in(int x, int y) { return (float)in[y * NPU_CK_IW + x]; }
X float t_ref(int x, int y, int a, int b) { int r = (y / 8 + a) % NPU_CK_PH, c = (x / 8 + b) % NPU_CK_PW; return ref[(r * NPU_CK_PW + c) * 64 + y % 8 * 8 + x % 8]; }
// a healthy NPU's result at a place: the exact one in half precision, a little off
X void t_npu(int a, int b, float off) { for (int y = 0; y < NPU_CK_OH; y++) for (int x = 0; x < NPU_CK_OW; x++) out[y * NPU_CK_OW + x] = (_Float16)(t_ref(x, y, a, b) + (x + y & 1 ? off : -off)); }
X void t_put(int x, int y, float v) { out[y * NPU_CK_OW + x] = (_Float16)v; }
X void t_reset(void) { memset(&q, 0, sizeof q); }
X void t_run(int a, int b) { npu_ck_compare(out, ref, a, b, &q); }
X int t_ok(void) { return npu_ck_ok(&q); }
X long t_wrong(void) { return q.wrong; }
X int t_bad(void) { return q.bad; }
X int t_at(int i) { return q.at[i]; }
X void t_weights(float *m) { static uint32_t w[NPU_CK_WORDS]; npu_ck_weights(w); m[0] = m[1] = 0; for (int i = 0; i < NPU_CK_WORDS * 2; i++) { _Float16 h; memcpy(&h, (char *)w + i * 2, 2); if ((float)h < m[0]) m[0] = (float)h; if ((float)h > m[1]) m[1] = (float)h; } }
X int t_write(const char *p, const char *w, int n, const char *s, const char *d) { return npu_ck_write(p, w, n, s, d); }
X int t_read(const char *p, const char *s, int *n) { return npu_ck_read(p, s, n); }
X int t_n(int i) { return (int[]){NPU_CK_W, NPU_CK_H, NPU_CK_IW, NPU_CK_IH, NPU_CK_OW, NPU_CK_OH, NPU_CK_SHIFTS, NPU_CK_REPS, NPU_CK_VER}[i]; }
'''
NONE, PASS, FAIL = 0, 1, 2


@unittest.skipIf(os.name == 'nt' or not CC[-1], 'a C compiler needed')
class NpuCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp()); cls.addClassCleanup(shutil.rmtree, cls.tmp)
        (cls.tmp / 't.c').write_text(SRC); lib = cls.tmp / 't.so'
        r = subprocess.run([*CC, '-O2', '-Wall', '-Werror', '-Wno-unused-function', '-Wno-parentheses', '-shared', '-fPIC', '-I', str(REPO / 'dm/android'), str(cls.tmp / 't.c'), '-o', str(lib)], capture_output=True, text=True)
        if r.returncode and '_Float16' in r.stderr: raise unittest.SkipTest('the compiler has no _Float16')
        if r.returncode: raise AssertionError(r.stderr)
        cls.c = c = ctypes.CDLL(str(lib))
        for f in ('t_k', 't_in', 't_ref'): getattr(c, f).restype = ctypes.c_float
        c.t_wrong.restype = ctypes.c_long
        c.t_npu.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]; c.t_put.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
        assert c.t_start()
        cls.W, cls.H, cls.IW, cls.IH, cls.OW, cls.OH, cls.SHIFTS, cls.REPS, cls.VER = (c.t_n(i) for i in range(9))
        cls.k = {n: [c.t_k(n, i) for i in range(m)] for n, m in ((1, 65536), (2, 65536), (3, 16384))}

    def place(self, i):
        a, b = ctypes.c_int(), ctypes.c_int(); self.c.t_place(i, ctypes.byref(a), ctypes.byref(b)); return a.value, b.value

    def patch(self, r, c):   # the network's sums at patch r, c of the input as it is now: the 8x8 block
        k = self.k; x = [self.c.t_in(c * 6 + i % 16, r * 6 + i // 16) for i in range(256)]
        y = [max(0.0, sum(k[1][o * 256 + i] * x[i] for i in range(256))) for o in range(256)]
        z = [max(0.0, sum(k[2][o * 256 + i] * y[i] for i in range(256))) for o in range(256)]
        return [sum(k[3][o * 256 + i] * z[i] for i in range(256)) for o in range(64)]

    def test_the_sizes_are_the_upscalers(self):
        self.assertEqual((self.IW, self.IH, self.OW, self.OH), (1450, 826, 1920, 1088))

    def test_the_exact_result_at_every_place(self):   # and with it: a moved picture's results are the reference's, moved
        rnd = random.Random(1); seen = set()
        for i in range(self.SHIFTS):
            a, b = self.place(i); seen.add((a, b))
            for r, c in [(0, 0), (135, 239), (rnd.randrange(136), rnd.randrange(240))]:
                want = self.patch(r, c); got = [self.c.t_ref(c * 8 + o % 8, r * 8 + o // 8, a, b) for o in range(64)]
                self.assertGreater(max(map(abs, want)), 0.02)
                for w, g in zip(want, got): self.assertAlmostEqual(w, g, delta=2e-4)
        self.assertEqual(len(seen), self.SHIFTS); self.assertIn((0, 0), seen)

    def healthy(self, last=None):   # every run off by rounding, another way each time; last: done to the last run's results before it is compared
        self.c.t_reset(); n = self.SHIFTS * self.REPS
        for r in range(n):
            a, b = self.place(r // self.REPS) if r % self.REPS == 0 else (a, b)
            if r % self.REPS < 2 or r == n - 1: self.c.t_npu(a, b, (0.002, -0.003)[r % 2])
            if r == n - 1 and last: last(a, b)
            self.c.t_run(a, b)

    def test_half_precisions_rounding_passes(self):   # not the same from run to run
        self.healthy(); self.assertEqual((self.c.t_wrong(), self.c.t_bad()), (0, 0)); self.assertTrue(self.c.t_ok())

    def test_it_must_have_run_every_time(self):
        self.c.t_reset(); a, b = self.place(0); self.c.t_npu(a, b, 0.0); self.c.t_run(a, b); self.assertFalse(self.c.t_ok())

    def test_one_wrong_value_in_one_run_fails(self):
        for v in (0.02, -0.5, float('nan'), float('inf')):
            self.healthy(lambda a, b: self.c.t_put(77, 501, self.c.t_ref(77, 501, a, b) + v))
            self.assertEqual((self.c.t_wrong(), self.c.t_bad(), self.c.t_at(0), self.c.t_at(1)), (1, 1, 78, 502)); self.assertFalse(self.c.t_ok())

    def test_the_weights_stay_small(self):
        m = (ctypes.c_float * 2)(); self.c.t_weights(m); self.assertTrue(-0.5 <= m[0] < -0.45 and 0.45 < m[1] <= 0.5, list(m))

    def test_the_verdicts_file(self):
        p = str(self.tmp / 'check.txt').encode(); n = ctypes.c_int()
        read = lambda s=b'a phone, QNN 1': (self.c.t_read(p, s, ctypes.byref(n)), n.value)
        self.assertEqual(read(), (NONE, 0))
        for w, r in ((b'pass', (PASS, 0)), (b'fail', (FAIL, 0)), (b'started', (NONE, 1))):
            self.assertTrue(self.c.t_write(p, w, 1, b'a phone, QNN 1', b'numbers')); self.assertEqual(read(), r); self.assertEqual(read(b'an updated phone, QNN 1'), (NONE, 0))
        Path(p.decode()).write_text(f'pass {self.VER + 1} 1\na phone, QNN 1\n\n'); self.assertEqual(read(), (NONE, 0))   # another version of the check
        Path(p.decode()).write_text(''); self.assertEqual(read(), (NONE, 0))
        self.assertFalse(Path(p.decode() + '.part').exists())


class Wiring(unittest.TestCase):
    def test_the_launcher_reads_what_the_host_writes(self):
        npu = (REPO / 'dm/android/gfx_vk_npu.inc').read_text(encoding='utf-8'); java = REPO / 'dm/android/java/org/nxnative/android'
        self.assertIn('"%s/check.txt", g_npu_dir', npu); l = (java / 'LauncherNpu.java').read_text(encoding='utf-8')
        self.assertIn('new File(dir(), "check.txt")', l); self.assertIn('startsWith("fail ")', l)
        self.assertIn('if (on && s.key.equals("DM_VK_NPU")) npu.checkAgain();', (java / 'Launcher.java').read_text(encoding='utf-8'))

    def test_checked_before_the_game_and_before_a_graph(self):
        f = (REPO / 'dm/android/front_android.c').read_text(encoding='utf-8'); p = f[f.index('static void *prep_thread('):]; p = p[:p.index('\n}')]
        self.assertLess(p.index('vk_prewarm_first();'), p.index('vk_npu_check_first();')); self.assertLess(p.index('vk_npu_check_first();'), p.index('guest_start();'))
        npu = (REPO / 'dm/android/gfx_vk_npu.inc').read_text(encoding='utf-8'); self.assertLess(npu.index('else if (!npu_checked())'), npu.index('else if (!(ss = npu_rt_make('))
        self.assertTrue(re.search(r'"DM_VK_NPU_VERIFY"', npu))


if __name__ == '__main__':
    unittest.main()
