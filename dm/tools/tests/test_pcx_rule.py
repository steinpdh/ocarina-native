"""dm/android/pcx_rule.h (whether a shard of the driver's pipeline cache is rebuilt beside, gfx_vk_pcx.inc), built for the PC with the system's clang and driven through
ctypes with the Odin 3 shards' sizes. POSIX only: skipped on Windows, and without a C compiler."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
CC = ['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else [shutil.which('clang') or shutil.which('cc') or '']
SRC = '''#include "pcx_rule.h"
#define X __attribute__((visibility("default")))
X int g_want(int64_t size, int st, int64_t lb, int64_t ln, int64_t n, int64_t max, int mode, int64_t *dead) { return pcx_want(size, st, lb, ln, n, max, mode, dead); }
X int g_take(int64_t made, int64_t miss) { return pcx_take(made, miss); }
X int g_stale(int st, int64_t ln, int64_t gseed) { return pcx_seed_stale(st, ln, gseed); }
'''
MB = 1 << 20
NONE, PENDING, LEAN = 0, 1, 2
NEVER, ALWAYS, RULE = 0, 1, 2
MAX = 512 * MB


@unittest.skipIf(os.name == 'nt' or not CC[0], 'needs a POSIX C compiler')
class PcxRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); c = Path(cls.tmp.name) / 'c.c'; so = Path(cls.tmp.name) / 'c.so'; c.write_text(SRC)
        subprocess.run(CC + ['-shared', '-fPIC', '-O1', '-Wall', '-Werror', '-I', str(REPO / 'dm/android'), str(c), '-o', str(so)], check=True)
        cls.lib = ctypes.CDLL(str(so))
        cls.lib.g_want.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        cls.lib.g_take.argtypes = [ctypes.c_int64, ctypes.c_int64]
        cls.lib.g_stale.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64]

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def want(self, size, st=NONE, lb=0, ln=0, n=13700, mode=RULE):
        d = ctypes.c_int64()
        w = self.lib.g_want(size, st, lb, ln, n, MAX, mode, ctypes.byref(d))
        return w, d.value

    def test_file_from_before_the_records(self):
        # the Portal's shard 0 after the DM_VK_RO_ANY runs: no record, all of it unaccounted for
        self.assertEqual(self.want(347 * MB), (1, 347 * MB))
        self.assertEqual(self.want(40 * MB)[0], 0)   # small: not worth a rebuild

    def test_lean_record(self):
        # lean at 258 MB with 13,700 in the list: the same list and 347 MB → 89 MB past it, more than a quarter → rebuilt
        w, d = self.want(347 * MB, LEAN, 258 * MB, 13700, 13700)
        self.assertEqual((w, d), (1, 89 * MB))
        # 300 MB: 42 MB past it, under 64 → kept
        self.assertEqual(self.want(300 * MB, LEAN, 258 * MB, 13700, 13700), (0, 42 * MB))

    def test_list_growth_counts_as_live(self):
        # the list grew by a third (new places): the file grew as much, nothing past it
        w, d = self.want(344 * MB, LEAN, 258 * MB, 12000, 16000)
        self.assertEqual((w, d), (0, 0))

    def test_pending_is_kept(self):
        self.assertEqual(self.want(300 * MB, PENDING), (0, 0))

    def test_past_the_limit(self):
        # past DM_VK_PC_MAX_MB: 40 MB past the list's is enough (over 32), where under it a quarter would be needed
        self.assertEqual(self.want(520 * MB, LEAN, 480 * MB, 13700, 13700)[0], 1)
        self.assertEqual(self.want(500 * MB, LEAN, 460 * MB, 13700, 13700)[0], 0)
        # past it with nothing past the list's: kept (more shards are the answer)
        self.assertEqual(self.want(520 * MB, LEAN, 515 * MB, 13700, 13700)[0], 0)

    def test_modes(self):
        self.assertEqual(self.want(347 * MB, mode=NEVER)[0], 0)
        self.assertEqual(self.want(10 * MB, LEAN, 10 * MB, 100, 100, mode=ALWAYS)[0], 1)
        self.assertEqual(self.want(0, mode=ALWAYS)[0], 0)


if __name__ == '__main__':
    unittest.main()

    def test_copy_takes_over_only_when_it_made_its_list(self):
        # the second Odin 3's self test (2026-12-16): 971 entries, none made → the shards are kept
        self.assertEqual(self.lib.g_take(0, 971), 0)
        # a game start: nearly all made or found, a few left out (a failed build, another GPU's) → taken
        self.assertEqual(self.lib.g_take(6900, 12), 1)
        self.assertEqual(self.lib.g_take(500, 500), 1)
        self.assertEqual(self.lib.g_take(400, 600), 0)

    def test_seed_markers_stale_after_a_copy_without_the_seed(self):
        # the test Odin after the self test: lean with 971 in the list, a graphics seed of 7,810 → stale
        self.assertEqual(self.lib.g_stale(LEAN, 971, 7810), 1)
        # a game start's copy: the whole list, the seeds' pipelines in it → not stale
        self.assertEqual(self.lib.g_stale(LEAN, 13792, 7810), 0)
        # no seed read, or a shard with no lean record or started empty in this generation → nothing to say
        self.assertEqual(self.lib.g_stale(LEAN, 971, 0), 0)
        self.assertEqual(self.lib.g_stale(PENDING, 0, 7810), 0)
        self.assertEqual(self.lib.g_stale(NONE, 0, 7810), 0)
