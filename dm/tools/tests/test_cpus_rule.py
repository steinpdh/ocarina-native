"""dm/android/cpus_rule.h (where the game's threads run on Android: DM_GUEST_CPUS / DM_HOST_CPUS auto, and DM_FAST_CORES, the launcher's Fast CPU cores for rendering),
built for the PC with the system's clang and driven through ctypes with the scheduler capacities of real phones' clusters. POSIX only: skipped on Windows, and without a C
compiler."""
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
SRC = '''#include "cpus_rule.h"
#define X __attribute__((visibility("default")))
X uint64_t g_auto(const long *cap, int n) { return cr_auto(cap, n); }
X uint64_t g_fast(const long *cap, int n) { return cr_fast(cap, n); }
'''
# cpu_capacity, cpu0 first
ELITE = [792] * 6 + [1024] * 2                   # Snapdragon 8 Elite (Odin 3 Portal): cpu0-5 Oryon M, cpu6-7 Oryon L
GEN3 = [325, 325, 775, 775, 775, 775, 775, 1024]  # Snapdragon 8 Gen 3: two A520, five A720, one X4
GEN2 = [379, 379, 379, 883, 883, 883, 883, 1024]  # Snapdragon 8 Gen 2 (Odin 2): three A510, four A715/A710, one X3
SAME = [1024] * 8


@unittest.skipIf(os.name == 'nt' or not CC[0], 'needs a POSIX C compiler')
class CpusRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); c = Path(cls.tmp.name) / 'c.c'; so = Path(cls.tmp.name) / 'c.so'; c.write_text(SRC)
        subprocess.run(CC + ['-shared', '-fPIC', '-O1', '-Wall', '-Werror', '-I', str(REPO / 'dm/android'), str(c), '-o', str(so)], check=True)
        cls.lib = ctypes.CDLL(str(so))
        for f in ('g_auto', 'g_fast'): getattr(cls.lib, f).restype = ctypes.c_uint64

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def call(self, f, caps): return getattr(self.lib, f)((ctypes.c_long * len(caps))(*caps), len(caps))

    def test_auto_takes_the_cores_below_the_fastest_cluster(self):
        self.assertEqual(self.call('g_auto', ELITE), 0x3f)
        self.assertEqual(self.call('g_auto', GEN3), 0x7c)   # the A720s: not the littles, not the X4
        self.assertEqual(self.call('g_auto', GEN2), 0x78)
        self.assertEqual(self.call('g_auto', SAME), 0)      # nothing below the top: every CPU
        self.assertEqual(self.call('g_auto', [500] * 2 + [1024] * 2), 0)   # fewer than four: every CPU

    def test_fast_takes_the_fastest_cluster_with_at_least_two_cores(self):
        self.assertEqual(self.call('g_fast', ELITE), 0xc0)
        self.assertEqual(self.call('g_fast', GEN3), 0xfc)   # one X4: with the A720s, so the two threads need not share it
        self.assertEqual(self.call('g_fast', GEN2), 0xf8)
        self.assertEqual(self.call('g_fast', SAME), 0)      # every CPU as fast: nothing to move
        self.assertEqual(self.call('g_fast', [0, 792, 792, 1024, 1024]), 0x18)   # a CPU not there (0) counts as none


if __name__ == '__main__': unittest.main()
