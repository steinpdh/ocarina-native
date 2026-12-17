"""dm/android/mem_press.h, the device's memory pressure as the Android replay reads it (gfx_vk_mpress.inc), built with the system's C compiler and called through
ctypes: MemAvailable from /proc/meminfo's text, the level with its hysteresis, and the clean images' age at each level. Skipped without a C compiler."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
CC = (['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else
      [c] if (c := shutil.which('clang') or shutil.which('cc') or shutil.which('gcc')) else None)
NONE, LOW, CRIT = 0, 1, 2
LOW_MIB, CRIT_MIB, HYST_MIB = 2048, 1280, 384   # gfx_vk_mpress.inc's lines
MEMINFO = ('MemTotal:       16212532 kB\nMemFree:          372092 kB\nMemAvailable:    2746588 kB\nBuffers:            1220 kB\n'
           'Cached:          7907836 kB\nSwapTotal:       6291452 kB\nSwapFree:        3489836 kB\n')   # the Odin 3 in Hyrule Field (2026-12-13)


@unittest.skipIf(CC is None or os.name == 'nt', 'no C compiler')
class MemoryPressure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert CC is not None   # (skipped without one; pyright doesn't follow skipIf)
        cls.tmp = Path(tempfile.mkdtemp())
        src = cls.tmp / 'm.c'
        src.write_text('#include "mem_press.h"\n'
                       '__attribute__((visibility("default"))) uint64_t avail(const char *m) { return mp_avail_mib(m); }\n'
                       '__attribute__((visibility("default"))) int level(uint64_t a, int p, uint64_t l, uint64_t c, uint64_t h) { return mp_level(a, p, l, c, h); }\n'
                       '__attribute__((visibility("default"))) uint64_t age(int l, uint64_t a, uint64_t la, uint64_t ca) { return mp_age(l, a, la, ca); }\n')
        subprocess.run([*CC, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', str(REPO / 'dm/android'), str(src), '-o', str(cls.tmp / 'm.so')], check=True)
        cls.lib = ctypes.CDLL(str(cls.tmp / 'm.so'))
        cls.lib.avail.argtypes = [ctypes.c_char_p]; cls.lib.avail.restype = ctypes.c_uint64
        cls.lib.level.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        cls.lib.age.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]; cls.lib.age.restype = ctypes.c_uint64

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def lv(self, mib, prev):
        return self.lib.level(mib, prev, LOW_MIB, CRIT_MIB, HYST_MIB)

    def test_memavailable_from_meminfo(self):
        self.assertEqual(self.lib.avail(MEMINFO.encode()), 2746588 >> 10)
        self.assertEqual(self.lib.avail(b'MemTotal: 1 kB\nMemFree: 2 kB\n'), 0)   # a kernel without the line: unread
        self.assertEqual(self.lib.avail(None), 0)

    def test_levels_by_their_lines(self):
        self.assertEqual(self.lv(2746, NONE), NONE)   # play on the Odin 3: nothing under pressure
        self.assertEqual(self.lv(2000, NONE), LOW)
        self.assertEqual(self.lv(1200, NONE), CRIT)
        self.assertEqual(self.lv(1200, LOW), CRIT)
        self.assertEqual(self.lv(0, CRIT), NONE)   # unread: none, whatever came before

    def test_a_level_holds_until_well_above_its_line(self):
        self.assertEqual(self.lv(LOW_MIB + 100, LOW), LOW)   # what the replay let go must not take it straight back out
        self.assertEqual(self.lv(LOW_MIB + HYST_MIB, LOW), NONE)
        self.assertEqual(self.lv(CRIT_MIB + 100, CRIT), CRIT)
        self.assertEqual(self.lv(CRIT_MIB + HYST_MIB, CRIT), LOW)   # out of critical into low, not straight to none
        self.assertEqual(self.lv(LOW_MIB + HYST_MIB, CRIT), NONE)
        self.assertEqual(self.lv(LOW_MIB + 100, NONE), NONE)   # coming from none, the line alone counts

    def test_clean_images_age_by_level(self):
        self.assertEqual(self.lib.age(NONE, 600, 150, 60), 600)
        self.assertEqual(self.lib.age(LOW, 600, 150, 60), 150)
        self.assertEqual(self.lib.age(CRIT, 600, 150, 60), 60)
        self.assertEqual(self.lib.age(CRIT, 40, 150, 60), 40)   # DM_VK_IMAGE_EVICT_AGE under both: never longer under pressure


if __name__ == '__main__':
    unittest.main()
