"""dm/android/maps_count.h (the process's memory mappings by kind in a crash dump, and whether they are used up), built for the PC with the system's clang and driven through
ctypes on maps files written here. POSIX only: skipped on Windows, and without a C compiler."""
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
SRC = '''#include "maps_count.h"
#define X __attribute__((visibility("default")))
static mc_t m;
X int c_read(const char *maps, const char *limit, uint64_t rl, uint64_t rh, uint64_t gl, uint64_t gh) { mc_read(&m, maps, limit, rl, rh, gl, gh); return m.total; }
X int c_limit(void) { return m.limit; }
X int c_full(void) { return mc_full(&m); }
X void c_text(char *s, size_t n) { mc_text(&m, s, n); }
'''
REGION, GAME = (0x7000000000, 0x7100000000), (0x6f00000000, 0x7200000000)


def line(lo, perms, name='', size=0x1000):
    head = f'{lo:x}-{lo + size:x} {perms} 00000000 00:00 0 '
    return f'{head:<73}{name}\n' if name else head + '\n'


@unittest.skipIf(os.name == 'nt' or not CC[-1], 'POSIX file calls and a C compiler needed')
class MapsCount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / 'm.c').write_text(SRC)
        subprocess.run([*CC, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', cls.tmp / 'm.c', '-o', cls.tmp / 'm.so'], check=True)
        cls.lib = ctypes.CDLL(str(cls.tmp / 'm.so'))
        cls.lib.c_read.argtypes = [ctypes.c_char_p, ctypes.c_char_p] + [ctypes.c_uint64] * 4
        cls.lib.c_text.argtypes = [ctypes.c_char_p, ctypes.c_size_t]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def read(self, text, limit='65530\n'):
        (self.tmp / 'maps').write_text(text)
        lim = self.tmp / 'limit'
        lim.unlink(missing_ok=True)
        if limit is not None:
            lim.write_text(limit)
        return self.lib.c_read(bytes(self.tmp / 'maps'), bytes(lim), *REGION, *GAME)

    def text(self, cap=1024):
        b = ctypes.create_string_buffer(cap)
        self.lib.c_text(b, cap)
        return b.value.decode()

    def test_kinds(self):
        r, g = REGION[0], GAME[0]
        n = self.read(line(r, '---p') * 2 + line(r + 0x5000, 'rw-p') * 3 + line(r + 0x9000, 'r--p') + line(r + 0xa000, 'rw-s', '/dmabuf:pool')
                      + line(g, 'rw-p') + line(g + 0x2000, 'rw-s', '/dmabuf:pool')
                      + line(0x1000, 'rw-p', '[anon:scudo:secondary]') * 5 + line(0x9000, '---p') * 4 + line(0xd000, 'rw-s', '/dev/kgsl-3d0') * 3
                      + line(0x11000, 'rw-s', '/dmabuf:one') + line(0x12000, 'rw-s', '/dmabuf:two')
                      + line(0x13000, 'rw-p', '[anon:stack_and_tls:123]') + line(0x14000, 'rw-p', '[anon:stack_and_tls:4567]') + line(0x15000, 'r-xp', '/apex/x/lib64/libc.so') + line(0x16000, 'r--p', '/dev/__properties__/u:object_r:x:s0')
                      + line(0x17000, 'rw-p', '[anon:dalvik-main space]') + line(0x18000, 'rw-p', '[anon:dalvik-LinearAlloc]') + line(0x19000, 'rw-s', '/memfd:jit-cache (deleted)') + line(0x1a000, '---p', '[page size compat]') * 9)
        self.assertEqual(n, 30)
        t = self.text()
        self.assertIn("The game's memory region: closed 2, open 3, read-only 1, shared 1; its other memory: private 1, shared 1; outside it:", t)
        self.assertIn('outside it: anon:scudo:secondary 5, closed without a name 4, kgsl-3d0 3, dmabuf 2, anon:stack_and_tls 2, files 2, anon:dalvik 2, memfd 1', t)
        self.assertNotIn('others', t)
        self.assertEqual(self.lib.c_full(), 0)

    def test_the_rest_is_counted(self):   # more names than are printed, and more than are kept
        n = self.read(''.join(line(0x1000 * i, 'r--p', f'[anon:lib{i}a]') for i in range(1, 201)) + line(0x900000, 'rw-p', '[heap]') * 7)
        self.assertEqual(n, 207)
        t = self.text()
        named = sum(int(x.rsplit(' ', 1)[1]) for x in t.split('outside it: ')[1].split(', '))
        self.assertEqual(named, 207)

    def test_full(self):
        for n, full in ((40000, 0), (64505, 0), (64506, 1), (65530, 1), (65531, 1)):   # MC_ROOM under the limit
            self.assertEqual(self.read(line(0x1000, 'rw-p') * n), n)
            self.assertEqual(self.lib.c_full(), full, n)
        self.assertEqual(self.read(line(0x1000, 'rw-p') * 40000, limit='40100\n'), 40000)   # the device's own limit
        self.assertEqual((self.lib.c_limit(), self.lib.c_full()), (40100, 1))
        self.read(line(0x1000, 'rw-p'), limit=None)   # it can't be read: the kernel's default
        self.assertEqual((self.lib.c_limit(), self.lib.c_full()), (65530, 0))

    def test_unreadable(self):
        self.assertEqual(self.lib.c_read(bytes(self.tmp / 'none'), bytes(self.tmp / 'none'), *REGION, *GAME), -1)
        self.assertEqual(self.lib.c_full(), 0)   # a build's record stays then
        self.assertIn('not readable', self.text())

    def test_odd_lines_and_a_short_buffer(self):
        n = self.read('\nnot a line\n12-\n12-34\n12-34 rw\n' + line(0x1000, 'rw-p', '/data/' + 'd/' * 900 + 'x') + line(0x1000, 'rw-p', '[anon:' + 'n' * 200 + ']') + line(0x1000, 'rw-p', '/dir/') + line(0x1000, 'rw-p', '[]'))
        self.assertEqual(n, 4)
        for cap in (1, 2, 60, 330, 400):
            self.assertLess(len(self.text(cap)), cap)


if __name__ == '__main__':
    unittest.main()
