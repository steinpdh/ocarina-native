"""dm/android/pool_ids.h (the texture IDs registered for each storage and description, newest first: an image just made finds the IDs registered before it), built for the
PC with the system's clang, driven through ctypes and checked against a model in Python. Skipped without a C compiler."""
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
SRC = '''#include "pool_ids.h"
#define X __attribute__((visibility("default")))
static pool_ids g;
X int t_set(int id, uint64_t key) { return pool_ids_set(&g, id, key); }
X int t_newest(uint64_t key, int *out, int max) { return pool_ids_newest(&g, key, out, max); }
X uint64_t t_key(const void *p, size_t n) { return pool_ids_key(p, n); }
X uint32_t t_slot(uint64_t key) { return pool_ids_slot(key); }
X void t_reset(void) { free(g.next); free(g.prev); free(g.key); memset(&g, 0, sizeof g); }
'''


@unittest.skipIf(os.name == 'nt' or not CC[-1], 'a C compiler needed')
class PoolIds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        (cls.tmp / 'p.c').write_text(SRC)
        subprocess.run([*CC, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', cls.tmp / 'p.c', '-o', cls.tmp / 'p.so'], check=True)
        L = cls.lib = ctypes.CDLL(str(cls.tmp / 'p.so'))
        L.t_set.argtypes = [ctypes.c_int, ctypes.c_uint64]
        L.t_newest.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.t_key.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        L.t_key.restype = ctypes.c_uint64
        L.t_slot.argtypes = [ctypes.c_uint64]
        L.t_slot.restype = ctypes.c_uint32

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.lib.t_reset()

    def newest(self, key, most=8):
        out = (ctypes.c_int * most)()
        return list(out[:self.lib.t_newest(key, out, most)])

    def test_registered_long_before_its_image(self):   # an ID a size, all over one storage; the size that gets an image finds its own ID alone
        sizes = {549: 15722, 554: 14280, 559: 20169}
        for s, i in sizes.items():
            self.assertTrue(self.lib.t_set(i, self.lib.t_key(b'%08d' % s, 8)))
        for i in range(100):   # other registrations come in between
            self.lib.t_set(30000 + i, self.lib.t_key(b'other%03d' % i, 8))
        for s, i in sizes.items():
            self.assertEqual(self.newest(self.lib.t_key(b'%08d' % s, 8)), [i])

    def test_newest_first_and_at_most_max(self):   # a ring of IDs for one storage
        for i in range(9000):
            self.lib.t_set(i, 77)
        self.assertEqual(self.newest(77), [8999 - i for i in range(8)])
        self.lib.t_set(4, 77)   # an old ID registered again is the newest
        self.assertEqual(self.newest(77, 3), [4, 8999, 8998])

    def test_registered_with_another_texture_or_none(self):
        self.lib.t_set(5, 1)
        self.lib.t_set(6, 1)
        self.lib.t_set(5, 2)
        self.assertEqual((self.newest(1), self.newest(2)), ([6], [5]))
        self.lib.t_set(6, 0)
        self.assertEqual(self.newest(1), [])
        self.assertEqual(self.newest(0), [])
        self.assertFalse(self.lib.t_set(-1, 3))

    def test_keys_of_one_bucket(self):   # kept apart; behind more of a bucket than is walked, not found
        a, b = 0x10000 + 5, 0x20000 + 5
        b = next(k for k in range(b, b + (1 << 20)) if self.lib.t_slot(k) == self.lib.t_slot(a))
        self.lib.t_set(1, a)
        self.lib.t_set(2, b)
        self.assertEqual((self.newest(a), self.newest(b)), ([1], [2]))
        for i in range(255):
            self.lib.t_set(10 + i, b)
        self.assertEqual(self.newest(a), [])
        self.assertEqual(len(self.newest(b)), 8)

    def test_key(self):
        k = self.lib.t_key
        self.assertNotEqual(k(b'abcdefghi', 9), k(b'abcdefghj', 9))
        self.assertNotEqual(k(b'\0' * 8, 8), k(b'\0' * 16, 16))
        self.assertEqual(k(b'abcdefghi', 9), k(b'abcdefghi', 9))

    def test_against_a_model(self):
        r, order, keys = random.Random(14), [], {}
        for step in range(20000):
            i, key = r.randrange(3000), r.choice((0, *range(1, 400)))
            self.lib.t_set(i, key)
            if i in keys:
                order.remove(i)
            keys.pop(i, None)
            if key:
                keys[i] = key
                order.append(i)
            if step % 50 == 0:
                q = r.randrange(1, 400)
                self.assertEqual(self.newest(q), [j for j in reversed(order) if keys[j] == q][:8])


if __name__ == '__main__':
    unittest.main()
