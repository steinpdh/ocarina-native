"""dm/android/img_heap.h, the image heap's ranges (gfx_vk_iheap.inc, DM_VK_IMAGE_HEAP), built with the system's C compiler and called through ctypes: an image takes the
free range that holds it at its alignment with the least left over, the pad and the rest stay free, ranges given back join their neighbours, and one given back
twice changes nothing. Skipped without a C compiler."""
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
CC = (['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else
      [c] if (c := shutil.which('clang') or shutil.which('cc') or shutil.which('gcc')) else None)
KIB = 1 << 10
MIB = 1 << 20
NONE = (1 << 64) - 1


@unittest.skipIf(CC is None or os.name == 'nt', 'no C compiler')
class ImageHeap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert CC is not None   # (skipped without one; pyright doesn't follow skipIf)
        cls.tmp = Path(tempfile.mkdtemp())
        src = cls.tmp / 'h.c'
        src.write_text('#include "img_heap.h"\n'
                       '#define X __attribute__((visibility("default")))\n'
                       'X ih_list *mk(uint64_t size) { ih_list *l = malloc(sizeof *l); if (!ih_init(l, size)) return 0; return l; }\n'
                       'X void rm(ih_list *l) { ih_done(l); free(l); }\n'
                       'X uint64_t alloc(ih_list *l, uint64_t size, uint64_t a) { int i = ih_best(l, size, a, 0); return i < 0 ? UINT64_MAX : ih_take(l, i, size, a); }\n'
                       'X int put(ih_list *l, uint64_t off, uint64_t size) { return ih_put(l, off, size); }\n'
                       'X uint32_t nfree(const ih_list *l) { return l->n; }\n'
                       'X uint64_t freeb(const ih_list *l) { return l->free; }\n'
                       'X uint64_t roff(const ih_list *l, uint32_t i) { return l->r[i].off; }\n'
                       'X uint64_t rsize(const ih_list *l, uint32_t i) { return l->r[i].size; }\n'
                       'X uint64_t largest(const ih_list *l) { return ih_largest(l); }\n')
        subprocess.run([*CC, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', str(REPO / 'dm/android'), str(src), '-o', str(cls.tmp / 'h.so')], check=True)
        lib = cls.lib = ctypes.CDLL(str(cls.tmp / 'h.so'))
        P, U64, U32 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32
        lib.mk.argtypes, lib.mk.restype = [U64], P
        lib.rm.argtypes = [P]
        lib.alloc.argtypes, lib.alloc.restype = [P, U64, U64], U64
        lib.put.argtypes = [P, U64, U64]
        lib.nfree.argtypes, lib.nfree.restype = [P], U32
        for f in (lib.freeb, lib.largest): f.argtypes, f.restype = [P], U64
        for f in (lib.roff, lib.rsize): f.argtypes, f.restype = [P, U32], U64

    def block(self, size):
        b = self.lib.mk(size)
        self.assertTrue(b)
        self.addCleanup(self.lib.rm, b)
        return b

    def ranges(self, b):
        return [(self.lib.roff(b, i), self.lib.rsize(b, i)) for i in range(self.lib.nfree(b))]

    def test_images_go_one_after_another_and_come_back_whole(self):
        b = self.block(32 * MIB)
        offs = [self.lib.alloc(b, 4 * MIB, 4 * KIB) for _ in range(8)]
        self.assertEqual(offs, [i * 4 * MIB for i in range(8)])
        self.assertEqual(self.lib.alloc(b, 4 * KIB, 4 * KIB), NONE)   # full
        for o in (offs[1], offs[3], offs[2], offs[0], offs[7], offs[5], offs[6], offs[4]):   # given back in any order: they join
            self.assertEqual(self.lib.put(b, o, 4 * MIB), 1)
        self.assertEqual(self.ranges(b), [(0, 32 * MIB)])
        self.assertEqual(self.lib.freeb(b), 32 * MIB)

    def test_the_closest_fit_is_taken(self):
        b = self.block(32 * MIB)
        a = [self.lib.alloc(b, s * MIB, 4 * KIB) for s in (2, 1, 3, 1, 5, 1)]   # 0, 2, 3, 6, 7, 12; 13-32 free
        self.lib.put(b, a[0], 2 * MIB); self.lib.put(b, a[2], 3 * MIB); self.lib.put(b, a[4], 5 * MIB)   # holes of 2, 3 and 5 MiB
        self.assertEqual(self.lib.alloc(b, 3 * MIB, 4 * KIB), a[2])   # the 3 MiB hole, not the first that holds it
        self.assertEqual(self.lib.alloc(b, 2 * MIB - 4 * KIB, 4 * KIB), a[0])   # the 2 MiB hole, 4 KiB left in it
        self.assertEqual(self.lib.alloc(b, 6 * MIB, 4 * KIB), 13 * MIB)   # none of the holes: the rest of the block
        self.assertEqual(self.lib.freeb(b), 32 * MIB - (1 + 1 + 1 + 3 + 6) * MIB - (2 * MIB - 4 * KIB))   # the three 1 MiB images, 3, 6 and the one in the 2 MiB hole

    def test_the_alignment_pad_stays_free(self):
        b = self.block(1 * MIB)
        self.assertEqual(self.lib.alloc(b, 4 * KIB, 4 * KIB), 0)
        o = self.lib.alloc(b, 64 * KIB, 64 * KIB)   # aligned up to 64 KiB: 4-64 KiB stays free
        self.assertEqual(o, 64 * KIB)
        self.assertEqual(self.ranges(b), [(4 * KIB, 60 * KIB), (128 * KIB, MIB - 128 * KIB)])
        self.assertEqual(self.lib.alloc(b, 60 * KIB, 4 * KIB), 4 * KIB)   # the pad serves a smaller image
        self.assertEqual(self.ranges(b), [(128 * KIB, MIB - 128 * KIB)])

    def test_a_range_given_back_twice_or_outside_changes_nothing(self):
        b = self.block(8 * MIB)
        o = self.lib.alloc(b, 2 * MIB, 4 * KIB)
        self.assertEqual(self.lib.put(b, o, 2 * MIB), 1)
        before = self.ranges(b)
        self.assertEqual(self.lib.put(b, o, 2 * MIB), 0)   # already free
        self.assertEqual(self.lib.put(b, 7 * MIB, 2 * MIB), 0)   # past the block's end
        self.assertEqual(self.lib.put(b, 0, 0), 0)
        self.assertEqual(self.ranges(b), before)
        self.assertEqual(self.lib.freeb(b), 8 * MIB)

    def test_random_traffic_keeps_the_ranges_sorted_apart_and_counted(self):
        rng = random.Random(7)
        size = 32 * MIB
        b = self.block(size)
        live = []
        for _ in range(4000):
            if live and (rng.random() < 0.45 or len(live) > 40):
                o, s = live.pop(rng.randrange(len(live)))
                self.assertEqual(self.lib.put(b, o, s), 1)
            else:
                s = rng.choice((4, 16, 64, 256, 1024, 2048, 4096)) * KIB + rng.choice((0, 4 * KIB))
                a = rng.choice((4 * KIB, 64 * KIB))
                o = self.lib.alloc(b, s, a)
                if o == NONE:
                    continue
                self.assertEqual(o % a, 0)
                for lo, ls in live:   # no two images overlap
                    self.assertTrue(o + s <= lo or lo + ls <= o)
                live.append((o, s))
            r = self.ranges(b)
            for (o1, s1), (o2, _) in zip(r, r[1:]):
                self.assertLess(o1 + s1, o2)   # sorted, apart (touching ranges would have joined)
            self.assertEqual(self.lib.freeb(b), sum(s for _, s in r))
            self.assertEqual(self.lib.freeb(b) + sum(s for _, s in live), size)
            self.assertEqual(self.lib.largest(b), max((s for _, s in r), default=0))
        for o, s in live:
            self.lib.put(b, o, s)
        self.assertEqual(self.ranges(b), [(0, size)])


if __name__ == '__main__':
    unittest.main()
