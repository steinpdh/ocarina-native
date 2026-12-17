"""dm/gfx/nvn/nvn_dirty.c's runs summary (gsum: per 64 pages, at least the largest generation of its pages), which lets nvn_dirty_since pass over a run left unwritten
since the stamp with one load. Built for the PC with the system's clang, the tracker included whole so the harness can scan the pages' generations one by one as the
check did before, and driven through ctypes: random protects, host writes (the pre-write hook, which stamps protected pages as a write fault does) and checks of random
spans against that scan. Needs no NDK."""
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

HARNESS = r'''
#include "nvn_dirty.c"
#include <string.h>
#define EXPORT __attribute__((visibility("default")))
static void (*prep)(void *, size_t);
void dm_fault_hook_register(int (*fn)(void *, int, void *)) { (void)fn; }
void dm_guest_write_prep_register(void (*fn)(void *, size_t)) { prep = fn; }
EXPORT size_t page(void) { return (size_t)getpagesize(); }
EXPORT void add(void *mem, size_t n) { nvn_dirty_add_range(mem, n); }
EXPORT void drop(void *mem) { nvn_dirty_remove_range(mem); }
EXPORT void protect(void *a, size_t n) { nvn_dirty_protect(a, n); }
EXPORT void host_write(void *a, size_t n) { if (prep) prep(a, n); memset(a, 0x5a, n); }
EXPORT uint64_t now(void) { return nvn_dirty_now(); }
EXPORT int since(const void *a, size_t n, uint64_t st) { return nvn_dirty_since(a, n, st); }
/* the check as it was: every page of the span, no summary */
EXPORT int scan(const void *a, size_t n, uint64_t st) {
    if (!n) return 0;
    range_t *r = find_span((uintptr_t)a, n); if (!r) return 1;
    if (st < r->born) return 1;
    uintptr_t ub = dirty_untag(r->base), p = ((uintptr_t)a - ub) >> g_shift, q = ((uintptr_t)a + n - 1 - ub) >> g_shift;
    for (uintptr_t i = p; i <= q; i++) if (pg_gen(r->gen, i) > st) return 1;
    return 0;
}
/* every run's summary at least its pages' largest generation */
EXPORT int summary_ok(const void *a) {
    range_t *r = find_span((uintptr_t)a, 1); if (!r) return 0;
    size_t np = (r->end - r->base) >> g_shift;
    for (size_t i = 0; i < np; i++) if (pg_gen(r->gen, i) > pg_gen(r->gsum, i >> GSUM_SHIFT)) return 0;
    return 1;
}
'''


def compiler():
    if os.name == 'nt': return None
    if sys.platform == 'darwin': return ['xcrun', 'clang']
    cc = shutil.which('clang') or shutil.which('cc')
    return [cc] if cc else None


@unittest.skipUnless(compiler() and sys.platform == 'darwin', 'needs clang and mach_time.h (nvn_dirty.c times its waits with it)')
class DirtySummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        src = cls.tmp / 'h.c'; src.write_text(HARNESS)
        subprocess.run([*compiler(), '-shared', '-fPIC', '-O1', '-std=gnu11', '-Wall', '-Wno-unused-function', '-I', REPO / 'dm/gfx/nvn', '-I', REPO / 'dm/host',
                        '-I', REPO / 'dm/host/tests/memory_profile', src, '-o', cls.tmp / 'h.so'], check=True)
        L = cls.lib = ctypes.CDLL(str(cls.tmp / 'h.so'))
        for f, a, r in (('add', [ctypes.c_void_p, ctypes.c_size_t], None), ('drop', [ctypes.c_void_p], None), ('protect', [ctypes.c_void_p, ctypes.c_size_t], None),
                        ('host_write', [ctypes.c_void_p, ctypes.c_size_t], None), ('now', [], ctypes.c_uint64), ('page', [], ctypes.c_size_t),
                        ('since', [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64], ctypes.c_int), ('scan', [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64], ctypes.c_int),
                        ('summary_ok', [ctypes.c_void_p], ctypes.c_int)):
            getattr(L, f).argtypes = a; getattr(L, f).restype = r
        cls.pg = L.page()
        libc = ctypes.CDLL(None); libc.mmap.restype = ctypes.c_void_p; libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        cls.libc = libc

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def pool(self, pages):
        m = self.libc.mmap(None, pages * self.pg, 3, 0x1002, -1, 0)   # PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON (macOS)
        self.assertNotIn(m, (None, ctypes.c_void_p(-1).value)); self.lib.add(m, pages * self.pg); return m

    def test_runs_against_the_scan(self):   # spans within a run, across runs' edges, whole runs and the whole pool, after writes landing in a few runs
        rnd = random.Random(7); L = self.lib; pages = 64 * 9 + 17; m = self.pool(pages); n = pages * self.pg
        stamps = []
        for step in range(300):
            k = rnd.random()
            if k < 0.3:
                stamps.append(L.now()); L.protect(m + rnd.randrange(pages) * self.pg if rnd.random() < 0.5 else m, rnd.choice((self.pg, 70 * self.pg, n)) if rnd.random() < 0.5 else n)
                stamps[-1] = L.now()
            elif k < 0.6:
                a = rnd.randrange(n - 64); L.host_write(m + a, rnd.choice((1, 16, self.pg, 3 * self.pg)) if a + 3 * self.pg < n else 1)
            self.assertEqual(L.summary_ok(m), 1)
            for _ in range(20):
                p = rnd.randrange(pages); q = min(pages - 1, p + rnd.choice((0, 1, 63, 64, 65, 128, 200, pages)))
                lo = m + p * self.pg + rnd.randrange(self.pg); hi = m + q * self.pg + rnd.randrange(self.pg) + 1
                if hi <= lo: continue
                st = rnd.choice(stamps) if stamps and rnd.random() < 0.8 else L.now()
                self.assertEqual(L.since(lo, hi - lo, st), L.scan(lo, hi - lo, st), (step, p, q, st))
        L.drop(m)

    def test_unwritten_run_passes(self):   # a protected pool with one page written: a span over clean runs is clean, one over the written page is not
        L = self.lib; pages = 64 * 4; m = self.pool(pages); L.protect(m, pages * self.pg); st = L.now()
        self.assertEqual(L.since(m, pages * self.pg, st), 0)
        L.host_write(m + 130 * self.pg + 5, 4)
        self.assertEqual(L.since(m, 128 * self.pg, st), 0)
        self.assertEqual(L.since(m + 192 * self.pg, 64 * self.pg, st), 0)
        self.assertEqual(L.since(m, pages * self.pg, st), 1)
        self.assertEqual(L.since(m + 130 * self.pg, 1, st), 1)
        self.assertEqual(L.since(m + 131 * self.pg, self.pg, st), 0)
        L.drop(m)

    def test_reregistered_slot_starts_clean(self):   # a slot reused by a smaller pool: its runs' summaries start at 0 again (a stamp before it counts as written: born)
        L = self.lib; m = self.pool(64 * 3); L.protect(m, 64 * 3 * self.pg); L.host_write(m + 70 * self.pg, 8); L.drop(m)
        m2 = self.pool(64 * 2); L.protect(m2, 64 * 2 * self.pg); st = L.now()
        self.assertEqual(L.since(m2, 64 * 2 * self.pg, st), 0); self.assertEqual(L.summary_ok(m2), 1)
        L.host_write(m2 + 65 * self.pg, 8)
        self.assertEqual(L.since(m2 + 64 * self.pg, 64 * self.pg, st), 1); self.assertEqual(L.since(m2, 64 * self.pg, st), 0)
        L.drop(m2)


if __name__ == '__main__':
    unittest.main()
