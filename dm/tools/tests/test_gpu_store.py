"""dm/android/gpu_store.h (whether an image the GPU wrote still holds the newest content of the guest memory it lies over: gfx_vk.c storage_first_use, gpu_wrote_over,
mtl_tex_cpu_rewritten), built for the PC with the system's clang and the real dirty tracker (dm/gfx/nvn/nvn_dirty.c), driven through ctypes. The game's writes are
made as write faults (the tracker's fault hook, called as the signal handler calls it), the host's through its pre-write hook. Needs no NDK."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]

HARNESS = r'''
#include "nvn_dirty.c"
#include "gpu_store.h"
#include <string.h>
#define EXPORT __attribute__((visibility("default")))
static void (*prep)(void *, size_t);
static int (*fault)(void *, int, void *);
void dm_fault_hook_register(int (*fn)(void *, int, void *)) { fault = fn; }
void dm_guest_write_prep_register(void (*fn)(void *, size_t)) { prep = fn; }
EXPORT size_t page(void) { return (size_t)getpagesize(); }
EXPORT void add(void *mem, size_t n) { nvn_dirty_add_range(mem, n); }
/* the game's write: a write fault on each protected page first, as the signal handler's call to the hook */
EXPORT void cpu_write(void *a, size_t n) {
    uintptr_t pg = (uintptr_t)getpagesize(), p = (uintptr_t)a & ~(pg - 1);
    for (; p < (uintptr_t)a + n; p += pg) if (fault) fault((void *)p, 1, NULL);
    memset(a, 0x33, n);
}
EXPORT void host_write(void *a, size_t n) { if (prep) prep(a, n); memset(a, 0x5a, n); }
static gs_rec rec[8];
EXPORT void reset(int i) { memset(&rec[i], 0, sizeof rec[i]); }
EXPORT void note(int i, uintptr_t lo, uintptr_t hi) { gs_note(&rec[i], lo, hi); }
EXPORT uint64_t stamp(int i) { return rec[i].stamp; }
EXPORT int owns(int i, uintptr_t klo, uintptr_t khi, uintptr_t lo, uintptr_t hi) { int newer = 0; int o = gs_owns(&rec[i], klo, khi, lo, hi, &newer); return o | newer << 1; }
EXPORT int cpu_since(int i, uintptr_t lo, uintptr_t hi) { return gs_cpu_since(&rec[i], lo, hi); }
'''


def compiler():
    if os.name == 'nt': return None
    if sys.platform == 'darwin': return ['xcrun', 'clang']
    cc = shutil.which('clang') or shutil.which('cc')
    return [cc] if cc else None


OWNS, NEWER = 1, 2


@unittest.skipUnless(compiler() and sys.platform == 'darwin', 'needs clang and mach_time.h (nvn_dirty.c times its waits with it)')
class GpuStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        src = cls.tmp / 'h.c'; src.write_text(HARNESS)
        subprocess.run([*compiler(), '-shared', '-fPIC', '-O1', '-std=gnu11', '-Wall', '-Wno-unused-function', '-I', REPO / 'dm/gfx/nvn', '-I', REPO / 'dm/host',
                        '-I', REPO / 'dm/android', '-I', REPO / 'dm/host/tests/memory_profile', src, '-o', cls.tmp / 'h.so'], check=True)
        L = cls.lib = ctypes.CDLL(str(cls.tmp / 'h.so'))
        P, U, S = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
        for f, a, r in (('page', [], S), ('add', [P, S], None), ('cpu_write', [P, S], None), ('host_write', [P, S], None), ('reset', [ctypes.c_int], None),
                        ('note', [ctypes.c_int, U, U], None), ('stamp', [ctypes.c_int], U), ('owns', [ctypes.c_int, U, U, U, U], ctypes.c_int),
                        ('cpu_since', [ctypes.c_int, U, U], ctypes.c_int)):
            getattr(L, f).argtypes = a; getattr(L, f).restype = r
        cls.pg = L.page()
        libc = ctypes.CDLL(None); libc.mmap.restype = ctypes.c_void_p; libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        cls.libc = libc

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def pool(self, pages, tracked=True):
        m = self.libc.mmap(None, pages * self.pg, 3, 0x1002, -1, 0)   # PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON (macOS)
        self.assertNotIn(m, (None, ctypes.c_void_p(-1).value))
        if tracked: self.lib.add(m, pages * self.pg)
        return m

    def test_cpu_rewrite_after_gpu_makes_storage_the_content(self):
        # Ocarina of Time's second visit to Hyrule Field: an old tile's GPU-drawn RG8 normal map (214,528 bytes), then the CPU writes a new tile's height map over its storage
        L, pg = self.lib, self.pg; m = self.pool(64); L.reset(0)
        nlo, nhi = m + 3 * pg, m + 3 * pg + 214528; L.note(0, nlo, nhi)
        tlo, thi = nlo + 512, nlo + 512 + 0x66000   # the new height map, 512-byte aligned, inside and past it
        self.assertEqual(L.owns(0, nlo, nhi, tlo, thi), OWNS, 'before the CPU writes there the drawn image is the content')
        L.cpu_write(tlo, thi - tlo)
        self.assertEqual(L.owns(0, nlo, nhi, tlo, thi), NEWER, 'the CPU wrote over the drawn image since: its storage is the content')
        self.assertEqual(L.cpu_since(0, nlo, nhi), 1)

    def test_gpu_write_after_cpu_keeps_the_gpu(self):
        L, pg = self.lib, self.pg; m = self.pool(32); L.reset(1)
        lo, hi = m + 2 * pg, m + 10 * pg; L.note(1, lo, hi); s0 = L.stamp(1)
        L.note(1, lo, hi); self.assertEqual(L.stamp(1), s0, 'no CPU write since: not stamped again')
        L.cpu_write(lo + 3 * pg, 16)
        self.assertEqual(L.owns(1, lo, hi, lo, hi), NEWER)
        L.note(1, lo, hi); self.assertGreater(L.stamp(1), s0, 'the GPU writes again: a new stamp, its pages protected again')
        self.assertEqual(L.owns(1, lo, hi, lo, hi), OWNS, 'the GPU wrote after the CPU: the image is the content')
        L.cpu_write(lo + 5 * pg + 100, 8)
        self.assertEqual(L.owns(1, lo, hi, lo, hi), NEWER, 'and the next CPU write is seen')

    def test_host_writes_are_not_the_games(self):
        L, pg = self.lib, self.pg; m = self.pool(16); L.reset(2)
        lo, hi = m + pg, m + 9 * pg; L.note(2, lo, hi)
        L.host_write(lo + pg, 2 * pg)   # a write-back or an upload of the host's own
        self.assertEqual(L.owns(2, lo, hi, lo, hi), OWNS)

    def test_untracked_memory_keeps_the_gpu(self):
        L, pg = self.lib, self.pg; m = self.pool(16, tracked=False); L.reset(3)
        lo, hi = m + pg, m + 9 * pg; L.note(3, lo, hi)
        L.host_write(lo, 8 * pg)
        self.assertEqual(L.owns(3, lo, hi, lo, hi), OWNS, 'no tracker over it: nothing says the CPU wrote since, as before')

    def test_slivers_and_shared_pages(self):
        L, pg = self.lib, self.pg; m = self.pool(32); L.reset(4)
        # a drawn neighbour ending 1,536 bytes into a texture: a sliver, it does not decide
        klo, khi = m + pg, m + 4 * pg + 1536; L.note(4, klo, khi)
        self.assertEqual(L.owns(4, klo, khi, m + 4 * pg, m + 8 * pg), 0)
        # a CPU write into the texture's first page, which the neighbour shares, is not a whole page of the overlap: the overlap is a sliver either way
        L.cpu_write(m + 4 * pg + 2048, 64)
        self.assertEqual(L.owns(4, klo, khi, m + 4 * pg, m + 8 * pg), 0)
        # a texture smaller than a page inside drawn storage stays the GPU's though the CPU writes a neighbour in its page
        L.reset(5); blo, bhi = m + 12 * pg, m + 20 * pg; L.note(5, blo, bhi)
        small = (m + 14 * pg + 512, m + 14 * pg + 1024)
        L.cpu_write(m + 14 * pg + 2048, 16)
        self.assertEqual(L.owns(5, blo, bhi, *small), OWNS, 'no whole page of it to ask about: the GPU keeps it')
        # a texture whose overlap holds whole pages the CPU did not write, beside one it did: the overlap as a whole counts as written
        self.assertEqual(L.owns(5, blo, bhi, m + 13 * pg, m + 16 * pg), NEWER)
        self.assertEqual(L.owns(5, blo, bhi, m + 16 * pg, m + 19 * pg), OWNS, 'pages the CPU did not write are still the GPU\'s')


if __name__ == '__main__':
    unittest.main()
