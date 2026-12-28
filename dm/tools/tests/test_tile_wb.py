"""dm/android/tile_wb.h (what the GPU drew into a block-linear texture, written into its storage: gfx_vk_draw.inc tw_note, gfx_vk.c tw_land), built for the PC with the
system's clang, the real dirty tracker (dm/gfx/nvn/nvn_dirty.c), the real layout (nvn_tex.c, nvn_deswizzle.c) and gpu_store.h, driven through ctypes. The game's writes
are made as write faults, the write-back's go through the host's pre-write hook. Needs no NDK."""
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
#include "tile_wb.h"
#include <stdlib.h>
#define EXPORT __attribute__((visibility("default")))
static void (*prep)(void *, size_t);
static int (*fault)(void *, int, void *);
void dm_fault_hook_register(int (*fn)(void *, int, void *)) { fault = fn; }
void dm_guest_write_prep_register(void (*fn)(void *, size_t)) { prep = fn; }
void dm_guest_write_prepare(void *a, size_t n) { if (prep) prep(a, n); }
EXPORT size_t page(void) { return (size_t)getpagesize(); }
EXPORT void add(void *mem, size_t n) { nvn_dirty_add_range(mem, n); }
EXPORT void game_copy(void *d, const void *s, size_t n) {   /* the game's memcpy: a write fault on each protected page first */
    uintptr_t pg = (uintptr_t)getpagesize(), p = (uintptr_t)d & ~(pg - 1);
    for (; p < (uintptr_t)d + n; p += pg) if (fault) fault((void *)p, 1, NULL);
    memmove(d, s, n);
}
static nvn_texdesc desc(int fmt, int w, int h, int lv, int fl) { nvn_texdesc d; memset(&d, 0, sizeof d); d.target = 1; d.format = fmt; d.width = (uint32_t)w; d.height = (uint32_t)h; d.depth = 1; d.levels = (uint32_t)lv; d.flags = fl; return d; }
EXPORT void switch2(int on) { nvn_gob_switch2 = on; }
EXPORT int ok(int fmt, int w, int h, int lv, int fl, int target) { nvn_texdesc d = desc(fmt, w, h, lv, fl); d.target = target; return twb_ok(&d); }
EXPORT uint64_t size(int fmt, int w, int h, int lv, int fl) { nvn_texdesc d = desc(fmt, w, h, lv, fl); nvn_texlayout L; nvn_tex_layout(&d, &L); return L.size; }
static gs_rec rec[4];
EXPORT void drawn(int i, uint8_t *mem, uint64_t n) { gs_note(&rec[i], (uintptr_t)mem, (uintptr_t)mem + n); }   /* vt_get_w: the pass's lookup */
EXPORT void forget(int i) { memset(&rec[i], 0, sizeof rec[i]); }
EXPORT int cpu_since(int i, uint8_t *mem, uint64_t n) { return gs_cpu_since(&rec[i], (uintptr_t)mem, (uintptr_t)mem + n); }
/* the drawing: every byte of level l its own value; the levels of the mask land */
static uint8_t px(unsigned seed, unsigned l, size_t k) { return (uint8_t)(1 + (k * 7 + k / 251 + l * 31 + seed * 57) % 255); }
EXPORT int land(int i, int fmt, int w, int h, int lv, int fl, uint8_t *mem, unsigned mask, unsigned seed) {
    twb_rec r = {.d = desc(fmt, w, h, lv, fl), .gs = rec[i], .mem = mem, .size = size(fmt, w, h, lv, fl), .levels = mask};
    size_t n = twb_plan(&r), p, q; uint8_t *s = malloc(n);
    for (unsigned l = 0; l < TWB_LEVELS; l++) if (mask >> l & 1) { twb_level(&r.d, l, &p, &q); for (size_t k = 0; k < p * q; k++) s[r.off[l] + k] = px(seed, l, k); }
    int o = twb_land(&r, s); free(s); return o;
}
/* the levels a texture made over mem now shows: a bit for each that is the drawing's */
EXPORT unsigned shows(int fmt, int w, int h, int lv, int fl, const uint8_t *mem, unsigned seed) {
    nvn_texdesc d = desc(fmt, w, h, lv, fl); unsigned m = 0;
    for (unsigned l = 0; l < (unsigned)lv; l++) { size_t p, q; twb_level(&d, l, &p, &q); uint8_t *o = malloc(p * q); int good = !nvn_deswizzle(&d, l, 0, mem, o, p);
        for (size_t k = 0; good && k < p * q; k++) good = o[k] == px(seed, l, k);
        m |= (unsigned)good << l; free(o); }
    return m;
}
static unsigned long long last; static unsigned run;
EXPORT void steady_reset(void) { last = 0; run = 0; }
EXPORT int steady(unsigned long long p) { return twb_steady(&last, &run, p); }
'''


def compiler():
    if os.name == 'nt': return None
    if sys.platform == 'darwin': return ['xcrun', 'clang']
    cc = shutil.which('clang') or shutil.which('cc')
    return [cc] if cc else None


RG8, R32F, BC1 = 0xd, 0xa, 0x42
TILE = (RG8, 260, 260, 9, 0x200)   # Ocarina of Time's terrain normal map: 9 levels, MINIMAL_LAYOUT
ALL = (1 << 9) - 1


@unittest.skipUnless(compiler() and sys.platform == 'darwin', 'needs clang and mach_time.h (nvn_dirty.c times its waits with it)')
class TileWriteBack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        src = cls.tmp / 'h.c'; src.write_text(HARNESS)
        inc = [x for p in ('dm/gfx/nvn', 'dm/gfx/nvn/include', 'dm/gfx/tex', 'dm/host', 'dm/android', 'dm/host/tests/memory_profile') for x in ('-I', REPO / p)]
        subprocess.run([*compiler(), '-shared', '-fPIC', '-O1', '-std=gnu11', '-Wall', '-Wno-unused-function', *inc, src, REPO / 'dm/gfx/tex/nvn_deswizzle.c',
                        REPO / 'dm/gfx/nvn/nvn_tex.c', '-o', cls.tmp / 'h.so'], check=True)
        L = cls.lib = ctypes.CDLL(str(cls.tmp / 'h.so'))
        P, U, S, I, N = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint
        for f, a, r in (('page', [], S), ('add', [P, S], None), ('game_copy', [P, P, S], None), ('switch2', [I], None), ('ok', [I] * 6, I), ('size', [I] * 5, U),
                        ('drawn', [I, P, U], None), ('forget', [I], None), ('cpu_since', [I, P, U], I), ('land', [I] * 6 + [P, N, N], I), ('shows', [I] * 5 + [P, N], N),
                        ('steady_reset', [], None), ('steady', [ctypes.c_ulonglong], I)):
            getattr(L, f).argtypes = a; getattr(L, f).restype = r
        L.switch2(1); cls.pg = L.page()
        libc = ctypes.CDLL(None); libc.mmap.restype = P; libc.mmap.argtypes = [P, S, I, I, I, ctypes.c_long]; cls.libc = libc

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def pool(self, pages):
        m = self.libc.mmap(None, pages * self.pg, 3, 0x1002, -1, 0)   # PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON (macOS)
        self.assertNotIn(m, (None, ctypes.c_void_p(-1).value)); self.lib.add(m, pages * self.pg)
        for i in range(4): self.lib.forget(i)
        return m

    def test_a_moved_tile_keeps_its_drawing(self):
        # the game draws a tile's normal map, moves the tile with memcpy and makes the texture again at the new address
        L = self.lib; n = L.size(*TILE); m = self.pool(64); a, b = m + 512, m + 512 + 2 * n
        L.drawn(0, a, n); L.game_copy(b, a, n)
        self.assertEqual(L.shows(*TILE, b, 1), 0, 'not written back: the moved tile is zeros')
        self.assertEqual(L.land(0, *TILE, a, ALL, 1), 1); L.game_copy(b, a, n)
        self.assertEqual(L.shows(*TILE, b, 1), ALL, 'every level of the moved tile is the drawing')

    def test_the_next_game_write_is_still_seen(self):
        # the slot is filled anew by the game after the write-back: its storage must count as the content again (gpu_store.h), or its height map comes up as zeros
        L = self.lib; n = L.size(*TILE); m = self.pool(64); a = m + 3 * self.pg
        L.drawn(0, a, n); self.assertEqual(L.land(0, *TILE, a, ALL, 2), 1)
        self.assertEqual(L.cpu_since(0, a, n), 0, 'the write-back is not the game\'s write')
        buf = ctypes.create_string_buffer(b'\x33' * (2 * self.pg)); L.game_copy(a + self.pg, buf, 2 * self.pg)
        self.assertEqual(L.cpu_since(0, a, n), 1)

    def test_what_the_game_wrote_since_stays(self):
        L = self.lib; n = L.size(*TILE); m = self.pool(64); a = m + self.pg
        L.drawn(0, a, n); buf = ctypes.create_string_buffer(b'\x44' * n); L.game_copy(a, buf, n)
        self.assertEqual(L.land(0, *TILE, a, ALL, 3), 0)
        self.assertEqual(ctypes.string_at(a, n), b'\x44' * n)

    def test_neighbours_in_shared_pages_are_untouched(self):
        L = self.lib; n = L.size(*TILE); m = self.pool(64); a = m + self.pg + 1536
        buf = ctypes.create_string_buffer(b'\x55' * (n + 2 * 1024)); L.game_copy(a - 1024, buf, n + 2048)
        L.drawn(0, a, n); self.assertEqual(L.land(0, *TILE, a, ALL, 4), 1)
        self.assertEqual(ctypes.string_at(a - 1024, 1024), b'\x55' * 1024); self.assertEqual(ctypes.string_at(a + n, 1024), b'\x55' * 1024)
        self.assertEqual(L.shows(*TILE, a, 4), ALL)

    def test_only_the_drawn_levels_land(self):
        L = self.lib; n = L.size(*TILE); m = self.pool(64); a = m + self.pg
        L.drawn(0, a, n); self.assertEqual(L.land(0, *TILE, a, 1, 5), 1); self.assertEqual(L.shows(*TILE, a, 5), 1)
        L.drawn(0, a, n); self.assertEqual(L.land(0, *TILE, a, ALL & ~1, 5), 1, 'the first write-back is not a game write: the next submission\'s levels land too')
        self.assertEqual(L.shows(*TILE, a, 5), ALL)

    def test_the_first_switchs_order(self):
        L = self.lib; L.switch2(0)
        try:
            n = L.size(*TILE); m = self.pool(64); L.drawn(0, m, n); self.assertEqual(L.land(0, *TILE, m, ALL, 6), 1); self.assertEqual(L.shows(*TILE, m, 6), ALL)
        finally: L.switch2(1)

    def test_which_textures(self):
        ok = self.lib.ok
        self.assertTrue(ok(*TILE, 1)); self.assertTrue(ok(R32F, 260, 260, 1, 0, 1))
        self.assertFalse(ok(BC1, 256, 256, 1, 0, 1), 'block-compressed')
        for fl in (0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40): self.assertFalse(ok(RG8, 260, 260, 1, fl, 1), hex(fl))
        for target in (2, 4, 5, 8, 10): self.assertFalse(ok(RG8, 64, 64, 1, 0, target), f'target {target}')

    def test_a_target_drawn_every_frame_stops(self):
        L = self.lib; L.steady_reset()
        self.assertEqual([L.steady(p) for p in range(100, 112)], [0] * 8 + [1] * 4)
        self.assertEqual(L.steady(111), 1, 'a second pass in the same present')
        self.assertEqual(L.steady(150), 0, 'drawn again after a pause: written back')
        L.steady_reset(); self.assertEqual([L.steady(p) for p in range(3, 40, 3)][-1], 1, 'one of three used in turn')
        L.steady_reset(); self.assertEqual([L.steady(p) for p in range(10, 400, 30)], [0] * 13, 'a tile slot reused now and then')


if __name__ == '__main__':
    unittest.main()
