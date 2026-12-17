// Whether an image the GPU wrote still holds the newest content of the guest memory it lies over, or the game's CPU wrote that memory since (gfx_vk.c storage_first_use,
// gpu_wrote_over, mtl_tex_cpu_rewritten): the Vulkan replay's counterpart of nvn_mtl.m's GPU-written spans (gws_span, gws_stamp, gws_rewritten, gws_cpu_since,
// gws_sliver, gws_owned), kept per image. Checked on the host (dm/tools/tests/test_gpu_store.py) with the real dirty tracker.
// Each GPU-written image over memory the CPU can write keeps a dirty stamp of the GPU's last write there and has its whole pages write-protected, so the game's next write
// there is seen; it is stamped again only when the CPU wrote one of them since the last stamp, which the GPU's write then overwrites. Without the "since", a GPU-written image
// decided for its storage for good: Ocarina of Time reuses its terrain tile slots, and on a second visit to Hyrule Field a new tile's height (R32F), blend and hole (RGBA8)
// maps, which the CPU had just written over the storage of an old tile's GPU-drawn RG8 normal map, came up as images of zeros at their first use: the ground went missing and
// the water plane showed through it, a flat mirror under the grass.
#pragma once
#include <stdint.h>
#include <unistd.h>
#include "nvn_dirty.h"

typedef struct { uint8_t st; uint64_t stamp, seen; const void *rg; } gs_rec;   // st: stamped; stamp: the GPU's last write that a CPU write may follow; seen: the generation at the last look; rg: the tracked range

// The whole pages inside [lo, hi): a page that holds part of a neighbour too is not the texture's to answer for (textures are 512-byte aligned)
static inline void gs_pages(uintptr_t lo, uintptr_t hi, uintptr_t *a, uintptr_t *e) {
    static uintptr_t pg; if (!pg) { long l = sysconf(_SC_PAGESIZE); pg = l > 0 ? (uintptr_t)l : 4096; }
    *a = (lo + pg - 1) & ~(pg - 1); *e = hi & ~(pg - 1);
    if (*e < *a) *e = *a;
}
// The game's CPU wrote a whole page of [lo, hi) after the GPU's last write (gs_note): what that memory holds is newer than the image. Write faults alone
// (nvn_dirty_cpu_since): a host write into guest memory is not the game's content. No stamp, or memory the dirty tracker does not cover: no
static inline int gs_cpu_since(const gs_rec *r, uintptr_t lo, uintptr_t hi) {
    uintptr_t a, e; gs_pages(lo, hi, &a, &e);
    return r->st && r->rg && e > a && nvn_dirty_cpu_since(r->rg, (const void *)a, e - a, r->stamp);
}
// The GPU writes the image over [lo, hi) (memory the CPU can write: the caller checks the pool): stamped and protected at its first write, and again when the CPU wrote one
// of its whole pages since the last stamp (the stamp first, then the protection)
static inline void gs_note(gs_rec *r, uintptr_t lo, uintptr_t hi) {
    if (r->st) { uint64_t now = nvn_dirty_now(); if (now == r->seen) return; r->seen = now; if (!gs_cpu_since(r, lo, hi)) return; }
    uintptr_t a, e; gs_pages(lo, hi, &a, &e);
    r->st = 1; r->stamp = r->seen = nvn_dirty_now();
    r->rg = e > a ? nvn_dirty_span((const void *)a, e - a) : NULL;
    if (r->rg) nvn_dirty_protect_span(r->rg, (const void *)a, e - a);
}
// Whether the GPU-written image over [klo, khi) keeps a texture over [lo, hi) the GPU's (nvn_mtl.m gws_owned for one span): it overlaps a whole page of the texture, or covers
// all of it, and the CPU has not written those pages since. A sliver (an overlap of less than a page that does not cover the texture) does not decide (nvn_mtl.m gws_sliver).
// *newer (when not NULL): set when the CPU's write since is what let the texture go
static inline int gs_owns(const gs_rec *r, uintptr_t klo, uintptr_t khi, uintptr_t lo, uintptr_t hi, int *newer) {
    if (khi <= lo || klo >= hi) return 0;
    uintptr_t ol = klo > lo ? klo : lo, oh = khi < hi ? khi : hi, a, e; gs_pages(ol, oh, &a, &e);
    if (!(klo <= lo && khi >= hi) && e <= a) return 0;
    if (gs_cpu_since(r, ol, oh)) { if (newer) *newer = 1; return 0; }
    return 1;
}
