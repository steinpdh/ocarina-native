// What the GPU drew into a block-linear texture, written into the texture's storage (gfx_vk_draw.inc tw_note, tw_record; gfx_vk.c chunk_done): the Vulkan replay's
// counterpart of nvn_mtl.m's rt_mirror_add / rt_mirror_flush. On the Switch a render pass writes the storage; here it writes the Vulkan image alone, and only linear targets
// were copied back (lin_writeback). A game that moves a drawn texture with memcpy and makes it again at the new address then gets what the storage held before. Ocarina of
// Time draws each terrain tile's normal map (260x260 RG8, 9 levels, in a CPU_CACHED pool) once and moves tiles while it plays, so a moved tile sampled zeros, or another
// tile's drawing left at its new address: dark ground in long streaks up to a straight tile edge (steinpdh/ocarina-native issue #10; Tears of the Kingdom's meadows on the
// Mac before).
// The drawn levels are copied out once per chunk, at its end, and land on the completion thread before the chunk's fence, so a game that waited for its drawing finds it.
// Landing opens the storage's pages, which gpu_store.h keeps protected to see the game's next write there: they are protected again after it. Left open, a tile slot the
// game filled anew would still count as the GPU's, and its height map came up as zeros (the missing ground gpu_store.h was made for).
// Checked on the host (dm/tools/tests/test_tile_wb.py) with the real dirty tracker and the real layout
#pragma once
#include <string.h>
#include "nvn.h"
#include "gpu_store.h"
#include "nvn_deswizzle.h"
#include "rb16.h"

void dm_guest_write_prepare(void *addr, size_t len);   // dm.h

enum { TWB_LEVELS = 16 };
typedef struct { nvn_texdesc d; gs_rec gs; uint8_t *mem; uint64_t size; uint32_t levels; int rbx; size_t off[TWB_LEVELS]; } twb_rec;   // levels: a bit per drawn level; gs: the image's record when they were drawn; off: each level's bytes in the copy

// Whether a texture of that description can be written back: a plain 2D one, uncompressed, of a power-of-two texel (the copies' offsets), whose storage is the block-linear
// layout of what it shows (not linear: lin_writeback's; not compressible, shader-written or sparse memory)
static inline int twb_ok(const nvn_texdesc *d) {
    int bw, bh, bpb = nvn_fmt_bpb(d->format, &bw, &bh);
    return bpb > 0 && !(bpb & (bpb - 1)) && bw == 1 && bh == 1 && d->target == 1 /* 2D */ && d->samples <= 1 && d->levels <= TWB_LEVELS
        && !(d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET | NVN_TEXTURE_FLAGS_COMPRESSIBLE | NVN_TEXTURE_FLAGS_IMAGE | NVN_TEXTURE_FLAGS_SPARSE
                         | NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_VIDEO_DECODE));
}
static inline void twb_level(const nvn_texdesc *d, unsigned l, size_t *pitch, size_t *rows) {
    int bw, bh; uint32_t w = d->width >> l, h = d->height >> l;
    *pitch = (size_t)(w ? w : 1) * (size_t)nvn_fmt_bpb(d->format, &bw, &bh); *rows = h ? h : 1;
}
// Where each drawn level goes in the copy, packed rows one level after the other → the copy's bytes
static inline size_t twb_plan(twb_rec *r) {
    size_t at = 0, pitch, rows;
    for (unsigned l = 0; l < TWB_LEVELS; l++) if (r->levels >> l & 1) { twb_level(&r->d, l, &pitch, &rows); r->off[l] = at; at = (at + pitch * rows + 15) & ~(size_t)15; }
    return at;
}
// The copy lands → 1; 0: the game wrote the storage after the drawing, so what it holds is newer and stays
static inline int twb_land(const twb_rec *r, uint8_t *s) {
    uintptr_t lo = (uintptr_t)r->mem, hi = lo + r->size, a, e;
    if (gs_cpu_since(&r->gs, lo, hi)) return 0;
    dm_guest_write_prepare(r->mem, r->size);
    for (unsigned l = 0; l < TWB_LEVELS; l++) if (r->levels >> l & 1) {
        size_t pitch, rows; twb_level(&r->d, l, &pitch, &rows);
        rb16_rows(s + r->off[l], pitch, rows, pitch, r->rbx);   // the image's order into the guest's
        nvn_swizzle(&r->d, l, 0, s + r->off[l], pitch, r->mem);
    }
    gs_pages(lo, hi, &a, &e);
    if (r->gs.rg && e > a) nvn_dirty_protect_span(r->gs.rg, (const void *)a, e - a);
    return 1;
}

// A target the game draws every frame is not written back: nothing reads its storage, and it would cost its copy every frame. Its first TWB_RUN drawings are; from then on
// not, as long as the next comes within TWB_GAP presents (a target of two or three used in turn)
enum { TWB_RUN = 8, TWB_GAP = 4 };
static inline int twb_steady(unsigned long long *last, unsigned *run, unsigned long long p) {   // p: the present it is drawn in, counted from 1
    if (*last != p) { *run = *last && p - *last <= TWB_GAP ? *run + 1 : 1; *last = p; }
    return *run > TWB_RUN;
}
