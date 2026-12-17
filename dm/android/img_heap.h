// The image heap's ranges (gfx_vk_iheap.inc) as plain functions, so dm/tools/tests/test_img_heap.py checks them on the host. A block's free ranges are kept sorted by
// offset and never touch (a range given back beside a free one joins it); an image takes the range that holds it at its alignment with the least left over, and the
// pad before the aligned start and what is left after the image stay free
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct { uint64_t off, size; } ih_range;
typedef struct { ih_range *r; uint32_t n, cap; uint64_t size, free; } ih_list;   // a block's free ranges; size: the block's, free: the sum of the ranges
static inline uint64_t ih_up(uint64_t x, uint64_t a) { return a > 1 ? (x + a - 1) / a * a : x; }
static inline int ih_room(ih_list *l, uint32_t more) {
    if (l->n + more <= l->cap) return 1;
    uint32_t c = l->cap ? 2 * l->cap : 8; while (c < l->n + more) c *= 2;
    ih_range *r = (ih_range *)realloc(l->r, c * sizeof *r); if (!r) return 0;
    l->r = r; l->cap = c; return 1;
}
// A block of size bytes, all of it free: 0 when the list could not be had
static inline int ih_init(ih_list *l, uint64_t size) { memset(l, 0, sizeof *l); if (!ih_room(l, 1)) return 0; l->r[0] = (ih_range){0, size}; l->n = 1; l->size = l->free = size; return 1; }
static inline void ih_done(ih_list *l) { free(l->r); memset(l, 0, sizeof *l); }
// The free range that holds size bytes at alignment a with the least left over: its index, -1 when none; *left the bytes it keeps free beside them
static inline int ih_best(const ih_list *l, uint64_t size, uint64_t a, uint64_t *left) {
    int best = -1; uint64_t bl = 0;
    for (uint32_t i = 0; i < l->n; i++) {
        uint64_t o = ih_up(l->r[i].off, a), e = l->r[i].off + l->r[i].size;
        if (o > e || e - o < size) continue;
        uint64_t lf = l->r[i].size - size;
        if (best < 0 || lf < bl) { best = (int)i; bl = lf; }
    }
    if (left) *left = bl;
    return best;
}
// Takes size bytes at alignment a from free range i (ih_best's answer): their offset, UINT64_MAX when the list could not grow (nothing changes then)
static inline uint64_t ih_take(ih_list *l, int i, uint64_t size, uint64_t a) {
    ih_range g = l->r[i]; uint64_t o = ih_up(g.off, a), pre = o - g.off, post = g.off + g.size - (o + size);
    if (pre && post) {
        if (!ih_room(l, 1)) return UINT64_MAX;
        memmove(&l->r[i + 2], &l->r[i + 1], (l->n - (uint32_t)i - 1) * sizeof *l->r); l->n++;
        l->r[i] = (ih_range){g.off, pre}; l->r[i + 1] = (ih_range){o + size, post};
    } else if (pre) l->r[i].size = pre;
    else if (post) l->r[i] = (ih_range){o + size, post};
    else { memmove(&l->r[i], &l->r[i + 1], (l->n - (uint32_t)i - 1) * sizeof *l->r); l->n--; }
    l->free -= size;
    return o;
}
// Gives [off, off + size) back, joined to the free ranges it touches: 0 when it overlaps a free range or leaves the block (given back twice; nothing changes) or the list
// could not grow (the range stays taken)
static inline int ih_put(ih_list *l, uint64_t off, uint64_t size) {
    if (!size || off > l->size || l->size - off < size) return 0;
    uint32_t lo = 0, hi = l->n;
    while (lo < hi) { uint32_t m = (lo + hi) / 2; if (l->r[m].off < off) lo = m + 1; else hi = m; }   // the first free range at or after off
    if (lo < l->n && off + size > l->r[lo].off) return 0;
    if (lo > 0 && l->r[lo - 1].off + l->r[lo - 1].size > off) return 0;
    int jp = lo > 0 && l->r[lo - 1].off + l->r[lo - 1].size == off, jn = lo < l->n && off + size == l->r[lo].off;
    if (jp && jn) { l->r[lo - 1].size += size + l->r[lo].size; memmove(&l->r[lo], &l->r[lo + 1], (l->n - lo - 1) * sizeof *l->r); l->n--; }
    else if (jp) l->r[lo - 1].size += size;
    else if (jn) { l->r[lo].off = off; l->r[lo].size += size; }
    else {
        if (!ih_room(l, 1)) return 0;
        memmove(&l->r[lo + 1], &l->r[lo], (l->n - lo) * sizeof *l->r); l->r[lo] = (ih_range){off, size}; l->n++;
    }
    l->free += size;
    return 1;
}
static inline uint64_t ih_largest(const ih_list *l) { uint64_t m = 0; for (uint32_t i = 0; i < l->n; i++) if (l->r[i].size > m) m = l->r[i].size; return m; }
