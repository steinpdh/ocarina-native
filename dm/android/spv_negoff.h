// A word address in a (32-k)-bit space, (x << k) >> k (OpShiftLeftLogical, then OpShiftRightLogical by the same constant k, at most one OpBitcast between), whose x is
// a sum (OpIAdd, through OpBitcasts) with a constant that is negative in that space: the sum rebuilt just before the left shift, the constant written as its negative
// 32-bit value (0x3fffffff, -1 in 30 bits, as 0xffffffff). The translator (Ryujinx's, in dmsh_xlate) writes Maxwell's -1 that way: Ocarina of Time's model shaders
// read their clustered light lists at ((start + 0x3fffffff + i + base) << 2) >> 2. Qualcomm's compiler (the Odin 3's Adreno 830) reads that about 2^30 words past the
// list, and so does it with the pair written as an AND with 0x3fffffff: it appears to drop the 30-bit wrap of a word index it takes to be in range (not confirmed in its
// code). The robust buffer access made the read 0: every light of every tile read as light 0, which was then added once per light listed, and the tiles' own lights
// were lost (the Key Items board's glow in 64-pixel steps, the Ice Cavern's floor flashing as its lights moved between tiles). Turnip and Metal take the sum as written.
// The value is the same on every GPU: a left shift by k keeps only the low 32-k bits of its operand, and those bits of a sum depend only on the same bits of its terms.
// The original sum stays for its other uses. Self-contained (no libc), so that dm/tools/tests/test_spv_negoff.py builds it alone.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { SPV_NEGOFF_MAXC = 64, SPV_NEGOFF_NODES = 64 };   // at most this many new constants; at most this many terms walked under one shift

typedef struct { uint32_t type, value, id; } spv_negoff_c;
typedef struct {
    uint32_t bound, next;   // the module's bound; the next new id
    uint32_t *cval, *ctype, *add_a, *add_b, *add_t, *cast_of, *cast_t, *shl_base, *shl_amt, *shl_t;   // per id
    uint8_t *it, *cset, *pair;   // a 32-bit scalar integer type's signedness (1 unsigned, 2 signed); a constant of one; a left shift's k when a right shift pairs it
    spv_negoff_c c[SPV_NEGOFF_MAXC]; int nc, reg;   // reg: the count, which registers the constants it needs
    uint32_t *o; size_t nw, cap;   // o NULL: count the words only (into nw)
    int nodes;
} spv_negoff_t;

static uint32_t spv_negoff_sext(uint32_t v, uint32_t k) { uint32_t m = 0xffffffffu >> k, lo = v & m; return lo >> (31 - k) & 1 ? lo | ~m : lo; }
// The constant (type, value): its id, registered when add is set; 0 when it is not there (or there is no room)
static uint32_t spv_negoff_const(spv_negoff_t *s, uint32_t type, uint32_t value, int add) {
    for (int q = 0; q < s->nc; q++) if (s->c[q].type == type && s->c[q].value == value) return s->c[q].id ? s->c[q].id : 1;
    if (!add || s->nc >= SPV_NEGOFF_MAXC) return 0;
    s->c[s->nc].type = type; s->c[s->nc].value = value; s->c[s->nc].id = 0; s->nc++;
    return 1;
}
// Whether the terms under v hold a constant to rewrite (1), none (0), or too many terms or no room for a constant (-1)
static int spv_negoff_has(spv_negoff_t *s, uint32_t v, uint32_t k, int add) {
    if (v >= s->bound || ++s->nodes > SPV_NEGOFF_NODES) return -1;
    if (s->cset[v]) { uint32_t x = spv_negoff_sext(s->cval[v], k); return x == s->cval[v] ? 0 : spv_negoff_const(s, s->ctype[v], x, add) ? 1 : -1; }
    if (s->cast_of[v]) return spv_negoff_has(s, s->cast_of[v], k, add);
    if (s->add_t[v]) {
        int a = spv_negoff_has(s, s->add_a[v], k, add); if (a < 0) return -1;
        int b = spv_negoff_has(s, s->add_b[v], k, add); if (b < 0) return -1;
        return a | b;
    }
    return 0;
}
static void spv_negoff_put(spv_negoff_t *s, uint32_t w) { if (s->o && s->nw < s->cap) s->o[s->nw] = w; s->nw++; }
// v rebuilt with its constants rewritten (spv_negoff_has said 1): its new id, or v when nothing under it changes
static uint32_t spv_negoff_build(spv_negoff_t *s, uint32_t v, uint32_t k) {
    if (s->cset[v]) { uint32_t x = spv_negoff_sext(s->cval[v], k); return x == s->cval[v] ? v : spv_negoff_const(s, s->ctype[v], x, 0); }
    if (s->cast_of[v]) {
        uint32_t a = spv_negoff_build(s, s->cast_of[v], k); if (a == s->cast_of[v]) return v;
        uint32_t r = s->next++; spv_negoff_put(s, 4u << 16 | 124); spv_negoff_put(s, s->cast_t[v]); spv_negoff_put(s, r); spv_negoff_put(s, a); return r;
    }
    if (s->add_t[v]) {
        uint32_t a = spv_negoff_build(s, s->add_a[v], k), b = spv_negoff_build(s, s->add_b[v], k);
        if (a == s->add_a[v] && b == s->add_b[v]) return v;
        uint32_t r = s->next++; spv_negoff_put(s, 5u << 16 | 128); spv_negoff_put(s, s->add_t[v]); spv_negoff_put(s, r); spv_negoff_put(s, a); spv_negoff_put(s, b); return r;
    }
    return v;
}
// One pass over the module: emit 0 records the scalars, the sums, the casts and the shifts, and marks the left shifts a right shift pairs; emit 1 writes it with each
// marked shift's sum rebuilt (into s->o, or counting into s->nw when it is NULL, registering the constants). → the sites, or -1 when w is no module
static int spv_negoff_pass(spv_negoff_t *s, const uint32_t *w, size_t n, int emit) {
    int sites = 0, placed = 0;
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (!len || i + len > n) return -1;
        i += len;
        if (!emit) {
            if (op == 21 && len == 4 && x[1] < s->bound && x[2] == 32) s->it[x[1]] = (uint8_t)(x[3] ? 2 : 1);   // OpTypeInt 32 signedness
            else if (op == 43 && len == 4 && x[1] < s->bound && x[2] < s->bound && s->it[x[1]]) { s->cval[x[2]] = x[3]; s->ctype[x[2]] = x[1]; s->cset[x[2]] = 1; }
            else if (op == 128 && len == 5 && x[1] < s->bound && x[2] < s->bound && s->it[x[1]]) { s->add_t[x[2]] = x[1]; s->add_a[x[2]] = x[3]; s->add_b[x[2]] = x[4]; }
            else if (op == 124 && len == 4 && x[1] < s->bound && x[2] < s->bound && s->it[x[1]]) { s->cast_t[x[2]] = x[1]; s->cast_of[x[2]] = x[3]; }
            else if (op == 196 && len == 5 && x[1] < s->bound && x[2] < s->bound && s->it[x[1]]) { s->shl_t[x[2]] = x[1]; s->shl_base[x[2]] = x[3]; s->shl_amt[x[2]] = x[4]; }
            else if (op == 194 && len == 5 && x[1] < s->bound && s->it[x[1]] && x[3] < s->bound && x[4] < s->bound && s->cset[x[4]]) {   // OpShiftRightLogical %T %r %b %k
                uint32_t b = x[3]; if (s->cast_of[b] && s->cast_of[b] < s->bound) b = s->cast_of[b];
                uint32_t a = s->shl_amt[b], kk = s->cval[x[4]];
                if (s->shl_t[b] && a < s->bound && s->cset[a] && s->cval[a] == kk && kk >= 1 && kk <= 31) s->pair[b] = (uint8_t)kk;
            }
            continue;
        }
        if (op == 54 && !placed) {   // before the first OpFunction: the new constants
            for (int q = 0; q < s->nc; q++) { spv_negoff_put(s, 4u << 16 | 43); spv_negoff_put(s, s->c[q].type); spv_negoff_put(s, s->c[q].id); spv_negoff_put(s, s->c[q].value); }
            placed = 1;
        }
        if (op == 196 && len == 5 && x[2] < s->bound && s->pair[x[2]] && x[3] < s->bound) {
            uint32_t k = s->pair[x[2]];
            s->nodes = 0;
            if (placed && spv_negoff_has(s, x[3], k, s->reg) == 1) {
                uint32_t v = spv_negoff_build(s, x[3], k);
                spv_negoff_put(s, x[0]); spv_negoff_put(s, x[1]); spv_negoff_put(s, x[2]); spv_negoff_put(s, v); spv_negoff_put(s, x[4]);
                sites++;
                continue;
            }
        }
        for (uint32_t q = 0; q < len; q++) spv_negoff_put(s, x[q]);
    }
    return sites;
}
// The module with those sums rebuilt in o (cap words, NULL to ask): its word count, or 0 when nothing was rewritten (no site, or cap too small); *need, when given,
// the words it takes; *nsites the shifts whose sums were rebuilt. scratch: 43 bytes for each id under the module's bound (w[3])
static size_t spv_negoff(const uint32_t *w, size_t n, void *scratch, uint32_t *o, size_t cap, size_t *need, int *nsites) {
    if (need) *need = 0;
    if (nsites) *nsites = 0;
    if (n < 5 || w[0] != 0x07230203) return 0;
    spv_negoff_t s; s.bound = w[3]; s.nc = 0; s.reg = 0; s.o = NULL; s.nw = 0; s.cap = 0; s.nodes = 0;
    uint32_t **f[] = { &s.cval, &s.ctype, &s.add_a, &s.add_b, &s.add_t, &s.cast_of, &s.cast_t, &s.shl_base, &s.shl_amt, &s.shl_t };
    for (int q = 0; q < 10; q++) *f[q] = (uint32_t *)scratch + (size_t)q * s.bound;
    s.it = (uint8_t *)((uint32_t *)scratch + 10u * s.bound); s.cset = s.it + s.bound; s.pair = s.cset + s.bound;
    for (size_t q = 0; q < 10u * s.bound; q++) ((uint32_t *)scratch)[q] = 0;
    for (size_t q = 0; q < 3u * s.bound; q++) s.it[q] = 0;
    if (spv_negoff_pass(&s, w, n, 0) < 0) return 0;
    s.next = s.bound + SPV_NEGOFF_MAXC;   // the count's ids: the constants are numbered once it has registered them all
    s.nw = 5; s.reg = 1;
    int sites = spv_negoff_pass(&s, w, n, 1);
    if (sites <= 0 || !s.nc) return 0;
    size_t want = s.nw + (size_t)s.nc * 4;   // the count wrote no constants: it registered them as it went
    if (need) *need = want;
    if (!o) return 0;
    uint32_t ids = (uint32_t)s.nc + (s.next - s.bound - SPV_NEGOFF_MAXC);
    if (cap < want || s.bound + ids < s.bound) return 0;
    for (int q = 0; q < s.nc; q++) s.c[q].id = s.bound + (uint32_t)q;
    s.next = s.bound + (uint32_t)s.nc; s.o = o; s.cap = cap; s.nw = 0; s.reg = 0;
    for (size_t q = 0; q < 5; q++) spv_negoff_put(&s, w[q]);
    int done = spv_negoff_pass(&s, w, n, 1);
    if (done != sites || s.nw != want || s.next != s.bound + ids) return 0;
    o[3] = s.next;
    if (nsites) *nsites = done;
    return s.nw;
}
