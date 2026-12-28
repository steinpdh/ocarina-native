// The texture IDs registered for each storage and description (a key: pool_ids_key), the newest registration first: what gfx_vk_pool.inc asks when an image is made, so that
// an ID registered before its texture had one holds a view of it from its first read on. A game may keep many IDs for one key (Ocarina of Time registers its frame's
// textures afresh at the next IDs of a ring: 9,021 for one target in a run), so only the newest few are taken. Self-contained, so that dm/tools/tests/test_pool_ids.py
// builds it alone. Not locked: the caller holds the registrations' lock (g_reg_mu)
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { POOL_IDS_HEADS = 1 << 16, POOL_IDS_WALK = 256 };   // buckets; at most this many entries of a bucket are looked at
typedef struct { int32_t head[POOL_IDS_HEADS], *next, *prev; uint64_t *key; int n; } pool_ids;   // links and heads hold an ID + 1 (0: none); key: 0, not in the index

static uint64_t pool_ids_key(const void *p, size_t n) {   // never 0
    const uint8_t *b = p; uint64_t h = 0x9e3779b97f4a7c15ull ^ n;
    for (; n; ) { uint64_t w = 0; size_t k = n < 8 ? n : 8; memcpy(&w, b, k); b += k; n -= k; h = (h ^ w) * 0xff51afd7ed558ccdull; h ^= h >> 32; }
    return h ? h : 1;
}
static uint32_t pool_ids_slot(uint64_t key) { return (uint32_t)(key ^ key >> 16) & (POOL_IDS_HEADS - 1); }
static void pool_ids_unlink(pool_ids *x, int id) {
    if (id < 0 || id >= x->n || !x->key[id]) return;
    int32_t p = x->prev[id], q = x->next[id];
    if (p) x->next[p - 1] = q; else x->head[pool_ids_slot(x->key[id])] = q;
    if (q) x->prev[q - 1] = p;
    x->key[id] = 0; x->next[id] = x->prev[id] = 0;
}
// ID id registered with key (0: with nothing to index), the newest of its key from now on. 0: no memory, the ID is not in the index
static int pool_ids_set(pool_ids *x, int id, uint64_t key) {
    if (id < 0) return 0;
    pool_ids_unlink(x, id);
    if (!key) return 1;
    if (id >= x->n) {
        int n = id + 1024; int32_t *a, *b; uint64_t *k;
        if (!(a = realloc(x->next, (size_t)n * sizeof *a))) return 0;
        x->next = a;
        if (!(b = realloc(x->prev, (size_t)n * sizeof *b))) return 0;
        x->prev = b;
        if (!(k = realloc(x->key, (size_t)n * sizeof *k))) return 0;
        x->key = k;
        memset(a + x->n, 0, (size_t)(n - x->n) * sizeof *a); memset(b + x->n, 0, (size_t)(n - x->n) * sizeof *b); memset(k + x->n, 0, (size_t)(n - x->n) * sizeof *k); x->n = n;
    }
    uint32_t s = pool_ids_slot(key); int32_t h = x->head[s];
    x->key[id] = key; x->prev[id] = 0; x->next[id] = h; if (h) x->prev[h - 1] = id + 1;
    x->head[s] = id + 1;
    return 1;
}
// The IDs registered with key, the newest first, at most max of them
static int pool_ids_newest(const pool_ids *x, uint64_t key, int *out, int max) {
    int n = 0, walk = 0;
    for (int32_t i = key ? x->head[pool_ids_slot(key)] : 0; i && n < max && walk < POOL_IDS_WALK; i = x->next[i - 1], walk++) if (x->key[i - 1] == key) out[n++] = i - 1;
    return n;
}
