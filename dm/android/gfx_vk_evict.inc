// ---------------- Images no draw has used for a while, evicted (included by gfx_vk.c after vt_drop_pool) ----------------
// The replay frees a GPU-made texture's image only when another description takes over its storage and no object resolves to it any more (share_take_over), or when
// the game finalizes its memory pool (vt_drop_pool); a packaged one when the game releases its object. On the console texture objects over the same memory are
// descriptors of that memory: aliases cost nothing. Here every description over a storage range is an image of its own, and Ocarina of Time keeps its objects and
// its pools for the whole game, so every scene's render targets stayed: on the Galaxy Z Fold 8 (11.3 GB) the start of its first story scene added 241 targets
// (365 MB) in 20 s, and Android's low-memory killer ended the game at 11 GB, 2.5 to 6 minutes in. Image memory is memory the system cannot page out, unlike the
// game's own. Two kinds go, every EV_EVERY presents, at a present, under g_bk:
// - Clean: an image whose content is still its storage's, so the next lookup makes it again as it was made: a packaged texture (uploaded from guest memory,
//   vt_upload) or a shared one filled from its storage when it was made (tex_init_fill). Nothing on the GPU wrote it since (vt_get_w: a pass's target, a copy's or
//   a clear's destination; an image slot), it was never read through the texture pool by ID (a view dropped from the pool set reads 0 until the sync after a draw
//   reads its ID again: pool_drop_views), and it had no lookup for DM_VK_IMAGE_EVICT_AGE presents (default EV_AGE).
// - Overwritten: a shared image that another shared image over its storage was written as since its last lookup, with no lookup for DM_VK_IMAGE_EVICT_ALIAS_AGE
//   presents (default EV_ALIAS_AGE). On the console that write landed in the same memory, so this image's content is gone there too; its next lookup makes it
//   again as a first one does (filled from its storage where tex_init_fill can, else zero).
// - Moved: an overwritten image whose target the game makes elsewhere in the pool now (an image of the same description made there after its last lookup: ie_moved) goes
//   after EV_MOVED_AGE presents instead, looked for every EV_MOVED_AGE presents while EV_MOVED_MIN shared images have been made since the last look. When the square of
//   Castle Town's market comes into view the game moves some 27 targets a frame for 1.5 s, about 50 MB; kept for 30 to 60 presents they took 1.5 GB, 27 new blocks of the
//   image heap of 46 ms each on the Ayn Odin 3, and while the driver made one, a new image took the replay 15-27 ms. DM_VK_IMAGE_EVICT_MOVED=0: at EV_ALIAS_AGE, as before
// Over the byte budget (ev_budget: DM_VK_IMAGE_BUDGET_MB, none unless it is set; checked at every present, scans every EV_EVERY_PRESSED presents while over it),
// clean images go after EV_BUDGET_AGE presents without a lookup instead of EV_AGE (overwritten ones already go at EV_ALIAS_AGE, the shorter), the least recently looked up first, until the image memory is 90 % of the
// budget (img_evict.h ie_budget_target, ie_pick). The ages work by time and the budget by bytes: a game that makes images faster than they age is held under it. Nothing
// the GPU wrote and no image the texture pool reads by ID goes for it, as for the ages, so a scene whose images are all of those stays over it (a line says so).
// Under the device's memory pressure (gfx_vk_mpress.inc: MemAvailable under 2 GiB low, 1.25 GiB critical) clean images go after EV_LOW_AGE / EV_CRIT_AGE presents
// without a lookup (marked 6), and the scans come every EV_EVERY_PRESSED presents. A block of the image heap being drained (ev_drain, gfx_vk_iheap.inc ih_drain_pick)
// lets its packaged textures go at once (marked 7), only when every one of them is clean.
// How either goes: as a pool's Finalize does it (vt_drop_pool): its objects stop resolving to it and the sharing table forgets it, so the next lookup goes the way
// a first one does (vt_create, then vt_upload or tex_init_fill); vt_destroy frees it when the chunks that may still use it have completed (dead_add), and g_vt_gen
// tells the draws' caches.
// DM_VK_IMAGE_EVICT=0 (env.txt): images stay until their storage is taken over or their pool goes, as before. DM_VK_IMAGE_EVICT_LOG=1: a line at every scan (the memory
// line comes every 300 frames, and a scene's targets come and go in less)
#include "img_evict.h"   // the rules, checked on the host (dm/tools/tests/test_img_evict.py)
#define EV_AGE 600
#define EV_ALIAS_AGE 30
#define EV_EVERY 30
#define EV_MOVED_AGE 4
#define EV_MOVED_MIN 16
#define EV_EVERY_PRESSED 10
#define EV_BUDGET_AGE 60   // an image looked up in the last 60 presents is likely to be looked up again (in-flight chunks are dead_add's: it keeps an evicted image until they complete)
#define EV_LOW_AGE 150     // clean images' age while the device's memory is low (gfx_vk_mpress.inc), and critical: 5 and 2 s at 30 fps
#define EV_CRIT_AGE EV_BUDGET_AGE
static int ev_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_IMAGE_EVICT"); v = !(e && *e == '0'); } return v; }
static uint64_t ev_env(const char *name, long def) { const char *e = getenv(name); return (uint64_t)(e && atol(e) > 0 ? atol(e) : def); }
static uint64_t ev_age(void) { static uint64_t a; if (!a) a = ev_env("DM_VK_IMAGE_EVICT_AGE", EV_AGE); return a; }
static int ev_log(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_IMAGE_EVICT_LOG"); v = e && *e == '1'; } return v; }
static uint64_t ev_alias_age(void) { static uint64_t a; if (!a) a = ev_env("DM_VK_IMAGE_EVICT_ALIAS_AGE", EV_ALIAS_AGE); return a; }
static int ev_moved_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_IMAGE_EVICT_MOVED"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_IMAGE_EVICT_MOVED=0: a moved target's old image stays as long as any overwritten one"); } return v; }
static uint64_t g_ev_n[6], g_ev_bytes[6], g_ev_back, g_ev_press_scans;   // images evicted and their bytes (clean, overwritten, over the byte budget, clean at the shorter age of memory pressure, a drained block's, moved), evicted storage made again; scans at that age (cumulative)
static uint64_t g_ev_mscans, g_ev_mns, g_ev_mmax;   // the looks for moved targets alone, their time and the longest (ns)
static uint64_t g_ev_bscans, g_ev_bshort;   // the budget's scans that chose images, and those that could not get under it
static nvn_hmap g_ev_store = {.klen = 8};   // the storage of evicted images not made again yet: the lookup that makes one again counts it (ev_made)
static void ev_made(vtex *v) { uint64_t k = (uint64_t)(uintptr_t)v->store; if (k && g_ev_store.n && nvn_hm_del(&g_ev_store, &k)) g_ev_back++; }
static int ev_clean(const vtex *v, uint64_t now, uint64_t age) { return v->img && ie_clean(v->gpu_w, v->pool_read, v->pkg, v->shared, v->filled, v->last_present, now, age); }
// The byte budget, chosen once: DM_VK_IMAGE_BUDGET_MB in MB; none (0) unless it is set, or with DM_VK_IMAGE_EVICT=0. The start's line says which
static uint64_t ev_budget(void) {
    static uint64_t b = UINT64_MAX;
    if (b != UINT64_MAX) return b;
    const char *e = getenv("DM_VK_IMAGE_BUDGET_MB");
    long long m = e && *e ? atoll(e) : 0;
    b = ev_on() && m > 0 ? (uint64_t)m << 20 : 0;
    if (b) LOG("[vk] image eviction: a byte budget of %llu MB (DM_VK_IMAGE_BUDGET_MB): over it, clean images go after %d presents without a lookup instead of %llu, the least recently looked up first",
               (unsigned long long)(b >> 20), EV_BUDGET_AGE, (unsigned long long)ev_age());
    else LOG("[vk] image eviction: no byte budget (%s)", !ev_on() ? "off: DM_VK_IMAGE_EVICT=0" : "DM_VK_IMAGE_BUDGET_MB unset or 0");
    return b;
}
static uint64_t ev_desc(const nvn_texdesc *d) { const uint8_t *b = (const uint8_t *)d; uint64_t h = 0xcbf29ce484222325ull; for (size_t i = 0; i < sizeof *d; i++) h = (h ^ b[i]) * 0x100000001b3ull; return h; }
static void ev_overwritten(uint64_t now, uint64_t age, uint8_t as) {   // the shared images another one over their storage overwrote (ie_sweep), marked as; 8: only the moved ones (ie_moved)
    if (!g_share.n) return;
    ie_ent *e = malloc((size_t)g_share.n * sizeof *e); uint8_t *mark = malloc(g_share.n); if (!e || !mark) { free(e); free(mark); return; }
    uint32_t n = 0;
    for (uint32_t i = 0; i < g_share.cap && n < g_share.n; i++) {
        vtex *v = g_share.vals[i]; if (!v) continue;
        share_key k; memcpy(&k, g_share.keys + (size_t)i * g_share.klen, sizeof k);
        nvn_texlayout L; nvn_tex_layout(&k.d, &L); e[n++] = (ie_ent){k.pool, k.off, k.off + (int64_t)(L.size ? L.size : 1), v->last_present, v->last_w, v, v->born, as == 8 ? ev_desc(&k.d) : 0};
    }
    ie_sweep(e, n, now, age, mark); if (as == 8) ie_moved(e, n, mark);
    for (uint32_t i = 0; i < n; i++) { vtex *v = e[i].p; if (mark[i] && !v->evict) v->evict = as; }
    free(e); free(mark);
}
// Each image once: the sharing table's, then the objects' that aren't shared (a shared image is in both)
#define EV_EACH(v, ...) do { for (uint32_t i_ = 0; i_ < g_share.cap; i_++) { vtex *v = g_share.vals[i_]; if (v) { __VA_ARGS__; } } \
                             for (uint32_t i_ = 0; i_ < g_tex.cap; i_++) { vtex *v = g_tex.vals[i_]; if (v && !v->shared) { __VA_ARGS__; } } } while (0)
static void ev_over_budget(uint64_t now, uint64_t target) {   // after the age rules: the least recently looked up images either rule allows at EV_BUDGET_AGE, down to target (marked 4)
    uint64_t gone = 0;
    EV_EACH(v, if (v->evict) gone += v->mem_bytes);
    if (g_im_live <= gone + target) return;
    if (ev_alias_age() > EV_BUDGET_AGE) ev_overwritten(now, EV_BUDGET_AGE, 5);   // (else the age sweep before this one has marked them all already)
    uint32_t n = 0;
    EV_EACH(v, if (!v->evict && ev_clean(v, now, EV_BUDGET_AGE)) v->evict = 5; if (v->evict == 5) n++);
    ie_cand *c = n ? malloc(n * sizeof *c) : NULL; uint8_t *mark = n ? malloc(n) : NULL; uint32_t k = 0;
    if (c && mark) EV_EACH(v, if (v->evict == 5 && k < n) c[k++] = (ie_cand){v->last_present, v->mem_bytes, v});
    uint64_t need = g_im_live - gone - target, got = k ? ie_pick(c, k, need, mark) : 0;
    if (k) g_ev_bscans++;
    if (got < need) { g_ev_bshort++; static int nl; if (nl++ < 8) LOG("[vk] image eviction: %.0f MB of images over the %llu MB byte budget, and only %.0f MB of them may go (%u images a lookup makes "
        "again with none for %d presents); the rest the GPU wrote, the texture pool reads by ID, or was looked up lately", g_im_live / 1048576.0, (unsigned long long)(ev_budget() >> 20), got / 1048576.0, k, EV_BUDGET_AGE); }
    for (uint32_t i = 0; i < k; i++) ((vtex *)c[i].p)->evict = mark[i] ? 4 : 0;
    EV_EACH(v, if (v->evict == 5) v->evict = 0);   // (left over when the arrays could not be had)
    free(c); free(mark);
}
// A block of each kind to drain (gfx_vk_iheap.inc ih_drain_pick): the shared GPU textures' empties by itself; the packaged textures' images go now (marked 7) if a lookup can make
// every one again, else the block is left as it was. A block being drained stops draining once empty (the sweep may let it go then) or after IH_DRAIN_EVERY presents;
// one that did not empty (images still in use) is not picked again for IH_DRAIN_SKIP drains, so that a block of long-lived images is not kept from new ranges for good
#define IH_DRAIN_SKIP 4
static void ev_drain(uint64_t now) {
    static uint64_t next[2], at[2], skip_until[2]; static uint32_t skip[2];   // skip: the id+1 of the block that did not empty
    if (!ih_drain_on() || !ih_on()) return;
    for (uint32_t k = 0; k < 2; k++) {
        ih_blk *d = g_ih_drain_b[k];
        if (d) {
            pthread_mutex_lock(&g_ih_mu); int empty = d->empty_since != 0; pthread_mutex_unlock(&g_ih_mu);
            if (empty || now - at[k] > IH_DRAIN_EVERY) { ih_drain_end(d); g_ih_drain_b[k] = NULL; g_ih_drained[k] += empty;
                if (!empty) { skip[k] = d->id + 1; skip_until[k] = now + IH_DRAIN_SKIP * IH_DRAIN_EVERY; } }
            continue;
        }
        if (now < next[k]) continue;
        next[k] = now + IH_DRAIN_EVERY;
        ih_blk *b = ih_drain_pick(k, now < skip_until[k] ? skip[k] : 0); if (!b) continue;
        if (k == 0) {
            int ok = 1; uint64_t bytes = 0;
            EV_EACH(v, if (v->mem_blk == b && !v->evict && !ev_clean(v, now, 0)) ok = 0);
            if (!ok) { ih_drain_end(b); g_ih_drain_left++; continue; }
            EV_EACH(v, if (v->mem_blk == b && !v->evict) { v->evict = 7; bytes += v->mem_bytes; });
            g_ih_drain_bytes += bytes;
        }
        g_ih_drain_b[k] = b; at[k] = now; g_ih_drains[k]++;
    }
}
static void vt_evict(void) {   // under g_bk, at a present
    static uint64_t last, mlast, made; uint64_t now = atomic_load(&g_presents);
    if (!ev_on()) return;
    int moved = now - mlast >= EV_MOVED_AGE && g_share_made - made >= EV_MOVED_MIN && ev_moved_on(), due = 1; uint64_t t0 = 0;
    uint64_t target = ie_budget_target(g_im_live, ev_budget());   // (UINT64_MAX: within the budget)
    if (now - last < (target != UINT64_MAX || g_mp_level ? EV_EVERY_PRESSED : EV_EVERY)) { if (!moved) return; due = 0; }
    if (moved) { mlast = now; made = g_share_made; if (!due) t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC); ev_overwritten(now, EV_MOVED_AGE, 8); }
    if (due) {
    last = now;
    uint64_t age = mp_age(g_mp_level, ev_age(), EV_LOW_AGE, EV_CRIT_AGE);   // (shorter while the device's memory is low: gfx_vk_mpress.inc)
    if (age < ev_age()) g_ev_press_scans++;
    for (uint32_t i = 0; i < g_share.cap; i++) { vtex *v = g_share.vals[i]; if (v && !v->evict && ev_clean(v, now, age)) v->evict = age < ev_age() ? 6 : 1; }
    for (uint32_t i = 0; i < g_tex.cap; i++) { vtex *v = g_tex.vals[i]; if (v && !v->evict && ev_clean(v, now, age)) v->evict = age < ev_age() ? 6 : 1; }
    ev_overwritten(now, ev_alias_age(), 3);
    if (target != UINT64_MAX) ev_over_budget(now, target);
    ev_drain(now);   // a packaged textures' block whose few images go, so that it empties (gfx_vk_iheap.inc)
    }
    size_t nt = 0, ns = 0;
    for (uint32_t i = 0; i < g_tex.cap; i++) { vtex *v = g_tex.vals[i]; if (v && v->evict) nt++; }
    for (uint32_t i = 0; i < g_share.cap; i++) { vtex *v = g_share.vals[i]; if (v && v->evict) ns++; }
    if (ev_log()) LOG("[vk] image eviction at present %llu: %llu images, %.0f MB alive before it, %zu objects' and %zu shared entries chosen; %llu evicted so far; %s the %llu MB byte budget",
                      (unsigned long long)now, (unsigned long long)g_im_n, g_im_live / 1048576.0, nt, ns, (unsigned long long)(g_ev_n[0] + g_ev_n[1] + g_ev_n[2] + g_ev_n[3]),
                      target != UINT64_MAX ? "over" : "within", (unsigned long long)(ev_budget() >> 20));
    if (!nt && !ns) { if (t0) { g_ev_mscans++; g_ev_mns += clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0; } return; }
    // the keys first, then the deletions: a deletion moves later entries of its probe chain (nvn_hm_del), so the tables are not walked while they change
    uint64_t *tk = nt ? malloc(nt * sizeof *tk) : NULL; share_key *sk = ns ? malloc(ns * sizeof *sk) : NULL;
    if ((nt && !tk) || (ns && !sk)) { free(tk); free(sk); for (uint32_t i = 0; i < g_tex.cap; i++) if (g_tex.vals[i]) ((vtex *)g_tex.vals[i])->evict = 0;
        for (uint32_t i = 0; i < g_share.cap; i++) if (g_share.vals[i]) ((vtex *)g_share.vals[i])->evict = 0; return; }
    size_t a = 0, b = 0;
    for (uint32_t i = 0; i < g_tex.cap && a < nt; i++) { vtex *v = g_tex.vals[i]; if (v && v->evict) memcpy(&tk[a++], g_tex.keys + (size_t)i * g_tex.klen, 8); }
    for (uint32_t i = 0; i < g_share.cap && b < ns; i++) { vtex *v = g_share.vals[i]; if (v && v->evict) memcpy(&sk[b++], g_share.keys + (size_t)i * g_share.klen, sizeof *sk); }
    #define EV_NOTE(v) do { if ((v)->evict == 1 || (v)->evict >= 3) { int c_ = (v)->evict == 3 ? 1 : (v)->evict == 4 ? 2 : (v)->evict == 6 ? 3 : (v)->evict == 7 ? 4 : (v)->evict == 8 ? 5 : 0; (v)->evict = 2; g_ev_n[c_]++; g_ev_bytes[c_] += (v)->mem_bytes; \
                                uint64_t k_ = (uint64_t)(uintptr_t)(v)->store; if (k_) nvn_hm_put(&g_ev_store, &k_, (void *)1); } } while (0)
    g_vd_on = 1;   // their views, framebuffers and pool elements in one pass over each table (vt_destroy_flush)
    for (size_t j = 0; j < a; j++) { vtex *v = nvn_hm_del(&g_tex, &tk[j]); if (!v) continue; EV_NOTE(v); g_vt_gen++; vt_unref(v); }   // a packaged one goes with its last object
    for (size_t j = 0; j < b; j++) { vtex *v = nvn_hm_del(&g_share, &sk[j]); if (!v) continue; EV_NOTE(v); v->shared = 0; g_vt_gen++; if (v->refs <= 0) vt_destroy(v); }
    vt_destroy_flush();
    #undef EV_NOTE
    free(tk); free(sk);
    if (t0) { uint64_t dt = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0; g_ev_mscans++; g_ev_mns += dt; if (dt > g_ev_mmax) g_ev_mmax = dt; }
}
static void ev_stat(void) {   // the periodic line (mtl_mem_stat)
    LOG("[vk] image memory: %llu images, %.0f MB; evicted clean %llu (%.0f MB, %llu presents without a lookup), overwritten %llu (%.0f MB, %llu presents), moved %llu (%.0f MB, %d presents; %llu looks of %.2f ms, the longest %.1f), over the %llu MB byte budget %llu (%.0f MB, "
        "at %llu scans, %llu of them short of it), under memory pressure %llu (%.0f MB, at %llu scans), %llu of them made again (cumulative; DM_VK_IMAGE_EVICT%s)",
        (unsigned long long)g_im_n, g_im_live / 1048576.0, (unsigned long long)g_ev_n[0], g_ev_bytes[0] / 1048576.0, (unsigned long long)ev_age(), (unsigned long long)g_ev_n[1], g_ev_bytes[1] / 1048576.0,
        (unsigned long long)ev_alias_age(), (unsigned long long)g_ev_n[5], g_ev_bytes[5] / 1048576.0, EV_MOVED_AGE, (unsigned long long)g_ev_mscans, g_ev_mscans ? g_ev_mns / 1e6 / (double)g_ev_mscans : 0., g_ev_mmax / 1e6, (unsigned long long)(ev_budget() >> 20), (unsigned long long)g_ev_n[2], g_ev_bytes[2] / 1048576.0, (unsigned long long)g_ev_bscans,
        (unsigned long long)g_ev_bshort, (unsigned long long)g_ev_n[3], g_ev_bytes[3] / 1048576.0, (unsigned long long)g_ev_press_scans, (unsigned long long)g_ev_back, ev_on() ? "" : "=0: off");
    LOG("[vk] GPU-written storage (gpu_store.h): %llu stamps protecting an image's pages, %llu textures taken from storage the CPU wrote over a GPU-written image since (cumulative)",
        (unsigned long long)g_ws_stamps, (unsigned long long)g_ws_newer);
    LOG("[vk] drawn textures written into their storage (tile_wb.h): %llu (%.1f MB, %.1f ms of the completion thread, the longest %.2f), %llu left to what the game wrote there since; not written back: %llu passes into targets drawn every frame, "
        "%llu into textures uploaded from their storage (cumulative)", (unsigned long long)atomic_load(&g_tw_n), atomic_load(&g_tw_bytes) / 1048576.0, atomic_load(&g_tw_ns) / 1e6, atomic_load(&g_tw_max) / 1e6,
        (unsigned long long)atomic_load(&g_tw_left), (unsigned long long)g_tw_steady, (unsigned long long)g_tw_pkg);
}
