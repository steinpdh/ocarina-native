// ---------------- Image memory from blocks (DM_VK_IMAGE_HEAP; included by gfx_vk.c before gfx_vk_spare.inc, whose img_mem asks it first) ----------------
// Every image had a vkAllocateMemory of its own, which the kernel pays for by allocating and zeroing its pages (kgsl): about 0.3 ms a MB on an Ayn Odin 3 (Adreno 830).
// Ocarina of Time moves its transient render targets within one pool every frame, so the replay makes about 120 images a second, about 2.3 MB each, in Kokiri Forest
// (the eviction scan lets the old ones go: gfx_vk_evict.inc). The spare list (gfx_vk_spare.inc) gave a freed image's memory to a new image only within a quarter of its
// size, and with its 256 MB cap 60 images a second there were still allocated anew: 43 ms a second of the replay thread, mostly in the three frames after each scan
// (19.7 ms of replay CPU against 15.0 in the rest, and half the late frames).
// So images take ranges of blocks of IH_BLOCK bytes, as an allocator like VMA does: a block is one vkAllocateMemory, an image the free range of a block of its memory
// type and kind (g_ih_cls) that holds it at its alignment with the least left over (img_heap.h; a new block when none does), bound at its offset (both kinds by
// default; =targets the shared GPU textures alone: ih_on). Its range goes back when the chunks that
// may use it complete (dead kind 8, on the completion thread), joined to the free ranges beside it. A thread keeps IH_RESERVE empty blocks of each kind ready
// (ih_grow_main). A block left empty goes at a present once it has been empty for IH_EMPTY_AGE presents, the IH_EMPTY_KEEP last emptied of its kind staying, freed on the
// completion thread (mem_free_later): as the camera turns over a scene its targets' blocks empty and fill again, and the grower makes them again off the replay
// thread (kept for 600 presents instead, Kokiri Forest's targets held 31 empty blocks, 1 GB). An image over IH_MAX, or one the driver wants memory of its own for (VkMemoryDedicatedRequirements),
// takes the spare list's path. Nothing is aliased: a range has one image at a time, and vt_clear_new clears a new image as it did. DM_VK_IMAGE_HEAP=0 (env.txt): the
// spare list's path for every image, as before
#include "img_heap.h"   // the ranges, checked on the host (dm/tools/tests/test_img_heap.py)
// Image memory let go at a present (an empty block here, a spare in gfx_vk_spare.inc) is freed on the completion thread (mem_free_drain, at the next chunk that
// completes): nothing uses it any more, and vkFreeMemory took the replay thread 15.5 ms on average in the third frame after each eviction scan in Kokiri Forest,
// the spares over the cap going together once the scan's memory came back
static pthread_mutex_t g_mfree_mu = PTHREAD_MUTEX_INITIALIZER;
static VkDeviceMemory *g_mfree; static uint32_t g_mfree_n, g_mfree_cap; static _Atomic int g_mfree_any;   // (g_mfree_any: a quick look for the completion thread)
static void mem_free_later(VkDeviceMemory m) {
    pthread_mutex_lock(&g_mfree_mu);
    if (g_mfree_n == g_mfree_cap) { uint32_t c = g_mfree_cap ? 2 * g_mfree_cap : 32; VkDeviceMemory *a = realloc(g_mfree, c * sizeof *a); if (!a) { pthread_mutex_unlock(&g_mfree_mu); vkFreeMemory(g_vk.dev, m, NULL); return; } g_mfree = a; g_mfree_cap = c; }
    g_mfree[g_mfree_n++] = m; atomic_store(&g_mfree_any, 1);
    pthread_mutex_unlock(&g_mfree_mu);
}
static void mem_free_drain(void) {   // the completion thread, after a chunk's dead objects
    if (!atomic_exchange(&g_mfree_any, 0)) return;
    pthread_mutex_lock(&g_mfree_mu); VkDeviceMemory *a = g_mfree; uint32_t n = g_mfree_n; g_mfree = NULL; g_mfree_n = g_mfree_cap = 0; pthread_mutex_unlock(&g_mfree_mu);
    for (uint32_t i = 0; i < n; i++) vkFreeMemory(g_vk.dev, a[i], NULL);
    free(a);
}
#define IH_BLOCK_MB 32
static uint64_t ih_block(void) { static uint64_t b; if (!b) { const char *e = getenv("DM_VK_IMAGE_HEAP_MB"); long m = e ? atol(e) : 0; b = (uint64_t)(m >= 4 && m <= 1024 ? m : IH_BLOCK_MB) << 20; } return b; }   // DM_VK_IMAGE_HEAP_MB
#define IH_BLOCK ih_block()
#define IH_MAX (IH_BLOCK / 2)
#define IH_EMPTY_AGE 120
// IH_RESERVE: the empty blocks of each type and kind the grower keeps ready (ih_grow_main), and IH_EMPTY_KEEP the empty ones the sweep leaves (at least IH_RESERVE).
// Two by default (DM_VK_IMAGE_HEAP_RESERVE, 1 to 4; 1: as before): with one, a scene whose render targets need two blocks at once took the second on the replay's thread.
// In Ocarina of Time's Castle Town market on the Ayn Odin 3 (the game resident at 7.5 GB) a block's vkAllocateMemory took the grower 23 ms on average and the replay
// 55-68 ms, each time one frame of about 100 ms, three times in 50 s of a camera route
static int ih_reserve(void) { static int v; if (!v) { const char *e = getenv("DM_VK_IMAGE_HEAP_RESERVE"); int n = e ? atoi(e) : 2; v = n >= 1 && n <= 4 ? n : 2;
    if (e) LOG("[vk] DM_VK_IMAGE_HEAP_RESERVE=%d: the image heap's grower keeps %d empty block%s of each kind ready%s", v, v, v == 1 ? "" : "s", v == 1 ? ", as before" : ""); } return v; }
#define IH_RESERVE ih_reserve()
#define IH_EMPTY_KEEP (IH_RESERVE > 2 ? IH_RESERVE : 2)
// While the device's memory is low (gfx_vk_mpress.inc) the grower keeps one block ready and the sweep one empty block of each kind, and an empty block goes after
// IH_LOW_EMPTY_AGE presents (critical: at the next sweep)
#define IH_LOW_EMPTY_AGE 30
static int ih_reserve_now(void) { return g_mp_level ? 1 : IH_RESERVE; }
static int ih_keep_now(void) { return g_mp_level ? 1 : IH_EMPTY_KEEP; }
static uint64_t ih_age_now(void) { return g_mp_level == MP_CRIT ? 0 : g_mp_level ? IH_LOW_EMPTY_AGE : IH_EMPTY_AGE; }
typedef struct ih_blk { VkDeviceMemory mem; uint32_t type, cls, id; ih_list l; uint64_t empty_since; uint8_t drain; } ih_blk;   // cls: g_ih_cls's; id: its number in the order made (the trace's); empty_since: the present it was left empty at (0: it holds an image)
typedef struct { ih_blk *b; uint64_t off, size; } ih_rel;   // dead kind 8: a range that goes back when the chunk completes
// The kind of image the next range is for, set by the caller around img_mem (under g_bk): 1 a GPU texture shared by storage (vt_get: render targets, which the game
// makes and lets go every frame), 0 anything else (packaged textures, which stay). Each kind has blocks of its own: at Lake Hylia, with one kind, the targets of the
// scene's loading left 322 MB free in holes between textures that stayed, in blocks that never emptied
static uint32_t g_ih_cls;   // (2: not from the heap: vt_create's block-compressed GPU textures)
static pthread_mutex_t g_ih_mu = PTHREAD_MUTEX_INITIALIZER;   // the blocks' ranges: taken on the replay thread (under g_bk), given back on the completion thread
static ih_blk **g_ih; static uint32_t g_ih_n, g_ih_cap;   // (under g_ih_mu: the replay and the grower add blocks, the sweep takes empty ones)
static uint64_t g_ih_taken, g_ih_blocks, g_ih_sync, g_ih_freed, g_ih_ded, g_ih_lost, g_ih_alloc_ns;   // ranges taken, blocks made (by the replay: g_ih_sync, g_ih_alloc_ns) and let go, images with memory of their own by the driver's wish, ranges lost
// Which kinds take ranges (DM_VK_IMAGE_HEAP): 2 both (the default), 1 the shared GPU textures alone (=targets), 0 none (=0). The packaged textures are made mostly at
// a scene's load (Kokiri Forest, kokiri_pan: 1,476 of them, 658 MB, against 12,375 targets, 27 GB, in 70 s of play; 1,000 of them at the load), and an evicted one's
// range is a hole until its block empties: in the Odin 3 Portal's 28-minute session the packaged kind's blocks held 100-260 MB free in a scene and 460-820 MB at the
// loads from Kokiri Forest on, where lmkd ended the game (2026-12-08). Given allocations of their own (=targets), kokiri_pan's start and load made 1,120 of them, 220-250
// ms of the replay thread against 110 ms (the load's second longest frame 343-346 ms against 312), and the device's lowest MemAvailable was the same (3,613 / 3,659 MB
// against 3,635 / 3,766, the texture pools backed by a file), so the default stays; the swap that ended that session was the pools' (gfx_vk_fileback.inc)
static int ih_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_IMAGE_HEAP"); v = e && *e == '0' ? 0 : e && !strcmp(e, "targets") ? 1 : 2;
        if (v) LOG("[vk] image memory: ranges of %llu MB blocks for %s, images up to %llu MB (DM_VK_IMAGE_HEAP%s, DM_VK_IMAGE_HEAP_MB)", (unsigned long long)(IH_BLOCK >> 20),
                   v == 2 ? "every image" : "the shared GPU textures", (unsigned long long)(IH_MAX >> 20), v == 1 ? "=targets" : ""); else LOG("[vk] image memory: an allocation per image (DM_VK_IMAGE_HEAP=0)"); }
    return v;
}
// Whether the driver wants the image's memory to be its own (requires or prefers a dedicated allocation; Vulkan 1.1)
static int ih_dedicated(VkImage img) {
    static PFN_vkGetImageMemoryRequirements2 f; static int got;
    if (!got) { got = 1; if (!(VK_API_VERSION_MAJOR(g_vk.props.apiVersion) == 1 && VK_API_VERSION_MINOR(g_vk.props.apiVersion) < 1)) f = (PFN_vkGetImageMemoryRequirements2)vkGetDeviceProcAddr(g_vk.dev, "vkGetImageMemoryRequirements2"); }
    if (!f) return 0;
    VkMemoryDedicatedRequirements dr = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 r2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dr};
    VkImageMemoryRequirementsInfo2 ri = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .image = img};
    f(g_vk.dev, &ri, &r2);
    return dr.requiresDedicatedAllocation || dr.prefersDedicatedAllocation;
}
// A new block of memory type mt for images of kind cls, not yet in the array: NULL when it could not be had
static ih_blk *ih_block_new(uint32_t mt, uint32_t cls) {
    ih_blk *b = calloc(1, sizeof *b); if (!b) return NULL;
    if (!ih_init(&b->l, IH_BLOCK)) { free(b); return NULL; }
    VkMemoryAllocateInfo ma = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = IH_BLOCK, .memoryTypeIndex = mt};
    VkResult r = vkAllocateMemory(g_vk.dev, &ma, NULL, &b->mem);
    if (r != VK_SUCCESS) { ih_done(&b->l); free(b); RED_ONCE(212, "image heap: a block of %llu MB could not be allocated (%d): images allocate their own memory", (unsigned long long)(IH_BLOCK >> 20), r); return NULL; }
    b->type = mt; b->cls = cls;
    return b;
}
static int ih_add(ih_blk *b) {   // (g_ih_mu held) 0: the array could not grow
    if (g_ih_n == g_ih_cap) { uint32_t c = g_ih_cap ? 2 * g_ih_cap : 16; ih_blk **a = realloc(g_ih, c * sizeof *a); if (!a) return 0; g_ih = a; g_ih_cap = c; }
    g_ih[g_ih_n++] = b; b->id = (uint32_t)++g_ih_blocks;
    return 1;
}
// DM_VK_IHEAP_TRACE=1 (diagnostic): every range taken and given back, one line each, in $DM_DUMP_DIR/iheap_trace.txt ("a present kind type size alignment block offset",
// "f present block offset size"), for replaying a play's images against other placements on a computer. Written under g_ih_mu
static FILE *g_iht; static int g_iht_on = -1; static uint32_t g_iht_n;
static FILE *iht(void) {   // (g_ih_mu held)
    if (g_iht_on < 0) { const char *e = getenv("DM_VK_IHEAP_TRACE"); g_iht_on = e && *e == '1';
        if (g_iht_on) { const char *d = getenv("DM_DUMP_DIR"); if (!d || !*d) d = "."; mkdir(d, 0777); char p[700]; snprintf(p, sizeof p, "%s/iheap_trace.txt", d);
                        g_iht = fopen(p, "w"); LOG("%s[vk] image heap: its ranges traced to %s (DM_VK_IHEAP_TRACE)", g_iht ? "" : "[RED] ", p); } }
    return g_iht;
}
static void iht_end(void) { if (g_iht && !(++g_iht_n % 256)) fflush(g_iht); }
// The block grower: a thread that makes a block whenever the heap has fewer than IH_RESERVE empty blocks of the memory type an image just took from, so that a
// scene whose images grow (the camera turning toward Kokiri Forest's village: 18 blocks in 1.6 s) finds its blocks made. A block's vkAllocateMemory took the replay
// thread 7-17 ms (zeroing 32 MB blocks), and those frames were most of the late ones left. When the grower is behind, the replay makes the block itself as before
static pthread_cond_t g_ih_cv = PTHREAD_COND_INITIALIZER;
static int g_ih_want = -1, g_ih_thr;   // (under g_ih_mu) the memory type and kind to keep IH_RESERVE empty blocks of (2 * type + kind; -1: none asked); the thread: 0 not made, 1 running, -1 none
static uint64_t g_ih_ahead, g_ih_ahead_ns;   // (under g_ih_mu) blocks the grower made, and their time
static uint32_t ih_empty(uint32_t mt, uint32_t cls) { uint32_t e = 0; for (uint32_t i = 0; i < g_ih_n; i++) e += g_ih[i]->empty_since && g_ih[i]->type == mt && g_ih[i]->cls == cls; return e; }   // (g_ih_mu held)
static void *ih_grow_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "dm-imgheap"); { void dm_android_host_thread_cpus(const char *who); dm_android_host_thread_cpus("imgheap"); }   // its CPUs, not its creator's (plat_android.c: the replay's are the fast cores with DM_FAST_CORES=1)
    pthread_mutex_lock(&g_ih_mu);
    for (;;) {
        while (g_ih_want < 0) pthread_cond_wait(&g_ih_cv, &g_ih_mu);
        uint32_t mt = (uint32_t)g_ih_want / 2, cls = (uint32_t)g_ih_want & 1;
        if (ih_empty(mt, cls) >= (uint32_t)ih_reserve_now()) { g_ih_want = -1; continue; }
        pthread_mutex_unlock(&g_ih_mu);
        uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        ih_blk *b = ih_block_new(mt, cls);
        uint64_t dt = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0;
        pthread_mutex_lock(&g_ih_mu);
        if (b) { uint64_t p = atomic_load(&g_presents); b->empty_since = p ? p : 1; }
        if (!b || !ih_add(b)) {   // no more blocks ahead: the replay makes them when it needs them
            if (b) { pthread_mutex_unlock(&g_ih_mu); vkFreeMemory(g_vk.dev, b->mem, NULL); ih_done(&b->l); free(b); pthread_mutex_lock(&g_ih_mu); }
            g_ih_thr = -1; g_ih_want = -1; pthread_mutex_unlock(&g_ih_mu); return NULL;
        }
        g_ih_ahead++; g_ih_ahead_ns += dt;
    }
}
static void ih_want(uint32_t mt, uint32_t cls) {   // (g_ih_mu held) keep IH_RESERVE empty blocks of type mt for kind cls
    if (!g_ih_thr) { pthread_t t; g_ih_thr = pthread_create(&t, NULL, ih_grow_main, NULL) == 0 ? 1 : -1; if (g_ih_thr > 0) pthread_detach(t); }
    if (g_ih_thr > 0 && g_ih_want < 0) { g_ih_want = (int)(2 * mt + (cls & 1)); pthread_cond_signal(&g_ih_cv); }
}
// A range for an image (under g_bk): the block's memory, the offset to bind it at, the bytes taken and the memory type through the pointers; 0 when the image takes the
// spare list's path (too large, the driver wants its own memory, the heap off, or no block could be had)
static int ih_alloc(VkImage img, const VkMemoryRequirements *mr, VkDeviceMemory *mem, uint64_t *off, uint32_t *type, ih_blk **blk) {
    int on = ih_on(); if (!on || mr->size > IH_MAX || !mr->size || g_ih_cls > 1 || (on == 1 && g_ih_cls != 1)) return 0;
    if (ih_dedicated(img)) { g_ih_ded++; return 0; }
    uint64_t al = mr->alignment > 1 ? mr->alignment : 1, g = g_vk.props.limits.bufferImageGranularity;
    if (g > al) al = g;   // (every image here is optimal: this only keeps any linear one apart)
    uint32_t cls = g_ih_cls;
    pthread_mutex_lock(&g_ih_mu);
    int bi = -1, ri = -1; uint64_t best = 0;
    for (uint32_t i = 0; i < g_ih_n; i++) {
        ih_blk *b = g_ih[i]; if (b->cls != cls || b->drain || !(mr->memoryTypeBits >> b->type & 1u) || b->l.free < mr->size) continue;
        uint64_t left; int r = ih_best(&b->l, mr->size, al, &left);
        if (r >= 0 && (bi < 0 || left < best)) { bi = (int)i; ri = r; best = left; }
    }
    uint64_t o = UINT64_MAX; ih_blk *b = NULL;
    if (bi >= 0 && (o = ih_take(&g_ih[bi]->l, ri, mr->size, al)) != UINT64_MAX) { b = g_ih[bi]; b->empty_since = 0; if (ih_empty(b->type, cls) < (uint32_t)ih_reserve_now()) ih_want(b->type, cls);
        if (iht()) { fprintf(g_iht, "a %llu %u %u %llu %llu %u %llu\n", (unsigned long long)atomic_load(&g_presents), cls, b->type, (unsigned long long)mr->size, (unsigned long long)al, b->id, (unsigned long long)o); iht_end(); } }
    pthread_mutex_unlock(&g_ih_mu);
    if (!b) {   // a new block here: none holds the image (outside the lock: the completion thread only gives ranges back, and never to a block not in the array yet)
        uint32_t mt = vkb_mem_type(mr->memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); if (mt == UINT32_MAX) mt = vkb_mem_type(mr->memoryTypeBits, 0);
        if (mt == UINT32_MAX) return 0;
        uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        b = ih_block_new(mt, cls);
        uint64_t dt = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0; g_ih_alloc_ns += dt; atomic_fetch_add(&g_ia_ns_a, dt);
        if (!b) return 0;
        pthread_mutex_lock(&g_ih_mu);
        if (!ih_add(b)) { pthread_mutex_unlock(&g_ih_mu); vkFreeMemory(g_vk.dev, b->mem, NULL); ih_done(&b->l); free(b); return 0; }
        g_ih_sync++;
        o = ih_take(&b->l, 0, mr->size, al);   // (the whole block is one free range: no pad at offset 0, so the list doesn't grow)
        if (iht()) { fprintf(g_iht, "a %llu %u %u %llu %llu %u %llu\n", (unsigned long long)atomic_load(&g_presents), cls, mt, (unsigned long long)mr->size, (unsigned long long)al, b->id, (unsigned long long)o); iht_end(); }
        ih_want(mt, cls);
        pthread_mutex_unlock(&g_ih_mu);
    }
    g_ih_taken++;
    *blk = b; *mem = b->mem; *off = o; *type = b->type;
    return 1;
}
static void ih_give(ih_blk *b, uint64_t off, uint64_t size) {   // a range back (g_ih_mu held)
    if (iht()) { fprintf(g_iht, "f %llu %u %llu %llu\n", (unsigned long long)atomic_load(&g_presents), b->id, (unsigned long long)off, (unsigned long long)size); iht_end(); }
    if (!ih_put(&b->l, off, size)) { g_ih_lost++; static int n; if (n++ < 4) LOG("[RED] [vk] image heap: a range of %llu bytes at %llu could not go back to its block", (unsigned long long)size, (unsigned long long)off); return; }
    if (b->l.free == b->l.size) { uint64_t p = atomic_load(&g_presents); b->empty_since = p ? p : 1; }
}
static void ih_put_rel(ih_rel *r) { if (!r) return; pthread_mutex_lock(&g_ih_mu); ih_give(r->b, r->off, r->size); pthread_mutex_unlock(&g_ih_mu); free(r); }   // dead kind 8, on the completion thread
static void ih_put_rel_(void *r) { ih_put_rel((ih_rel *)r); }
static void ih_undo(ih_blk *b, uint64_t off, uint64_t size) { pthread_mutex_lock(&g_ih_mu); ih_give(b, off, size); pthread_mutex_unlock(&g_ih_mu); }   // a range no command used
// Blocks drained (DM_VK_IMAGE_HEAP_DRAIN): a range given back is a hole until its whole block empties, and in Hyrule Field the shared GPU textures' blocks held 240-530 MB
// free between targets that stayed and the packaged textures' 340-370 MB between textures that stayed (2026-12-13). Every IH_DRAIN_EVERY presents, while a kind has more than
// IH_DRAIN_FREE free in blocks that hold an image, its block with the least in use (at most 1/IH_DRAIN_USE of it) takes no new range for IH_DRAIN_EVERY presents (drain), so
// that it empties and goes as any empty block: the targets' blocks by themselves (the game moves its transient targets within its pool every frame, and an overwritten one
// goes after 30 presents), the packaged textures' as their images go at once if a lookup can make every one again (gfx_vk_evict.inc ev_drain: else the block is left as it
// was), each made again in another block's hole. IH_DRAIN_FREE is a third while the device's memory is low (gfx_vk_mpress.inc)
#define IH_DRAIN_EVERY 150
#define IH_DRAIN_FREE (96ull << 20)
#define IH_DRAIN_USE 4   // a quarter: at most 8 MB of a 32 MB block's packaged textures made again
static ih_blk *g_ih_drain_b[2]; static uint64_t g_ih_drains[2], g_ih_drained[2], g_ih_drain_bytes, g_ih_drain_left;   // each kind's block being drained (under g_bk); drains begun, those that emptied it; the bytes of the packaged textures they let go, drains given up
static int ih_drain_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_IMAGE_HEAP_DRAIN"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_IMAGE_HEAP_DRAIN=0: the image heap's blocks are not drained"); } return v; }
static ih_blk *ih_drain_pick(uint32_t cls, uint32_t skip) {   // under g_bk: kind cls's block to drain, marked (NULL: none due); skip: a block id+1 not to pick (0: none)
    pthread_mutex_lock(&g_ih_mu);
    uint64_t fr = 0; ih_blk *o = NULL;
    for (uint32_t i = 0; i < g_ih_n; i++) { ih_blk *b = g_ih[i]; if (b->cls != cls || b->empty_since) continue;
        fr += b->l.free; if (b->id + 1 != skip && (!o || b->l.free > o->l.free)) o = b; }
    uint64_t want = g_mp_level ? IH_DRAIN_FREE / 3 : IH_DRAIN_FREE;
    if (o && (fr < want || (o->l.size - o->l.free) * IH_DRAIN_USE > o->l.size)) o = NULL;
    if (o) o->drain = 1;
    pthread_mutex_unlock(&g_ih_mu);
    return o;
}
static void ih_drain_end(ih_blk *b) { pthread_mutex_lock(&g_ih_mu); b->drain = 0; pthread_mutex_unlock(&g_ih_mu); }
// At a present, under g_bk: the blocks empty for IH_EMPTY_AGE presents go (freed on the completion thread), the IH_EMPTY_KEEP last emptied of each type and kind staying
// (at least IH_RESERVE: the grower would make them again)
static void ih_sweep(uint64_t now) {
    if (!g_ih_n) return;
    uint32_t ng = 0; uint64_t age = ih_age_now(); uint32_t keep = (uint32_t)ih_keep_now();
    pthread_mutex_lock(&g_ih_mu);
    for (;;) {
        int o = -1;   // the longest empty block past the age whose type and kind keep IH_EMPTY_KEEP others (fewer and sooner under memory pressure: ih_keep_now, ih_age_now)
        for (uint32_t i = 0; i < g_ih_n; i++) {
            ih_blk *b = g_ih[i]; if (!b->empty_since || now - b->empty_since < age || (o >= 0 && b->empty_since >= g_ih[o]->empty_since)) continue;
            if (ih_empty(b->type, b->cls) > keep) o = (int)i;
        }
        if (o < 0 || ng >= 16) break;
        ih_blk *b = g_ih[o]; memmove(&g_ih[o], &g_ih[o + 1], (g_ih_n - (uint32_t)o - 1) * sizeof *g_ih); g_ih_n--;   // (kept in the order made: the older blocks are tried first on a tie)
        for (int k = 0; k < 2; k++) if (b == g_ih_drain_b[k]) { g_ih_drain_b[k] = NULL; g_ih_drained[k]++; }   // (emptied while drained)
        mem_free_later(b->mem); ih_done(&b->l); free(b); g_ih_freed++; ng++;
    }
    pthread_mutex_unlock(&g_ih_mu);
}
static void ih_stat(void) {   // the periodic line (mtl_mem_stat)
    if (!ih_on()) return;
    pthread_mutex_lock(&g_ih_mu);
    uint64_t fr = 0, lg = 0; uint32_t empty = 0, nr = 0;
    uint32_t nk[2] = {0, 0}; uint64_t fk[2] = {0, 0};
    for (uint32_t i = 0; i < g_ih_n; i++) { fr += g_ih[i]->l.free; nr += g_ih[i]->l.n; empty += g_ih[i]->empty_since != 0; uint64_t x = ih_largest(&g_ih[i]->l); if (x > lg) lg = x; nk[g_ih[i]->cls & 1]++; fk[g_ih[i]->cls & 1] += g_ih[i]->l.free; }
    uint32_t fq[2][4] = {{0}};   // blocks of each kind by the share of them in use: under a quarter, a half, three quarters, more (an empty one counts in the first)
    for (uint32_t i = 0; i < g_ih_n; i++) { const ih_list *l = &g_ih[i]->l; uint32_t q = (uint32_t)(4 * (l->size - l->free) / (l->size ? l->size : 1)); fq[g_ih[i]->cls & 1][q > 3 ? 3 : q]++; }
    uint32_t n = g_ih_n; uint64_t ah = g_ih_ahead, ahns = g_ih_ahead_ns;
    pthread_mutex_unlock(&g_ih_mu);
    LOG("[vk] image heap: %u blocks of %llu MB (%u empty), %.0f MB free in %u ranges (largest %.1f MB); shared GPU textures %u blocks, %.0f MB free, the rest %u, %.0f MB free; %llu ranges taken, %llu blocks made (by the replay %llu, %.0f ms; ahead %llu, %.0f ms), %llu let go, "
        "%llu images with memory of their own by the driver's wish, %llu ranges lost (cumulative)",
        n, (unsigned long long)(IH_BLOCK >> 20), empty, fr / 1048576.0, nr, lg / 1048576.0, nk[1], fk[1] / 1048576.0, nk[0], fk[0] / 1048576.0, (unsigned long long)g_ih_taken, (unsigned long long)g_ih_blocks, (unsigned long long)g_ih_sync, g_ih_alloc_ns / 1e6,
        (unsigned long long)ah, ahns / 1e6, (unsigned long long)g_ih_freed, (unsigned long long)g_ih_ded, (unsigned long long)g_ih_lost);
    LOG("[vk] image heap blocks by the share in use (under 1/4, 1/2, 3/4, more): shared GPU textures %u %u %u %u, the rest %u %u %u %u; drained: shared GPU textures' %llu (%llu "
        "of them emptied and let go), the rest's %llu (%llu; %.0f MB of textures made again from guest memory), given up %llu (cumulative; DM_VK_IMAGE_HEAP_DRAIN)",
        fq[1][0], fq[1][1], fq[1][2], fq[1][3], fq[0][0], fq[0][1], fq[0][2], fq[0][3], (unsigned long long)g_ih_drains[1], (unsigned long long)g_ih_drained[1],
        (unsigned long long)g_ih_drains[0], (unsigned long long)g_ih_drained[0], g_ih_drain_bytes / 1048576.0, (unsigned long long)g_ih_drain_left);
}
