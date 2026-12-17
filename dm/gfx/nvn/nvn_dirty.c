// Write-protect dirty-page tracking for guest memory: pool pages of packaged textures (CPU writes, GPU reads) are set read-only after upload, and as soon as the game writes it faults -> mark dirty, unprotect;
// before use, check the write generation of the covered pages and re-upload if newer than at upload time. NVN semantics: a texture descriptor points to pool memory, and the GPU reads the current content every time
// (measured: the game writes streamed assets into texture storage that is still being sampled, without re-registering).
// Signal handler constraint: the page-fault path uses only atomic operations and mprotect, no allocation, no locks.
#include "nvn_dirty.h"
#include "range_index.h"
#include "../../host/dm.h"
#include <stdatomic.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <mach/mach_time.h>
#include <sched.h>

// Order of page state and mprotect: the side changing protection first sets the state to BUSY and sets the final state only after mprotect has landed; other threads wait when they see BUSY.
//   set read-only: NONE -> BUSY -> mprotect(read-only) -> PROT; unprotect: PROT -> BUSY -> mprotect(writable) -> NONE.
// Invariant: a page whose state is NONE is always writable, one whose state is PROT is always read-only. Setting read-only used to be "record PROT, then mprotect"; in between, another thread's unprotect-before-write
// (the movie decoder thread writing a frame into texture storage, a disk read into a guest buffer) could set the state back to NONE, then the mprotect landed => the page read-only with state NONE: a game thread writing it got only
// "re-execute" from the fault handler and spun forever; a host system call reading into it saw NONE in prep_write, skipped, and failed with EFAULT (reproduced by t_dirty_race).
// BUSY lasts at most one mprotect (plus a few atomic writes when setting read-only). The wait is capped at BUSY_WAIT_MS and reports red beyond it: in the fault handler it then returns "not our page" so the crash handler reports truthfully
// OPEN (nvn_dirty_open): protected, made writable for a moment without counting as written; a host write takes it as it takes a protected page.
enum { PG_NONE = 0, PG_PROT = 1, PG_BUSY = 2, PG_OPEN = 3 };
enum { BUSY_WAIT_MS = 2000 };
// Android tags heap pointers in the top byte (TBI, 0xb4... from Scudo), while the kernel's si->si_addr in SIGSEGV strips the tag.
// Keep the original tagged pointer in range_t for memory accesses/mprotect, and untag for all address comparisons and page-index math.
static inline uintptr_t dirty_untag(uintptr_t a) {
#if defined(__ANDROID__)
    return a & 0x00ffffffffffffffULL;
#else
    return a;
#endif
}
// Tracked ranges = the memory pools (registered by MemoryPoolInitialize). After a pool is destroyed its live=0 slot is reused; the signal handler scans without locks.
// The table grows in blocks of 1,024 slots, up to 262,144; a block is never moved or freed, so the signal handler reads it without locks. A pool past the end goes untracked: its textures count
// as dirty and are re-uploaded at every use. The table was a fixed 256 slots (Zelda has about 300 pools at the title), then a fixed 4,096, and Breath of the Wild reaches 4,006 pools in its first
// shrine. The scans only cover slots in use, so the capacity itself costs nothing
enum { BLK_SHIFT = 10, BLK = 1 << BLK_SHIFT, NBLK = 256, MAX_RANGE = BLK * NBLK };
// Ranges are rounded to host pages (16 KB) but guest memory pools are only 4 KB aligned: adjacent pools share their first / last pages, so one address can fall in several registered ranges.
// So: "is this texture tracked" looks for a range that holds its whole span; a fault / host pre-write unprotects and stamps every range covering that page; pool destruction identifies its range by the pool's exact start mem.
// (Previously the first range containing the address was always taken: two SMBW ASTC 6x5 textures whose pool's first page is shared with a small preceding pool were judged untracked and re-uploaded on every use, about 6 MB per frame)
// born: the clock when the range was registered. A page's generation starts at 0 then, so a stamp taken before that (content checked in a pool this memory held before, or while
// it was in no pool) could not see a write made in between: the old pool's pages were made writable when it was destroyed, and the game wrote the next pool's data into them
// without a fault. A stamp older than born therefore counts as written (nvn_dirty_since_cached, nvn_dirty_since_except)
// gsum: per run of GSUM_PAGES pages, at least the largest generation of its pages (stamp_page raises it with theirs), so that a check (nvn_dirty_since_cached) passes over
// a run left unwritten since its stamp with one load. Android's texture checks walked every page of large textures: the page loop was 3.4 % of Ocarina of Time's replay
// thread in its save scene on the Odin 3 (dm/android/sprof.c)
enum { GSUM_SHIFT = 6, GSUM_PAGES = 1 << GSUM_SHIFT };
typedef struct { uintptr_t base, end, mem; _Atomic uint8_t *state; _Atomic uint64_t *gen, *cgen, *gsum; _Atomic(_Atomic uint8_t *) sparse; size_t cap; _Atomic int live; uint64_t born; } range_t;   // sparse: per page, protected for a placement sparse tile (nvn_dirty_protect_sparse)
static _Atomic(range_t *) g_blk[NBLK];
static inline range_t *rg(int i) { return &atomic_load_explicit(&g_blk[i >> BLK_SHIFT], memory_order_acquire)[i & (BLK - 1)]; }
static _Atomic int g_nr;
static uintptr_t g_pg, g_shift;
static _Atomic uint64_t g_now = 1;
static _Atomic uint64_t g_faults, g_preps;
static _Atomic uint64_t g_adds_total;
static _Atomic int g_live, g_live_peak;   // number of registered pools and peak (for the memory readout line)
void nvn_dirty_stat(int *live, int *peak, int *cap) { *live = atomic_load(&g_live); *peak = atomic_load(&g_live_peak); *cap = MAX_RANGE; }
static _Atomic int g_overflow_logged;
static pthread_mutex_t g_slot_mu = PTHREAD_MUTEX_INITIALIZER;   // Pool creation, retirement and protection serialize descriptor lifetime; the page-fault path does not touch this mutex
static _Atomic uint64_t g_mp_calls, g_mp_pages, g_mp_ticks;   // This module's mprotect: call count, pages covered, time spent (mach timebase, safe in the page-fault path too)
static void mp(uintptr_t a, size_t len, int prot) {
    uint64_t t = mach_absolute_time(); mprotect((void *)a, len, prot);
    atomic_fetch_add(&g_mp_ticks, mach_absolute_time() - t); atomic_fetch_add(&g_mp_calls, 1); atomic_fetch_add(&g_mp_pages, len >> g_shift);
}

static mach_timebase_info_data_t g_tb;   // obtained when the first pool is registered (the fault path only multiplies and divides)
static _Atomic int g_busy_red;
// Wait for this page to leave BUSY. Returns 1 = it has left; 0 = waited past the limit (reported red once). Usable in a signal handler: only atomic reads, mach_absolute_time and sched_yield
static int busy_wait(range_t *r, uintptr_t p) {
    uint64_t t0 = 0;
    for (unsigned n = 1; atomic_load(&r->state[p]) == PG_BUSY; n++) {
        if (n & 0x3ff) continue;
        uint64_t now = mach_absolute_time(); if (!t0) t0 = now;
        if ((now - t0) * g_tb.numer / g_tb.denom > (uint64_t)BUSY_WAIT_MS * 1000000ull) {
            if (!atomic_exchange(&g_busy_red, 1)) LOG("[RED] dirty-page tracking: page %p stuck 'busy' for over %d ms (the thread changing its protection has not finished), no longer waiting", (void *)(r->base + (p << g_shift)), BUSY_WAIT_MS);
            return 0; }
        sched_yield();
    }
    return 1;
}
static int live_at(int i) { return atomic_load_explicit(&rg(i)->live, memory_order_acquire); }
static _Atomic uint64_t g_rgen;   // registrations and retirements (below, with prep_write)
// The live ranges sorted by base (range_index.h), kept per thread and made again when g_rgen has moved: a host write the remembered sets miss (prep_write) and a span the one-range
// memo misses (find_span) look their ranges up there instead of walking every one. Ocarina of Time registers about 4,500 ranges; on a Galaxy Z Fold 8 in Kokiri Forest the walks
// for its completion thread's counter reports and write-backs were about 8 ms of that thread's 10-11 ms a frame. Never made from the fault handler (it allocates): on_fault walks
static __thread ri_t t_ri;
static int ri_build(ri_t *x, uint64_t gen) {   // 0: no memory (the caller walks every range)
    int n = atomic_load(&g_nr);
    if (!ri_reserve(x, n)) return 0;
    for (int i = 0; i < n; i++) if (live_at(i)) { range_t *r = rg(i); ri_add(x, dirty_untag(r->base), dirty_untag(r->end), i); }
    ri_sort(x); x->gen = gen; return 1;
}
static ri_t *ri_now(void) { uint64_t gen = atomic_load_explicit(&g_rgen, memory_order_acquire); ri_t *x = &t_ri; return x->gen == gen || ri_build(x, gen) ? x : NULL; }
// The registered range that holds all of [a, a+len) (used for a texture's tracking / protection / dirty check)
static _Atomic int g_span_last;   // the last range found: looks come in runs over one pool, and a scan of Mario Kart World's 5,000 pools per look took a quarter of its submit thread's time
static range_t *find_span(uintptr_t a, size_t len) {
    a = dirty_untag(a);
    int n = atomic_load(&g_nr), k = atomic_load_explicit(&g_span_last, memory_order_relaxed);
    if (k < n) { range_t *r = rg(k); if (live_at(k) && a >= dirty_untag(r->base) && a + len <= dirty_untag(r->end)) return r; }
    const ri_t *x = ri_now();
    if (x) {   // (a range registered since the index was made holds nothing protected or stamped yet: not finding it reads as untracked, as before its registration)
        for (int j = ri_first(x, a); j < x->n && x->e[j].lo <= a; j++) { int i = x->e[j].idx; range_t *r = rg(i);
            if (live_at(i) && a >= dirty_untag(r->base) && a + len <= dirty_untag(r->end)) { atomic_store_explicit(&g_span_last, i, memory_order_relaxed); return r; } }
        return NULL;
    }
    for (int i = 0; i < n; i++) { range_t *r = rg(i); if (live_at(i) && a >= dirty_untag(r->base) && a + len <= dirty_untag(r->end)) { atomic_store_explicit(&g_span_last, i, memory_order_relaxed); return r; } }
    return NULL;
}
static void stamp_page(range_t *r, uintptr_t p) {
    uint64_t g = atomic_fetch_add(&g_now, 1) + 1; _Atomic uint64_t *s = &r->gsum[p >> GSUM_SHIFT];
    for (uint64_t o = atomic_load_explicit(s, memory_order_relaxed); o < g && !atomic_compare_exchange_weak_explicit(s, &o, g, memory_order_relaxed, memory_order_relaxed);) {}   // (the run's first: a check that finds it clean skips the page)
    atomic_store(&r->gen[p], g);
    // Publish completion after the generation: a checker may have cached "clean" using the incremented clock before the generation store. Both fault and host-write paths
    // must invalidate that cached clock, as the page stays writable until the next upload protects it again.
    atomic_fetch_add(&g_now, 1);
}
static _Atomic uint64_t g_sparse_writes;   // writes to pages protected for a placement sparse tile (nvn_dirty_sparse_writes)
static void sparse_note(range_t *r, uintptr_t p) { _Atomic uint8_t *sp = atomic_load(&r->sparse); if (sp && atomic_exchange(&sp[p], 0)) atomic_fetch_add(&g_sparse_writes, 1); }
static void unprotect_page(range_t *r, uintptr_t p) {   // The caller has already changed the state from PROT to BUSY
    mp(r->base + (p << g_shift), g_pg, PROT_READ | PROT_WRITE);
    stamp_page(r, p); sparse_note(r, p);
    atomic_store(&r->state[p], PG_NONE);
}
// Take a protected or open page for unprotecting (-> BUSY): 1 = taken; 0 = not, with the state found in *st
static int take_page(range_t *r, uintptr_t p, uint8_t *st) {
    *st = PG_PROT;
    if (atomic_compare_exchange_strong(&r->state[p], st, PG_BUSY)) return 1;
    return *st == PG_OPEN && atomic_compare_exchange_strong(&r->state[p], st, PG_BUSY);
}
// Unprotect one page of a range: if protected, unprotect and stamp it; if another thread is changing its protection, wait for it to finish and look again -- if the other side was setting read-only, the page is PROT after the wait and still has to be unprotected
// (an unprotect-before-write never reaches the fault handler, so it must be done here). Returns 1 = this page is managed by this module; 0 = it is not, or the wait on BUSY timed out
static int release_page(range_t *r, uintptr_t p, _Atomic uint64_t *count) {
    for (;;) {
        uint8_t st;
        if (take_page(r, p, &st)) { unprotect_page(r, p); if (count) atomic_fetch_add(count, 1); return 1; }
        if (st != PG_BUSY) return atomic_load(&r->gen[p]) != 0;   // already NONE: just unprotected by another thread (the fault happened before the unprotect) -> re-execute; pages never protected are not ours
        if (!busy_wait(r, p)) return 0;
    }
}
// The fault handler's index: the same sorted ranges, in one of two buffers made under g_slot_mu by protect_in (fi_refresh, which the handler can't do: it allocates and sorts)
// and published by pointer. A buffer is made again only while it is not the published one; its seq is odd while it is being made, and a handler that read it across a change
// (seq moved) walks every range instead, as it does when the index is older than g_rgen. Arrays outgrown are not freed, since a handler may still be reading them (as the page
// tables above): one block per size, grown by half. Made again only after a fault had to walk (g_fi_walks), so registrations in a burst, as at a load, don't make one each.
// A guest write to a protected page walked about 4,500 ranges in Ocarina of Time: 24 us a fault on a Galaxy Z Fold 8 in Kokiri Forest, where the uniform buffers' stamps
// (gfx_vk_draw.inc ucopy) protect pages the game writes every frame
typedef struct { int cap; ri_e *e; uintptr_t *mx; } fi_arr;
typedef struct { _Atomic uint64_t seq; uint64_t gen; _Atomic int n; _Atomic(fi_arr *) arr; } fi_t;
static fi_t g_fib[2]; static _Atomic(fi_t *) g_fi; static _Atomic uint64_t g_fi_walks;
static void fi_refresh(void) {   // g_slot_mu held
    uint64_t gen = atomic_load_explicit(&g_rgen, memory_order_acquire); fi_t *p = atomic_load_explicit(&g_fi, memory_order_acquire);
    if ((p && p->gen == gen) || !atomic_load_explicit(&g_fi_walks, memory_order_relaxed)) return;
    fi_t *q = p == &g_fib[0] ? &g_fib[1] : &g_fib[0]; fi_arr *ar = atomic_load_explicit(&q->arr, memory_order_relaxed); int n = atomic_load(&g_nr);
    atomic_fetch_add_explicit(&q->seq, 1, memory_order_relaxed); atomic_thread_fence(memory_order_release);   // odd: a handler reading q looks again
    if (!ar || ar->cap < n) {
        int c = n + n / 2 + 64; fi_arr *na = malloc(sizeof *na + (size_t)c * (sizeof *na->e + sizeof *na->mx));
        if (!na) { atomic_thread_fence(memory_order_release); atomic_fetch_add_explicit(&q->seq, 1, memory_order_relaxed); return; }   // (unchanged, still stale: not published)
        na->cap = c; na->e = (ri_e *)(na + 1); na->mx = (uintptr_t *)(na->e + c); ar = na; atomic_store_explicit(&q->arr, na, memory_order_relaxed);
    }
    ri_t t = {gen, 0, ar->cap, ar->e, ar->mx};
    for (int i = 0; i < n; i++) if (live_at(i)) { range_t *r = rg(i); ri_add(&t, dirty_untag(r->base), dirty_untag(r->end), i); }
    ri_sort(&t); q->gen = gen; atomic_store_explicit(&q->n, t.n, memory_order_relaxed);
    atomic_thread_fence(memory_order_release); atomic_fetch_add_explicit(&q->seq, 1, memory_order_relaxed);
    atomic_store_explicit(&g_fi, q, memory_order_release); atomic_store_explicit(&g_fi_walks, 0, memory_order_relaxed);
}
static int fi_find(uintptr_t a, int *idx, int max) {   // the fault handler: the ranges holding a into idx, how many; -1: walk them all
    fi_t *p = atomic_load_explicit(&g_fi, memory_order_acquire); if (!p) return -1;
    uint64_t s = atomic_load_explicit(&p->seq, memory_order_acquire);
    if ((s & 1) || p->gen != atomic_load_explicit(&g_rgen, memory_order_acquire)) return -1;
    fi_arr *ar = atomic_load_explicit(&p->arr, memory_order_relaxed); int n = atomic_load_explicit(&p->n, memory_order_relaxed), cnt = 0;
    if (!ar || n > ar->cap) return -1;   // (read across a change: the arrays read are whole either way, never freed)
    ri_t t = {0, n, ar->cap, ar->e, ar->mx};
    for (int k = ri_first(&t, a); k < n && ar->e[k].lo <= a; k++) if (ar->e[k].end > a) { if (cnt == max) return -1; idx[cnt++] = ar->e[k].idx; }
    atomic_thread_fence(memory_order_acquire);
    return atomic_load_explicit(&p->seq, memory_order_relaxed) == s ? cnt : -1;
}
// A diagnostic: a write fault inside a watched span calls a hook with the address and the fault's context (nvn_dirty_watch; Android's DM_VK_SB_INPLACE_CHECK names
// the code that writes a buffer the GPU still reads in place). The hook runs in the fault handler: it must not take locks or log
static _Atomic uintptr_t g_wlo[8], g_whi[8]; static _Atomic int g_nw;
void (*nvn_dirty_watch_hook)(uintptr_t addr, void *uc);
void nvn_dirty_watch(const void *addr, size_t len) {
    int i = atomic_fetch_add(&g_nw, 1); if (i >= 8) return;
    uintptr_t a = dirty_untag((uintptr_t)addr); atomic_store(&g_wlo[i], a); atomic_store(&g_whi[i], a + len);
}
// A write fault is the CPU's own write (the game's, or the host's where it did not prepare one): its page's CPU generation takes the generation the release gave it
// (nvn_dirty_cpu_since). A page another thread released first (the fault came before that unprotect) counts too: this write is the CPU's
static int fault_page(range_t *r, uintptr_t p) {
    int o = release_page(r, p, &g_faults);
    if (o) atomic_store(&r->cgen[p], atomic_load(&r->gen[p]));
    return o;
}
static int on_fault(void *addr, int is_write, void *uc) {
    if (!is_write) return 0;
    uintptr_t a = dirty_untag((uintptr_t)addr);
    { int nw = atomic_load(&g_nw); if (nw > 8) nw = 8;
      for (int i = 0; i < nw; i++) if (a >= atomic_load(&g_wlo[i]) && a < atomic_load(&g_whi[i]) && nvn_dirty_watch_hook) { nvn_dirty_watch_hook(a, uc); break; } } int ours = 0, n = atomic_load(&g_nr), idx[16], nf = fi_find(a, idx, 16);
    if (nf >= 0) {   // (each checked again against its range: a slot reused since is not ours)
        for (int k = 0; k < nf; k++) { range_t *r = rg(idx[k]); if (live_at(idx[k])) { uintptr_t ub = dirty_untag(r->base); if (a >= ub && a < dirty_untag(r->end)) ours |= fault_page(r, (a - ub) >> g_shift); } }
        return ours;
    }
    atomic_fetch_add_explicit(&g_fi_walks, 1, memory_order_relaxed);
    for (int i = 0; i < n; i++)   // Every range sharing the page must be released: releasing only one leaves the other range's state at "protected", and later writes no longer fault and are missed
        { range_t *r = rg(i); if (live_at(i)) { uintptr_t ub = dirty_untag(r->base); if (a >= ub && a < dirty_untag(r->end)) ours |= fault_page(r, (a - ub) >> g_shift); } }
    return ours;
}
// Unprotect pages p..q of a range with one mprotect per run of protected pages (a host write over a whole texture, e.g. WriteTexels, used to make one system call per 16 KB page:
// Link's Awakening, about 275 a frame). Pages another thread is changing are handled one by one after the run so far is finished, so no BUSY page is held while waiting
static void release_pages(range_t *r, uintptr_t p, uintptr_t q, _Atomic uint64_t *count) {
    uintptr_t run = 0; int open = 0;
    for (uintptr_t i = p; i <= q + 1; i++) {
        uint8_t st = PG_NONE; int took = i <= q && take_page(r, i, &st);
        if (took) { if (!open) { run = i; open = 1; } continue; }
        if (open) {
            mp(r->base + (run << g_shift), (i - run) << g_shift, PROT_READ | PROT_WRITE);
            for (uintptr_t k = run; k < i; k++) { stamp_page(r, k); sparse_note(r, k); atomic_store(&r->state[k], PG_NONE); }
            if (count) atomic_fetch_add(count, i - run);
            open = 0;
        }
        if (i <= q && st == PG_BUSY) release_page(r, i, count);   // another thread is changing it: wait, then unprotect it if it ended up protected
    }
}
// The ranges covering the pages of a host write, remembered per thread for the next write to the same pages while no pool was registered or retired since (g_rgen): a scan of
// every registered range for each write cost 14.8 us on a Galaxy Z Fold 8 in Ocarina of Time's Kokiri Forest, where the completion thread writes about 2,200 counter reports a frame,
// 16 bytes each at the next address of one pool (about 30 ms a frame on that thread, which then retired chunks slower than the GPU finished them, and the GPU went idle between them).
// A page's ranges change only at a registration or a retirement, and a range registered since has no protected page yet, so a set remembered before it is still right to release
static _Atomic uint64_t g_rgen = 1;   // registrations and retirements so far, + 1 (nvn_dirty_add_range, nvn_dirty_remove_range)
enum { PW_MAX = 4, PW_N = 32 };   // ranges a page can be in (adjacent pools share their rounded boundary pages; more are not remembered); page spans remembered, by their first page
typedef struct { uint64_t gen; uintptr_t lo, hi; int n, idx[PW_MAX]; } pw_t;
// A host write prepared by a thread inside nvn_dirty_gpu_writes(1) is the GPU's, already made through its own mapping (a storage buffer written in place in its placed
// pool, Android's gfx_vk_gmem_inplace.inc gm_ip_done): its protected pages are stamped written but stay protected, so the CPU's next write to them still faults and is
// told apart (nvn_dirty_cpu_since). Unprotecting them, as a CPU write needs, hid the game's later CPU writes to a buffer the GPU also writes
static __thread int t_gpu_w;
static _Atomic uint64_t g_gpu_marks;
void nvn_dirty_gpu_writes(int on) { t_gpu_w = on; }
static void mark_pages(range_t *r, uintptr_t p, uintptr_t q) {
    for (uintptr_t i = p; i <= q; i++)
        for (;;) {
            uint8_t st = atomic_load(&r->state[i]);
            if (st == PG_PROT) { stamp_page(r, i); sparse_note(r, i); atomic_fetch_add(&g_gpu_marks, 1); break; }   // (a fault meanwhile releases it as usual, stamped again)
            if (st == PG_OPEN) { release_page(r, i, &g_preps); break; }   // (writable already: as before)
            if (st != PG_BUSY || !busy_wait(r, i)) break;   // NONE: written since its last protect, as before; BUSY: looked at again once settled
        }
}
static __thread pw_t t_pw[PW_N];
static void prep_write(void *addr, size_t len) {
    uintptr_t a = dirty_untag((uintptr_t)addr), e = a + len;
    if (!len) return;
    uintptr_t lo = a & ~(g_pg - 1), hi = (e + g_pg - 1) & ~(g_pg - 1); uint64_t gen = atomic_load_explicit(&g_rgen, memory_order_acquire);
    pw_t *c = &t_pw[(lo >> g_shift) % PW_N];
    int n = atomic_load(&g_nr), cached = c->gen == gen && lo >= c->lo && hi <= c->hi;
    if (!cached) { c->gen = gen; c->lo = lo; c->hi = hi; c->n = 0; }
    ri_t *x = cached ? NULL : ri_now(); int ix = x != NULL;   // the walk goes through the index, from its first entry that can reach lo
    for (int k = cached ? 0 : ix ? ri_first(x, lo) : 0; k < (cached ? c->n : ix ? x->n : n); k++) {
        if (ix && x->e[k].lo >= hi) break;   // (sorted by base: no later entry reaches the write)
        int i = cached ? c->idx[k] : ix ? x->e[k].idx : k; range_t *r = rg(i);
        if (!live_at(i)) continue;
        uintptr_t ub = dirty_untag(r->base), ue = dirty_untag(r->end);
        if (hi <= ub || lo >= ue) continue;   // (base and end are page-aligned: the pages overlap when the bytes do)
        if (!cached) { if (c->n < PW_MAX) c->idx[c->n++] = i; else c->gen = 0; }
        uintptr_t l = a > ub ? a : ub, h = e < ue ? e : ue;
        if (t_gpu_w) mark_pages(r, (l - ub) >> g_shift, (h - 1 - ub) >> g_shift);
        else release_pages(r, (l - ub) >> g_shift, (h - 1 - ub) >> g_shift, &g_preps);
    }
}

void nvn_dirty_add_range(const void *mem, size_t size) {
    static int inited;
    if (!inited) { inited = 1; g_pg = (uintptr_t)getpagesize(); g_shift = __builtin_ctzl(g_pg); mach_timebase_info(&g_tb); dm_fault_hook_register(on_fault); dm_guest_write_prep_register(prep_write); }
    atomic_fetch_add(&g_adds_total, 1);
    pthread_mutex_lock(&g_slot_mu);
    int n = atomic_load(&g_nr);
    int slot = -1;
    for (int i = 0; i < n; i++) if (!live_at(i)) { slot = i; break; }
    if (slot < 0) {
        if (n >= MAX_RANGE) {
            int expected = 0;
            if (atomic_compare_exchange_strong(&g_overflow_logged, &expected, 1)) LOG("[RED] dirty-page tracking ranges are full (%d), pool %p not tracked", MAX_RANGE, mem);
            pthread_mutex_unlock(&g_slot_mu); return;
        }
        slot = n;
        if (!atomic_load_explicit(&g_blk[n >> BLK_SHIFT], memory_order_acquire)) {   // published before g_nr counts the slot (the scans read g_nr first)
            range_t *b = calloc(BLK, sizeof *b); if (!b) die("dirty-page tracking range table allocation failed (block %d)", n >> BLK_SHIFT);
            atomic_store_explicit(&g_blk[n >> BLK_SHIFT], b, memory_order_release);
        }
    }
    { int lv = atomic_fetch_add(&g_live, 1) + 1, pk = atomic_load(&g_live_peak); while (lv > pk && !atomic_compare_exchange_weak(&g_live_peak, &pk, lv)) {} }
    range_t *r = rg(slot);
    uintptr_t base = (uintptr_t)mem & ~(g_pg - 1), end = ((uintptr_t)mem + size + g_pg - 1) & ~(g_pg - 1);
    size_t np = (end - base) >> g_shift;
    _Atomic uint8_t *state = r->state;
    _Atomic uint64_t *gen = r->gen, *cgen = r->cgen, *gsum = r->gsum; size_t ns = (np + GSUM_PAGES - 1) >> GSUM_SHIFT;
    if (r->cap < np) {
        state = calloc(np, 1); gen = calloc(np, sizeof *gen); cgen = calloc(np, sizeof *cgen); gsum = calloc(ns, sizeof *gsum);
        if (!state || !gen || !cgen || !gsum) die("dirty-page table allocation failed (%zu pages)", np);
        // The old array is not freed: the signal handler may still have a very brief stale reader; leak = 9 bytes per page.
        atomic_store(&r->sparse, NULL);   // sized for the old cap, not freed for the same reason
        r->cap = np;
    } else {
        memset((void *)state, 0, np); memset((void *)gen, 0, np * sizeof *gen); memset((void *)cgen, 0, np * sizeof *cgen); memset((void *)gsum, 0, ns * sizeof *gsum);
        _Atomic uint8_t *sp = atomic_load(&r->sparse); if (sp) memset((void *)sp, 0, np);
    }
    r->base = base; r->end = end; r->mem = (uintptr_t)mem; r->state = state; r->gen = gen; r->cgen = cgen; r->gsum = gsum;
    r->born = atomic_fetch_add(&g_now, 1) + 1; atomic_fetch_add(&g_now, 1);   // published by the release store of live below; stamps taken from now on are past it
    if (slot == n) atomic_store(&g_nr, n + 1);
    atomic_store_explicit(&r->live, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_rgen, 1, memory_order_release);   // (prep_write's remembered ranges)
    pthread_mutex_unlock(&g_slot_mu);
}
// Pool destruction: first restore still-protected pages to writable (the pool memory may be reused for something else once returned to the game), then mark invalid
void nvn_dirty_remove_range(const void *mem) {
    pthread_mutex_lock(&g_slot_mu);
    range_t *r = NULL; int n = atomic_load(&g_nr);
    uintptr_t umem = dirty_untag((uintptr_t)mem);
    for (int i = 0; i < n && !r; i++) if (live_at(i) && dirty_untag(rg(i)->mem) == umem) r = rg(i);   // Match by the pool's exact start: an adjacent pool sharing a page may have the same rounded base
    if (r) { prep_write((void *)r->base, r->end - r->base); atomic_store_explicit(&r->live, 0, memory_order_release); atomic_fetch_sub(&g_live, 1); atomic_fetch_add_explicit(&g_rgen, 1, memory_order_release); }
    pthread_mutex_unlock(&g_slot_mu);
}
// A zero-copy Metal buffer made while any of its pages is read-only drops every GPU write through it, with no error, even to pages never protected and even once its pages are writable again;
// one made over writable pages keeps working when they are protected later (M4 Pro probe; LEGO Star Wars: The Skywalker Saga's font copies inside its 1.4 GB pool, issue #1591). So the protected
// pages of [addr, addr + len) are opened for the buffer: nvn_dirty_open makes them writable without counting them as written, the buffer is made, and nvn_dirty_close protects them again and
// counts as written only the pages whose bytes changed meanwhile (a write to an open page does not fault, so their hash before and after is what sees it). Counting every opened page as written
// (2d544e0d) read every packaged texture there again, though nothing wrote it: 34 on Ocarina of Time's village walk, 4,038 in its first load on a contributor's build that makes chunks there,
// and storage the GPU drew into lost its content (LEGO's 3D picture went black). A host write to an open page takes it as a protected one (stamped, left writable, not protected again). No protection starts between open and close:
// protection and pool retirement wait meanwhile (g_slot_mu, under which a page cannot become protected); the page-fault path takes no lock and is not held up
typedef struct { range_t *r; uintptr_t p; uint64_t h; } open_pg;
static open_pg *g_open; static size_t g_nopen, g_copen;   // the pages nvn_dirty_open opened, by range and then page; g_slot_mu held
static _Atomic uint64_t g_opened, g_open_changed;
static uint64_t page_hash(const void *page) {   // xxHash64's rounds over a page's four lanes: a change to any word changes it, and changes to several cancel only by chance (2^-64)
    const uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, *w = page;
    uint64_t a = P1 + P2, b = P2, c = 0, d = -P1;
    for (size_t i = 0, n = g_pg / 8; i < n; i += 4) {
        a = __builtin_rotateleft64(a + w[i] * P2, 31) * P1; b = __builtin_rotateleft64(b + w[i + 1] * P2, 31) * P1;
        c = __builtin_rotateleft64(c + w[i + 2] * P2, 31) * P1; d = __builtin_rotateleft64(d + w[i + 3] * P2, 31) * P1;
    }
    uint64_t h = __builtin_rotateleft64(a, 1) + __builtin_rotateleft64(b, 7) + __builtin_rotateleft64(c, 12) + __builtin_rotateleft64(d, 18);
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P1; return h ^ (h >> 32);
}
static void open_add(range_t *r, uintptr_t p, uint64_t h) {
    if (g_nopen == g_copen) {
        size_t cap = g_copen ? 2 * g_copen : 1024; open_pg *grown = realloc(g_open, cap * sizeof *g_open);
        if (!grown) die("dirty-page tracking: out of memory for %zu open pages", cap);
        g_open = grown; g_copen = cap;
    }
    g_open[g_nopen++] = (open_pg){r, p, h};
}
void nvn_dirty_open(const void *addr, size_t len) {
    pthread_mutex_lock(&g_slot_mu);
    g_nopen = 0;
    uintptr_t a = dirty_untag((uintptr_t)addr), e = a + len; int n = atomic_load(&g_nr);
    for (int k = 0; len && k < n; k++) {
        range_t *r = rg(k);
        if (!live_at(k)) continue;
        uintptr_t ub = dirty_untag(r->base), ue = dirty_untag(r->end);
        if (e <= ub || a >= ue) continue;
        uintptr_t lo = a > ub ? a : ub, hi = e < ue ? e : ue, p = (lo - ub) >> g_shift, q = (hi - 1 - ub) >> g_shift, run = 0; int open = 0;
        for (uintptr_t i = p; i <= q + 1; i++) {
            // A protected page is read-only and, with g_slot_mu held, stays protected until someone unprotects it: hashed first, then taken; one unprotected meanwhile is not ours
            uint8_t st = i <= q ? atomic_load(&r->state[i]) : PG_NONE; int took = 0;
            if (st == PG_PROT) {
                uint64_t h = page_hash((const void *)(r->base + (i << g_shift)));
                if ((took = atomic_compare_exchange_strong(&r->state[i], &st, PG_BUSY))) open_add(r, i, h);
            }
            if (took) { if (!open) { run = i; open = 1; } continue; }
            if (open) {
                mp(r->base + (run << g_shift), (i - run) << g_shift, PROT_READ | PROT_WRITE);
                for (uintptr_t j = run; j < i; j++) atomic_store(&r->state[j], PG_OPEN);
                open = 0;
            }
            if (st == PG_BUSY) busy_wait(r, i);   // being unprotected: writable once it is done (with g_slot_mu held nothing protects it), and the buffer must not be made before
        }
    }
    atomic_fetch_add(&g_opened, g_nopen);
}
void nvn_dirty_close(void) {
    size_t changed = 0;
    for (size_t j = 0; j < g_nopen; ) {
        // A run: one range's consecutive pages still open. A page a host write took meanwhile (stamped, left writable) ends the run and is left as it is
        range_t *r = g_open[j].r; size_t s = j;
        for (uint8_t st = PG_OPEN; j < g_nopen && g_open[j].r == r && g_open[j].p == g_open[s].p + (j - s) && atomic_compare_exchange_strong(&r->state[g_open[j].p], &st, PG_BUSY); st = PG_OPEN) j++;
        if (j == s) { j++; continue; }
        mp(r->base + (g_open[s].p << g_shift), (j - s) << g_shift, PROT_READ);   // protected again first: a write from here on faults as usual, and the bytes stay as hashed below
        for (size_t k = s; k < j; k++) atomic_store(&r->state[g_open[k].p], PG_PROT);
        for (size_t k = s; k < j; k++)
            if (page_hash((const void *)(r->base + (g_open[k].p << g_shift))) != g_open[k].h) { stamp_page(r, g_open[k].p); sparse_note(r, g_open[k].p); changed++; }
    }
    atomic_fetch_add(&g_open_changed, changed);
    g_nopen = 0;
    pthread_mutex_unlock(&g_slot_mu);
}
void nvn_dirty_open_stats(uint64_t *opened, uint64_t *changed) { *opened = atomic_load(&g_opened); *changed = atomic_load(&g_open_changed); }
int nvn_dirty_tracked(const void *addr, size_t len) {
    return find_span((uintptr_t)addr, len) != NULL;
}
// The tracked range holding [addr, addr+len), as a handle a caller keeps (packaged textures: the scan over every range ran twice per texture lookup). NULL = untracked
const void *nvn_dirty_span(const void *addr, size_t len) { return len ? find_span((uintptr_t)addr, len) : NULL; }
// Set read-only: mark the pages BUSY first and mark them PROT only after mprotect has landed (for the order and the invariant see the state notes at the top of the file)
static void protect_in(const void *span, const void *addr, size_t len) {
    // Keep this descriptor live through the last mprotect. Retirement restores
    // RW under this same mutex; it must not finish between lookup and PG_BUSY.
    pthread_mutex_lock(&g_slot_mu);
    fi_refresh();   // (the pages about to be protected fault next)
    range_t *r = (range_t *)span; uintptr_t ua = dirty_untag((uintptr_t)addr);
    if (!len) r = NULL;
    else if (!r || !atomic_load_explicit(&r->live, memory_order_acquire) || ua < dirty_untag(r->base) || ua + len > dirty_untag(r->end)) r = find_span((uintptr_t)addr, len);
    if (!r) { pthread_mutex_unlock(&g_slot_mu); return; }
    uintptr_t a = dirty_untag((uintptr_t)addr), ub = dirty_untag(r->base), p = (a - ub) >> g_shift, q = (a + len - 1 - ub) >> g_shift;
    // Consecutive pages are merged into one mprotect (per-page calls reach thousands per frame on the first upload of large textures; character select page startup frame 5: 4888 calls).
    // Pages already PROT / BUSY break the consecutive run: do not protect again, and do not touch pages another thread is changing.
    // A BUSY page is waited out (the run so far is protected first, so none of ours is BUSY meanwhile) and looked at again: an unprotect in progress leaves the page writable
    // with a generation the caller's stamp may cover, so skipped, its later writes never faulted and the texture stayed stale (MacNativeGames a166602)
    uintptr_t run = 0; int open = 0;
    for (uintptr_t i = p; i <= q + 1; i++) {
        uint8_t st = PG_NONE;
        int took = i <= q && atomic_compare_exchange_strong(&r->state[i], &st, PG_BUSY);
        if (took && !open) { run = i; open = 1; }
        if (!took && open) { mp(r->base + (run << g_shift), (i - run) << g_shift, PROT_READ); for (uintptr_t k = run; k < i; k++) atomic_store(&r->state[k], PG_PROT); open = 0; }
        if (!took && i <= q && st == PG_BUSY && busy_wait(r, i)) i--;   // this page again
    }
    pthread_mutex_unlock(&g_slot_mu);
}
void nvn_dirty_protect(const void *addr, size_t len) { protect_in(NULL, addr, len); }
// A caller that keeps its range (nvn_dirty_span) skips the lookup: a uniform buffer stamped again at each rebind after a write (gfx_vk_draw.inc ucopy) looked its pool up among
// about 4,500 ranges each time, past find_span's one-range memo whenever the buffers bound in turn lie in different pools
void nvn_dirty_protect_span(const void *span, const void *addr, size_t len) { protect_in(span, addr, len); }
// As nvn_dirty_protect, for the pages behind a placement sparse tile: a write to one of them moves nvn_dirty_sparse_writes, which nothing else moves, so its textures need no look at their tiles
// until one is written (the page table's walk per look is what this replaces; nvn_mtl.m sparse_look)
void nvn_dirty_protect_sparse(const void *addr, size_t len) {
    nvn_dirty_protect(addr, len);
    pthread_mutex_lock(&g_slot_mu);
    range_t *r = len ? find_span((uintptr_t)addr, len) : NULL;
    if (r) {
        _Atomic uint8_t *sp = atomic_load(&r->sparse);
        if (!sp) { sp = calloc(r->cap, 1); atomic_store(&r->sparse, sp); }
        if (sp) { uintptr_t a = dirty_untag((uintptr_t)addr), ub = dirty_untag(r->base); for (uintptr_t i = (a - ub) >> g_shift, q = (a + len - 1 - ub) >> g_shift; i <= q; i++) atomic_store(&sp[i], 1); }
    }
    pthread_mutex_unlock(&g_slot_mu);
}
uint64_t nvn_dirty_sparse_writes(void) { return atomic_load(&g_sparse_writes); }
uint64_t nvn_dirty_now(void) { return atomic_load(&g_now); }
// A page's generation, read to compare with a stamp. Relaxed: the generations order nothing themselves. A write the check must see was made before the reader's own
// synchronization with the writer (the game's submit and the command queue that brings the draw, a fence), which orders the generation's store before this load too; one
// made while the check runs may be seen or not, with any ordering. As sequentially consistent loads (ldar on arm64) each waited for the one before, with the array's
// pointer read again every page: Android's check of the read-only storage buffers read in place (gfx_vk_gmem_inplace.inc cpw_copy, buffers up to 1 MiB) took 23 % of
// the replay thread's time at Lake Hylia in Ocarina of Time, about 8 ms a frame (dm/android/sprof.c), and this scan 8 % more
static inline uint64_t pg_gen(_Atomic uint64_t *g, uintptr_t i) { return atomic_load_explicit(&g[i], memory_order_relaxed); }
// As nvn_dirty_since, with the caller's last range kept in *span (rechecked, scanned again only if it no longer holds the span; a slot reused by another pool over the same memory
// holds it too, and a stamp older than that pool's registration then counts as written: born): a packaged texture keeps its handle (the scan over every range ran twice per texture lookup), and a sparse texture's page-table walk (hle_nvn.c vpt_walk) asks once per run of
// physical pages, which mostly lie in one pool, where find_span scans every registered range (about 4,300 in a Mario Kart World race)
int nvn_dirty_since_cached(const void **span, const void *addr, size_t len, uint64_t stamp) {
    if (!len) return 0;
    range_t *r = (range_t *)*span; uintptr_t a = dirty_untag((uintptr_t)addr);
    if (!r || !atomic_load_explicit(&r->live, memory_order_acquire) || a < dirty_untag(r->base) || a + len > dirty_untag(r->end)) { r = find_span(a, len); *span = r; }
    if (!r) return 1;   // When untracked, conservatively treat as dirty: better to upload more than to show stale content
    if (stamp < r->born) return 1;   // checked before this pool was registered over the memory: what was written there in between left no generation (born)
    uintptr_t ub = dirty_untag(r->base), p = (a - ub) >> g_shift, q = (a + len - 1 - ub) >> g_shift;
    _Atomic uint64_t *g = r->gen, *gs = r->gsum;
    for (uintptr_t i = p; i <= q;) {   // The generation of the last write before upload is <= the stamp; any later write must be > the stamp
        if (!(i & (GSUM_PAGES - 1)) && q - i >= GSUM_PAGES - 1 && pg_gen(gs, i >> GSUM_SHIFT) <= stamp) { i += GSUM_PAGES; continue; }   // a whole run, none of it written since
        if (pg_gen(g, i) > stamp) return 1;
        i++;
    }
    return 0;
}
int nvn_dirty_since_span(const void *span, const void *addr, size_t len, uint64_t stamp) { return nvn_dirty_since_cached(&span, addr, len, stamp); }
// As nvn_dirty_since_span, for the CPU's writes alone (write faults, fault_page): a page the host prepared or the GPU wrote has moved only its generation. Untracked: 0
int nvn_dirty_cpu_since(const void *span, const void *addr, size_t len, uint64_t stamp) {
    if (!len) return 0;
    range_t *r = (range_t *)span; uintptr_t a = dirty_untag((uintptr_t)addr);
    if (!r || !atomic_load_explicit(&r->live, memory_order_acquire) || a < dirty_untag(r->base) || a + len > dirty_untag(r->end)) r = find_span(a, len);
    if (!r) return 0;
    if (stamp < r->born) return 1;
    uintptr_t ub = dirty_untag(r->base), p = (a - ub) >> g_shift, q = (a + len - 1 - ub) >> g_shift;
    _Atomic uint64_t *cg = r->cgen;
    for (uintptr_t i = p; i <= q; i++) if (pg_gen(cg, i) > stamp) return 1;
    return 0;
}
uint64_t nvn_dirty_gpu_marks(void) { return atomic_load(&g_gpu_marks); }
// The generation of the CPU's first write over [addr, addr + len) since the stamp: the least CPU generation past it among its pages (a page's first write fault after
// its protect gives it the generation, later writes to the open page none), so it says when the write landed, against generations taken elsewhere (nvn_dirty_now).
// 0: no CPU write since the stamp, or untracked
uint64_t nvn_dirty_cpu_first(const void *span, const void *addr, size_t len, uint64_t stamp) {
    if (!len) return 0;
    range_t *r = (range_t *)span; uintptr_t a = dirty_untag((uintptr_t)addr);
    if (!r || !atomic_load_explicit(&r->live, memory_order_acquire) || a < dirty_untag(r->base) || a + len > dirty_untag(r->end)) r = find_span(a, len);
    if (!r) return 0;
    if (stamp < r->born) return r->born;   // (a pool registered over the memory since: written, as nvn_dirty_cpu_since takes it, at its registration)
    uintptr_t ub = dirty_untag(r->base), p = (a - ub) >> g_shift, q = (a + len - 1 - ub) >> g_shift; uint64_t m = 0;
    _Atomic uint64_t *cg = r->cgen;
    for (uintptr_t i = p; i <= q; i++) { uint64_t g = pg_gen(cg, i); if (g > stamp && (!m || g < m)) m = g; }
    return m;
}
int nvn_dirty_since(const void *addr, size_t len, uint64_t stamp) { return nvn_dirty_since_span(NULL, addr, len, stamp); }
// A page counts unless it holds a byte of an excepted range: the host wrote those pages itself (a GPU copy's bytes written into the storage, nvn_mtl.m pkg_copy_absorb), and the caller
// judges any other write into them (none can be told from the host's own by the page's generation)
size_t nvn_dirty_since_except(const void *span, const void *addr, size_t len, uint64_t stamp, const uintptr_t (*ex)[2], int nex, uintptr_t *first) {
    if (!len) return 0;
    range_t *r = (range_t *)span; uintptr_t a = dirty_untag((uintptr_t)addr);
    if (!r || !atomic_load_explicit(&r->live, memory_order_acquire) || a < dirty_untag(r->base) || a + len > dirty_untag(r->end)) r = find_span(a, len);
    if (!r) return SIZE_MAX;
    uintptr_t ub = dirty_untag(r->base), p = (a - ub) >> g_shift, q = (a + len - 1 - ub) >> g_shift; size_t n = 0; int before = stamp < r->born;   // every page counts (born)
    for (uintptr_t i = p; i <= q; i++) {
        if (!before && pg_gen(r->gen, i) <= stamp) continue;
        uintptr_t lo = ub + (i << g_shift), hi = lo + g_pg; int mine = 0;
        for (int k = 0; k < nex && !mine; k++) mine = dirty_untag(ex[k][0]) < hi && dirty_untag(ex[k][1]) > lo;
        if (mine) continue;
        if (!n++ && first) *first = lo < a ? a : lo;
    }
    return n;
}
void nvn_dirty_slot_stats(int *live, int *used_slots, uint64_t *adds_total) {
    int n = atomic_load(&g_nr), active = 0;
    for (int i = 0; i < n; i++) active += live_at(i) != 0;
    *live = active; *used_slots = n; *adds_total = atomic_load(&g_adds_total);
}
void nvn_dirty_stats(uint64_t *faults, uint64_t *preps) { *faults = atomic_load(&g_faults); *preps = atomic_load(&g_preps); }
void nvn_dirty_mp_stats(uint64_t *calls, uint64_t *pages, uint64_t *ns) {
    static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
    *calls = atomic_load(&g_mp_calls); *pages = atomic_load(&g_mp_pages); *ns = atomic_load(&g_mp_ticks) * tb.numer / tb.denom;
}
