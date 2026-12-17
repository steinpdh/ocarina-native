// A freeze window over guest memory: a range made read-only (or, in a pool merge, unmapped for a moment) while the host swaps its backing, gfx_vk_gmem_lazy.inc's chunk
// placements and merges and gfx_vk_fileback.inc's pool file swaps, one at a time (each under its own lock; a merge's swap freezes its range again inside its own window). A
// guest access that faults inside the window waits in the fault handler until the window moves on, then runs again on the new pages.
// The handler sees the window when it looks, not when the fault happened. A window that closed between the two (the swap finished on another thread while the kernel was
// delivering the signal) used to be gone by then: the fault went on to the crash path, and the game died on a page that was writable again. Ocarina of Time on the Odin 3
// Portal died so twice in a burst of chunk placements at a save's load (a store to the first word of a page, CRASH sig=11 at main+0x3459fc, with the pool table rebuilt in
// the same millisecond). So a window leaves its range and the time it closed: a fault in no open window but in the one that closed last, less than FW_LATE_NS ago, runs
// again once. The same fault again on the same thread with no window begun or ended since goes on to the other hooks and the crash path as before: a page read-only for
// another reason costs one fault more, never a loop.
// The handler side (fw_fault) uses only atomics, clock_gettime, gettid and sched_yield (async-signal-safe; bionic's gettid); begin and end are made by one thread at a time.
#ifndef DM_FAULT_WINDOW_H
#define DM_FAULT_WINDOW_H
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
static inline uint64_t fw_tid(void) {
#if defined(__APPLE__)
    uint64_t t = 0; pthread_threadid_np(NULL, &t); return t;   // (the host test, dm/android/tests/t_fault_window.c)
#else
    return (uint64_t)gettid();
#endif
}
#define FW_LATE_NS 250000000ull   // a window that closed this long ago or more explains no fault (a signal is delivered in microseconds)
#define FW_MEMO 64
typedef struct {
    _Atomic uint64_t seq;                                   // odd while a begin or end is under way; each moves it by two
    _Atomic uintptr_t lo, hi; _Atomic int reads;            // the open window (hi 0: none); reads: reads wait too
    _Atomic uintptr_t plo, phi; _Atomic int preads; _Atomic uint64_t pend;   // the last window closed, and when (CLOCK_MONOTONIC ns)
    _Atomic uint64_t waits, preps, late;                    // faults that waited in an open window; host writes that waited; faults after their window closed, run again
    _Atomic uint64_t memo[FW_MEMO]; _Atomic uintptr_t memo_a[FW_MEMO];   // by thread (tid % FW_MEMO): the last late fault run again (tid << 32 | seq) and its address
} fault_window;
static inline uint64_t fw_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
// Before the range is made read-only. A window inside an open one over the same range keeps its reads
static inline void fw_begin(fault_window *w, uintptr_t lo, uintptr_t hi, int reads) {
    int r = reads || (atomic_load(&w->hi) && atomic_load(&w->reads));
    atomic_fetch_add(&w->seq, 1);
    atomic_store(&w->lo, lo); atomic_store(&w->reads, r); atomic_store(&w->hi, hi);
    atomic_fetch_add(&w->seq, 1);
}
// Once the range is on its new pages (or writable again after a failed swap)
static inline void fw_end(fault_window *w) {
    atomic_fetch_add(&w->seq, 1);
    uintptr_t hi = atomic_load(&w->hi);
    if (hi) { atomic_store(&w->plo, atomic_load(&w->lo)); atomic_store(&w->phi, hi); atomic_store(&w->preads, atomic_load(&w->reads)); atomic_store(&w->pend, fw_ns()); }
    atomic_store(&w->hi, 0); atomic_store(&w->reads, 0);
    atomic_fetch_add(&w->seq, 1);
}
// The fault handler: 1 = the window's (run the access again), 0 = not
static inline int fw_fault(fault_window *w, uintptr_t a, int is_write) {
    for (int tries = 0; tries < 100000; tries++) {
        uint64_t s = atomic_load(&w->seq);
        if (s & 1) { sched_yield(); continue; }
        uintptr_t lo = atomic_load(&w->lo), hi = atomic_load(&w->hi), plo = atomic_load(&w->plo), phi = atomic_load(&w->phi);
        int rd = atomic_load(&w->reads), prd = atomic_load(&w->preads); uint64_t pend = atomic_load(&w->pend);
        if (atomic_load(&w->seq) != s) continue;   // read across a begin or an end: look again
        if (hi && a >= lo && a < hi && (is_write || rd)) {
            atomic_fetch_add(&w->waits, 1);
            while (atomic_load(&w->seq) == s) sched_yield();
            return 1;
        }
        if (!phi || a < plo || a >= phi || !(is_write || prd) || fw_ns() - pend >= FW_LATE_NS) return 0;
        uint64_t tid = fw_tid(); unsigned k = (unsigned)(tid % FW_MEMO); uint64_t key = tid << 32 | (uint32_t)s;
        if (atomic_load(&w->memo[k]) == key && atomic_load(&w->memo_a[k]) == a) return 0;   // this fault again, no window since: not the window's
        atomic_store(&w->memo_a[k], a); atomic_store(&w->memo[k], key); atomic_fetch_add(&w->late, 1);
        return 1;
    }
    return 0;
}
// The host is about to write [a, a + len) itself (a system call writing a read-only page fails rather than faults): it waits while an open window holds any of it
static inline void fw_prep(fault_window *w, uintptr_t a, size_t len) {
    for (int counted = 0;;) {
        uint64_t s = atomic_load(&w->seq); uintptr_t lo = atomic_load(&w->lo), hi = atomic_load(&w->hi);
        if (!(s & 1) && (!hi || a + len <= lo || a >= hi)) return;
        if (!counted++) atomic_fetch_add(&w->preps, 1);
        while (atomic_load(&w->seq) == s) sched_yield();
    }
}
#endif
