// fault_window.h on the host (dm/tools/tests/test_fault_window.py builds and runs it): a thread writes a page in a loop while another opens and closes freeze windows over
// it (the window's mprotect read-only, a moment, writable again: a chunk placement's swap). The SIGSEGV handler asks fw_fault; a fault it disowns is counted and its page
// made writable (as the crash path would have ended the game there). The old rule (only an open window's faults) is run too, to show the race the new one covers.
// Then a page read-only for another reason inside the last window: run again once, then disowned (no loop).
// Prints "old <disowned> new <disowned> late <run again> tail <ok>"; exit 0 when the new rule disowned none and the tail held.
#include "../fault_window.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
static fault_window g_w;
static uint8_t *g_pg; static size_t g_psz;
static _Atomic int g_old, g_stop;
static _Atomic uint64_t g_disowned, g_faults;
static int old_rule(uintptr_t a) {   // before fault_window.h: the window as the handler finds it
    uintptr_t hi = atomic_load(&g_w.hi);
    if (!hi || a < atomic_load(&g_w.lo) || a >= hi) return 0;
    while (atomic_load(&g_w.hi) == hi) sched_yield();
    return 1;
}
static void on_segv(int sig, siginfo_t *si, void *uc) {
    (void)sig; (void)uc; uintptr_t a = (uintptr_t)si->si_addr; atomic_fetch_add(&g_faults, 1);
    if (atomic_load(&g_old) ? old_rule(a) : fw_fault(&g_w, a, 1)) return;
    atomic_fetch_add(&g_disowned, 1);
    mprotect(g_pg, g_psz, PROT_READ | PROT_WRITE);   // (the game would have died here)
}
static void *writer(void *arg) {
    (void)arg; volatile uint32_t *p = (volatile uint32_t *)g_pg; uint32_t i = 0;
    while (!atomic_load(&g_stop)) { p[(i * 16) % (g_psz / 4)] = i; i++; }
    return NULL;
}
static uint64_t run(int old, int rounds) {
    atomic_store(&g_old, old); atomic_store(&g_disowned, 0); atomic_store(&g_stop, 0); memset(&g_w, 0, sizeof g_w);
    pthread_t t; pthread_create(&t, NULL, writer, NULL);
    for (int r = 0; r < rounds; r++) {
        fw_begin(&g_w, (uintptr_t)g_pg, (uintptr_t)g_pg + g_psz, 0);
        mprotect(g_pg, g_psz, PROT_READ);
        for (volatile int k = 0; k < 200 + (r % 7) * 50; k++) {}   // the copy
        mprotect(g_pg, g_psz, PROT_READ | PROT_WRITE);   // the new pages in place
        fw_end(&g_w);
        for (volatile int k = 0; k < 300; k++) {}
    }
    atomic_store(&g_stop, 1); pthread_join(t, NULL);
    return atomic_load(&g_disowned);
}
int main(int argc, char **argv) {
    int rounds = argc > 1 ? atoi(argv[1]) : 200000;
    g_psz = (size_t)getpagesize(); g_pg = mmap(NULL, g_psz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    struct sigaction sa = {0}; sa.sa_sigaction = on_segv; sa.sa_flags = SA_SIGINFO; sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL);
    uint64_t o = run(1, rounds), n = run(0, rounds), late = atomic_load(&g_w.late);
    // The tail: a window over the page ends, then the page goes read-only for another reason; a write is run again once, then disowned
    atomic_store(&g_old, 0); atomic_store(&g_disowned, 0); memset(&g_w, 0, sizeof g_w);
    fw_begin(&g_w, (uintptr_t)g_pg, (uintptr_t)g_pg + g_psz, 0); fw_end(&g_w);
    mprotect(g_pg, g_psz, PROT_READ);
    *(volatile uint32_t *)g_pg = 7;   // faults: late (run again), faults again: disowned (the handler makes it writable), then lands
    int tail = atomic_load(&g_w.late) == 1 && atomic_load(&g_disowned) == 1 && *(volatile uint32_t *)g_pg == 7;
    printf("old %llu new %llu late %llu tail %s\n", (unsigned long long)o, (unsigned long long)n, (unsigned long long)late, tail ? "ok" : "FAILED");
    return n == 0 && tail ? 0 : 1;
}
