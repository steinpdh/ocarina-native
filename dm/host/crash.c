#include <TargetConditionals.h>
// Crash state: prints the faulting address, pc, lr (converted to module-relative offsets) and the registers; dispatches page fault hooks.
// Only signal handling itself lives here: diagnostic features (probes / UI messages / sampling) are in diag.c, and this file does not depend on them (the graphics unit tests link only this file).
#include "dm.h"
#include "crash_text.h"
#include <signal.h>
#include <dlfcn.h>
#include <sys/ucontext.h>
#include <unistd.h>
#include <sys/mman.h>
#include <libkern/OSCacheControl.h>
#include <mach/mach.h>
#include <stdatomic.h>
#include <time.h>

static _Atomic uint64_t g_watch_last_ns;
static _Atomic uint64_t g_watch_count;
static _Atomic uint32_t g_watch_tick;
static _Atomic int g_watch_pregame = 1;
static _Atomic int g_watch_stage_idx;
static char g_watch_stage[2][256] = {"startup", "startup"};
static unsigned g_watch_stall;
static void (*g_dump_hook)(void);
static void (*g_gfx_hook)(void);   // the graphics backend's part of a crash dump (crash_set_gfx_hook)
static void (*g_mark_hook)(void);   // the graphics backend's records for the next start, async-signal-safe writes only (crash_set_mark_hook)
static void (*g_pc_hook)(int sig, uint64_t pc, uint64_t lr, uint64_t fp);   // told where a crash is, before the dump (crash_set_pc_hook)
static void (*g_end_hook)(void);   // what the platform puts back before the process ends: a crash, or the watchdog's end of a stalled run (crash_set_end_hook)
static void (*g_wait_dump)(void);

static uint64_t watch_now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
uint64_t crash_watch_progress_count(void) { return atomic_load(&g_watch_count); }
void crash_watch_progress(uint32_t tick, const char *stage) {
    int next = 1 - atomic_load(&g_watch_stage_idx);
    if (stage && *stage) snprintf(g_watch_stage[next], sizeof g_watch_stage[next], "%s", stage);
    atomic_store(&g_watch_tick, tick);
    atomic_store(&g_watch_stage_idx, next);
    atomic_fetch_add(&g_watch_count, 1);
    atomic_store(&g_watch_last_ns, watch_now_ns());
}
void crash_watch_frame(void) { if (atomic_load(&g_watch_pregame)) crash_watch_progress(0, "present frame"); }
void crash_watch_pregame_done(void) { atomic_store(&g_watch_pregame, 0); }
void crash_watch_pregame_again(void) { atomic_store(&g_watch_pregame, 1); }   // Back from a run to the front end: count progress by presented frames again (diag.c)
void crash_dump_now(const char *why);
__attribute__((weak)) uint64_t guest_clock_hold_end(void) { return 0; }   // hle_os.c; the graphics unit tests, which link this file without it, have no background hold (their build failed from 2026-12-04, 6066a269)
static void *watchdog_main(void *arg) {
    (void)arg;
    for (;;) {
        usleep(250000);
        // Read the last progress time first, then read now: reading in the opposite order, if the game thread happens to record progress between the two reads, last is newer than now and now − last underflows as unsigned into "no progress since second 18446744073",
        // which is misjudged on the spot as a hang and exits (accept inv_drag_out, local load 11, the watchdog thread was switched out between the two reads). Reading this way gives last ≤ now; and if the clock ever wraps around it is not judged either
        uint64_t last = atomic_load(&g_watch_last_ns), now = watch_now_ns();
        if (last > now) continue;
        // A game held as Horizon suspends one (the background on Android for every focus handling mode but 1, the pause menu; hle_os.c's freeze reason 1) makes no progress
        // by design: the hold counts as progress, so a stall is timed from its end. Before, a game left in the background for DM_WATCH_STALL (600 s in test runs and
        // play sessions) was ended as stuck, after the stall's thread dumps from its first second
        if (guest_clock_hold_end() == UINT64_MAX) { atomic_store(&g_watch_last_ns, now); continue; }
        // Second-scale stall (progress has stopped for more than 1 second but has not yet reached the kill threshold): do not exit, dump what each thread is waiting on. When hitting a case of "only one frame every 2 seconds", the 15-second threshold cannot catch it and the log has nothing on what it is waiting for.
        // Dump only after entering a run; at most 3 dumps per process, at least 10 seconds between two dumps (the loading screen and the pause menu also stop ticks, do not let them flood the log)
        { static int dumps; static uint64_t last_dump, dumped_for;
          if (g_watch_stall && !atomic_load(&g_watch_pregame) && atomic_load(&g_watch_tick) > 0 && now - last >= 1000000000ull && now - last < (uint64_t)g_watch_stall * 1000000000ull
              && dumps < 3 && dumped_for != last && (!last_dump || now - last_dump >= 10000000000ull)) { dumps++; last_dump = now; dumped_for = last; crash_dump_now("progress stalled for over 1 second"); } }
        if (g_watch_stall && now - last >= (uint64_t)g_watch_stall * 1000000000ull) {
            uint64_t sec = (now - last) / 1000000000ull;
            int idx = atomic_load(&g_watch_stage_idx);
            LOG("[RED] watchdog: no progress since second %llu, stuck at tick %u / stage %s", (unsigned long long)sec,
                atomic_load(&g_watch_tick), g_watch_stage[idx]);
            if (g_dump_hook) g_dump_hook();
            if (g_wait_dump) g_wait_dump();   // State of all blocking wait points on the graphics side (registered when nvn_mtl.m initializes)
            if (g_end_hook) g_end_hook();
            _exit(128 + SIGALRM);
        }
    }
    return NULL;
}
void crash_off(const char *tag, uint64_t a) {   // Also used by diag.c
#define off crash_off

    module_t *m = module_of((void *)a);
    Dl_info di;
    if (m) fprintf(stderr, " %s%s%s+%#llx", tag, *tag ? "=" : "", m->name, a - (uint64_t)m->base);
    else if (dladdr((void *)a, &di) && di.dli_sname) fprintf(stderr, " %s%s%s+%#lx", tag, *tag ? "=" : "", di.dli_sname, (unsigned long)(a - (uint64_t)di.dli_saddr));
    else if (dladdr((void *)a, &di) && di.dli_fname) {   // a hidden symbol (the Android host's library is built with hidden visibility): the library and the offset in it, for llvm-addr2line
        const char *b = strrchr(di.dli_fname, '/');
        fprintf(stderr, " %s%s%#llx(%s+%#lx)", tag, *tag ? "=" : "", a, b ? b + 1 : di.dli_fname, (unsigned long)(a - (uint64_t)di.dli_fbase));
    }
    else fprintf(stderr, " %s%s%#llx", tag, *tag ? "=" : "", a);
}
// Frame pointer backtrace: x29 chain [fp]=previous frame's fp, [fp+8]=return address; only 8-byte aligned, monotonically increasing frames are walked.
// Each frame is read with vm_read_overwrite, which fails instead of faulting: code built without frame pointers keeps data in x29 (STEINS;GATE RE:BOOT's main+0x38921c: x29 = 0x430),
// and a probe's backtrace there used to crash the host
void dm_backtrace(uint64_t fp) {
    fprintf(stderr, "[dm] bt:");
    // the first 32 frames; a longer chain (a recursion that overflowed the stack) also gets its last 16 (where it began) and its length
    uint64_t tail[16]; int n = 0;
    for (; n < 1 << 20 && fp && !(fp & 7); n++) {
        uint64_t w[2]; vm_size_t got = 0;
        if (vm_read_overwrite(mach_task_self(), (vm_address_t)fp, sizeof w, (vm_address_t)w, &got) != KERN_SUCCESS || got != sizeof w) break;
        uint64_t nfp = w[0], ra = w[1];
        if (n < 32) off("", ra); else tail[n % 16] = ra;
        if (nfp <= fp) { n++; break; }
        fp = nfp;
    }
    if (n > 32) { fprintf(stderr, " ... (%d frames in all) ...", n); for (int i = n > 48 ? n - 16 : 32; i < n; i++) off("", tail[i % 16]); }
    fputc('\n', stderr);
}
// The same for a host function the game called: its frames go on into the game's stack, which lies apart from the host thread's, so the chain may step down once there.
// At most 24 frames, each read as above (DM_NVN_SIZE_TRACE)
void dm_backtrace_guest(uint64_t fp) {
    fprintf(stderr, "[dm] bt:");
    for (int n = 0, down = 0; n < 24 && fp && !(fp & 7); n++) {
        uint64_t w[2]; vm_size_t got = 0;
        if (vm_read_overwrite(mach_task_self(), (vm_address_t)fp, sizeof w, (vm_address_t)w, &got) != KERN_SUCCESS || got != sizeof w) break;
        off("", w[1]);
        if (w[0] <= fp && down++) break;
        fp = w[0];
    }
    fputc('\n', stderr);
}
// ---------- Page fault hooks (write-protect dirty page tracking) ----------
// Called in registration order before on_crash prints the crash state; returning 1 = handled (return directly and re-execute the faulting instruction); the crash path is taken only when all return 0.
// Hooks run in signal handler context: only table lookups / atomic operations / mprotect are allowed, no memory allocation and no locking.
#define MAX_FAULT_HOOK 8   // the sandbox check, the dirty tracker, raw global memory's and the pool file's freeze windows, DM_PROBE_WATCH
static int (*g_fault_hook[MAX_FAULT_HOOK])(void *addr, int is_write, void *uc);
static void (*g_write_prep[MAX_FAULT_HOOK])(void *addr, size_t len);
static int g_nfault_hook, g_nwrite_prep;
void dm_fault_hook_register(int (*fn)(void *addr, int is_write, void *uc)) {
    if (g_nfault_hook >= MAX_FAULT_HOOK) die("too many page fault hooks");
    g_fault_hook[g_nfault_hook++] = fn;
}
static void (*g_res_report)(uint32_t tick, const char *why);   // Resource count callback (registered by the graphics layer, called by diag.c per tick / event)
void dm_res_report_register(void (*fn)(uint32_t tick, const char *why)) { g_res_report = fn; }
void (*dm_res_report_cb(void))(uint32_t, const char *) { return g_res_report; }
void dm_guest_write_prep_register(void (*fn)(void *addr, size_t len)) {
    if (g_nwrite_prep >= MAX_FAULT_HOOK) die("too many host pre-write hooks");
    g_write_prep[g_nwrite_prep++] = fn;
}
// Called before the host itself writes guest memory (read() straight into a guest buffer, etc.): for a system call a write-protected page does not trigger a page fault but returns EFAULT
void dm_guest_write_prepare(void *addr, size_t len) { for (int i = 0; i < g_nwrite_prep; i++) g_write_prep[i](addr, len); }

// The diagnostics module (the probes in diag.c) and the thread state dump (hle_thread.c) each register themselves here: a unit test that links only this file does not depend on them
static int (*g_trap_hook)(ucontext_t *uc);
void crash_set_trap_hook(int (*fn)(ucontext_t *uc)) { g_trap_hook = fn; }
void crash_set_dump_hook(void (*fn)(void)) { g_dump_hook = fn; }
// The Android Vulkan backend lists the pipelines it is building (gfx_vk_draw.inc pb_dump): a crash in a driver's shader compiler (libllvm-qgl.so) said nothing of which one
void crash_set_gfx_hook(void (*fn)(void)) { g_gfx_hook = fn; }
// The Android host's pipeline crash guards (dm/android/pk_guard.h): the build the crashing thread was in, written before the dump, which can stop on the stderr lock or fault
void crash_set_mark_hook(void (*fn)(void)) { g_mark_hook = fn; }
// The Android host's driver guard: a crash in the code of a Vulkan driver the player chose (DM_VK_DRIVER) is recorded, so the next start runs the system's (vk_driver.c)
void crash_set_pc_hook(void (*fn)(int sig, uint64_t pc, uint64_t lr, uint64_t fp)) { g_pc_hook = fn; }
// The Android host's AutoTDP (autotdp.c): the clocks it set go back to the device's own before the process ends. Called on the crashing thread with signals blocked, and by
// the watchdog before it ends a stalled run: it may only make async-signal-safe calls and must return within a second (it waits for another thread to do the work)
void crash_set_end_hook(void (*fn)(void)) { g_end_hook = fn; }
void crash_set_wait_dump(void (*fn)(void)) { g_wait_dump = fn; }
// Dump the current state on demand (without exiting): the iOS app has no no-progress watchdog, so when the smoke test fails it sends dump through DM_LOG_PORT to trigger this -- what each guest thread is waiting on + the graphics-side wait points, the same thing the watchdog prints
void crash_dump_now(const char *why) { fprintf(stderr, "[dm] state dump (%s): tick %u / stage %s\n", why, atomic_load(&g_watch_tick), g_watch_stage[atomic_load(&g_watch_stage_idx)]); if (g_dump_hook) g_dump_hook(); if (g_wait_dump) g_wait_dump(); }
// Only the first crashing thread prints its state: when several threads crash at once (Unity's job threads often do), the dumps used to interleave and the process hung in the dump without exiting.
// Later threads stop in pause() until the process exits; the first thread re-entering (crashing again while printing, or the SIGALRM of the 15 s safety below) exits at once.
static _Atomic uintptr_t g_crash_owner;
static void crash_gate(int sig) {
    uintptr_t me = (uintptr_t)pthread_self(), none = 0;
    if (atomic_compare_exchange_strong(&g_crash_owner, &none, me)) { alarm(15); return; }
    if (none == me) _exit(128 + sig);
    for (;;) pause();
}
static int crash_rd(uint64_t a, void *to, size_t n) { vm_size_t got = 0; return vm_read_overwrite(mach_task_self(), (vm_address_t)a, n, (vm_address_t)to, &got) == KERN_SUCCESS && got == n; }
// `[dm] *xN text`: the text a register points at, when there is some (crash_text.h); an unaligned register can point into one too
static void crash_text(int i, uint64_t a) {
    unsigned char b[CRASH_TEXT_MAX]; char t[CRASH_TEXT_OUT]; int wide = 0;
    int chars = a < 0x100000000ull ? 0 : crash_text_format(b, crash_text_read(a, b, crash_rd), !(a & 1), t, sizeof t, &wide);
    if (chars) fprintf(stderr, "[dm] *x%d text (%s, %d characters): %s\n", i, wide ? "utf-16" : "utf-8", chars, t);
}
static void on_crash(int sig, siginfo_t *si, void *uc_) {
    ucontext_t *uc = uc_;
    if (sig == SIGTRAP && g_trap_hook && g_trap_hook(uc)) return;
    if (sig == SIGSEGV || sig == SIGBUS) {
        int is_write = (int)((DM_UC_ESR(uc) >> 6) & 1);   // The WnR bit of ESR
        for (int i = 0; i < g_nfault_hook; i++) if (g_fault_hook[i](si->si_addr, is_write, uc)) return;
    }
    crash_gate(sig);
    if (g_pc_hook) g_pc_hook(sig, DM_SS(uc).__pc, DM_SS(uc).__lr, DM_SS(uc).__fp);   // first: the dump below can hang or die
    if (g_end_hook) g_end_hook();   // next, for the same reason
    if (g_mark_hook) g_mark_hook();
    // The stderr lock may be held by another thread (stuck or suspended): the fprintf below would hang with it, the time limit's SIGALRM could not end the run, and the log would get nothing.
    // If it still cannot be taken after 1 s, write a single line with write() (pc / lr as module offsets) and exit. When this thread itself holds the lock, ftrylockfile still succeeds (file locks are recursive), unaffected
    for (int i = 0; ftrylockfile(stderr); i++) {
        if (i < 100) { usleep(10000); continue; }
        char b[256]; int n = snprintf(b, sizeof b, "[dm] CRASH sig=%d (stderr held for 1 s, no dump)", sig);
        uint64_t at[2] = {DM_SS(uc).__pc, DM_SS(uc).__lr};
        for (int k = 0; k < 2; k++) { module_t *m = module_of((void *)at[k]);
            n += m ? snprintf(b + n, sizeof b - n, " %s=%s+%#llx", k ? "lr" : "pc", m->name, at[k] - (uint64_t)m->base) : snprintf(b + n, sizeof b - n, " %s=%#llx", k ? "lr" : "pc", at[k]); }
        n += snprintf(b + n, sizeof b - n, "\n");
        if (write(2, b, (size_t)n) < 0) {}
        _exit(128 + sig);
    }
    funlockfile(stderr);
    fprintf(stderr, "[dm] CRASH sig=%d", sig);
    off("addr", (uint64_t)si->si_addr); off("pc", DM_SS(uc).__pc); off("lr", DM_SS(uc).__lr);
    fprintf(stderr, " sp=%#llx", DM_SS(uc).__sp);
    {   // the crashing thread by name: a crash in a host thread (the replay, its completion thread, a pipeline build) or a driver's own was told apart only by the stack
        char tn[32] = ""; pthread_getname_np(pthread_self(), tn, sizeof tn);
#if defined(__ANDROID__)
        fprintf(stderr, " thread %d \"%s\"\n", (int)gettid(), tn);
#else
        fprintf(stderr, " thread \"%s\"\n", tn);
#endif
    }
    for (int i = 0; i < 29; i++) fprintf(stderr, "x%d=%#llx%s", i, DM_SS(uc).__x[i], i % 6 == 5 ? "\n" : " ");
    fprintf(stderr, "\n");
    dm_backtrace(DM_SS(uc).__fp);   // first: the most useful line, out before anything below can fail (an Android stack overflow lost everything after the registers)
    if (g_gfx_hook) g_gfx_hook();   // next: what the graphics backend was building (a few lines, read from fixed slots)
    // What the registers point at: the first six words of each readable target (read with vm_read_overwrite, which fails instead of faulting); a word inside a module prints as a module offset, so an object's vtable names its class
    for (int i = 0; i < 29; i++) {
        uint64_t a = DM_SS(uc).__x[i], w[6]; vm_size_t got = 0;
        if (a < 0x100000000ull || (a & 7) || vm_read_overwrite(mach_task_self(), (vm_address_t)a, sizeof w, (vm_address_t)w, &got) != KERN_SUCCESS || got != sizeof w) { crash_text(i, a); continue; }
        fprintf(stderr, "[dm] *x%d:", i);
        for (int k = 0; k < 6; k++) off("", w[k]);
        fputc('\n', stderr);
        crash_text(i, a);
    }
    // Stack scan: when the frame chain is broken (a return address was overwritten, pc = lr lands on garbage) the backtrace prints nothing; scan 512 words up from sp and list everything that resolves to a module / host symbol (nearest callers first)
    {   uint64_t sp = DM_SS(uc).__sp;   // The frame just popped (when a return address was overwritten, the bad value and the leftovers of whatever overwrote it sit below sp)
        fprintf(stderr, "[dm] fp=%#llx  0x100 bytes below sp:", (unsigned long long)DM_SS(uc).__fp);
        // read without faulting (vm_read_overwrite): on a stack overflow the words below sp are the guard page, and a fault in this handler (SIGSEGV blocked) kills the
        // process before the lines printed so far reach the log (Android's stderr goes to logcat through a pipe)
        for (int i = -32; i < 0 && sp && !(sp & 7); i++) { uint64_t v = 0; vm_size_t got = 0; int ok = vm_read_overwrite(mach_task_self(), (vm_address_t)(sp + 8 * i), 8, (vm_address_t)&v, &got) == KERN_SUCCESS;
            fprintf(stderr, "%s%s", (i + 32) % 4 ? " " : "\n[dm]   ", ok ? "" : "?"); if (ok) fprintf(stderr, "%llx", (unsigned long long)v); }
        fputc('\n', stderr); }
    {   uint64_t sp = DM_SS(uc).__sp; int n = 0;
        fprintf(stderr, "[dm] stack scan sp=%#llx:", (unsigned long long)sp);
        for (int i = -32; i < 512 && n < 24 && sp && !(sp & 7); i++) {
            uint64_t v = 0; vm_size_t got = 0; Dl_info di;
            if (vm_read_overwrite(mach_task_self(), (vm_address_t)(sp + 8 * i), 8, (vm_address_t)&v, &got) != KERN_SUCCESS) continue;
            if (v < 0x100000000ull || (v & 3)) continue;
            int mod = -1; for (int k = 0; k < g_nmod; k++) { uint64_t b = (uint64_t)(uintptr_t)g_mod[k].base; if (v >= b && v < b + g_mod[k].size) mod = k; }
            if (mod >= 0) { fprintf(stderr, " [%+d]%s+%#llx", i * 8, g_mod[mod].name, (unsigned long long)(v - (uint64_t)(uintptr_t)g_mod[mod].base)); n++; }
            else if (dladdr((void *)v, &di) && di.dli_sname && di.dli_fname && strstr(di.dli_fname, "dmhost")) { fprintf(stderr, " [%+d]%s+%#llx", i * 8, di.dli_sname, (unsigned long long)(v - (uint64_t)di.dli_saddr)); n++; }
        }
        fputc('\n', stderr); }
    if (g_dump_hook) g_dump_hook();
#if defined(__ANDROID__)
    usleep(500000);   // stderr reaches logcat and log.txt through a pipe a reader thread empties (front_android.c log_reader): exiting at once lost all but the first lines
#endif
    _exit(128 + sig);
}
// The signal alternate stack is per thread: every guest thread must call this when it starts running (only then can the crash state be printed on the alternate stack on a stack overflow)
// The alternate stack is released when the thread exits: the pthread key destructor is called at thread exit (disable the alternate stack first, then free). The game frequently starts short-lived threads, and without releasing each one leaks 64 KiB.
static pthread_key_t g_altstack_key;
static pthread_once_t g_altstack_once = PTHREAD_ONCE_INIT;
static void altstack_free(void *p) { stack_t off = {.ss_flags = SS_DISABLE}; sigaltstack(&off, 0); free(p); }
static void altstack_key_init(void) { if (pthread_key_create(&g_altstack_key, altstack_free)) die("altstack key"); }
void crash_thread_init(void) {
    pthread_once(&g_altstack_once, altstack_key_init);
    if (pthread_getspecific(g_altstack_key)) return;                 // Repeated calls on the same thread do not allocate again
    stack_t ss = {.ss_sp = malloc(65536), .ss_size = 65536}; sigaltstack(&ss, 0);
    pthread_setspecific(g_altstack_key, ss.ss_sp);
}
// Some Vulkan drivers set the app's fault handlers back to the default action when they make their device or load their shader compiler (nx2arm d278d283 and 068d4c20,
// an Adreno 750's driver): with the default action in place a fault, even one the dirty tracker expects and handles, kills the process with no report. Called after the device
// is made and after pipeline builds: a default or ignored action gets ours back, said once; another handler (perhaps the driver's own) is left in place with a red line.
// Nothing before crash_install: Android's front end makes its device first, while the system's own handlers (debuggerd's, ART's) are in place, and crash_install replaces them
static _Atomic int g_crash_installed;
void crash_recheck(const char *when) {
    static const int sigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGABRT};
    static _Atomic int nred;
    if (!atomic_load(&g_crash_installed)) return;
    struct sigaction sa = {.sa_sigaction = on_crash, .sa_flags = SA_SIGINFO | SA_ONSTACK};
    for (size_t i = 0; i < sizeof sigs / sizeof *sigs; i++) {
        struct sigaction cur;
        if (sigaction(sigs[i], NULL, &cur) || ((cur.sa_flags & SA_SIGINFO) && cur.sa_sigaction == on_crash)) continue;
        if (cur.sa_handler == SIG_DFL || cur.sa_handler == SIG_IGN) {
            sigaction(sigs[i], &sa, 0);
            if (atomic_fetch_add(&nred, 1) < 8) LOG("[RED] crash: the handler of signal %d was the default action %s: ours is back", sigs[i], when);
        } else if (atomic_fetch_add(&nred, 1) < 8) LOG("[RED] crash: signal %d has another handler %s (%p), left in place: a fault may not reach the host", sigs[i], when, (void *)cur.sa_handler);
    }
}
void crash_install(void) {
    crash_thread_init();
    struct sigaction sa = {.sa_sigaction = on_crash, .sa_flags = SA_SIGINFO | SA_ONSTACK};
    sigaction(SIGALRM, &sa, 0);
    // Both watchdogs are turned on only when a test explicitly sets DM_WATCH / DM_WATCH_STALL: the product (the player launches from the desktop, no environment variables) turns on neither.
    // Found by reading the code: iOS main.m did setenv DM_WATCH=30 by default → the player's launch was killed by SIGALRM at 30 s; the no-progress watchdog defaulted to 15 s → the pause menu (ticks stopped) was killed at 15 s
    const char *watch = getenv("DM_WATCH"), *stall = getenv("DM_WATCH_STALL");
    if (watch) alarm(atoi(watch));
    if (watch || stall) {
        g_watch_stall = stall && atoi(stall) > 0 ? (unsigned)atoi(stall) : 15;
        atomic_store(&g_watch_last_ns, watch_now_ns());
        pthread_t th; if (pthread_create(&th, NULL, watchdog_main, NULL)) die("watchdog thread");
        pthread_detach(th);
    }
    sigaction(SIGSEGV, &sa, 0); sigaction(SIGBUS, &sa, 0); sigaction(SIGILL, &sa, 0); sigaction(SIGTRAP, &sa, 0);
    // abort() too (an assertion or an uncaught exception in the host or a framework): Big Brain Academy: Brain vs. Brain died once with SIGABRT 11 minutes into a run with nothing
    // in the log and no crash report, so where it came from was lost
    sigaction(SIGABRT, &sa, 0);
    atomic_store(&g_crash_installed, 1);
}
