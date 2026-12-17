// A diagnostic sampling profiler for the host's own threads, where simpleperf cannot run: on a user build it needs security.perf_harden turned off, a system setting.
// DM_SPROF=<names> (comma-separated, as dm_android_host_thread_cpus names its threads: replay, completion, vk-record): each such thread gets a timer on its own CPU-time
// clock, every DM_SPROF_US microseconds of its CPU (1000 by default), whose signal (SIGPROF) records the interrupted PC, the link register and up to 8 return addresses
// through the frame records (x29), checked against the thread's stack. Sampled from DM_SPROF_AT seconds after the first such thread starts (120 by default) for
// DM_SPROF_LEN seconds (20), then written to <external files>/sprof_<name>.bin (a header line: the module's load address, the sample's width in words, the samples;
// then the samples, 11 64-bit words each: pc, lr, up to 8 return addresses, 0 past the frames found, and the tag: 1 while the GPU had nothing of the replay's to run
// (gfx_vk.c dm_sprof_tag)), and the process's maps to sprof_maps.txt, for a report on a computer
// A long system call delivers the timer's signal once, at its return: the periods it ran out meanwhile (timer_getoverrun) are written as copies of that sample, so the
// call weighs its time (before, a 38 ms vkAllocateMemory in a frame was one sample of the frame's 13, and the frame looked uniformly slower)
#include "dm.h"
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

const char *dm_android_ext_dir(void);   // front_android.c
enum { SP_MAX = 4, SP_W = 11 };   // a sample: pc, lr, 8 return addresses, the tag (dm_sprof_tag)
int dm_sprof_tag(void) __attribute__((weak));   // gfx_vk.c: 1 while the GPU has nothing of the replay's to run (atomic loads only)
typedef struct { char name[16]; timer_t tm; uint64_t *buf; size_t cap; _Atomic size_t n; uintptr_t slo, shi; int armed; } sp_t;
static sp_t g_sp[SP_MAX];
static _Atomic int g_spn, g_sp_live;   // threads registered; sampling on (the window)
static pthread_mutex_t g_sp_mu = PTHREAD_MUTEX_INITIALIZER;
static long g_sp_us = 1000;
// DM_SPROF_TIME=1: the last word is the sample's CLOCK_MONOTONIC time in ns instead of the tag (the file's header says timed), and the window's start is logged with its
// clock, so the samples of one frame (frames.tsv @t_s, @frame_ms: log time) can be picked out: a frame of 90 ms gets about 20 of the replay's at the kernel's 4 ms tick
static int g_sp_time;
// DM_SPROF_CLOCK=mono: the timer runs on CLOCK_MONOTONIC (a high-resolution timer) instead of the thread's CPU clock, so DM_SPROF_US under the kernel's tick (4 ms on
// the Odin 3) is kept, and a thread asleep is sampled where it waits (in libc); with DM_SPROF_AT and DM_SPROF_LEN in fractions of a second, one frame's replay in detail
static int g_sp_mono;
static void sp_sleep(double s) { struct timespec ts; ts.tv_sec = (time_t)s; ts.tv_nsec = (long)((s - (double)ts.tv_sec) * 1e9); while (nanosleep(&ts, &ts) && errno == EINTR) {} }
static const uint64_t SP_VA = (1ull << 48) - 1;   // return addresses without a pointer-authentication code or tag

static void sp_handler(int sig, siginfo_t *si, void *ucv) {
    (void)sig;
    int i = si->si_value.sival_int;
    if (i < 0 || i >= SP_MAX || !atomic_load_explicit(&g_sp_live, memory_order_relaxed)) return;
    sp_t *s = &g_sp[i]; size_t k = atomic_load_explicit(&s->n, memory_order_relaxed);
    if (!s->buf || k >= s->cap) return;
    ucontext_t *uc = ucv; uint64_t *o = s->buf + k * SP_W;
    for (int d = 0; d < SP_W; d++) o[d] = 0;
    o[0] = uc->uc_mcontext.pc; o[1] = uc->uc_mcontext.regs[30] & SP_VA;
    uintptr_t fp = uc->uc_mcontext.regs[29];
    if (g_sp_time) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); o[SP_W - 1] = (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }   // (async-signal-safe)
    else o[SP_W - 1] = dm_sprof_tag ? (uint64_t)dm_sprof_tag() : 0;
    for (int d = 2; d < SP_W - 1; d++) {
        if (fp < s->slo || fp + 16 > s->shi || (fp & 7)) break;
        uintptr_t nfp = ((const uintptr_t *)fp)[0], lr = ((const uintptr_t *)fp)[1] & SP_VA;
        o[d] = lr;
        if (nfp <= fp) break;
        fp = nfp;
    }
    // The periods the timer ran out while the signal was pending (a long system call: the signal comes once, at its return) count as copies of this sample, so a
    // 38 ms ioctl weighs 38 ms and not one period (timer_getoverrun is async-signal-safe)
    size_t m = k + 1; int ov = timer_getoverrun(s->tm);
    for (int j = 0; j < ov && m < s->cap; j++, m++) for (int d = 0; d < SP_W; d++) s->buf[m * SP_W + d] = o[d];
    atomic_store_explicit(&s->n, m, memory_order_release);
}
static void sp_arm(sp_t *s, long us) {
    struct itimerspec it; memset(&it, 0, sizeof it);
    it.it_value.tv_sec = it.it_interval.tv_sec = us / 1000000; it.it_value.tv_nsec = it.it_interval.tv_nsec = (us % 1000000) * 1000;
    timer_settime(s->tm, 0, &it, NULL); s->armed = us != 0;
}
static void sp_write(void) {
    Dl_info di; uintptr_t base = dladdr((void *)sp_handler, &di) ? (uintptr_t)di.dli_fbase : 0; const char *dir = dm_android_ext_dir(); char p[700];
    if (!dir || !*dir) return;
    for (int i = 0; i < atomic_load(&g_spn) && i < SP_MAX; i++) {
        sp_t *s = &g_sp[i]; size_t n = atomic_load(&s->n);
        snprintf(p, sizeof p, "%s/sprof_%s.bin", dir, s->name); FILE *f = fopen(p, "wb"); if (!f) continue;
        fprintf(f, "sprof %#llx %d %zu %s %s\n", (unsigned long long)base, SP_W, n, di.dli_fname ? di.dli_fname : "?", g_sp_time ? "timed" : "tagged");   // tagged: the last word is dm_sprof_tag's; timed: CLOCK_MONOTONIC ns
        fwrite(s->buf, sizeof(uint64_t) * SP_W, n, f); fclose(f);
        LOG("[sprof] %s: %zu samples of %ld us of %s written to %s", s->name, n, g_sp_us, g_sp_mono ? "wall time" : "its CPU", p);
    }
    snprintf(p, sizeof p, "%s/sprof_maps.txt", dir); FILE *in = fopen("/proc/self/maps", "r"), *out = in ? fopen(p, "w") : NULL; char b[4096]; size_t k;
    if (in && out) while ((k = fread(b, 1, sizeof b, in)) > 0) fwrite(b, 1, k, out);
    if (in) fclose(in); if (out) fclose(out);
}
static void *sp_window(void *arg) {
    (void)arg;
    const char *e = getenv("DM_SPROF_AT"); double at = e ? atof(e) : 120; e = getenv("DM_SPROF_LEN"); double len = e ? atof(e) : 20;
    sp_sleep(at);
    pthread_mutex_lock(&g_sp_mu); atomic_store(&g_sp_live, 1); for (int i = 0; i < atomic_load(&g_spn); i++) sp_arm(&g_sp[i], g_sp_us); pthread_mutex_unlock(&g_sp_mu);
    { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
      LOG("[sprof] sampling %d threads every %ld us of %s for %.3f s (CLOCK_MONOTONIC now %llu ns%s)", atomic_load(&g_spn), g_sp_us, g_sp_mono ? "wall time (DM_SPROF_CLOCK=mono)" : "their CPU", len,
          (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec, g_sp_time ? "; each sample timed on it, DM_SPROF_TIME" : ""); }
    sp_sleep(len);
    pthread_mutex_lock(&g_sp_mu); for (int i = 0; i < atomic_load(&g_spn); i++) sp_arm(&g_sp[i], 0); atomic_store(&g_sp_live, 0); pthread_mutex_unlock(&g_sp_mu);
    usleep(100000);   // (a handler still running finishes)
    sp_write();
    return NULL;
}
// The calling thread, named who, is sampled when DM_SPROF names it
void dm_sprof_thread(const char *who) {
    const char *e = getenv("DM_SPROF"); if (!e || !*e || !who) return;
    size_t wl = strlen(who); int match = 0;
    for (const char *p = e; *p; ) { const char *q = strchr(p, ','); size_t l = q ? (size_t)(q - p) : strlen(p); if (l == wl && !strncmp(p, who, l)) match = 1; p += l + (q != NULL); }
    if (!match) return;
    pthread_mutex_lock(&g_sp_mu);
    int i = atomic_load(&g_spn);
    if (i >= SP_MAX) { pthread_mutex_unlock(&g_sp_mu); return; }
    if (!i) {
        const char *u = getenv("DM_SPROF_US"); if (u) g_sp_us = atol(u); if (g_sp_us < 100) g_sp_us = 100;
        const char *tm = getenv("DM_SPROF_TIME"); g_sp_time = tm && *tm == '1';
        const char *ck = getenv("DM_SPROF_CLOCK"); g_sp_mono = ck && !strcmp(ck, "mono");
        struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = sp_handler; sa.sa_flags = SA_SIGINFO | SA_RESTART; sigemptyset(&sa.sa_mask); sigaction(SIGPROF, &sa, NULL);
        pthread_t t; if (!pthread_create(&t, NULL, sp_window, NULL)) pthread_detach(t);
    }
    sp_t *s = &g_sp[i]; memset(s, 0, sizeof *s); snprintf(s->name, sizeof s->name, "%s", who);
    const char *l = getenv("DM_SPROF_LEN"); double len = l ? atof(l) : 20;
    s->cap = (size_t)((len + 5) * (1e6 / (double)g_sp_us)); s->buf = calloc(s->cap, sizeof(uint64_t) * SP_W);
    pthread_attr_t a; void *lo; size_t sz;
    if (!pthread_getattr_np(pthread_self(), &a)) { if (!pthread_attr_getstack(&a, &lo, &sz)) { s->slo = (uintptr_t)lo; s->shi = (uintptr_t)lo + sz; } pthread_attr_destroy(&a); }
    clockid_t ck; struct sigevent ev; memset(&ev, 0, sizeof ev);
    ev.sigev_notify = SIGEV_THREAD_ID; ev.sigev_signo = SIGPROF; ev.sigev_value.sival_int = i; ev.sigev_notify_thread_id = gettid();
    if (g_sp_mono) ck = CLOCK_MONOTONIC;
    if (!s->buf || (!g_sp_mono && pthread_getcpuclockid(pthread_self(), &ck)) || timer_create(ck, &ev, &s->tm)) { free(s->buf); s->buf = NULL; pthread_mutex_unlock(&g_sp_mu); LOG("[sprof] %s: no timer", who); return; }
    atomic_store(&g_spn, i + 1);
    if (atomic_load(&g_sp_live)) sp_arm(s, g_sp_us);
    pthread_mutex_unlock(&g_sp_mu);
    LOG("[sprof] %s (thread %d) is sampled (DM_SPROF)", who, gettid());
}
