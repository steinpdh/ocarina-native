// AutoTDP (DM_AUTOTDP=1: the launcher's CPU/GPU AutoTDP for AYN devices, off by default): the game manages the GPU's clock floor and ceiling and each CPU cluster's
// clock cap while it is in front, from what the host knows of each frame, and everything goes back to what the device had whenever it is not (pause, stop, exit, a
// crash; and at the next start of the app after a session that could not). The rule is autotdp_rule.h's; the writes go through AYN's root helper (AutoTdp.java, PServerBinder).
//   Frames: hle_nvn.c's pacers call dm_tdp_frame once a frame (the unlocked frame rate's ul_tick, or the frame step's fstep_tick) with the frame's hold, the next
//   shorter hold, and each stage's busy time. A window closes after a second with at least 8 frames and wakes the worker thread, which measures the GPU's clock (KGSL
//   gpuclk, every 100 ms), runs the rule and writes what changed, in an order KGSL and cpufreq take: a faster GPU range gets its ceiling first, a slower one its floor.
//   No window for 1.5 s while in front (a load, a menu that presents nothing): the device's own values back until frames come again.
//   Nodes: KGSL min_pwrlevel (the floor) and max_pwrlevel (the ceiling), cpufreq policy<N>/scaling_max_freq (each cluster's cap). CPU floors are left as the device has
//   them. The rule's range: every GPU level, and each cluster's caps from 55 % of its top (at or above the Odin 3's floors, 2.00 / 1.02 GHz) to its hardware top
//   (cpuinfo_max_freq), above a cap another app set (OdinHub's). What each node gets back is AutoTdp.java's (backValue: a locked node its value and mode, a writable
//   one released to the firmware). Nothing is written in a session's first 10 s, while the firmware's boost at an app's start may still hold the GPU's floor. What the
//   rule decided meanwhile is written once the 10 s are over (a put-back for a load cut the first runs' control for 40 s: it started the 10 s again, and what was
//   decided in them waited for the next change).
//   The no-root KGSL floor (gfx_vk_floor.inc, the launcher's Keep the GPU clock up) would pin the GPU at the ceiling, so AutoTDP turns it off while it holds the GPU.
//   Without PServerBinder (another phone, DM_AUTOTDP=gpu, or a helper that refuses the app), AutoTDP holds the GPU only, through that no-root floor: on while the rule
//   wants a floor above the slowest level and the GPU is the slower stage, off otherwise (its constraint is the highest clock, or a share of it where the GMU decides).
// DM_AUTOTDP_LOG=1: every window in the log, not only the changes; DM_AUTOTDP_WATCH=0: no root watcher (AutoTdp.java watch), a test of the next start's put-back
#include <errno.h>
#include <fcntl.h>
#include <jni.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "dm.h"
#include "autotdp_rule.h"

enum { AT_WIN = 256, AT_IDLE_NS = 1500000000, AT_WIN_NS = 1000000000, AT_W_WIN = 1, AT_W_PAUSE = 2, AT_W_END = 4, AT_FLOOR_MIN = 5 };
#define AT_FLOOR_NS 10000000000ull
#define AT_KGSL "/sys/class/kgsl/kgsl-3d0/"
#define AT_CPU "/sys/devices/system/cpu/cpufreq/"
void vk_gpu_floor_auto(int on);   // gfx_vk_floor.inc: −1 the setting decides, 0 off, 1 on
void dm_fps_hold_min(int refreshes);   // hle_nvn.c: the unlocked pacer's shortest hold, 0 none

static struct {
    _Atomic int mode;              // 0 off, 1 the CPU and the GPU through PServerBinder, 2 the GPU only through KGSL's no-root floor
    _Atomic int fg;                // the game's activity is in front (APP_CMD_RESUME .. APP_CMD_PAUSE)
    _Atomic int want;              // to the worker, bits: AT_W_WIN a window, AT_W_PAUSE put everything back (not in front), AT_W_END the same (the game ends or crashed)
    _Atomic int done;              // from the worker: the last put-back's sequence number
    _Atomic int seq;               // put-backs asked for
    int wake[2];                   // the worker's wake-up pipe (written from the present thread, the app's main thread and the crash handler)
    pthread_mutex_t mu; float fr[5][AT_WIN]; int n; uint64_t t0, last_win;   // the window being filled (present thread), under mu
    JavaVM *vm; jclass cls; jmethodID set, restore, begin, holding, err, pending;
    char files[512];
    int tid;                       // the worker's thread
    tr_state st; int ok;           // the device as found, and the rule's state
    char cpath[TR_CL][96];         // each cluster's scaling_max_freq
    int held;                      // something written since the last put-back
    int wgf, wgc, wcap[TR_CL];     // what is written (−1: the device's own)
    double gsum; int gn;           // the GPU clock's samples in this window (MHz)
    float gmhz;                    // the last window's mean GPU clock
    long gfloor; uint64_t gfloor_since;   // the slowest min_pwrlevel read while nothing was held, for the log, and since when the worker reads it: nothing is written in a
                                          // session's first AT_FLOOR_NS (the firmware's boost at an app's start lasts up to 8 s, and is not fought)
    int fl_on, fl_n;               // the GPU only: the no-root floor on, and for how many windows it has been as it is
    int dirty;                     // the rule decided a change while nothing could be written yet (the first 10 s): written once it can be
    int hmin;                      // the pacer's shortest hold AutoTDP has set (refreshes, 0 none): the settled hold while the rule settles a swinging frame rate
    _Atomic uint64_t last_frame;   // the last frame dm_tdp_frame took (present thread)
    int lifted;                    // a late frame lifted the ceiling and the caps since the last window (tr_lift)
    unsigned nlog, nwin;
} A = {.mu = PTHREAD_MUTEX_INITIALIZER, .wake = {-1, -1}};

static uint64_t at_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void at_poke(int what) { atomic_fetch_or(&A.want, what); char c = 1; if (A.wake[1] >= 0 && write(A.wake[1], &c, 1) < 0) {} }   // async-signal-safe

// ---------------- frames (present thread) ----------------
int dm_tdp_wants_frames(void) { return atomic_load(&A.mode) > 0 && atomic_load(&A.fg); }   // hle_nvn.c measures nothing for AutoTDP otherwise (the locked step's replay CPU time)
void dm_tdp_frame(double hold_ms, double faster_ms, double game_ms, double replay_ms, double gpu_ms) {
    if (atomic_load(&A.mode) <= 0 || !atomic_load(&A.fg) || hold_ms <= 0) return;
    uint64_t now = at_now(); int ready; atomic_store(&A.last_frame, now);
    pthread_mutex_lock(&A.mu);
    if (!A.n) A.t0 = now;
    if (A.n < AT_WIN) { float *v[5] = {A.fr[0], A.fr[1], A.fr[2], A.fr[3], A.fr[4]}; double x[5] = {hold_ms, faster_ms, game_ms, replay_ms, gpu_ms};
        for (int i = 0; i < 5; i++) v[i][A.n] = x[i] > 0 ? (float)x[i] : 0; A.n++; }
    ready = (A.n >= 8 && now - A.t0 >= AT_WIN_NS) || A.n >= AT_WIN;
    pthread_mutex_unlock(&A.mu);
    if (ready) at_poke(AT_W_WIN);
}

uint64_t dm_android_game_cpus(void);   // plat_android.c: the CPUs the game's threads may run on (0: every CPU)
int dm_thermal_now(void); float dm_thermal_headroom(void); float dm_thermal_headroom_at(int android_status);   // plat_android.c: the status, ADPF's 10 s forecast, the thresholds
// ---------------- the device ----------------
static int at_read(const char *p, char *b, int n) { int f = open(p, O_RDONLY | O_CLOEXEC); if (f < 0) return -1; int k = (int)read(f, b, (size_t)n - 1); close(f); if (k < 0) return -1; b[k] = 0; return k; }
static long at_num(const char *p) { char b[64]; return at_read(p, b, sizeof b) > 0 ? strtol(b, NULL, 10) : -1; }
// What the device has now: the GPU's levels and its range, each cluster's steps, floor and top. → 0 when it can't be read (no KGSL: not an Adreno)
static int at_found(tr_state *s, int gpu_only) {
    char b[1024]; memset(s, 0, sizeof *s);
    if (at_read(AT_KGSL "gpu_available_frequencies", b, sizeof b) <= 0) return 0;
    for (char *p = b, *e; s->ng < TR_LV; p = e) { long hz = strtol(p, &e, 10); if (e == p) break; if (hz > 0) s->mhz[s->ng++] = (unsigned)(hz / 1000000); }
    // the rule's range: every level. Not min_pwrlevel and max_pwrlevel as read: the firmware raises the floor to level 0 for 3-8 s about every 30 s (with no game running
    // too) and at an app's start, so a read at the wrong moment made a session's range 0-0 and AutoTDP held the GPU at 1.1 GHz against the firmware's own put-back
    if (s->ng < 2 || at_num(AT_KGSL "min_pwrlevel") < 0) return 0;
    s->gbot = s->ng - 1; s->gtop = 0;
    if (gpu_only) return 1;
    for (int pn = 0; pn < 16 && s->ncl < TR_CL; pn++) {
        char p[96]; snprintf(p, sizeof p, AT_CPU "policy%d/scaling_available_frequencies", pn);
        if (at_read(p, b, sizeof b) <= 0) continue;
        int k = s->ncl; s->cl[k].nf = 0;
        for (char *q = b, *e; s->cl[k].nf < TR_FQ; q = e) { long f = strtol(q, &e, 10); if (e == q) break; if (f > 0) s->cl[k].khz[s->cl[k].nf++] = (unsigned)f; }
        int nf = s->cl[k].nf; if (nf < 2) continue;
        // a cluster none of the game's threads may run on (plat_android.c's placement: cpu0-5 on a Snapdragon 8 Elite) is left as the phone has it. Its cap would cut
        // only what else runs there: on the Odin 3 the game's threads took about 3 % of a core on cpu6-7, the video decoder's binder 11 %, OdinHub's service 7.6 %; and
        // an idle core's scaling_cur_freq is the last clock asked for, not power
        uint64_t game = dm_android_game_cpus(), mine = 0;
        snprintf(p, sizeof p, AT_CPU "policy%d/related_cpus", pn);
        if (game && at_read(p, b, sizeof b) > 0) for (char *q = b, *e; ; q = e) { long c = strtol(q, &e, 10); if (e == q) break; if (c >= 0 && c < 64) mine |= 1ull << c; }
        if (game && mine && !(mine & game)) { LOG("[autotdp] policy%d (CPUs 0x%llx) left as the phone has it: none of the game's threads runs there (CPUs 0x%llx)", pn, (unsigned long long)mine, (unsigned long long)game); continue; }
        for (int i = 1; i < nf; i++) for (int j = i; j > 0 && s->cl[k].khz[j - 1] > s->cl[k].khz[j]; j--) { unsigned t = s->cl[k].khz[j]; s->cl[k].khz[j] = s->cl[k].khz[j - 1]; s->cl[k].khz[j - 1] = t; }
        snprintf(p, sizeof p, AT_CPU "policy%d/cpuinfo_max_freq", pn); long top = at_num(p);
        int h = nf - 1; while (h > 0 && top > 0 && s->cl[k].khz[h] > (unsigned)top) h--;
        // the lowest cap: 55 % of the top. Not the floor as read: the vendor's launch boost raises it to the cap for about 0.3 s while the game starts (on the Odin 3,
        // against 2.00 / 1.02 GHz after it), and cpufreq takes a cap under a floor anyway (the floor follows it down)
        int l = 0; while (l < h && s->cl[k].khz[l] * 100ull < s->cl[k].khz[h] * 55ull) l++;
        s->cl[k].hi = h; s->cl[k].lo = l;
        snprintf(A.cpath[k], sizeof A.cpath[k], AT_CPU "policy%d/scaling_max_freq", pn);
        s->ncl++;
    }
    return 1;
}

// Each cluster's own cap, read while nothing is held: the rule's top from there (tr_own); → 1 when one came down
static int at_own(void) {
    tr_state *s = &A.st; int any = 0;
    for (int k = 0; k < s->ncl; k++) {
        long v = at_num(A.cpath[k]); if (v <= 0) continue;
        int i = s->cl[k].nf - 1; while (i > 0 && s->cl[k].khz[i] > (unsigned long)v) i--;
        if (tr_own(s, k, i)) { any = 1; if (A.nlog < 400) LOG("[autotdp] cluster %d's own cap: %u MHz (%s): the highest the rule sets", k, s->cl[k].khz[i] / 1000, A.cpath[k]); }
    }
    return any;
}

// ---------------- the writes (worker thread) ----------------
static JNIEnv *at_env;
static int at_set(const char *path, long v) {   // → 0 taken as written, 1 written but read back otherwise, −1 not written
    JNIEnv *e = at_env; char val[24]; snprintf(val, sizeof val, "%ld", v);
    jstring jp = (*e)->NewStringUTF(e, path), jv = (*e)->NewStringUTF(e, val);
    jstring r = (jstring)(*e)->CallStaticObjectMethod(e, A.cls, A.set, jp, jv);
    if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionClear(e); r = NULL; }
    int out = -1; char got[32] = "";
    if (r) { const char *u = (*e)->GetStringUTFChars(e, r, NULL); if (u) { snprintf(got, sizeof got, "%s", u); (*e)->ReleaseStringUTFChars(e, r, u); } out = strcmp(got, val) ? 1 : 0; (*e)->DeleteLocalRef(e, r); }
    else {
        jstring m = (jstring)(*e)->CallStaticObjectMethod(e, A.cls, A.err); const char *u = m ? (*e)->GetStringUTFChars(e, m, NULL) : NULL;
        if (A.nlog < 400) LOG("[RED] [autotdp] %s = %s not written: %s", path, val, u ? u : "?");
        if (u) (*e)->ReleaseStringUTFChars(e, m, u);
    }
    if (out == 1 && A.nlog < 400) LOG("[autotdp] %s = %s reads %s (the kernel's own limit on it)", path, val, got);
    // the helper answers but writes nothing (a firmware whose SELinux keeps apps from it, as OdinHub found on the Odin 2 Mini): after three refusals in a row, the GPU only
    static int refused; refused = out < 0 ? refused + 1 : 0;
    if (refused == 3 && atomic_load(&A.mode) == 1) { LOG("[RED] [autotdp] AYN's PServerBinder took none of the last three writes: the GPU only from here, through KGSL's no-root floor"); atomic_store(&A.mode, 2); }
    (*e)->DeleteLocalRef(e, jp); (*e)->DeleteLocalRef(e, jv);
    if (out >= 0) A.held = 1;
    return out;
}
static void at_java_line(jmethodID m, const char *why, const char *what) {   // AutoTdp.restore(why) / holding(): its line in the log
    JNIEnv *e = at_env; jstring jw = why ? (*e)->NewStringUTF(e, why) : NULL;
    jstring r = (jstring)(why ? (*e)->CallStaticObjectMethod(e, A.cls, m, jw) : (*e)->CallStaticObjectMethod(e, A.cls, m));
    if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionDescribe(e); (*e)->ExceptionClear(e); r = NULL; }
    if (r) {
        const char *u = (*e)->GetStringUTFChars(e, r, NULL);
        for (const char *p = u; p && *p;) {   // a line each, without the Java side's own "autotdp: "
            const char *nl = strchr(p, '\n'); int len = nl ? (int)(nl - p) : (int)strlen(p);
            if (!strncmp(p, "autotdp: ", 9)) { p += 9; len -= 9; }
            if (len > 0) LOG("[autotdp] %s%.*s", what, len, p);
            p = nl ? nl + 1 : p + strlen(p);
        }
        if (u) (*e)->ReleaseStringUTFChars(e, r, u);
        (*e)->DeleteLocalRef(e, r);
    }
    if (jw) (*e)->DeleteLocalRef(e, jw);
}
static void at_putback(const char *why) {
    if (A.hmin) { dm_fps_hold_min(0); A.hmin = 0; }   // the pacer's own holds again
    A.dirty = 0;   // (the floor found stays: what was read before is still the device's own, and the reads go on while nothing is held)
    if (atomic_load(&A.mode) == 2) { if (A.fl_on) LOG("[autotdp] the GPU's no-root floor off (%s)", why); vk_gpu_floor_auto(0); A.fl_on = 0; A.fl_n = 0; }
    else at_java_line(A.restore, why, "");   // AutoTdp.restore: nothing to do when nothing is held
    A.held = 0; A.lifted = 0; A.wgf = A.wgc = -1; for (int k = 0; k < TR_CL; k++) A.wcap[k] = -1;
    tr_start(&A.st);
}
// What the rule decided, written: the GPU range in the order KGSL takes (it clamps a floor above the ceiling and a ceiling under the floor), then the caps
static void at_apply(void) {
    tr_state *s = &A.st;
    if (atomic_load(&A.mode) == 2) {   // the GPU only: the floor (the highest clock) on while the governor gives the GPU a slower level than it needs, off once two levels slower would do
        int at = s->gbot; while (at > s->gtop && (float)s->mhz[at] < A.gmhz - 1) at--;   // the level the governor gave it
        int on = s->gf < at ? 1 : s->gf > at + 1 ? 0 : A.fl_on;
        if (on != A.fl_on && A.fl_n >= AT_FLOOR_MIN) { A.fl_on = on; A.fl_n = 0; vk_gpu_floor_auto(on); LOG("[autotdp] the GPU's no-root floor %s (needs level %d, %u MHz; the governor gave %.0f MHz)", on ? "on" : "off", s->gf, s->mhz[s->gf], A.gmhz); }
        else A.fl_n++;
        return;
    }
    if (!A.held) LOG("[autotdp] holding the clocks from here (the GPU's own floor: level %ld)", A.gfloor);
    int gf = s->gf, gc = s->gc, ogf = A.wgf < 0 ? s->gbot : A.wgf;
    if (gf != A.wgf || gc != A.wgc) {
        if (gf <= ogf) { if (gc != A.wgc) at_set(AT_KGSL "max_pwrlevel", gc); if (gf != A.wgf) at_set(AT_KGSL "min_pwrlevel", gf); }   // faster (or the same floor): the ceiling first
        else { at_set(AT_KGSL "min_pwrlevel", gf); if (gc != A.wgc) at_set(AT_KGSL "max_pwrlevel", gc); }
        A.wgf = gf; A.wgc = gc;
    }
    for (int k = 0; k < s->ncl; k++) if (s->cap[k] != A.wcap[k]) { at_set(A.cpath[k], s->cl[k].khz[s->cap[k]]); A.wcap[k] = s->cap[k]; }
}
// Every window: a node that no longer reads what was written is written again, if it reads a slower floor, a faster ceiling or a higher cap than written. On the Odin 3
// the firmware raises the GPU's floor to level 0 for 3-8 s about every 30 s, with no game running too, and then puts back what it found when it began (the floor
// AutoTDP had written, or the slowest level), and OdinHub writes its caps when the foreground changes, AYN's pservice when the performance mode does. A faster floor
// (the firmware's boost) or a lower cap (the kernel's other limits: thermal) is left as it is
static void at_recheck(void) {
    tr_state *s = &A.st; static unsigned n;
    if (atomic_load(&A.mode) != 1) return;
    long a = at_num(AT_KGSL "min_pwrlevel"), b = at_num(AT_KGSL "max_pwrlevel");
    // a floor slower than written (the firmware's boost ending, putting back what it found when it began) or a ceiling faster: written again. A faster floor is a boost
    // of the firmware's, left to end by itself
    int again = (A.wgf >= 0 && a > A.wgf) || (A.wgc >= 0 && b < A.wgc);
    for (int k = 0; k < s->ncl; k++) if (A.wcap[k] >= 0 && at_num(A.cpath[k]) > (long)s->cl[k].khz[A.wcap[k]]) { again = 1; A.wcap[k] = -2; }
    if (again) { if (n++ < 20) LOG("[autotdp] a node no longer reads what AutoTDP wrote (GPU levels %ld/%ld for %d/%d; another writer): written again%s", a, b, A.wgf, A.wgc, n == 20 ? "; further ones not logged" : "");
                 A.wgf = A.wgc = -2; at_apply(); }
}

// ---------------- the worker ----------------
static void at_window(void) {
    tr_win w; float v[5][AT_WIN]; int n;
    pthread_mutex_lock(&A.mu); n = A.n; for (int i = 0; i < 5; i++) memcpy(v[i], A.fr[i], (size_t)n * sizeof(float)); A.n = 0; pthread_mutex_unlock(&A.mu);
    if (n < 4) return;
    for (int i = 0; i < n; i++) if (v[3][i] > v[2][i]) v[2][i] = v[3][i];   // the slower CPU stage of each frame
    memset(&w, 0, sizeof w); w.n = n;
    w.hold = tr_q(v[0], n, 0.5f); w.faster = tr_q(v[1], n, 0.5f); w.cpu90 = tr_q(v[2], n, 0.9f); w.gpu90 = tr_q(v[4], n, 0.9f);
    w.gmhz = A.gmhz = A.gn ? (float)(A.gsum / A.gn) : 0; A.gsum = 0; A.gn = 0;
    w.thermal = dm_thermal_now(); w.headroom = dm_thermal_headroom();
    int gf0 = A.st.gf, gc0 = A.st.gc, c0[TR_CL]; for (int k = 0; k < TR_CL; k++) c0[k] = A.st.cap[k];
    int ch = tr_step(&A.st, &w); A.lifted = 0;
    A.last_win = at_now(); A.nwin++;
    {   // heat that ended a run of shorter holds: held at 30 fps' until the forecast says the shorter hold would last (tr_lock), or the scene changes
        static unsigned locks; static float lock_ms;
        if (A.st.locks != locks && A.st.lock_ms > 0) {
            char u[64]; if (A.st.lock_hr >= 0) snprintf(u, sizeof u, "the forecast is down to %.2f", A.st.lock_hr);
            else if (A.st.lock_h0 >= 0 && A.st.lock_h1 > A.st.lock_h0) snprintf(u, sizeof u, "the scene changes (that rate needs %.2f)", A.st.lock_hr);
            else snprintf(u, sizeof u, "the scene changes (no rate from the forecast)");
            LOG("[autotdp] heat ended %u windows of holds shorter than %.1f ms (forecast %.2f to %.2f): held at %.1f ms until %s, from where they would last %d windows",
                A.st.lock_d, A.st.lock_ms, A.st.lock_h0, A.st.lock_h1, A.st.lock_ms, u, TR_LAST);
        } else if (lock_ms > 0 && A.st.lock_ms <= 0) LOG("[autotdp] the heat's hold at %.1f ms is over (forecast %.2f: cool enough, or the scene changed)", lock_ms, w.headroom);
        locks = A.st.locks; lock_ms = A.st.lock_ms;
    }
    {   // the pacer's shortest hold: the settled one, in refreshes (not a clock: written in the first 10 s too)
        float m = tr_hold_min(&A.st); int hm = m > 0 && A.st.refresh > 0 ? (int)(m / A.st.refresh + 0.5f) : 0;
        if (hm != A.hmin) { dm_fps_hold_min(hm); if (A.nlog < 400) { if (hm) LOG("[autotdp] the pacer's shortest hold: %d refreshes (%.1f ms, %s)", hm, m, A.st.settle_ms >= m - 0.01f ? "settled" : "the heat's"); else LOG("[autotdp] the pacer's shortest hold: none (its own holds again)"); } A.hmin = hm; }
    }
    int wait = atomic_load(&A.mode) == 1 && at_now() - A.gfloor_since < AT_FLOOR_NS;   // a session's first 10 s: nothing written (the next window writes what changed)
    static int logall = -1; if (logall < 0) { const char *e = getenv("DM_AUTOTDP_LOG"); logall = e && *e == '1'; }
    if ((ch || logall) && A.nlog++ < 400) {
        char cp[96] = ""; size_t o = 0;
        for (int k = 0; k < A.st.ncl && o < sizeof cp; k++) o += (size_t)snprintf(cp + o, sizeof cp - o, "%s%u", k ? "/" : "", A.st.cl[k].khz[A.st.cap[k]] / 1000);
        char cw[96] = ""; o = 0;
        for (int k = 0; k < A.st.ncl && o < sizeof cw; k++) o += (size_t)snprintf(cw + o, sizeof cw - o, "%s%u", k ? "/" : "", A.st.cl[k].khz[c0[k]] / 1000);
        char st[96] = ""; if (A.st.trying) snprintf(st, sizeof st, ", trying %.1f ms", A.st.try_ms); else if (A.st.settle_ms > 0) snprintf(st, sizeof st, ", settled at %.1f ms", A.st.settle_ms);
        if (!A.st.trying && A.st.lock_ms > 0) { size_t l = strlen(st);
            if (A.st.lock_hr >= 0) snprintf(st + l, sizeof st - l, ", held at %.1f ms until %.2f", A.st.lock_ms, A.st.lock_hr);
            else snprintf(st + l, sizeof st - l, ", held at %.1f ms until the scene changes", A.st.lock_ms); }
        LOG("[autotdp] %d frames: hold %.1f ms (shorter %.1f), GPU p90 %.1f ms at %.0f MHz, CPU p90 %.1f ms, thermal %d, headroom %.2f (%s)%s → GPU %u-%u MHz (levels %d/%d, were %d/%d), CPU caps %s MHz (were %s)%s",
            n, w.hold, w.faster, w.gpu90, w.gmhz, w.cpu90, w.thermal, w.headroom, A.st.heat == 2 ? "warm settle's heat" : A.st.heat ? "warm" : "cool", st,
            A.st.mhz[A.st.gf], A.st.mhz[A.st.gc], A.st.gf, A.st.gc, gf0, gc0, cp, cw, !ch ? " (no change)" : wait ? " (not written yet: nothing in a session's first 10 s)" : "");
        if (A.nlog == 400) LOG("[autotdp] further windows not logged");
    }
    if (wait) { A.dirty |= ch; return; }
    if (ch || A.dirty || atomic_load(&A.mode) == 2) { at_apply(); A.dirty = 0; }
    at_recheck();
}
static void *at_main(void *arg) {
    (void)arg; JNIEnv *e;
    if ((*A.vm)->AttachCurrentThread(A.vm, &e, NULL)) { atomic_store(&A.mode, 0); return NULL; }
    at_env = e; A.tid = gettid();
    pthread_setname_np(pthread_self(), "autotdp");
    jstring jf = (*e)->NewStringUTF(e, A.files);
    const char *wv = getenv("DM_AUTOTDP_WATCH"); int watch = !(wv && !strcmp(wv, "0"));
    if (!watch) LOG("[autotdp] DM_AUTOTDP_WATCH=0: no root watcher; a session that ends without its put-back is put back at the app's next start");
    jstring r = (jstring)(*e)->CallStaticObjectMethod(e, A.cls, A.begin, jf, (jboolean)watch);
    if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionDescribe(e); (*e)->ExceptionClear(e); r = NULL; }
    if (r) { const char *u = (*e)->GetStringUTFChars(e, r, NULL); if (u) { LOG("[autotdp] %s", u); (*e)->ReleaseStringUTFChars(e, r, u); } }
    int mode = atomic_load(&A.mode);
    if (!at_found(&A.st, mode == 2)) { LOG("[autotdp] no KGSL GPU levels to hold (not an Adreno under Qualcomm's kernel driver): AutoTDP off"); atomic_store(&A.mode, 0); return NULL; }
    A.wgf = A.wgc = -1; for (int k = 0; k < TR_CL; k++) A.wcap[k] = -1; A.gfloor = at_num(AT_KGSL "min_pwrlevel"); A.gfloor_since = at_now();
    float mod = dm_thermal_headroom_at(2); A.st.hr_warm = mod;   // warm from a forecast of the device's MODERATE threshold (Android 15's; else TR_HR_WARM: tr_start)
    tr_start(&A.st);
    LOG("[autotdp] warm from a 10 s headroom forecast of %.2f (%s), the warm settle from %.2f; Android's thermal status alone while it gives no forecast", A.st.hr_warm,
        A.st.hr_warm == mod ? "this device's MODERATE threshold" : "Google's 0.85: the device gives no MODERATE threshold", (double)TR_HR_NOW);
    if (mode == 1) at_own();
    {   char cl[256] = ""; size_t o = 0;
        for (int k = 0; k < A.st.ncl && o < sizeof cl; k++) o += (size_t)snprintf(cl + o, sizeof cl - o, "; cluster %d caps %u-%u MHz (%s)", k, A.st.cl[k].khz[A.st.cl[k].lo] / 1000, A.st.cl[k].khz[A.st.cl[k].hi] / 1000, A.cpath[k]);
        LOG("[autotdp] on, %s: GPU levels %d-%d (%u-%u MHz)%s; the device's own values come back whenever the game is not in front",
            mode == 1 ? "the CPU and the GPU through AYN's PServerBinder" : "the GPU only, through KGSL's no-root floor", A.st.gtop, A.st.gbot, A.st.mhz[A.st.gbot], A.st.mhz[A.st.gtop], cl);
    }
    vk_gpu_floor_auto(0);   // the no-root floor: off while AutoTDP holds the GPU through PServerBinder (it would pin the GPU at the ceiling); the GPU only, off until wanted
    int gclk = open(AT_KGSL "gpuclk", O_RDONLY | O_CLOEXEC); unsigned tick = 0;
    struct pollfd pf = {.fd = A.wake[0], .events = POLLIN};
    for (;;) {
        int pr = poll(&pf, 1, 100);
        if (pr > 0) { char b[64]; if (read(A.wake[0], b, sizeof b) < 0) {} }
        if (pr == 0 && ++tick % 10 == 0) at_java_line(A.pending, NULL, "");   // the Java side's lines (the watcher started, a recheck after a put-back), once a second
        int want = atomic_exchange(&A.want, 0);
        if (want & (AT_W_PAUSE | AT_W_END)) {
            at_putback(want & AT_W_END ? "the game ends" : "the game is not in front");
            pthread_mutex_lock(&A.mu); A.n = 0; pthread_mutex_unlock(&A.mu);
            atomic_store(&A.done, atomic_load(&A.seq));
            continue;
        }
        if (!A.held && mode == 1) { long f = at_num(AT_KGSL "min_pwrlevel"); if (f > A.gfloor) A.gfloor = f; at_own(); }   // in front or not
        if (!atomic_load(&A.fg)) continue;
        if (gclk >= 0) { char b[32]; ssize_t k = pread(gclk, b, sizeof b - 1, 0); if (k > 0) { b[k] = 0; A.gsum += atof(b) / 1e6; A.gn++; } }
        if (A.held && !A.lifted && atomic_load(&A.mode) == 1) {   // a frame running late: the ceiling and the caps lifted now (tr_lift), at 3 holds and at least 100 ms
            uint64_t lf = atomic_load(&A.last_frame), now = at_now(), late = (uint64_t)(3.0f * (A.st.last_ms > 0 ? A.st.last_ms : 33.3f) * 1e6f);
            if (late < 100000000ull) late = 100000000ull;
            if (lf && now > lf + late) { A.lifted = 1; if (tr_lift(&A.st)) { if (A.nlog++ < 400) LOG("[autotdp] a frame %.0f ms late: the GPU's ceiling and the CPU caps lifted until the next window", (now - lf) / 1e6); at_apply(); } }
        }
        if (want & AT_W_WIN) at_window();
        else if (A.held && A.last_win && at_now() - A.last_win > AT_IDLE_NS) { at_putback("no frames for 1.5 s"); A.last_win = 0; }
    }
    return NULL;
}

// The app's main thread (front_android.c): a put-back, waited for up to wait_ms (the activity's onPause waits for this thread)
static void at_putback_wait(int what, int wait_ms) {
    if (atomic_load(&A.mode) <= 0 || A.wake[1] < 0) return;
    int s = atomic_fetch_add(&A.seq, 1) + 1;
    at_poke(what);
    for (int i = 0; i < wait_ms / 5 && atomic_load(&A.done) < s; i++) usleep(5000);
}
void dm_autotdp_foreground(int in) {
    if (!in) dm_fps_hold_min(0);   // at once (the worker clears its own record at the put-back)
    int was = atomic_exchange(&A.fg, in ? 1 : 0);
    if (!in && was) at_putback_wait(AT_W_PAUSE, 1500);
    if (in && !was) { pthread_mutex_lock(&A.mu); A.n = 0; pthread_mutex_unlock(&A.mu); A.last_win = 0; }
}
void dm_autotdp_end(void) { dm_fps_hold_min(0); atomic_store(&A.fg, 0); at_putback_wait(AT_W_END, 1500); }
// crash.c's end hook, on the crashing thread in its signal handler: the worker puts everything back while this waits (a pipe write and a sleep, both async-signal-safe).
// The worker itself crashing can't: the next start does it (AutoTdp.leftover)
static void at_crash(void) {
    if (atomic_load(&A.mode) <= 0 || A.wake[1] < 0) return;
    dm_fps_hold_min(0);   // an atomic store: async-signal-safe
    if (gettid() == A.tid) return;
    atomic_store(&A.fg, 0);
    int s = atomic_fetch_add(&A.seq, 1) + 1; at_poke(AT_W_END);
    for (int i = 0; i < 200 && atomic_load(&A.done) < s; i++) usleep(5000);
}

// front_android.c, once the Java side is loaded (cls: org.nxnative.android.AutoTdp, a global reference; NULL: none)
void dm_autotdp_init(JavaVM *vm, JNIEnv *e, jclass cls, const char *files) {
    const char *v = getenv("DM_AUTOTDP");
    int mode = v && !strcmp(v, "1") ? 1 : v && !strcmp(v, "gpu") ? 2 : 0;
    if (!cls) { if (mode) LOG("[RED] [autotdp] no AutoTdp class in the app: AutoTDP off"); return; }
    A.vm = vm; A.cls = cls; snprintf(A.files, sizeof A.files, "%s", files);
    A.set = (*e)->GetStaticMethodID(e, cls, "set", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;");
    A.restore = (*e)->GetStaticMethodID(e, cls, "restore", "(Ljava/lang/String;)Ljava/lang/String;");
    A.begin = (*e)->GetStaticMethodID(e, cls, "begin", "(Ljava/lang/String;Z)Ljava/lang/String;");
    A.holding = (*e)->GetStaticMethodID(e, cls, "holding", "()Ljava/lang/String;");
    A.err = (*e)->GetStaticMethodID(e, cls, "lastError", "()Ljava/lang/String;");
    A.pending = (*e)->GetStaticMethodID(e, cls, "pending", "()Ljava/lang/String;");
    jmethodID avail = (*e)->GetStaticMethodID(e, cls, "available", "()Z");
    if ((*e)->ExceptionCheck(e) || !A.set || !A.restore || !A.begin || !A.err || !A.pending || !avail) { (*e)->ExceptionClear(e); LOG("[RED] [autotdp] the app's AutoTdp lacks a method: AutoTDP off"); return; }
    if (mode == 1 && !(*e)->CallStaticBooleanMethod(e, cls, avail)) { LOG("[autotdp] DM_AUTOTDP=1 on a phone without AYN's PServerBinder: the GPU only, through KGSL's no-root floor"); mode = 2; }
    if ((*e)->ExceptionCheck(e)) (*e)->ExceptionClear(e);
    if (!mode) {   // off: only what a session that ended without its put-back left (the leftover marker)
        jstring jf = (*e)->NewStringUTF(e, files);
        jstring r = (jstring)(*e)->CallStaticObjectMethod(e, cls, A.begin, jf, (jboolean)1);   // AutoTdp.leftover only reads a file unless a marker is there
        if ((*e)->ExceptionCheck(e)) { (*e)->ExceptionClear(e); r = NULL; }
        if (r) { const char *u = (*e)->GetStringUTFChars(e, r, NULL); if (u) { LOG("[autotdp] %s", u); (*e)->ReleaseStringUTFChars(e, r, u); } }
        return;
    }
    if (pipe2(A.wake, O_CLOEXEC | O_NONBLOCK)) { LOG("[RED] [autotdp] no pipe (%s): AutoTDP off", strerror(errno)); return; }
    atomic_store(&A.mode, mode);
    void crash_set_end_hook(void (*fn)(void)); crash_set_end_hook(at_crash);
    pthread_t t; if (pthread_create(&t, NULL, at_main, NULL)) { atomic_store(&A.mode, 0); LOG("[RED] [autotdp] no worker thread: AutoTDP off"); return; }
    pthread_detach(t);
}
