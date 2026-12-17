// ---------------- The slow-places journal (DM_VK_SLOW_WATCH: 1 the default, 0 off) ----------------
// Included by gfx_vk.c, after gfx_vk_draw.inc (its profiler). Where the game misses 30 fps in real play, and what held it, kept across starts in
// <external files>/slow_places.txt, as the fault watch keeps gpu_faults.txt: no save or route is needed for a place to be measured.
// Each frame of the unlocked frame rate (hle_nvn.c ul_tick → dm_frame_costs, the game's thread) counts into a window of SW_WIN_MS on screen: its frames, those shown
// longer than SW_SLOW_MS (below 30 fps: 24 fps and less on the 120 Hz screen), and each stage's busy time (the game's thread, the replay's and the recorder's CPU, the GPU)
// in 0.25 ms bins. A window with SW_SLOW_SHARE of its frames below 30 fps, or under SW_SLOW_FPS in all, is slow. Slow windows in a row in one place are a stretch, written
// when it ends (and each minute while it lasts) with its frame rate, the stage that held it (the largest 90th percentile), the GPU's clock, the thermal state, and the
// seconds since a load (the place's, or a frame of a second or more: the GPU idled) when it began within 30 s of one (the GPU's clock climbs back after a load). A slow place
// gets a profiled frame (gfx_vk_draw.inc prof_*, as prof_now but without its wait for the GPU: its timestamps are taken once their chunks have completed) at its first slow
// window and again after SW_PROF_AGAIN_NS, at most one in SW_PROF_GAP_NS: its costliest passes and dispatches with their shaders. Each visit of a place gets a line when the
// game leaves it (and every SW_VISIT_MS on screen while it stays): minutes, frame rate, the share of frames below 30 fps, the stages' 90th percentiles, so the journal also shows the
// places that were played and are fine.
// The place: the newest file the game opened whose name ends in one of the profile's place_files (hle_fs.c dm_place_seen; Ocarina of Time: a stage's GameBancParam or
// SceneLayerConfig), named as the file without that ending; "(no place yet)" before the first, which gets a visit line but no stretches or profiles (the title, where
// the start-up list builds pipelines). A name is taken at the load's first long frame (SW_LOAD_MS or more) within SW_PEND_NS
// of its file, and the frames between (the loading screen) count for no place; a name with no such frame after it is dropped (a menu that read a stage's file).
// Frames shown SW_GAP_MS or longer (a load, the game held in the background) count for nothing. The frame step's own pacer (a 30 or 60 fps cap without the unlocked
// frame rate) has no such hook: its frames are not counted. Cost: a few adds a frame, the GPU clock and the thermal state read every SW_SAMPLE frames, a line written
// at most every SW_WIN_MS. When the app goes to the background (dm_slow_flush) what is open is written at once: a player who leaves the app may close it there, and the
// first player journal (2026-12-07) lost its last two and a half minutes so.
#include <stdarg.h>
#define SW_BINS 1000                    // 0.25 ms bins, the last one 250 ms or more
#define SW_WIN_MS 10000.0
#define SW_SLOW_MS 37.5                 // a frame on screen longer than this: below 30 fps (4.5 refreshes of 120 Hz: 5 is 24 fps; at 60 Hz 3 refreshes, 20 fps)
#define SW_SLOW_SHARE 0.10
#define SW_SLOW_FPS 28.5
#define SW_LOAD_MS 250.0
#define SW_GAP_MS 1000.0
#define SW_SAMPLE 30
#define SW_STRETCH_MS 60000.0           // a stretch that lasts is written each minute on screen
#define SW_AFTER_LOAD_NS 30000000000ull
#define SW_VISIT_MS 300000.0            // a visit that lasts gets a line every 5 minutes on screen
#define SW_PEND_NS 20000000000ull
#define SW_PROF_AGAIN_NS 600000000000ull
#define SW_PROF_GAP_NS 60000000000ull
typedef struct { uint32_t n, below, hitch; double ms; uint32_t h[4][SW_BINS];   // h: the game's thread, the replay, the GPU, the pacer's hold
                 double clk; uint32_t nclk, clk_min; int therm; } sw_acc;
static sw_acc g_sw_win, g_sw_str, g_sw_vis;   // the game's thread's (dm_frame_costs)
static int g_sw_on = -1, g_sw_open, g_sw_clk_fd = -2, g_sw_npl, g_sw_placed;
static char g_sw_place[64] = "(no place yet)", g_sw_pend[64];
static int64_t g_sw_str_load = -1;   // the stretch began this long after a load (the place's, or a frame of SW_GAP_MS or more: the GPU idled) in ns; -1: not within SW_AFTER_LOAD_NS
static uint64_t g_sw_load_at, g_sw_str_t0, g_sw_pend_at, g_sw_prof_last; static double g_sw_vis_rep; static unsigned g_sw_fr, g_sw_pseq_seen, g_sw_nstr;   // (lengths: the frames' time on screen, not the clock: the game may wait in the background)
static struct { char name[64]; uint64_t prof_at; } g_sw_pl[64];
static _Atomic unsigned g_sw_pseq; static char g_sw_pnew[64]; static pthread_mutex_t g_sw_pmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sw_mu = PTHREAD_MUTEX_INITIALIZER; static int g_sw_flushing;   // the state above: the game's thread (dm_frame_costs) and the app's (dm_slow_flush)
// hle_fs.c: a file named by the profile's place_files was opened (any thread): name is the place, n its length. Every open counts (dm_frame_costs compares the name
// with the place): a name dropped once (no load after it) is taken when its file is opened again for a load
void dm_place_seen(const char *name, size_t n) {
    if (n >= sizeof g_sw_pnew) n = sizeof g_sw_pnew - 1;
    pthread_mutex_lock(&g_sw_pmu); memcpy(g_sw_pnew, name, n); g_sw_pnew[n] = 0; atomic_fetch_add(&g_sw_pseq, 1); pthread_mutex_unlock(&g_sw_pmu);
}
// A line in the journal (and the log): <date> <time> <build> <text>. Over 1 MB the journal becomes slow_places.prev.txt and starts again. The game's thread and the
// replay's (the profile's line) write it
static void sw_journal(const char *fmt, ...) {
    char line[4000]; va_list ap; va_start(ap, fmt); vsnprintf(line, sizeof line, fmt, ap); va_end(ap);
    LOG("[slow] %s", line);
    static FILE *jf;
    { const char *dm_android_ext_dir(void); const char *dir = dm_android_ext_dir(); static int tried; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
      pthread_mutex_lock(&mu);
      if (!tried && dir && *dir) { tried = 1; char p[700]; snprintf(p, sizeof p, "%s/slow_places.txt", dir); struct stat st;
          if (stat(p, &st) == 0 && st.st_size > (1 << 20)) { char q[720]; snprintf(q, sizeof q, "%s/slow_places.prev.txt", dir); rename(p, q); }
          jf = fopen(p, "a"); }
      if (jf) { time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm); char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", &tm); const char *dm_build_commit(void);
                fprintf(jf, "%s %s %s\n", ts, dm_build_commit(), line); fflush(jf); }
      pthread_mutex_unlock(&mu); }
}
static void sw_add(sw_acc *a, double shown, const double st[4]) {
    a->n++; a->ms += shown; if (shown > SW_SLOW_MS) a->below++; if (shown >= SW_LOAD_MS) a->hitch++;
    for (int k = 0; k < 4; k++) { int b = st[k] > 0 ? (int)(st[k] * 4) : 0; a->h[k][b < SW_BINS ? b : SW_BINS - 1]++; }
}
static void sw_merge(sw_acc *d, const sw_acc *s) {
    d->n += s->n; d->below += s->below; d->hitch += s->hitch; d->ms += s->ms; d->clk += s->clk; d->nclk += s->nclk;
    if (s->nclk && (!d->clk_min || s->clk_min < d->clk_min)) d->clk_min = s->clk_min;
    if (s->therm > d->therm) d->therm = s->therm;
    for (int k = 0; k < 4; k++) for (int b = 0; b < SW_BINS; b++) d->h[k][b] += s->h[k][b];
}
static double sw_pct(const sw_acc *a, int k, double q) {   // the stage's q-th quantile in ms (the bin's middle)
    if (!a->n) return 0;
    uint32_t want = (uint32_t)ceil(a->n * q), c = 0; if (!want) want = 1;
    for (int b = 0; b < SW_BINS; b++) { c += a->h[k][b]; if (c >= want) return (b + 0.5) / 4; }
    return SW_BINS / 4.0;
}
static const char *const g_sw_stage[3] = {"the game's thread", "the replay", "the GPU"};
static int sw_held(const sw_acc *a, double p[3]) {   // the stage with the largest 90th percentile; p: the three
    int m = 0; for (int k = 0; k < 3; k++) { p[k] = sw_pct(a, k, 0.9); if (p[k] > p[m]) m = k; }
    return m;
}
static void sw_stretch_write(uint64_t now, int lasting) {
    sw_acc *a = &g_sw_str; if (!a->n || a->ms <= 0) return;
    double p[3]; int m = sw_held(a, p); char ld[64] = "";
    if (g_sw_str_load >= 0) snprintf(ld, sizeof ld, ", from %.0f s after a load", g_sw_str_load / 1e9);
    // the stage with the largest 90th percentile; the pacer's hold beside it (frames held longer than every stage's busy time: the stages ran one after another, or the hold
    // had not come down yet)
    sw_journal("%s: %.0f s below 30 fps%s%s: %.1f fps, %.0f %% of %u frames below 30 fps, %u of 250 ms or more; the pacer's hold median %.1f ms; largest stage %s (90th percentile %.1f ms: GPU %.1f, replay %.1f, game %.1f; GPU median %.1f); GPU clock %.0f MHz (lowest %u), thermal state %d",
               g_sw_place, a->ms / 1e3, lasting ? " so far" : "", ld, a->n * 1000.0 / a->ms, 100.0 * a->below / a->n, a->n, a->hitch, sw_pct(a, 3, 0.5), g_sw_stage[m], p[m], p[2], p[1], p[0],
               sw_pct(a, 2, 0.5), a->nclk ? a->clk / a->nclk : 0.0, a->clk_min, a->therm);
    g_sw_nstr++;
}
static void sw_visit_write(uint64_t now, int lasting) {
    sw_acc *a = &g_sw_vis; if (a->ms < 20000) return;   // a visit of under 20 s (a room crossed) gets no line
    double p[3]; sw_held(a, p);
    sw_journal("%s: %s%.1f min played: %.1f fps, %.1f %% of frames below 30 fps, %u of 250 ms or more, %u slow stretches; the pacer's hold median %.1f ms; 90th percentiles GPU %.1f ms, replay %.1f, game %.1f; GPU clock %.0f MHz, thermal state up to %d",
               g_sw_place, lasting ? "so far " : "", a->ms / 6e4, a->n * 1000.0 / a->ms, 100.0 * a->below / a->n, a->hitch, g_sw_nstr, sw_pct(a, 3, 0.5), p[2], p[1], p[0], a->nclk ? a->clk / a->nclk : 0.0, a->therm);
}
static void sw_profile(uint64_t now) {   // a slow window: a profiled frame for the place, if it has none from the last SW_PROF_AGAIN_NS and none came in the last SW_PROF_GAP_NS
    if (g_sw_flushing) return;   // (the app going to the background: its next frame would be the one it comes back with)
    if (g_sw_prof_last && now - g_sw_prof_last < SW_PROF_GAP_NS) return;
    int i = 0; while (i < g_sw_npl && strcmp(g_sw_pl[i].name, g_sw_place)) i++;
    if (i == g_sw_npl) { if (g_sw_npl == 64) return; snprintf(g_sw_pl[i].name, sizeof g_sw_pl[i].name, "%s", g_sw_place); g_sw_pl[i].prof_at = 0; g_sw_npl++; }
    if (g_sw_pl[i].prof_at && now - g_sw_pl[i].prof_at < SW_PROF_AGAIN_NS) return;
    if (!prof_auto_request(g_sw_place)) return;
    g_sw_pl[i].prof_at = g_sw_prof_last = now;
}
static void sw_window_end(uint64_t now) {
    sw_acc *w = &g_sw_win;
    if (w->n >= 20 && w->ms >= 2000) {
        double fps = w->n * 1000.0 / w->ms; int slow = (double)w->below / w->n >= SW_SLOW_SHARE || fps < SW_SLOW_FPS;
        if (!g_sw_placed) slow = 0;   // the title and its menus, where the start-up list builds pipelines: a visit line only
        sw_merge(&g_sw_vis, w);
        if (slow) {
            if (!g_sw_open) { g_sw_open = 1; memset(&g_sw_str, 0, sizeof g_sw_str); g_sw_str_t0 = now - (uint64_t)(w->ms * 1e6);
                              int64_t d = (int64_t)(g_sw_str_t0 - g_sw_load_at); g_sw_str_load = g_sw_load_at && d < (int64_t)SW_AFTER_LOAD_NS ? (d > 0 ? d : 0) : -1; }
            sw_merge(&g_sw_str, w); sw_profile(now);
            if (g_sw_str.ms >= SW_STRETCH_MS) { sw_stretch_write(now, 1); g_sw_open = 0; }   // the next slow window opens a new stretch
        } else if (g_sw_open) { sw_stretch_write(now, 0); g_sw_open = 0; }
        if (g_sw_vis.ms - g_sw_vis_rep >= SW_VISIT_MS) { sw_visit_write(now, 1); g_sw_vis_rep = g_sw_vis.ms; }
    }
    memset(w, 0, sizeof *w);
}
static void sw_leave(uint64_t now) {   // the game left the place (a new one was taken): what is open of it is written
    sw_window_end(now);
    if (g_sw_open) { sw_stretch_write(now, 0); g_sw_open = 0; }
    sw_visit_write(now, 0);
    memset(&g_sw_vis, 0, sizeof g_sw_vis); g_sw_nstr = 0; g_sw_vis_rep = 0;
}
static void sw_frame(double shown_ms, double hold_ms, double game_ms, double replay_ms, double gpu_ms);
void dm_frame_costs(double shown_ms, double hold_ms, double game_ms, double replay_ms, double gpu_ms) {
    if (g_sw_on < 0) { const char *e = getenv("DM_VK_SLOW_WATCH"); int on = !(e && *e == '0'); if (!on) LOG("[slow] DM_VK_SLOW_WATCH=0: no slow-places journal");
                       const char *pf = DM_GAME_PLACE_FILES; if (!pf || !*pf) { g_sw_placed = 1; snprintf(g_sw_place, sizeof g_sw_place, "(a game without place_files)"); }
                       __atomic_store_n(&g_sw_on, on, __ATOMIC_RELEASE); }
    if (!g_sw_on) return;
    pthread_mutex_lock(&g_sw_mu); sw_frame(shown_ms, hold_ms, game_ms, replay_ms, gpu_ms); pthread_mutex_unlock(&g_sw_mu);
}
// The app went to the background (front_android.c APP_CMD_PAUSE, the app's thread; the game is held there, so dm_frame_costs is not running): the window so far is judged,
// an open stretch written and closed, and the visit gets a "so far" line if it grew by 20 s since its last. Coming back, the first frame (held: a second or more) counts
// for nothing, as after a load, and the visit goes on
void dm_slow_flush(void) {
    if (__atomic_load_n(&g_sw_on, __ATOMIC_ACQUIRE) <= 0) return;
    pthread_mutex_lock(&g_sw_mu); g_sw_flushing = 1;
    uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    if (!g_sw_pend_at) {   // (on a loading screen nothing is open: sw_frame judged the window when the place's file was opened)
        sw_window_end(now);
        if (g_sw_open) { sw_stretch_write(now, 0); g_sw_open = 0; }
        if (g_sw_vis.ms - g_sw_vis_rep >= 20000) { sw_visit_write(now, 1); g_sw_vis_rep = g_sw_vis.ms; }
    }
    g_sw_flushing = 0; pthread_mutex_unlock(&g_sw_mu);
}
static void sw_frame(double shown_ms, double hold_ms, double game_ms, double replay_ms, double gpu_ms) {
    uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    unsigned s = atomic_load_explicit(&g_sw_pseq, memory_order_acquire);
    if (s != g_sw_pseq_seen) { g_sw_pseq_seen = s; pthread_mutex_lock(&g_sw_pmu); memcpy(g_sw_pend, g_sw_pnew, sizeof g_sw_pend); pthread_mutex_unlock(&g_sw_pmu);
                               if (strcmp(g_sw_pend, g_sw_place)) { if (!g_sw_pend_at) sw_window_end(now); g_sw_pend_at = now; } else g_sw_pend_at = 0; }   // (the loading screen's frames count for neither)
    if (g_sw_pend_at) {
        if (shown_ms >= SW_LOAD_MS) { sw_leave(now); memcpy(g_sw_place, g_sw_pend, sizeof g_sw_place); g_sw_pend_at = 0; g_sw_load_at = now; g_sw_placed = 1; return; }
        if (now - g_sw_pend_at > SW_PEND_NS) { static int nlog; if (nlog++ < 8) LOG("[slow] %s's file was opened, but no load followed in %.0f s: still %s", g_sw_pend, SW_PEND_NS / 1e9, g_sw_place); g_sw_pend_at = 0; }
        else return;
    }
    if (shown_ms >= SW_GAP_MS) { sw_window_end(now); g_sw_load_at = now; return; }   // a load, or the game held in the background: the window so far is judged alone
    double st[4] = {game_ms, replay_ms, gpu_ms, hold_ms};
    sw_add(&g_sw_win, shown_ms, st);
    if (g_sw_fr++ % SW_SAMPLE == 0) {   // the GPU's clock and the thermal state
        if (g_sw_clk_fd == -2) g_sw_clk_fd = open("/sys/class/kgsl/kgsl-3d0/clock_mhz", O_RDONLY | O_CLOEXEC);
        char b[32]; ssize_t r = g_sw_clk_fd >= 0 ? pread(g_sw_clk_fd, b, sizeof b - 1, 0) : -1;
        if (r > 0) { b[r] = 0; unsigned mhz = (unsigned)atoi(b); if (mhz) { g_sw_win.clk += mhz; g_sw_win.nclk++; if (!g_sw_win.clk_min || mhz < g_sw_win.clk_min) g_sw_win.clk_min = mhz; } }
        int dm_thermal_now(void); int t = dm_thermal_now(); if (t > g_sw_win.therm) g_sw_win.therm = t;
    }
    if (g_sw_win.ms >= SW_WIN_MS) sw_window_end(now);
}
