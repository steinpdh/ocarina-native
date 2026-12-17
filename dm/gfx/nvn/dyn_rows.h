// The Dynamic 3D resolution's rule (DM_RENDER_ROWS=dynamic over the profile's DM_RENDER_LEVELS; hle_nvn.c dyn_tick runs it once a frame from the unlocked pacer): which of
// the game's own 3D sizes to draw at, so that the frame rate the player chose holds. The game's own controller cannot be used as it is: Ocarina of Time's load is the GPU's
// time a frame in percent of 1/60 s (main+0x5a8f0: the span between two of its timestamps, ns x 0.001 x 100 / 16666.67), held under a threshold of 108 (18 ms) in handheld
// mode, which the Odin 3's 22-37 ms frames are always over: it would sit at its floor. Nor can a frame's GPU time alone: at a frame rate the GPU has time to spare for, its
// governor lowers the clock until the frame fills most of its time, and the time read says "full" at any size. So each frame's GPU time is taken at the GPU's top clock
// (the pacer's clock scale, as its top-clock trials take it), in refreshes, against the hold of the chosen rate (unlocked: 30 fps's).
// Windows of DR_WIN frames; a window's 90th percentile decides:
// - over the hold (DR_DOWN): one level down (two when over by a quarter again);
// - the first window after a step down checks that the step freed GPU time, DR_GAIN of the hold at least. Where it did not, the size is not what holds the frame there
//   (in this game the GPU's time hardly follows the size in places: on the Odin 3 at Zora's Fountain, 810 to 576 rows freed about 1 ms of a 33 ms 90th percentile,
//   2026-12-15), so it goes back up, and that level is not left downwards again for DR_BACK0 s, doubled each time (to DR_BACK_MAX): a smaller picture for nothing;
// - under DR_FIT of the hold twice in a row: one level up, if the level above is not waiting out its time and the window's time grown by the two sizes' ratio of rows
//   still fits. The cost grows more slowly than the pixels in this game, mesh and compute work being most of it (at Lake Hylia on the Odin 3 Portal, 30.1 fps at 540
//   rows and 28.3 at 810, unlocked: the game note, Render scale), so the pixels' ratio would keep it below sizes that fit; a guess too low comes back down after a window.
//   A level left downwards waits DR_BACK0 s before it is tried again, doubled each time it does not hold (to DR_BACK_MAX).
// After a change DR_SETTLE frames count for nothing (the GPU's time is read up to 8 frames late, and the first frames at a size make its render targets); a load or a
// hitch (a frame on screen for more than DR_GAP_HOLDS holds) starts the window again. dm/tools/tests/test_dyn_rows.py checks it
#pragma once
#include <stdint.h>
#include <string.h>

#define DR_MAX 16           // levels
#define DR_WIN 60           // frames a window (2 s at 30 fps)
#define DR_SETTLE 12        // frames left out after a change, a load or a hitch
#define DR_DOWN 1.0         // a window over this much of the hold (its 90th percentile GPU time at the top clock): a level down
#define DR_FIT 0.9          // a window at most this much of the hold fits, and the level above is tried once its time grown by the rows' ratio fits too
#define DR_GAIN 0.03        // a step down that freed less GPU time than this much of the hold did not help
#define DR_GAP_HOLDS 3.0    // a frame on screen for more than this many holds: a load or a hitch
#define DR_BACK0 20.0       // s a level waits before it is tried again (upwards: it did not hold; downwards: going down from it did not help); doubled each time
#define DR_BACK_MAX 160.0

typedef struct {
    int n, at;                       // levels (rows, largest first) and the one in effect
    int rows[DR_MAX];
    int settle, nw, fits;            // frames still left out; samples in the window; windows in a row that fitted at this level
    int from;                        // the level a step down came from, until the first window after it has said whether it helped (-1: none)
    float w[DR_WIN];                 // the window: GPU time at the top clock, refreshes
    float p90[DR_MAX];               // each level's last window's 90th percentile (0: never measured)
    double back[DR_MAX], dback[DR_MAX];      // s the level waits after its next failure upwards / its next step down that did not help
    uint64_t until[DR_MAX], duntil[DR_MAX];  // when it may be tried again upwards / left downwards again (ns)
    int changes, undone;             // changes; steps down undone for not helping
} dr_state;

static inline void dr_init(dr_state *s, const int *rows, int n, int at) {
    memset(s, 0, sizeof *s); if (n > DR_MAX) n = DR_MAX; s->n = n > 0 ? n : 0; memcpy(s->rows, rows, (size_t)s->n * sizeof *rows);
    s->at = at < 0 ? 0 : at >= s->n ? s->n - 1 : at; s->settle = DR_SETTLE; s->from = -1;
    for (int i = 0; i < DR_MAX; i++) s->back[i] = s->dback[i] = DR_BACK0;
}
// The level nearest a number of rows (a tie: the larger)
static inline int dr_level_of(const dr_state *s, int rows) {
    int best = 0; for (int i = 1; i < s->n; i++) { int d = s->rows[i] - rows, b = s->rows[best] - rows; if ((d < 0 ? -d : d) < (b < 0 ? -b : b)) best = i; }
    return best;
}
static inline void dr_restart(dr_state *s) { s->nw = 0; s->fits = 0; s->settle = DR_SETTLE; }
static inline double dr_twice(double b) { return b * 2 > DR_BACK_MAX ? DR_BACK_MAX : b * 2; }
// One frame: g its GPU time at the top clock in refreshes (< 0: not known), shown its time on screen in refreshes, hold the chosen rate's hold in refreshes, now in ns.
// -> the level to draw at (s->at)
static inline int dr_frame(dr_state *s, double g, double shown, int hold, uint64_t now) {
    if (s->n < 2 || hold <= 0) return s->at;
    if (shown > DR_GAP_HOLDS * hold) { dr_restart(s); return s->at; }
    if (s->settle > 0) { s->settle--; return s->at; }
    if (g < 0) return s->at;
    s->w[s->nw++] = (float)g;
    if (s->nw < DR_WIN) return s->at;
    float v[DR_WIN]; memcpy(v, s->w, sizeof v); s->nw = 0;
    for (int i = 1; i < DR_WIN; i++) for (int j = i; j > 0 && v[j - 1] > v[j]; j--) { float t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    const float p = v[(DR_WIN * 9 + 9) / 10 - 1], down = (float)(DR_DOWN * hold), fit = (float)(DR_FIT * hold);
    s->p90[s->at] = p;
    if (s->from >= 0) {   // the first window after a step down: did it free GPU time?
        const int u = s->from; s->from = -1;
        if (s->p90[u] - p < (float)(DR_GAIN * hold)) {   // no: back up, and not down from there again for a while
            s->duntil[u] = now + (uint64_t)(s->dback[u] * 1e9); s->dback[u] = dr_twice(s->dback[u]);
            s->until[u] = 0; s->at = u; s->fits = 0; s->settle = DR_SETTLE; s->changes++; s->undone++;
            return s->at;
        }
        s->dback[u] = DR_BACK0;   // it helped: the size holds the frame there
    }
    if (p > down) {   // too slow here: down, if that is not known not to help from here, and this level waits before it is tried again
        s->fits = 0;
        if (s->at >= s->n - 1 || now < s->duntil[s->at]) return s->at;
        s->until[s->at] = now + (uint64_t)(s->back[s->at] * 1e9); s->back[s->at] = dr_twice(s->back[s->at]);
        s->from = s->at;
        s->at += p > 1.25f * down && s->at + 2 < s->n ? 2 : 1;
        s->settle = DR_SETTLE; s->changes++;
        return s->at;
    }
    if (p > fit) { s->fits = 0; return s->at; }   // between: stays
    s->back[s->at] = DR_BACK0;   // it fits: a later failure here waits the shortest time again
    if (++s->fits < 2 || s->at == 0 || now < s->until[s->at - 1]) return s->at;
    if (p * (float)s->rows[s->at - 1] / (float)s->rows[s->at] > fit) return s->at;
    s->at--; s->fits = 0; s->settle = DR_SETTLE; s->changes++;
    return s->at;
}
