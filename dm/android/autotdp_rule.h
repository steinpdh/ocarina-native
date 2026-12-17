// AutoTDP's rule (DM_AUTOTDP: the launcher's CPU/GPU AutoTDP for AYN devices): once a window of frames (about a second), the GPU's allowed clock range and each CPU
// cluster's clock cap. autotdp.c feeds it the frames and writes what it decides through AYN's root helper (AutoTdp.java); dm/tools/tests/test_autotdp_rule.py drives it
// on the PC. Its order is the player's (2026-11-30, against the Odin's stock setup: Standard performance mode, Smart fan): first an even frame rate over a long session
// (no frames late for want of a clock, no stall like the Deku Tree's GPU left at 443 MHz), then never slower than stock anywhere, then power and heat where they cost
// neither, mostly so that the phone reaches SEVERE (where the frame step's thermal cap holds 30 fps) later or never. Any clock up to the hardware's top is allowed.
//   What it knows of each frame (hle_nvn.c ul_tick, the unlocked frame rate's pacer): the time the pacer holds it on screen (its hold, whole refreshes), the next shorter
//   hold's time (0 at the frame-rate cap), and how long each stage of the pipeline was busy with it: the game's thread (less its waits on the host), the replay's CPU
//   (the slower of the NVN queue replay and Android's recorder) and the GPU. Over a window: the median hold, each stage's 90th percentile, and the GPU's mean clock.
//   The budget is the hold's time: a stage over it makes the pacer hold the frames a refresh longer.
//   - the GPU: its time is taken to scale with 1/clock (true of the shaders; memory-bound work slows less, so the prediction errs on the safe side and each level down
//     is measured the next window). Over TR_LATE of the hold, where the clock it ran at fell short of what it needs, the floor (min_pwrlevel) goes at once to the
//     slowest level whose predicted time fits TR_FIT: the floor the governor lacked where the replay kept the GPU waiting. Where the governor already gave that clock
//     no floor is set, and a floor raised before comes down a level a window once its hold (TR_FHOLD windows, doubling on each raise up to TR_FHOLD_MAX) is over; if
//     the governor falls short on the way down, the floor goes back up at once. A floor at the governor's own top only kept the GPU's top voltage through its idle
//     gaps: Lake Hylia (GPU 31-32 ms of a 33.3 ms hold, the governor at 1.1 GHz in every sample without AutoTDP) drew 0.5 W more with the floor held at the top level
//     for 8 minutes, at the same frames. With TR_DOWN to spare under TR_FIT, the floor comes down a level a window; in between nothing changes (a
//     memory-bound GPU, whose time hardly follows the clock, was otherwise stepped up level by level for nothing). A ceiling (the level above the floor) only where
//     it costs no frame rate: the GPU's time at the ceiling's clock under TR_GPU_ROOM of the CPU stage's and under TR_FIT of the hold (a CPU-bound scene, a menu). Else
//     none, as on stock: the governor may take the GPU to the top, and the pacer to a shorter hold (a ceiling a level above the floor held the Deku Tree at 34.5 fps
//     where the phone without AutoTDP reached 35.6).
//   - the CPU clusters: a cap's slowdown is taken as the full step (the busy thread ran at the cap), the most it can be. Over TR_HOT_CPU of the hold every cap goes to
//     the hardware's top (above the firmware's own in-game caps, 2.23 / 3.51 GHz on stock); over TR_FIT_CPU + TR_DOWN each to what fits TR_FIT_CPU; with TR_DOWN to
//     spare under TR_FIT_CPU a cap comes down a step a window, no lower than the cluster's lo. A GPU-bound scene so gives the CPU's power to the GPU's thermal room
//     (Kokiri Forest against OdinHub's caps: the same 24 fps at 3.8 W less, the prime cores 20 °C cooler, no SEVERE).
//   - a shorter hold (a higher frame rate: the frame step's target is the cap): tried while the phone is cool (the heat, below) where the pacer itself would step down
//     at the top clocks (every stage's 90th percentile, at the top clocks, a tenth of a refresh within the shorter hold), and no try failed recently. Not only where it
//     fit 85 % of it: in the Deku Tree (chain 7) the pacer came out of a load at 33.3 ms in half the runs, the governor then held the GPU at 967 MHz, where its
//     26.6 ms did not fit 25, and the scene stayed at 30 fps; at the top clock it takes 23.4 ms, 94 % of 25, and the runs that came out at 25 ms held near 40 fps
//     (36.6, p95 29.3 ms against 33.7). The aim is 40 fps wherever it holds; the warm settle brings it back to 30 as the phone warms. The budget becomes
//     the shorter hold; the pacer steps down by itself once the frames fit (its 30-frame 90th percentile). A try that has not brought the hold down within TR_TRY windows failed: the clocks go back to what they were before it, and no other try for cool
//     windows, doubling up to TR_COOL_MAX. Not while warm: a shorter hold bought then brings SEVERE, and its 30 fps, sooner.
//   - a hold that went up by at most half while the rule held clocks below the top (a GPU ceiling under the top level or a cap under its top): the rule's own lowering
//     may have made those frames late (three late frames in a row step the pacer up, and it steps down only when its 90th percentile fits the shorter hold with a tenth
//     of a refresh to spare, which clocks fitted to TR_FIT of the longer one never give), so the hold before is tried again at once, whatever the cooldown. A floor at
//     the slowest level with no ceiling is the device's own and doesn't count (counted, a load from the 60 fps title, 16.7 → 50 ms, tried 16.7 at the top clock).
//     Back to a hold shorter than 30 fps' only where the top clocks reach it and no failed try's cooldown runs: a 20-minute play session on stock clocks (2026-12-01)
//     had 27 tries of 25 ms back from 33.3, most with the GPU at 1.1 GHz already (28 ms against 25), each a few late frames, and they found it stuttered more than
//     without AutoTDP. The cooldown outlasts the put-backs of loads and pauses (tr_start), which started it again at each of that session's 27.
//   - never slower than the device alone: at a hold a refresh or two longer than 30 fps' (24 and 20 fps, not a load) the clocks are fitted to 30 fps' (the aim), so
//     the rule's own lowering never keeps a scene there
//   - steadiness over the mean: a hold that changed TR_SWINGS times in TR_HIST windows between neighbouring holds (two refreshes apart at most: 40 and 30 fps in turn;
//     a bigger change is a scene's, a load's, and starts the count again) settles at the longest of them but never past 30 fps' (a 30 / 24 fps swing settled at
//     24 fps for minutes in that session: at 30 fps' it only stops the tries and leaves the longer frames to the pacer, as without AutoTDP), and from thermal state 1 (or a forecast from TR_HR_NOW: the
//     heat, below) a hold shorter than 30 fps' settles at 30 fps' while the phone stays warm. Settled, the pacer holds at least the settled hold (tr_hold_min →
//     autotdp.c dm_fps_hold_min: no late frames to get there, no step down from it), no try is made, and the clocks are fitted to the settled hold, which saves the
//     power the shorter one took. When a settle ends the shorter hold may come back; a hold back up at the settled one within the next settle's length settles again at
//     once. A settle ends at once when the scene got clearly lighter (every stage would fit a hold two refreshes shorter at the top clocks).
//   - heat that ends a shorter hold holds 30 fps' for as long as the shorter one would not last (2026-12-01: as long as necessary). The run that heated
//     the phone (the windows from the first hold shorter than 30 fps' while cool to the warm settle, and the forecast at both ends) gives a rate; the shorter hold
//     comes back (a try, or the pacer stepping down by itself) only once the warm settle is over and the forecast is down to where, at that rate, it would last
//     TR_LAST windows (about 10 minutes), or the scene changes (a load: another scene's work heats the phone at another rate). Without a forecast (or one that did
//     not rise), a run shorter than TR_LAST holds until the scene changes. A light scene doesn't end it, as it doesn't end the warm settle. The Deku Tree on stock
//     before (b07496a3): 25 ms from a forecast of 0.63 to LIGHT at 0.94 in 200 windows; at 30 fps the forecast fell to 0.82 within 100 s, the warm settle ended,
//     and back at 25 ms it rose 0.82 → 0.91 in 36 s (the phone's slower heat stays): 3 minutes at 40 fps and 1.6 at 30 in turn, the 40 fps runs shorter each time.
//     The rate is the run's mean, which errs long (the forecast rises fastest from a warm start), hence 10 minutes for what should hold five.
//   - while warm (thermal state 1, Android's LIGHT and MODERATE, or the forecast: the heat, below) the CPU's share is TR_FIT_CPU_WARM (more of its power to the GPU
//     while the phone warms). No closer at SEVERE: a share of 92 % there (TR_FIT_HOT, removed) took Lake Hylia's performance cores to 2.0 GHz for minutes with the
//     CPU stage at 25-30 ms of a 33.3 ms hold beside the GPU's 31: with both stages that near the hold more frames missed it, 49 changes of the hold against 23
//     without AutoTDP, p95 40.8 ms against 39.6, for 7 % less power. Steadiness comes first, so a stage keeps its room whatever the heat.
//   - the heat: Android's thermal status (dm_thermal_now), and its forecast of the thermal headroom 10 s ahead (ADPF's AThermal_getThermalHeadroom, 1.0 where SEVERE
//     starts; dm_thermal_headroom, −1 while Android has given none). Google's thermal guide: over 0.85 reduce work if you can, over 0.95 now. The forecast only makes
//     the rule act sooner than the status would: warm (no try, the CPU's warm share) from the device's MODERATE threshold (hr_warm: dm_thermal_headroom_at(2), else
//     TR_HR_WARM), kept until it falls TR_HR_HYST under it; from TR_HR_NOW the warm settle at 30 fps, and a try fails (no hold is tried again either). The status
//     paths stay as they were, and are all there is without a forecast: warm and the warm settle from thermal state 1, a try's failure from 2. Not the other way round
//     (the forecast replacing the status): in AOSP the status is the highest of every sensor the thermal HAL reports, the forecast the skin's alone, and a skin
//     forecast that stays low while the cores reach LIGHT would have put the warm settle off, against the player's order (steadiness first).
#pragma once
#include <stdint.h>
#include <string.h>

enum { TR_LV = 16, TR_FQ = 32, TR_CL = 3, TR_TRY = 3, TR_COOL = 4, TR_COOL_MAX = 120, TR_HIST = 30, TR_SWINGS = 3, TR_SETTLE = 60, TR_SETTLE_MAX = 600,
       TR_FHOLD = 30, TR_FHOLD_MAX = 600, TR_LAST = 600 };
#define TR_30 (1000.0f / 30)   // the frame step's thermal cap holds 30 fps at SEVERE
#define TR_LATE 0.90f       // a GPU over this share of the hold gets the floor it needs at once (the pacer steps up on frames a tenth of a refresh over the hold)
#define TR_FIT 0.80f        // the share a stage's 90th percentile is given room for when a clock is raised
#define TR_FIT_CPU 0.75f    // the CPU's share (its time is less certain: the cap's effect is guessed at its most)
#define TR_FIT_CPU_WARM 0.80f   // the CPU's share while warm
#define TR_HOT_CPU 0.90f    // over this share every cap goes back to the top
#define TR_DOWN 0.05f       // a clock comes down a step only when the stage would still fit this much under its share (no step back and forth on the measurements' noise)
#define TR_GPU_ROOM 0.90f   // a GPU gets a ceiling (a level above its floor) only where its time at the ceiling stays under this share of the CPU stage's
#define TR_STEP 0.1f        // the pacer steps down when its 90th percentile fits the shorter hold with this share of a refresh to spare (hle_nvn.c ul_step): a try's test
#define TR_FASTER 0.85f     // a settle ends early when every stage, at the top clocks, would take at most this share of a hold two refreshes shorter
#define TR_HR_WARM 0.85f    // a 10 s headroom forecast from which the phone counts as warm, where the device gives no MODERATE threshold (Google: reduce work if you can)
#define TR_HR_HYST 0.05f    // warm by the forecast ends only this far under where it began (no warm and cool in turn on the forecast's noise)
#define TR_HR_NOW 0.95f     // a 10 s headroom forecast from which the phone counts as near SEVERE (Google: reduce work now)

typedef struct {
    int ng; unsigned mhz[TR_LV];   // the GPU's levels, fastest first (KGSL's pwrlevel order: level 0 the fastest)
    int gtop, gbot;                // the fastest and the slowest level the rule may use (the range the device had when AutoTDP took it)
    int ncl; struct { int nf; unsigned khz[TR_FQ]; int lo, hi; } cl[TR_CL];   // each cluster's steps, slowest first; the lowest and highest cap index the rule may use
    int gf, gc;                    // decided: the GPU's floor and ceiling levels (min_pwrlevel, max_pwrlevel)
    int cap[TR_CL];                // decided: each cluster's cap index
    int try_gf, try_gc, try_cap[TR_CL];   // the clocks before the try in progress, put back if it fails
    int cool, cool_len, trying, try_n; float try_ms, last_ms;   // windows before the next try; the next cooldown; a try in progress, its windows so far, the hold it aims
                                                                // at; the last window's hold
    unsigned char hchg[TR_HIST]; float hlen[TR_HIST]; unsigned hn;   // the last TR_HIST windows: whether the hold changed, and the hold
    float refresh;                 // ms: a refresh (the hold less the next shorter one), the last seen
    float settle_ms; int settle_n, settle_len;   // settled at this hold (0: not) for settle_n more windows (the pacer's shortest hold: tr_hold_min); the next settle's length
    float settled_ms; int since_settle;   // the last settle's hold, and windows since it ended (a hold back up to it within settle_len settles again at once)
    float hr_warm;                 // the 10 s headroom forecast from which the phone counts as warm: the device's MODERATE threshold (0: TR_HR_WARM)
    int warm, heat;                // warm by the forecast (with its hysteresis); the heat the last window acted on: 0 cool, 1 warm, 2 the warm settle's (or hotter)
    int fhold, fhold_len;          // windows the GPU's floor is held before it may come down while the GPU is late; the next raise's hold
    unsigned sh_w0; float sh_hr0; int sh_off;   // the run of holds shorter than 30 fps' (begun cool) began at window sh_w0 (0: none) at forecast sh_hr0; windows at 30 fps' or
                                                // longer since (TR_SETTLE of them end the run)
    float lock_ms, lock_hr;        // heat ended the last run: no hold shorter than lock_ms (0: none) until the forecast is down to lock_hr (under 0: until the scene changes)
    unsigned lock_d; float lock_h0, lock_h1;   // that run, for the log: its windows, and the forecast at its start and end
    unsigned windows, gpu_up, gpu_down, cpu_up, cpu_down, tries, backs, wins, fails, settles, lifts, locks;
} tr_state;

typedef struct {
    int n;                         // frames in the window
    float hold, faster;            // ms: the median hold, and the next shorter hold's (0: none, at the cap)
    float gpu90, cpu90;            // ms: the GPU's 90th percentile, and the slower CPU stage's (game thread or replay)
    float gmhz;                    // the GPU's mean clock over the window (0: not known, its floor is taken)
    int thermal;                   // dm_thermal_now: 0 none, 1 light/moderate, 2 severe, 3 critical and above, −1 unknown
    float headroom;                // dm_thermal_headroom: Android's forecast 10 s ahead, 1.0 where SEVERE starts; −1 none (and with no forecast, any value under 0)
} tr_win;

// The q-quantile of v[0..n) (0.5 the median), v sorted in place
static void tr_sort(float *v, int n) { for (int i = 1; i < n; i++) for (int j = i; j > 0 && v[j - 1] > v[j]; j--) { float t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; } }
static float tr_q(float *v, int n, float q) { if (n <= 0) return 0; tr_sort(v, n); int i = (int)(q * (float)n); return v[i < n ? i : n - 1]; }

// The device's range when AutoTDP takes it: GPU levels gtop..gbot (max_pwrlevel, min_pwrlevel as found), every cluster at its cap index hi. Nothing is changed yet:
// the floor is the device's own (gf = gbot), the ceiling too (gc = gtop)
static void tr_start(tr_state *s) {
    s->gf = s->gbot; s->gc = s->gtop;
    for (int k = 0; k < s->ncl; k++) s->cap[k] = s->cl[k].hi;
    if (!s->cool_len) s->cool_len = TR_COOL;   // a failed try's cooldown outlasts a put-back (a load's, a pause's): it started again at each of the player's loads
    s->trying = 0; s->try_n = 0; s->try_ms = s->last_ms = 0; s->fhold = 0; s->fhold_len = TR_FHOLD;
    memset(s->hchg, 0, sizeof s->hchg); memset(s->hlen, 0, sizeof s->hlen); s->hn = 0; s->settle_ms = 0; s->settle_n = 0; s->settled_ms = 0; s->since_settle = 0;
    if (!s->settle_len) s->settle_len = TR_SETTLE;
    if (!(s->hr_warm > 0 && s->hr_warm <= 1)) s->hr_warm = TR_HR_WARM;   // a threshold the device gives outside (0, 1] is not one
    s->warm = 0; s->heat = 0; s->sh_w0 = 0; s->sh_off = 0; s->lock_ms = 0;
}

// The cap cluster k has of its own, as step index i (the firmware's: 2.23 / 3.51 GHz on the Odin 3 in Standard; or a tool's lock): the highest cap the rule uses from
// here, as read while AutoTDP holds nothing (the lowest such read: a put-back's release to the hardware's top reads until the firmware writes its own again). Above it
// the cores only ran hotter: on Lake Hylia (stock, 10 min) caps up to 3.53 / 4.32 GHz took the hottest core from 90 to 99 °C and the thermal status from 3 to 4, for a
// lower mean frame rate and a longer 99th percentile; the firmware never moved its own caps in the stock run, at SEVERE either
static int tr_own(tr_state *s, int k, int i) {
    if (k < 0 || k >= s->ncl || i < 0 || i >= s->cl[k].hi) return 0;
    s->cl[k].hi = i; if (s->cl[k].lo > i) s->cl[k].lo = i;
    if (s->cap[k] > i) s->cap[k] = i;
    if (s->try_cap[k] > i) s->try_cap[k] = i;
    return 1;
}

// The slowest GPU level whose predicted time fits budget: the GPU took gpu ms at mhz; a level of m MHz takes gpu·mhz/m
static int tr_gpu_need(const tr_state *s, float gpu, float mhz, float budget) {
    for (int l = s->gbot; l > s->gtop; l--) if (gpu * mhz <= budget * (float)s->mhz[l]) return l;
    return s->gtop;
}
// The lowest cap of cluster k whose predicted time fits budget: the slower CPU stage took cpu ms at its cap now; a cap of K takes cpu·khz[cap]/khz[K]
static int tr_cpu_need(const tr_state *s, int k, float cpu, float budget) {
    float at = (float)s->cl[k].khz[s->cap[k]];
    for (int i = s->cl[k].lo; i < s->cl[k].hi; i++) if (cpu * at <= budget * (float)s->cl[k].khz[i]) return i;
    return s->cl[k].hi;
}

// A frame running late (a load starting while a light scene's clocks are held): the GPU's ceiling to the top level and every cap to its top at once, not at the next window,
// which waits for 8 frames (Lake Hylia's load began with the title screen's 222 MHz ceiling held and took 1.6 and 1.3 s a frame, against 0.8 and 0.8 s without AutoTDP; the
// floor stays, it only makes the GPU faster). → 1 when anything changed
static int tr_lift(tr_state *s) {
    int ch = s->gc != s->gtop; s->gc = s->gtop;
    for (int k = 0; k < s->ncl; k++) if (s->cap[k] < s->cl[k].hi) { s->cap[k] = s->cl[k].hi; ch = 1; }
    if (ch) s->lifts++;
    return ch;
}

// The pacer's shortest hold the rule wants, in ms (0: none): the settled hold while settled, and 30 fps' while heat holds it there
static float tr_hold_min(const tr_state *s) { return s->settle_ms > s->lock_ms ? s->settle_ms : s->lock_ms; }

// The warm settle has just ended a run of shorter holds (h30: 30 fps' hold; hr: the forecast now, under 0 none): how long 30 fps' holds. The forecast's rate over the
// run, from at least TR_SETTLE windows (a run of a few windows says nothing of a rate), gives the forecast from which the shorter hold would last TR_LAST windows
static void tr_lock(tr_state *s, float h30, float hr) {
    if (!s->sh_w0) return;
    unsigned d = s->windows - s->sh_w0 + 1; float h0 = s->sh_hr0;
    s->sh_w0 = 0; s->lock_d = d; s->lock_h0 = h0; s->lock_h1 = hr;
    if (h0 >= 0 && hr > h0 + 0.005f) { float dd = (float)(d > TR_SETTLE ? d : TR_SETTLE); s->lock_hr = hr - (hr - h0) * (float)TR_LAST / dd; }
    else if (d < TR_LAST) s->lock_hr = -1;   // no rate: until the scene changes
    else return;                             // it lasted: the warm settle's own time, as before
    s->lock_ms = h30; s->locks++;
}

// One window: the new floor, ceiling and caps in s (gf, gc, cap); → 1 when any changed
static int tr_step(tr_state *s, const tr_win *w) {
    s->windows++;
    if (w->n < 4 || w->hold <= 0) return 0;
    // the heat: warm (no try, the CPU's warm share), s30 (the warm settle at 30 fps), hot (a try fails, no hold is tried again). The status as before; the forecast,
    // where Android gives one, only sooner
    int fc = w->headroom >= 0, now = fc && w->headroom >= TR_HR_NOW;
    s->warm = fc && (w->headroom >= s->hr_warm || (s->warm && w->headroom >= s->hr_warm - TR_HR_HYST));
    int s30 = w->thermal >= 1 || now, warm = s30 || s->warm, hot = w->thermal >= 2 || now;
    s->heat = s30 ? 2 : warm;
    float fit = TR_FIT, fitc = warm ? TR_FIT_CPU_WARM : TR_FIT_CPU;
    float gmhz = w->gmhz > 0 ? w->gmhz : (float)s->mhz[s->gf];
    if (s->cool > 0) s->cool--;
    if (s->fhold > 0) s->fhold--;
    int gf0 = s->gf, gc0 = s->gc, cap0[TR_CL], back = 0, changed = 0; memcpy(cap0, s->cap, sizeof cap0);
    // steadiness first: the holds of the last TR_HIST windows. TR_SWINGS changes among them (a scene that swings between two holds, 40 and 30 fps, as on stock when the
    // GPU's clock or the phone's heat moves) settle at the longest of them for settle_len windows, doubling up to TR_SETTLE_MAX each time it comes back; from thermal
    // state 1 (or a forecast from TR_HR_NOW) a hold shorter than 30 fps' settles there for as long as the phone stays warm (the frame step's thermal cap would bring it there at SEVERE anyway, as a
    // swing). A steady 30 plays better than 40 that drops to 30: a lower mean is not traded for steadiness
    if (w->faster > 0) s->refresh = w->hold - w->faster;
    // a change between neighbouring holds (two refreshes apart at most, and by at most half) counts; a bigger one is a scene change (a load: 25 → 100 → 66.7 → 50 ms on
    // Lake Hylia's, which settled the pacer at 100 ms, 10 fps, when it counted) and starts the history again
    float d = w->hold - s->last_ms; if (d < 0) d = -d;
    int moved = s->last_ms > 0 && d > 0.5f, near = s->refresh > 0 && d <= s->refresh * 2 + 0.5f && d <= s->last_ms * 0.5f + 0.01f;
    int scene = moved && !near;
    if (scene) { memset(s->hchg, 0, sizeof s->hchg); memset(s->hlen, 0, sizeof s->hlen); s->hn = 0; s->settled_ms = 0; s->lock_ms = 0; s->sh_w0 = 0; }
    { unsigned k = s->hn % TR_HIST; s->hchg[k] = moved && near; s->hlen[k] = w->hold; s->hn++; }
    int swings = 0; float longest = 0;
    for (int k = 0; k < TR_HIST && k < (int)s->hn; k++) { swings += s->hchg[k]; if (s->hlen[k] > longest) longest = s->hlen[k]; }
    float h30 = s->refresh > 0 ? s->refresh * (float)(int)(TR_30 / s->refresh + 0.99f) : 0;
    // a scene change (a load) ends a settle but the warm one at 30 fps': the swings were the last scene's (the title's 16.7 / 25 ms settled the Deku Tree at 25 ms
    // through its load and blocked tries for a minute)
    if (scene && s->settle_ms > 0 && !(s30 && s->settle_ms >= h30 - 0.01f && s->settle_ms <= h30 + 0.01f)) { s->settle_ms = 0; s->settle_n = 0; }
    // a settle ends when its time is up, or at once when the scene got clearly lighter: every stage would fit, at the top clocks, a hold two refreshes shorter. While
    // the phone is warm, not for a hold shorter than 30 fps': the warm settle is the heat's, not the scene's, and ended by a light scene it came back the next window
    // (Lake Hylia's start on stock: 60 and 30 fps a second each for 45 s)
    if (s->settle_ms > 0 && s->refresh > 0 && w->faster > 0) {
        float sp = 1; for (int k = 0; k < s->ncl; k++) { float r = (float)s->cl[k].khz[s->cl[k].hi] / (float)s->cl[k].khz[s->cap[k]]; if (k == 0 || r < sp) sp = r; }
        float two = s->settle_ms - 2 * s->refresh, gtop = w->gpu90 * gmhz / (float)s->mhz[s->gtop];
        if (two > 0 && (!s30 || two >= h30 - 0.01f) && gtop <= two * TR_FASTER && w->cpu90 / sp <= two * TR_FASTER) { s->settle_n = 0; s->settle_ms = 0; s->settled_ms = 0; }
    }
    if (s->settle_n > 0 && !--s->settle_n) { s->settled_ms = s->settle_ms; s->since_settle = 0; s->settle_ms = 0; }
    else if (!s->settle_ms && s->settled_ms > 0 && ++s->since_settle > s->settle_len) s->settled_ms = 0;
    if (!s->settle_ms && s->settled_ms > 0 && w->hold >= s->settled_ms - 0.01f && w->hold <= s->settled_ms + 0.01f && s->hchg[(s->hn - 1) % TR_HIST]) swings = TR_SWINGS;   // back up to the last settle's hold, from a neighbour
    // never at a hold longer than 30 fps' (a swing between 30 and 24 fps settled at 24 for minutes in a play session; on its own the pacer shows mostly 30 there):
    // at 30 fps' then, which stops the tries for a shorter one and leaves the longer frames to the pacer, as without AutoTDP
    if (h30 > 0 && longest > h30 + 0.01f) longest = h30;
    if (swings >= TR_SWINGS && longest > s->settle_ms + 0.01f) {
        s->settle_ms = longest; s->settle_n = s->settle_len; s->settle_len = s->settle_len * 2 > TR_SETTLE_MAX ? TR_SETTLE_MAX : s->settle_len * 2; s->settles++;
        memset(s->hchg, 0, sizeof s->hchg); s->trying = 0;
    }
    if (s30 && h30 > 0 && w->hold < h30 - 0.01f && s->settle_ms < h30 - 0.01f) { s->settle_ms = h30; s->settles++; s->trying = 0; tr_lock(s, h30, w->headroom); }
    if (s30 && s->settle_ms >= h30 - 0.01f && s->settle_n < TR_SETTLE) s->settle_n = TR_SETTLE;   // (kept while warm)
    // the run of shorter holds the heat may end: begun while cool, over after TR_SETTLE windows at 30 fps' or longer (the phone cools there). Heat that ended one
    // holds 30 fps' until the forecast is down to where the shorter hold would last (tr_lock), or a scene change, above
    if (h30 > 0 && w->hold < h30 - 0.01f && !s30) { if (!s->sh_w0) { s->sh_w0 = s->windows; s->sh_hr0 = fc ? w->headroom : -1; } s->sh_off = 0; }
    else if (s->sh_w0 && ++s->sh_off >= TR_SETTLE) s->sh_w0 = 0;
    if (s->lock_ms > 0 && !s30 && !s->warm && fc && w->headroom <= s->lock_hr) s->lock_ms = 0;
    // a try for a shorter hold: done once the pacer is there; failed after TR_TRY windows, or on heat. A failed try's clocks go back to what they were before it, and this
    // window decides nothing more: measured at the try's clocks, a GPU whose time did not follow the clock (memory-bound work) reads as needing more than it did
    if (s->trying) {
        s->try_n++;
        if (w->hold <= s->try_ms + 0.01f) { s->trying = 0; s->wins++; s->cool_len = TR_COOL; }
        else if (s->try_n >= TR_TRY || hot) {
            s->trying = 0; s->fails++; s->cool = s->cool_len; s->cool_len = s->cool_len * 2 > TR_COOL_MAX ? TR_COOL_MAX : s->cool_len * 2;
            s->gf = s->try_gf; s->gc = s->try_gc; memcpy(s->cap, s->try_cap, sizeof s->cap); back = 1;
        }
    }
    if (back) { s->last_ms = w->hold; return s->gf != gf0 || s->gc != gc0 || memcmp(s->cap, cap0, sizeof cap0) != 0; }
    // the hold went up by a step or two (at most half again: a load's jump is not the rule's doing) while the rule held clocks below the top (a GPU ceiling under the
    // top level, or a cap under its top; a floor at the slowest level with no ceiling is the device's own): the hold before, again at once
    int below = s->gc > s->gtop; for (int k = 0; k < s->ncl; k++) below |= s->cap[k] < s->cl[k].hi;
    // each stage's 90th percentile at the top clocks (the GPU's top level, every cap at its top: the CPU's speed-up the least of the clusters', one already there gives
    // none), and the pacer's margin: a hold is within reach where both fit it with a tenth of a refresh to spare (the pacer steps down there by itself)
    float sp = 1; for (int k = 0; k < s->ncl; k++) { float r = (float)s->cl[k].khz[s->cl[k].hi] / (float)s->cl[k].khz[s->cap[k]]; if (k == 0 || r < sp) sp = r; }
    float gtop = w->gpu90 * gmhz / (float)s->mhz[s->gtop], ctop = w->cpu90 / sp, m = TR_STEP * (s->refresh > 0 ? s->refresh : w->hold - w->faster);
    int go = 0;
    // back to a hold shorter than 30 fps' (40) only where it is within reach at the top clocks, and not in a failed try's cooldown: a play session had 27 tries of
    // 25 ms back from 33.3, most with the GPU at 1.1 GHz already (28 ms of 25), each a stutter, and the loads' put-backs started the cooldown again. To 30 fps' or a
    // longer hold, at once as before (the rule's clocks must not make a scene slower than it runs without AutoTDP)
    int reach = !(h30 > 0 && s->last_ms < h30 - 0.01f) || (!s->cool && gtop + m <= s->last_ms && ctop + m <= s->last_ms);
    if (!s->trying && !s->settle_ms && s->last_ms > 0 && w->hold > s->last_ms + 0.01f && w->hold <= s->last_ms * 1.5f + 0.01f && below && !hot && reach
        && !(s->lock_ms > 0 && s->last_ms < s->lock_ms - 0.01f)) { go = 1; s->try_ms = s->last_ms; s->backs++; }
    s->last_ms = w->hold;
    // a shorter hold, while the phone is cool, where the pacer would step down at the top clocks: every stage's 90th percentile there a tenth of a refresh within it
    if (!s->trying && !go && !s->settle_ms && w->faster > 0 && !warm && !s->cool && !(s->lock_ms > 0 && w->faster < s->lock_ms - 0.01f)
        && gtop + m <= w->faster && ctop + m <= w->faster) { go = 1; s->try_ms = w->faster; }
    if (go) { s->trying = 1; s->try_n = 0; s->tries++; s->try_gf = s->gf; s->try_gc = s->gc; memcpy(s->try_cap, s->cap, sizeof s->cap); }
    float hm = tr_hold_min(s), aim = s->trying ? s->try_ms : hm > w->hold ? hm : w->hold;
    // clocks never fitted to a hold a refresh or two longer than 30 fps' (24 and 20 fps: a scene at its limit): what 30 needs, as the device would give it. Not for a
    // load's jump or its long holds, whose frames are the load's work: fitted to 30 they pinned the GPU's floor at the top through the light title after it
    if (!s->trying && h30 > 0 && aim > h30 && !scene && w->hold <= h30 + 2 * s->refresh + 0.01f) aim = h30;
    int gf = s->gf, gc;
    // the GPU's floor: over TR_LATE of the hold, the level it needs to fit TR_FIT, at once; with TR_DOWN to spare under TR_FIT, one level slower, a level a window
    // (none during a try); in between, as it is (a GPU whose time does not follow the clock, memory-bound, read at each higher clock as needing that clock, and was
    // stepped up to the top level by level). With no range set yet, the first step down is from the level the governor gave it
    int at = s->gbot; while (at > s->gtop && (float)s->mhz[at] < gmhz - 1) at--;   // the level it ran at (the slowest at or above its mean clock)
    // over TR_LATE: the floor where the clock it ran at fell short of the need (or for a try), held; where the governor gave the clock, none, and one raised before a
    // level a window down once its hold is over (back up at once if the governor falls short)
    if (w->gpu90 > aim * TR_LATE || s->trying) {
        int need = tr_gpu_need(s, w->gpu90, gmhz, aim * fit);
        if (need < gf && (need < at || s->trying)) {
            gf = need; s->fhold = s->fhold_len;
            if (!s->trying) s->fhold_len = s->fhold_len * 2 > TR_FHOLD_MAX ? TR_FHOLD_MAX : s->fhold_len * 2;
        } else if (!s->trying && !s->fhold && gf < s->gbot && ++gf == s->gbot) s->fhold_len = TR_FHOLD;   // the governor kept the clock all the way: the next hold short again
    }
    else { int base = s->gf == s->gbot && s->gc == s->gtop ? at : s->gf;   // no range set yet: from the level the governor gave it; else from the floor
           if (tr_gpu_need(s, w->gpu90, gmhz, aim * (fit - TR_DOWN)) > base) gf = base + 1; }
    if (gf > s->gbot) gf = s->gbot;
    if (gf < s->gtop) gf = s->gtop;
    // its ceiling, a level above the floor, only where it costs no frame rate: where the GPU's time at the ceiling's clock (its work this window over that clock, which
    // does not depend on the ceiling, so it doesn't turn on and off by itself) stays under TR_GPU_ROOM of the CPU stage and under TR_FIT of the hold. Else none, as stock
    // (the governor may take it to the top, the pacer to a shorter hold); none during a try or while no floor has been set either
    float tc = w->gpu90 * gmhz / (float)s->mhz[gf > s->gtop ? gf - 1 : s->gtop];
    int limit = s->trying || tc >= w->cpu90 * TR_GPU_ROOM || tc > aim * fit;
    gc = limit || (gf == s->gbot && gf == s->gf && s->gc == s->gtop) ? s->gtop : gf - 1 < s->gtop ? s->gtop : gf - 1;
    if (gf < s->gf) s->gpu_up++; else if (gf > s->gf) s->gpu_down++;
    if (gf != s->gf || gc != s->gc) changed = 1;
    s->gf = gf; s->gc = gc;
    // the CPU clusters: every cap to the top when the slower CPU stage is about to be late; else what it needs at once, or a step down a window (none during a try)
    for (int k = 0; k < s->ncl; k++) {
        int c = s->cap[k];
        if (w->cpu90 > aim * TR_HOT_CPU) c = s->cl[k].hi;
        else if (w->cpu90 > aim * (fitc + TR_DOWN) || s->trying) { int n = tr_cpu_need(s, k, w->cpu90, aim * fitc); if (n > c) c = n; }
        else if (tr_cpu_need(s, k, w->cpu90, aim * (fitc - TR_DOWN)) < c) c--;
        if (c < s->cl[k].lo) c = s->cl[k].lo;
        if (c > s->cl[k].hi) c = s->cl[k].hi;
        if (c > s->cap[k]) s->cpu_up++; else if (c < s->cap[k]) s->cpu_down++;
        if (c != s->cap[k]) { s->cap[k] = c; changed = 1; }
    }
    return changed;
}
