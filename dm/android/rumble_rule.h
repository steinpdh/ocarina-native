// Game vibration on a vibrator that can only start new vibrations (Android's Vibrator: a playing vibration's amplitude cannot change; haptics_android.c): which
// level the motor plays, and when a new vibration is made, from the stream of levels the game's vibration values mix to (hle_haptics.h dm_haptics_level).
// Why: each new vibration stops the motor first, and a resonant actuator needs some 20 ms to build up after a start (the AYN Odin 3's: Qualcomm hv-haptics,
// 170 Hz, braked actively at each stop). A game sends its vibration every few ms (Ocarina of Time: 200 values a second); made into a vibration each, the levels
// restarted the motor at every value,
// half of them were superseded before they started (the vibrator service's `ignored_superseded`), and nothing was felt (2026-12-16, Ocarina of Time on the Odin 3).
// So the motor plays one level for a window, and the game's levels decide the next one together:
//   - onset: from silence, the game's level plays at once;
//   - each window (RR_WINDOW_NS) the window's power (the time-weighted RMS of the game's levels) is the new level, made only when it differs from the playing one by
//     more than RR_STEP (a factor; a smaller change is not worth the restart), and silence below RR_MIN;
//   - a hit: a level RR_HIT times the playing one plays at once, at most once every RR_HOLD_NS;
//   - a stop: the game's level at 0 for RR_QUIET_NS stops the motor (a texture's short gaps do not). While the game's level is 0 no window decides: the stop
//     or the level's return does (on the Odin 3 the rumble check's end made a vibration of its own at the window's 0.69, 9 ms before the stop);
// The amplitude itself stays the game's (linear, with the player's gain). Pure C, no host state:
// dm/tools/tests/test_rumble_rule.py drives it on the PC. Times in ns on one clock (the caller's CLOCK_MONOTONIC)
#pragma once
#include <math.h>
#include <stdint.h>

#define RR_WINDOW_NS 40000000ull   // a window: two to eight of the game's values; the actuator's build-up is about half of it
#define RR_HOLD_NS 20000000ull     // the shortest a level plays before a hit replaces it
#define RR_QUIET_NS 30000000ull    // the game's level at 0 this long ends the effect (longer than a 60 fps frame's gap in a texture)
#define RR_MIN 0.02f               // below: silent
#define RR_STEP 1.4f               // a window's level replaces the playing one beyond this factor either way (about 3 dB)
#define RR_HIT 2.0f                // a level this many times the playing one is a hit

typedef struct {
    float cur; uint64_t since, zero_t;   // the game's newest level, since when (the energy is counted up to there), and since when it is 0
    double e2; uint64_t w0;              // the window's energy (level² · ns) and its start
    float play; uint64_t play_t;         // the level the motor plays (0: stopped) and when that vibration was made
    unsigned made;                       // vibrations made or stopped (the log's count)
} rr_state;

static inline void rr_count(rr_state *r, uint64_t now) {
    if (now > r->since) { r->e2 += (double)r->cur * r->cur * (double)(now - r->since); r->since = now; }
}
static inline int rr_is_hit(const rr_state *r) { return r->play > 0 && r->cur >= RR_HIT * r->play; }
// The game's level changed. 1: the caller should poll now (an onset or a hit); otherwise the poll's own deadline covers it
static inline int rr_input(rr_state *r, float level, uint64_t now) {
    if (!(level >= RR_MIN)) level = 0;   // NaN too
    if (level > 1) level = 1;
    rr_count(r, now);
    if (level == 0 && r->cur != 0) r->zero_t = now;
    r->cur = level;
    return (r->play == 0 && level > 0) || rr_is_hit(r);
}
// At now: 1 when the motor must change (*out: the level to play, 0 to stop); *next: when to poll again (0: on the next input)
static inline int rr_poll(rr_state *r, uint64_t now, float *out, uint64_t *next) {
    rr_count(r, now);
    float lv = r->play; int fresh = 0;   // fresh: a new window starts with the new level
    if (r->play == 0) {
        if (r->cur > 0) { lv = r->cur; fresh = 1; }
    } else if (r->cur == 0 && now - r->zero_t >= RR_QUIET_NS) {
        lv = 0;
    } else if (rr_is_hit(r) && now - r->play_t >= RR_HOLD_NS) {
        lv = r->cur; fresh = 1;
    } else if (r->cur > 0 && now - r->w0 >= RR_WINDOW_NS) {
        float rms = (float)sqrt(r->e2 / (double)(now - r->w0));
        if (!(rms >= RR_MIN)) lv = 0;
        else if (rms > r->play * RR_STEP || rms * RR_STEP < r->play) lv = rms > 1 ? 1 : rms;
        r->e2 = 0; r->w0 = now;
        if (lv == 0 && r->cur > 0) { lv = r->cur; fresh = 1; }   // a quiet window, and the game's level back up at its end: an onset, not a stop
    }
    int change = lv != r->play;
    if (change) { r->play = lv; r->play_t = now; r->made++; }
    if (fresh) { r->e2 = 0; r->w0 = now; }
    *out = lv;
    if (r->play == 0) { *next = 0; return change; }
    uint64_t t;
    if (r->cur == 0) t = r->zero_t + RR_QUIET_NS;   // the stop's time; a window waits for the game's level to come back
    else { t = r->w0 + RR_WINDOW_NS; if (rr_is_hit(r) && r->play_t + RR_HOLD_NS < t) t = r->play_t + RR_HOLD_NS; }
    *next = t > now ? t : now + 1;
    return change;
}
