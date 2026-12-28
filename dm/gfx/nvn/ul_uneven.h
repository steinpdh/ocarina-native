// The unlocked pacer's rule for a frame rate the frames only just miss (hle_nvn.c ul_tick). Its other rules look at what a frame costs: three late frames in a row lengthen the
// hold, a window whose 90th percentile fits shortens it. A GPU whose frames take almost exactly the hold passes both, and every fourth picture still comes up a refresh late:
// 54 to 55 pictures a second at a hold of 60, 18 to 27 % of them on the screen for three refreshes where the rest have two, which looks restless, where the next rate down
// (40) has nearly all of them alike (the Odin 3 with Qualcomm's 512.891.17 in Kakariko, at Zora's Fountain and in the Deku Tree, 2026-12-24). So this one looks at the
// pictures: over UE_SPAN_S seconds of a hold, when UE_SHARE of them or more were shown for longer than it, and all through those seconds (ue_spread: a hitch of a second is no
// reason), the hold is given up for the next. It is taken again only once the
// frames fit it with room to spare (UE_FIT of it, at the GPU's top clock), so the rate does not go back and forth; a load forgets it, as the scene after it is another.
// The times are the screen's own, as the swapchain reports them (front_pictures_shown): the pacer's slots were two refreshes apart all the while in those places, so its own
// numbers (ul_step's lateness) said nothing.
// Plain C, no state of its own: dm/tools/tests/test_ul_uneven.py runs it on the PC
#pragma once
#include <stdint.h>
#include <string.h>
#define UE_SPAN_S 5.0
#define UE_SHARE 0.12   // (evenly shown places have 1 to 3 % late, those on the edge 18 to 27)
#define UE_FIT 0.90   // (reckoned from 60 % of the top clock, Kakariko's frames came out at 1.83 refreshes; they took 1.94 to 2.06 there)
#define UE_PARTS 5
#define UE_SKIP 8   // the pictures reported just after a restart were shown before it
enum { UE_MAX = 640 };   // frames kept: UE_SPAN_S at 120 pictures a second and some
typedef struct { uint8_t late[UE_MAX]; int n, at, want, nlate, hold, skip; int gave; } ue_state;   // the last pictures at hold; how many make UE_SPAN_S; the hold given up last (0: none)

static inline void ue_restart(ue_state *s) { s->n = s->at = s->nlate = 0; s->skip = UE_SKIP; }   // the pictures so far say nothing of the next (a trial's start, a load)
static inline void ue_forget(ue_state *s) { ue_restart(s); s->gave = 0; }
// The span in UE_PARTS parts: 1 when all but one of them have half of UE_SHARE late or more
static inline int ue_spread(const ue_state *s) {
    int few = 0;
    for (int p = 0; p < UE_PARTS; p++) { int a = s->want * p / UE_PARTS, b = s->want * (p + 1) / UE_PARTS, k = 0;
        for (int i = a; i < b; i++) k += s->late[(s->at + UE_MAX - s->want + i) % UE_MAX];
        few += k < UE_SHARE / 2 * (b - a); }
    return few <= 1;
}
// One picture shown for `shown` refreshes (0: not known) at `hold`, a refresh of `ns` → 1: too many were late, give the hold up
static inline int ue_picture(ue_state *s, int hold, double shown, double ns) {
    if (hold != s->hold) { ue_restart(s); s->hold = hold; }
    if (hold < 1 || ns <= 0 || shown <= 0) return 0;
    if (s->skip) { s->skip--; return 0; }
    double w = UE_SPAN_S * 1e9 / (hold * ns); s->want = w < 20 ? 20 : w > UE_MAX ? UE_MAX : (int)w;
    int l = shown > hold + 0.5;
    if (s->n >= s->want) s->nlate -= s->late[(s->at + UE_MAX - s->n) % UE_MAX]; else s->n++;
    s->late[s->at] = (uint8_t)l; s->at = (s->at + 1) % UE_MAX; s->nlate += l;
    if (s->n < s->want || s->nlate < UE_SHARE * s->want || !ue_spread(s)) return 0;
    s->gave = hold; ue_restart(s); return 1;
}
// Whether the pacer may go to hold `to`, whose frames would cost `cost` refreshes (their 90th percentile, the GPU at its top clock)
static inline int ue_may(const ue_state *s, int to, double cost) { return !s->gave || to > s->gave || cost <= UE_FIT * to; }
