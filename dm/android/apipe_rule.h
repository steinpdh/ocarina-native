// Which draws may be left out while the pipeline they meet for the first time builds in the background (gfx_vk_draw.inc apipe_ok, DM_VK_ASYNC_PIPE). A left-out draw is
// meant to show a few frames late on a target the game draws every frame, so every target of its pass must have been drawn into in this present and the two before
// (runs >= 3), and not be a linear render target (the CPU reads it back) or a transform feedback capture (later draws read what it writes). A target the game comes back
// to on a short beat counts too (beats >= APR_BEATS: its runs began again within APR_BEAT presents of its last drawing, that many times in a row), as two kinds in Ocarina of
// Time do: the display buffers it rotates (three, each drawn every third present, so a run is never longer than one) and its reflection probes (three 128x128 targets drawn
// round-robin, about seven presents each). Their new pipelines were built at once, one after another on the replay thread: 2 to 3 s each for the probes' large shaders on
// the Odin 3's Qualcomm driver, a 19 s and a 36 s stop on a first visit to Kakariko. Left out for a few frames, a probe or a buffer is drawn whole again a beat later.
// A target drawn for the first time counts as drawn in the two presents before (apr_inherit) when a target of its shape (size, format, samples) was drawn into as such a
// target in this present or the one before: the game swapped one of its every-frame buffers for another of the same kind. Ocarina of Time's arrival in Kakariko draws its
// scene colour (13 presents in a row) against a new depth target of the same size as the one before it (drawn on from then on), and new half- and quarter-size targets, a
// new shadow map and the next reflection probe beside the ones it drew until then: 240 pipelines met in that present, 154 of them with that depth target.
// A draw that tests depth EQUAL without writing it re-draws geometry an earlier pass laid the depth down for (a depth pre-pass, or a copy of its depth): left out, it does
// not show late, because that depth keeps every other draw out of its pixels and the target's clear colour shows there instead. The Elder Scrolls V: Skyrim draws its
// first-person hands and weapons into its depth with a depth-only pipeline it has, copies that depth, and draws them in colour against the copy with depth EQUAL; left out
// for the frames its pipeline took to build, a new hand or weapon showed as a flat silhouette of the scene's clear colour (droidplay-core#444). Such a draw builds at once.
// Self-contained (no Vulkan headers), so that dm/tools/tests/test_apipe_rule.py builds it alone.
#pragma once

enum { APR_DEPTH_FUNC_EQUAL = 3 };   // NVN_DEPTH_FUNC_EQUAL

enum { APR_BEAT = 32, APR_BEATS = 2 };
typedef struct { int runs, linear, beats; } apr_target;   // a target of the draw's pass: presents in a row it was drawn in (vtex rt_runs), a linear render target, its beats (rt_beats)

// a target drawn into in present p (counted from 1; *last 0: never before): the last present it was drawn in, the presents in a row up to it, and the runs in a row that
// began within APR_BEAT presents of the drawing before
static inline void apr_note(unsigned long long *last, unsigned *runs, unsigned *beats, unsigned long long p) {
    if (*last == p) return;
    if (*last && *last + 1 == p) (*runs)++;
    else { *beats = *last && p - *last <= APR_BEAT ? *beats + 1 : 0; *runs = 1; }
    *last = p;
}

// a draw that re-draws geometry whose depth is in its depth attachment already: depth tested EQUAL, not written
static inline int apr_redraw(int depth_test, int depth_write, int depth_func) { return depth_test && !depth_write && depth_func == APR_DEPTH_FUNC_EQUAL; }

// the runs of a target drawn for the first time in present p, given the last present a target of its shape was drawn into while regular (0: none)
static inline unsigned apr_inherit(unsigned long long shape_regular_last, unsigned long long p) { return shape_regular_last && p - shape_regular_last <= 1 ? 3 : 1; }
// a target that lends its shape to new ones (apr_inherit): drawn every frame, or on a beat
static inline int apr_regular(unsigned runs, unsigned beats) { return runs >= 3 || beats >= APR_BEATS; }

// 1 = the draw may be left out while its pipeline builds in the background; 0 = the pipeline builds at once. tf: a transform feedback capture; t: its pass's colour
// targets and depth target (n of them); redraw_too: depth-equal re-draws are left out as well (DM_VK_ASYNC_EQUAL=1, the rule before #444)
static inline int apr_leave_out(int tf, const apr_target *t, int n, int depth_test, int depth_write, int depth_func, int redraw_too) {
    if (tf || n <= 0) return 0;
    for (int i = 0; i < n; i++) if (!apr_regular((unsigned)t[i].runs, (unsigned)t[i].beats) || t[i].linear) return 0;
    return redraw_too || !apr_redraw(depth_test, depth_write, depth_func);
}
