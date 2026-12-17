// The unlocked pacer's shortest hold, set from outside (hle_nvn.c dm_fps_hold_min: Android's AutoTDP, while it settles a frame rate that swings between two holds): ul_tick's
// hold after its kmax clamp. 0 (the default) changes nothing; a minimum above kmax gives kmax. *set says whether the minimum decided the hold (for the pacer's log line).
// dm/tools/tests/test_autotdp_rule.py checks it
#pragma once
static inline int ul_hold_min(int h, int hmin, int kmax, int *set) {
    int out = hmin > h ? (hmin < kmax ? hmin : kmax) : h;
    if (set) *set = out != h;
    return out;
}
