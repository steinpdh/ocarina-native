// ul_fresh.h: whether the unlocked pacer's top-clock trial (hle_nvn.c ul_tick) failed just after a load. Checked by dm/tools/tests/test_ul_fresh.py
#pragma once
#include <stdint.h>
// A trial that fails within UL_FRESH_S of a light stretch's end or a load does not count: the next may start at the next window, and the wait does not double. What failed it
// is the clock still low and the load's own work, not the scene. Castle Town's market on the Odin 3 (2026-12-24, six entries of nine, and the player's): hold 2, the fade's,
// tried in the scene's first frames, failed after 0.5 s, and the next trial 8 s later; until then the frames took 27-40 ms of GPU at 60-76 % of its top clock at holds 4 to 8,
// where a trial 2 s after the load held 3 or 4. A load's longest frame there takes 0.35 s, so the rule for one of a second (ul_tick) does not see it.
// Off by default, DM_FPS_UNLOCK_FRESH=1 turns it on: its gain is small and shown in that one place. In ten other loads on the Odin 3 (2026-12-28) no trial failed that
// early, so the rule had nothing to do there
#define UL_FRESH_S 4.0
static inline int ul_fresh(uint64_t ended, uint64_t now) {   // ended: when the last light stretch or load ended (0: none so far); ns
    return ended && now >= ended && now - ended < (uint64_t)(UL_FRESH_S * 1e9);
}
