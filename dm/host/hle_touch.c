// Touchscreen: the front end pushes the whole set of touch points (dm_touch_set, front.h). The game reads no touch screen (no GetTouchScreenState or gesture
// takeover binds), so the points go only to DM_REC, which records the front ends' touches (hle_hid.c sets the observer); DM_KEYS and DM_CTL touch through
// dm_touch_script, which it does not see, so a recording never holds scripted input
#include "dm.h"
#include "front.h"
#include <stdatomic.h>
void (*_Atomic dm_touch_observer)(const dm_touch *t, int n);
void dm_touch_set(const dm_touch *t, int n) {
    void (*o)(const dm_touch *, int) = atomic_load_explicit(&dm_touch_observer, memory_order_relaxed); if (o) o(t, n);
}
void dm_touch_script(const dm_touch *t, int n) { (void)t; (void)n; }
