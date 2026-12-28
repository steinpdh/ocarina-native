// The process's memory mappings at a crash (maps_count.h), by kind and against the kernel's limit, in the crash dump beside the pipelines being built (crash.c's hooks). Reading
// /proc/self/maps holds the memory map's lock, which every first touch of a page and every mprotect waits for, so play never does it: only a crash does, a build that failed, and the game going to the background (maps_log).
// At the limit a build fails for want of a mapping, whatever its shaders, and the driver's compiler may crash on it. Neither says anything against the shaders:
//   - the play guard's record of the build that crashed (pb_mark, pk_guard.h) is taken back: left there, each such crash would leave one more sound pipeline out of every later
//     session, its draws missing;
//   - a build that failed is not recorded either (lfail_add), so the start-up list goes on making it.
// The start-up list's own guard keeps its flag: two starts in a row that crash inside the list set the list aside, which is the cure for a list that uses the mappings up, and an entry
// left out comes back once a draw builds it
#include "maps_count.h"
void svc_guest_range(uint8_t **base, size_t *size); void svc_alias_range(uint8_t **base, size_t *size);
static void maps_read(mc_t *m) {
    uint8_t *g, *a; size_t gn, an; svc_guest_range(&g, &gn); svc_alias_range(&a, &an);
    mc_read(m, "/proc/self/maps", "/proc/sys/vm/max_map_count", (uintptr_t)a, (uintptr_t)a + an, (uintptr_t)g, (uintptr_t)g + gn);
}
static int maps_full(void) {   // after a build that failed: lfail_add, under g_lfail_mu
    static mc_t m; static int said; maps_read(&m); if (!mc_full(&m)) return 0;
    if (!said) { said = 1; char s[1024]; mc_text(&m, s, sizeof s); LOG("[RED] [vk] a pipeline's build failed with the memory mappings used up: not held against its shaders. %s", s); }
    return 1;
}
static mc_t g_mc;   // written once, on the crashing thread
static void maps_mark(void) {   // crash.c's mark hook, before the dump
    pb_mark();   // first, so that a count that can't end still leaves the record
    maps_read(&g_mc); if (mc_full(&g_mc)) pgd_unnote(g_pgd_fd);
}
static void maps_dump(void) {   // crash.c's graphics hook, after the backtrace
    pb_dump();
    static char s[1024]; int full = mc_full(&g_mc); mc_text(&g_mc, s, sizeof s); fprintf(stderr, "[dm] %s\n", s);
    if (full) fprintf(stderr, "[dm] memory mappings: used up. Memory calls fail with errno 12 from here on, however much memory is free, so this is the likely cause of the crash; a pipeline being built is not blamed for it\n");
}
// The count when the game goes to the background or is closed (front_android.c, APP_CMD_PAUSE, on that thread alone): the game is held and no picture is on the screen, so nobody waits
// for the lock. So the log of a session without a crash also says how near the limit it came
void vk_maps_log(void) { static mc_t m; char s[1024]; maps_read(&m); mc_text(&m, s, sizeof s); LOG("[vk] in the background: %s", s); }
