// The device's memory pressure (gfx_vk_mpress.inc) as plain functions, so dm/tools/tests/test_mem_press.py checks them on the host. The replay reads /proc/meminfo's
// MemAvailable every MP_EVERY presents and, under its lines, lets go sooner of what it keeps only to save work later: clean images it can make again from guest memory,
// empty heap blocks, the geometry cache's blocks past its base. Android's lmkd ends the foreground game when the kernel stalls reclaiming memory (kill reason "device is
// not responding": on the Odin 3 at 90 MB free with 5.2 GB of the game's GPU memory pinned, 2026-12-12), and graphics memory is memory the kernel can neither swap nor drop
#pragma once
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
enum { MP_NONE = 0, MP_LOW = 1, MP_CRIT = 2 };
// /proc/meminfo's text → MemAvailable in MiB (0: not found)
static inline uint64_t mp_avail_mib(const char *meminfo) {
    const char *m = meminfo ? strstr(meminfo, "MemAvailable:") : NULL;
    return m ? strtoull(m + 13, NULL, 10) >> 10 : 0;
}
// The level for MemAvailable avail_mib (0: unread, none), from the last one prev: under crit_mib critical, under low_mib low; a level holds until MemAvailable is hyst_mib
// above its line, so that what the replay lets go at a level does not take it straight out of it and back
static inline int mp_level(uint64_t avail_mib, int prev, uint64_t low_mib, uint64_t crit_mib, uint64_t hyst_mib) {
    if (!avail_mib) return MP_NONE;
    if (avail_mib < crit_mib) return MP_CRIT;
    if (prev == MP_CRIT && avail_mib < crit_mib + hyst_mib) return MP_CRIT;
    if (avail_mib < low_mib) return MP_LOW;
    if (prev >= MP_LOW && avail_mib < low_mib + hyst_mib) return MP_LOW;
    return MP_NONE;
}
// The age in presents a clean image may go without a lookup before it is evicted: age with no pressure, low_age when low, crit_age when critical (each at most the one before)
static inline uint64_t mp_age(int level, uint64_t age, uint64_t low_age, uint64_t crit_age) {
    uint64_t a = level >= MP_CRIT ? crit_age : level == MP_LOW ? low_age : age;
    return a < age ? a : age;
}
