// ---------------- The device's memory pressure (DM_VK_MEM_PRESSURE; included by gfx_vk.c before gfx_vk_iheap.inc) ----------------
// What the replay keeps only to save work later goes sooner while the device is short of memory (mem_press.h for why): mp_poll reads /proc/meminfo's MemAvailable at a
// present every MP_EVERY presents, and the level it gives is read by
//   - the image eviction (gfx_vk_evict.inc vt_evict): clean images go after EV_LOW_AGE / EV_CRIT_AGE presents without a lookup instead of DM_VK_IMAGE_EVICT_AGE, scanned
//     every EV_EVERY_PRESSED presents;
//   - the image heap (gfx_vk_iheap.inc ih_sweep, ih_want): its empty blocks go after IH_LOW_EMPTY_AGE presents (critical: at once) with one of each kind kept, and the grower
//     keeps one ready instead of IH_RESERVE;
//   - the geometry cache (gfx_vk_draw.inc gc_shrink): its blocks past GC_BASE_MB go back, the last first.
// The lines: MP_LOW_MIB, MP_CRIT_MIB, each left again only MP_HYST_MIB above it. In play on the 16 GB Ayn Odin 3 MemAvailable is 2.7-3.1 GB with nothing under pressure (the
// geometry cache grows only above GC_GROW_MIB, 2.5 GB), so the lines are below that. DM_VK_MEM_PRESSURE=0 (env.txt): the level stays none, as before;
// DM_VK_MEM_PRESSURE=low|crit forces that level (a test of what each lets go), low@<n>|crit@<n> from present n on (what the replay gives back of what it grew to)
#include "mem_press.h"   // the rules, checked on the host (dm/tools/tests/test_mem_press.py)
#define MP_EVERY 30
#define MP_LOW_MIB 2048
#define MP_CRIT_MIB 1280
#define MP_HYST_MIB 384
static int g_mp_level;   // MP_NONE, MP_LOW, MP_CRIT: written at a present (under g_bk), read by the replay's sweeps
static uint64_t g_mp_avail, g_mp_min = UINT64_MAX, g_mp_reads, g_mp_ups, g_mp_at[3], g_mp_from;   // the last MemAvailable (MiB) and the lowest; reads; moves up a level; presents spent at each level; the present a forced level starts at
static int mp_mode(void) {   // 0 off, 1 read, 2 forced low, 3 forced critical
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_MEM_PRESSURE"), *at = e ? strchr(e, '@') : NULL; size_t n = e ? (at ? (size_t)(at - e) : strlen(e)) : 0;
        v = e && *e == '0' ? 0 : n == 3 && !strncmp(e, "low", 3) ? 2 : n == 4 && !strncmp(e, "crit", 4) ? 3 : 1;
        if (v >= 2 && at) g_mp_from = strtoull(at + 1, NULL, 10);
        if (!v) LOG("[vk] DM_VK_MEM_PRESSURE=0: the device's memory pressure is not read");
        else if (v >= 2) LOG("[vk] DM_VK_MEM_PRESSURE=%s: the memory pressure held at %s from present %llu", e, v == 2 ? "low" : "critical", (unsigned long long)g_mp_from);
        if (v != 0) LOG("[vk] memory pressure: MemAvailable read every %d presents; under %d MiB low, under %d MiB critical (each left %d MiB above its line): images, empty heap blocks and "
                 "the geometry cache's blocks past its base go sooner (DM_VK_MEM_PRESSURE)", MP_EVERY, MP_LOW_MIB, MP_CRIT_MIB, MP_HYST_MIB); }
    return v;
}
static uint64_t mp_read_mib(void) {   // /proc/meminfo's MemAvailable in MiB (0: unreadable)
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC); if (fd < 0) return 0;
    char b[512]; ssize_t n = read(fd, b, sizeof b - 1); close(fd);   // (MemAvailable is its third line)
    if (n <= 0) return 0;
    b[n] = 0; return mp_avail_mib(b);
}
static void mp_poll(uint64_t now) {   // at a present, under g_bk
    int m = mp_mode(); if (!m) return;
    g_mp_at[g_mp_level]++;
    if (m >= 2 && now >= g_mp_from) { if (!g_mp_level) LOG("[vk] memory pressure at present %llu: %s, held (DM_VK_MEM_PRESSURE)", (unsigned long long)now, m == 2 ? "low" : "critical");
        g_mp_level = m == 2 ? MP_LOW : MP_CRIT; return; }
    if (now % MP_EVERY) return;
    uint64_t av = mp_read_mib(); g_mp_reads++;
    if (av) { g_mp_avail = av; if (av < g_mp_min) g_mp_min = av; }
    int l = mp_level(av, g_mp_level, MP_LOW_MIB, MP_CRIT_MIB, MP_HYST_MIB);
    if (l > g_mp_level) { g_mp_ups++; static int nl; if (nl++ < 16) LOG("[vk] memory pressure at present %llu: %s, MemAvailable %llu MiB (DM_VK_MEM_PRESSURE)", (unsigned long long)now, l == MP_CRIT ? "critical" : "low", (unsigned long long)av); }
    else if (l < g_mp_level) { static int nl; if (nl++ < 16) LOG("[vk] memory pressure at present %llu: %s again, MemAvailable %llu MiB", (unsigned long long)now, l ? "low" : "none", (unsigned long long)av); }
    g_mp_level = l;
}
static void mp_stat(void) {   // the periodic line (mtl_mem_stat)
    if (!mp_mode()) return;
    LOG("[vk] memory pressure: now %s, MemAvailable %llu MiB (lowest %llu); presents at none / low / critical %llu / %llu / %llu, %llu moves up (cumulative; DM_VK_MEM_PRESSURE)",
        g_mp_level == MP_CRIT ? "critical" : g_mp_level ? "low" : "none", (unsigned long long)g_mp_avail, (unsigned long long)(g_mp_min == UINT64_MAX ? 0 : g_mp_min),
        (unsigned long long)g_mp_at[0], (unsigned long long)g_mp_at[1], (unsigned long long)g_mp_at[2], (unsigned long long)g_mp_ups);
}
