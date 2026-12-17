// Which CPUs the game's threads take, from each CPU's scheduler capacity (plat_android.c cpus_caps: cpu_capacity, or cpuinfo_max_freq where there is none; 0 for a CPU
// not there), apart from sysfs so that dm/tools/tests/test_cpus_rule.py can drive it with the clusters of real phones.
#pragma once
#include <stdint.h>

// The CPUs below the fastest cluster (DM_GUEST_CPUS / DM_HOST_CPUS auto): those whose capacity is below the top and at least half of it (no little cores), when there are
// at least four; 0 (every CPU) otherwise
static inline uint64_t cr_auto(const long *cap, int n) {
    long top = 0; for (int c = 0; c < n; c++) if (cap[c] > top) top = cap[c];
    uint64_t m = 0; int k = 0; for (int c = 0; c < n; c++) if (cap[c] && cap[c] < top && 2 * cap[c] >= top) { m |= 1ull << c; k++; }
    return k >= 4 ? m : 0;
}

// The fastest CPUs, at least two (DM_FAST_CORES: the replay and the recorder, which hand records to each other): the top capacity, and the next below it where the top has
// a single CPU (a Cortex-X beside its big cores, as on a Snapdragon 8 Gen 2 or 8 Gen 3); 0 when that is every CPU
static inline uint64_t cr_fast(const long *cap, int n) {
    long top = 0, next = 0; for (int c = 0; c < n; c++) if (cap[c] > top) top = cap[c];
    uint64_t m = 0; int k = 0;
    for (int c = 0; c < n; c++) { if (!cap[c]) continue; if (cap[c] == top) { m |= 1ull << c; k++; } else if (cap[c] > next) next = cap[c]; }
    if (k < 2 && next) for (int c = 0; c < n; c++) if (cap[c] == next) m |= 1ull << c;
    for (int c = 0; c < n; c++) if (cap[c] && !(m >> c & 1)) return m;
    return 0;
}
