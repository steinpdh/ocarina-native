// DM_VK_PIPE_STATS=1 (env.txt, a diagnostic): each pipeline's executable statistics (VK_KHR_pipeline_executable_properties) as it is made, and with DM_VK_MEMREPORT=1
// the driver memory made with it. A line goes out for each pipeline whose shaders need scratch memory (=2: for every pipeline), and a summary every 10 s.
// Why: Qualcomm's Adreno 7xx drivers give every pipeline whose shader needs any scratch memory a block of its scratch, rounded up to 512 bytes, for each fiber the
// GPU can run at once (24,576 on the Ayn Odin 2's 740, so 12 MiB for 1 to 512 bytes; 8 MiB on the Razr's 730), held until the pipeline is destroyed. The statistic
// "Scratch memory usage per shader instance" says which pipelines pay it, and why is then a question of the shader (register spills, an array, a pointer in a variable)
static int g_ps_on;   // 1: scratch pipelines logged; 2: every pipeline; 3: every pipeline with every statistic the driver gives, by its own name (Turnip names them otherwise than
                      // Qualcomm's driver, whose names the summary reads: Ocarina of Time's compute shaders that ran 10-30 times slower on Turnip read 0 everywhere)
static PFN_vkGetPipelineExecutablePropertiesKHR g_ps_props; static PFN_vkGetPipelineExecutableStatisticsKHR g_ps_stats;
static VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR g_ps_feat = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
static _Atomic uint64_t g_ps_made, g_ps_scr, g_ps_scr_bytes, g_ps_scr_mem;   // pipelines reported; those with scratch; their scratch a shader instance, summed; the driver memory made with them
static struct timespec g_ps_last; static pthread_mutex_t g_ps_mu = PTHREAD_MUTEX_INITIALIZER;
static int ps_feature(const VkExtensionProperties *de, uint32_t nd) {   // the extension and its feature pipelineExecutableInfo
    static int v = -1; if (v >= 0) return v;
    v = 0; if (!has_ext(de, nd, "VK_KHR_pipeline_executable_properties")) return v;
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &g_ps_feat}; vkGetPhysicalDeviceFeatures2(g_vk.pd, &f2);
    return v = g_ps_feat.pipelineExecutableInfo != 0;
}
// vk_try: whether to ask for the statistics (the extension and its feature)
static int ps_want(const VkExtensionProperties *de, uint32_t nd) {
    const char *e = getenv("DM_VK_PIPE_STATS");
    if (!e || (*e != '1' && *e != '2' && *e != '3') || !has_ext(de, nd, "VK_KHR_pipeline_executable_properties")) return 0;
    if (!ps_feature(de, nd)) { LOG("[vk] DM_VK_PIPE_STATS: the driver has no pipelineExecutableInfo"); return 0; }
    g_ps_on = *e - '0'; return 1;
}
static void *ps_chain(void *next) { g_ps_feat.pNext = next; return &g_ps_feat; }
static int ps_fns(void) {
    if (!g_ps_props) g_ps_props = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(g_vk.dev, "vkGetPipelineExecutablePropertiesKHR");
    if (!g_ps_stats) g_ps_stats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(g_vk.dev, "vkGetPipelineExecutableStatisticsKHR");
    return g_ps_props && g_ps_stats;
}
static void ps_device_made(void) {
    if (!ps_fns()) g_ps_on = 0;
    LOG("[vk] DM_VK_PIPE_STATS: %s", g_ps_on ? "each pipeline's statistics captured (VK_KHR_pipeline_executable_properties)" : "the statistics functions were not found");
}
static VkPipelineCreateFlags ps_flags(void) { return g_ps_on ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0; }
static uint64_t ps_stat_u(const VkPipelineExecutableStatisticKHR *s) {
    switch (s->format) { case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: return s->value.b32; case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: return s->value.i64 < 0 ? 0 : (uint64_t)s->value.i64;
                         case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: return s->value.u64; default: return (uint64_t)s->value.f64; }
}
// After a pipeline is made: its statistics, under the names Qualcomm's driver gives them (another driver's names are logged as they are with =2).
// what: its shaders' keys; mem: the driver memory made on this thread while it was made (DM_VK_MEMREPORT), big: the largest such object
static void ps_report(VkPipeline p, const char *what, uint64_t mem, uint64_t big) {
    if (!g_ps_on || !p) return;
    VkPipelineInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = p};
    uint32_t ne = 0; if (g_ps_props(g_vk.dev, &pi, &ne, NULL) != VK_SUCCESS || !ne) return;
    VkPipelineExecutablePropertiesKHR ep[5]; if (ne > 5) ne = 5;
    for (uint32_t i = 0; i < ne; i++) ep[i] = (VkPipelineExecutablePropertiesKHR){.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
    g_ps_props(g_vk.dev, &pi, &ne, ep);
    char s[600]; size_t n = 0; uint64_t scr = 0; s[0] = 0;
    for (uint32_t e = 0; e < ne; e++) {
        VkPipelineExecutableInfoKHR xi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = p, .executableIndex = e};
        VkPipelineExecutableStatisticKHR st[48]; uint32_t ns = 48;
        for (uint32_t i = 0; i < ns; i++) st[i] = (VkPipelineExecutableStatisticKHR){.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR};
        if (g_ps_stats(g_vk.dev, &xi, &ns, st) < 0) continue;
        uint64_t es = 0, fr = 0, hr = 0, ins = 0;
        for (uint32_t i = 0; i < ns; i++) {
            if (strstr(st[i].name, "Scratch") || strstr(st[i].name, "scratch")) es = ps_stat_u(&st[i]);
            else if (strstr(st[i].name, "Full precision register")) fr = ps_stat_u(&st[i]);
            else if (strstr(st[i].name, "Half precision register")) hr = ps_stat_u(&st[i]);
            else if (!strcmp(st[i].name, "Instruction count all")) ins = ps_stat_u(&st[i]);
        }
        scr += es;
        if (g_ps_on == 3) { char all[1400]; size_t m = 0; all[0] = 0;
            for (uint32_t i = 0; i < ns && m < sizeof all - 80; i++) {
                const VkPipelineExecutableStatisticKHR *x = &st[i];
                if (x->format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) m += (size_t)snprintf(all + m, sizeof all - m, "%s%s=%.3g", i ? ", " : "", x->name, x->value.f64);
                else if (x->format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) m += (size_t)snprintf(all + m, sizeof all - m, "%s%s=%lld", i ? ", " : "", x->name, (long long)x->value.i64);
                else if (x->format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR) m += (size_t)snprintf(all + m, sizeof all - m, "%s%s=%s", i ? ", " : "", x->name, x->value.b32 ? "yes" : "no");
                else m += (size_t)snprintf(all + m, sizeof all - m, "%s%s=%llu", i ? ", " : "", x->name, (unsigned long long)x->value.u64); }
            LOG("[vk] pipeline stats (all): %s: %s: %s", what, ep[e].name, all); }
        if (n < sizeof s) n += (size_t)snprintf(s + n, sizeof s - n, "%s%s: scratch %llu B, registers %llu full / %llu half, %llu instructions", e ? "; " : "", ep[e].name,
                                                (unsigned long long)es, (unsigned long long)fr, (unsigned long long)hr, (unsigned long long)ins);
    }
    atomic_fetch_add(&g_ps_made, 1);
    if (scr) { atomic_fetch_add(&g_ps_scr, 1); atomic_fetch_add(&g_ps_scr_bytes, scr); atomic_fetch_add(&g_ps_scr_mem, big); }
    if (scr || g_ps_on == 2) LOG("[vk] pipeline stats: %s: %s; driver memory made with it %.2f MB, largest object %.2f MB", what, s, mem / 1048576.0, big / 1048576.0);
    struct timespec now; clock_gettime(CLOCK_MONOTONIC, &now);
    pthread_mutex_lock(&g_ps_mu);
    if (now.tv_sec - g_ps_last.tv_sec >= 10) {
        g_ps_last = now;
        LOG("[vk] pipeline stats: %llu pipelines made, %llu of them with scratch memory (%llu B a shader instance summed), their largest driver objects %.1f MB (cumulative; DM_VK_PIPE_STATS)",
            (unsigned long long)atomic_load(&g_ps_made), (unsigned long long)atomic_load(&g_ps_scr), (unsigned long long)atomic_load(&g_ps_scr_bytes), atomic_load(&g_ps_scr_mem) / 1048576.0);
    }
    pthread_mutex_unlock(&g_ps_mu);
}
// Compute dispatches that use scratch memory never run side by side on Qualcomm's driver: a full barrier between any two of them (cs_scratch_order). Its Adreno 830
// driver (0x80320048, 0.800.72) corrupts the private memory of compute dispatches that run at once, with no barrier between them, when two of them use scratch memory
// (where a shader keeps an array it indexes at run time, or registers it spills): t_indq (dm/android/tests, test_cs_scratch.py) reads back 160,000 to a million words
// wrong in 40 rounds of four kernels with private arrays of 128 to 1,024 words and no barriers, also with a kernel without scratch between two that use it, and none
// with a barrier between each; four that use 1,024 words each lost the device. Kernels without scratch are never hit, nor workgroup memory. Ocarina of Time's distant
// mountain lost triangles at the castle moat: its mesh kernel 3439aaa071d868ae (552 bytes of scratch a shader instance) ran beside the other task parts' mesh kernels
// in a mesh group (gfx_vk_meshemu.inc mg_emit). The driver's statistic "Scratch memory usage per shader instance" (VK_KHR_pipeline_executable_properties) says which
// pipelines use it: every compute pipeline is made with VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR (scr_create_cp, which wraps vkCreateComputePipelines; the
// driver's cache answers a pipeline made with it as one made without), and those that use any are noted by handle in g_scr. Where the driver has no statistics,
// every compute dispatch is taken to use it. DM_VK_CS_SCRATCH=0 (env.txt, a diagnostic): dispatches ordered as before, by the game's barriers alone
#define SCR_N 8192
static struct { _Atomic uint64_t p; _Atomic uint32_t b; } g_scr[SCR_N];   // compute pipelines that use scratch memory (or did: a handle the driver gave again is noted again), its bytes
static int g_scr_on;   // 1: ordered by g_scr; 2: every compute dispatch taken to use scratch (no statistics)
static int g_scr_open;   // a dispatch that uses scratch memory recorded since the last full barrier (cb_barrier), on the replay thread
static _Atomic int g_scr_full; static uint64_t g_scr_disp, g_scr_bars;   // g_scr full (every pipeline then taken to use it); dispatches that use it; the barriers put in for them
static _Atomic uint64_t g_scr_made, g_scr_with, g_scr_qns, g_scr_qmax;   // compute pipelines made, those that use scratch memory; the statistics' queries, ns in all and the longest
static PFN_vkCreateComputePipelines g_scr_next;
static uint32_t scr_h(uint64_t p) { p ^= p >> 33; p *= 0xff51afd7ed558ccdull; p ^= p >> 33; return (uint32_t)p & (SCR_N - 1); }
static void scr_set(VkPipeline pp, uint32_t b) {
    uint64_t p = (uint64_t)(uintptr_t)pp; if (!p) return;
    for (uint32_t i = scr_h(p), k = 0; k < SCR_N; k++, i = (i + 1) & (SCR_N - 1)) {
        uint64_t q = atomic_load(&g_scr[i].p);
        if (!q) { if (!b) return;   // not there: nothing to note
                  if (atomic_compare_exchange_strong(&g_scr[i].p, &q, p)) { atomic_store(&g_scr[i].b, b); return; } }
        if (q == p) { atomic_store(&g_scr[i].b, b); return; }
    }
    if (!atomic_exchange(&g_scr_full, 1)) LOG("[RED] [vk] compute pipelines that use scratch memory: the table of %d is full: every compute dispatch is taken to use it", SCR_N);
}
static uint32_t scr_of(VkPipeline pp) {   // the pipeline's scratch memory a shader instance, bytes (1 when not known)
    if (g_scr_on == 2 || atomic_load(&g_scr_full)) return 1;
    uint64_t p = (uint64_t)(uintptr_t)pp; if (!p) return 0;
    for (uint32_t i = scr_h(p), k = 0; k < SCR_N; k++, i = (i + 1) & (SCR_N - 1)) {
        uint64_t q = atomic_load(&g_scr[i].p); if (q == p) return atomic_load(&g_scr[i].b); if (!q) return 0; }
    return 0;
}
static uint32_t scr_bytes(VkPipeline p) {   // the driver's statistic, over the pipeline's executables (1 when it gives none)
    VkPipelineInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = p};
    uint32_t ne = 0; if (g_ps_props(g_vk.dev, &pi, &ne, NULL) != VK_SUCCESS || !ne) return 1;
    uint64_t s = 0; int seen = 0;
    for (uint32_t e = 0; e < ne && e < 4; e++) {
        VkPipelineExecutableInfoKHR xi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = p, .executableIndex = e};
        VkPipelineExecutableStatisticKHR st[48]; uint32_t ns = 48;
        for (uint32_t i = 0; i < ns; i++) st[i] = (VkPipelineExecutableStatisticKHR){.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR};
        if (g_ps_stats(g_vk.dev, &xi, &ns, st) < 0) continue;
        for (uint32_t i = 0; i < ns; i++) if (strstr(st[i].name, "Scratch") || strstr(st[i].name, "scratch")) { s += ps_stat_u(&st[i]); seen = 1; }
    }
    return !seen ? 1 : s > 0xffffffffull ? 0xffffffffu : (uint32_t)s;
}
static VKAPI_ATTR VkResult VKAPI_CALL scr_create_cp(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo *ci, const VkAllocationCallbacks *a, VkPipeline *p) {
    VkComputePipelineCreateInfo w[8]; int fit = n <= 8;
    if (fit) for (uint32_t i = 0; i < n; i++) { w[i] = ci[i]; w[i].flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR; }
    VkResult r = g_scr_next(d, c, n, fit ? w : ci, a, p);
    for (uint32_t i = 0; i < n; i++) if (p[i]) {
        uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC); uint32_t b = fit ? scr_bytes(p[i]) : 1; uint64_t t = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0;
        atomic_fetch_add(&g_scr_qns, t); uint64_t m = atomic_load(&g_scr_qmax); while (t > m && !atomic_compare_exchange_weak(&g_scr_qmax, &m, t)) {}
        scr_set(p[i], b); atomic_fetch_add(&g_scr_made, 1); if (b) atomic_fetch_add(&g_scr_with, 1); }
    return r;
}
static int scr_want(const VkExtensionProperties *de, uint32_t nd) {   // vk_try, on Qualcomm's driver: whether the statistics are asked for for it
    const char *e = getenv("DM_VK_CS_SCRATCH");
    if (!g_qcom_driver || (e && *e == '0')) { if (e && *e == '0') LOG("[vk] DM_VK_CS_SCRATCH=0: compute dispatches that use scratch memory may run side by side (diagnostic)"); return 0; }
    g_scr_on = ps_feature(de, nd) ? 1 : 2; return g_scr_on == 1;
}
static void scr_device_made(void) {   // before the first compute pipeline is made
    if (g_scr_on == 1 && !ps_fns()) g_scr_on = 2;
    if (g_scr_on == 1) { g_scr_next = vkCreateComputePipelines; vkCreateComputePipelines = scr_create_cp; }
    if (g_scr_on) LOG("[vk] compute dispatches that use scratch memory: a full barrier between any two (Qualcomm's driver corrupts their private memory when they run side by side; %s; DM_VK_CS_SCRATCH)",
                      g_scr_on == 1 ? "each compute pipeline's use from the driver's statistics, VK_KHR_pipeline_executable_properties" : "no statistics: every compute dispatch taken to use it");
}
static void cb_barrier(void);
static void cs_scratch_order(VkPipeline p) {   // as a compute dispatch is recorded with nothing but a dispatch before it since the last barrier (vk_dispatch's runs, mg_emit's steps)
    if (!g_scr_on || !scr_of(p)) return;
    g_scr_disp++;
    if (g_scr_open) { cb_barrier(); g_scr_bars++; }
    g_scr_open = 1;
}
