// ---------------- The driver's pipeline cache rebuilt beside (lean copies) ----------------
// A shard's file only grows (gfx_vk_draw.inc, the pipeline cache): when the module the host makes for a pipeline changes within a generation (a build's rewrite that did not
// raise PC_GEN, a switch that rewrites modules), the pipeline is compiled again and its old copy stays in the file for good, asked for by nothing; and Qualcomm's driver keeps
// the whole file in memory. On the Odin 3 Portal four Castle Town runs with DM_VK_RO_ANY (2026-12-13), which made every module's storage read-only, each compiled a further
// part of the list in that form: the files went from 258 + 248 to 347 + 331 MB, and the game's resident memory in Castle Town from 5,363 to 5,532 MB (median of 10 and of
// 33 runs), with the same frames and the start-up list as fast (10.6 s either way). Past DM_VK_PC_MAX_MB a shard was started anew, and the next starts compiled in play
// (2026-12-08, the second Odin 3: 150 compiles and more, the CPU at 98 °C and 21 W, textures missing for minutes). Qualcomm's driver offers no way to take one pipeline out
// of a cache (no VK_KHR_pipeline_binary), so a shard holding much more than the start-up list makes (pcx_rule.h) is rebuilt beside: it is loaded and serves play as before,
// and a lean copy is built from the list alone (this device's lists and the seeds) on DM_VK_PC_COMPACT_THREADS workers (1) at a low priority on the host's CPUs, once the start-up
// list is done, one shard after the other. The copy's file (<shard>.x) is written as it grows and at a pause, and an unfinished one is carried on at the next start (on the
// second Odin 3, 12,000 entries found in a resumed copy in 21 s); done, the copy takes the shard's place in memory and in its file, its size is the shard's lean record
// (<generation>.lean, pcx_rule.h), and the cache it replaced is destroyed once no create may still hold it (vk_driver.c vk_pc_retire), before the next shard's copy grows.
// What play made meanwhile is in this device's lists and is built into the copy after the list's pass. The host's own pipelines (shard 0: clears, copies, the upscalers,
// the mesh launch) are in no list: they are compiled again at their first use after shard 0's copy took over. A rebuild compiles everything (an entry can only be put into
// a cache by compiling it into that cache): on the second Odin 3 (2026-12-13) 13,810 entries took about 48 minutes of play on two workers (px_thread: one is the
// default), the game held at its 30 fps cap meanwhile; from Android's CRITICAL on the workers wait (px_worker).
// DM_VK_PC_COMPACT=0 (env.txt): never (a shard past DM_VK_PC_MAX_MB is started anew, as before); =1: every shard at every start (a test); unset: the rule
#include "pcx_rule.h"
static int pcx_mode(void) { static int m = -1; if (m < 0) { const char *e = getenv("DM_VK_PC_COMPACT"); m = e && *e == '0' ? PCX_NEVER : e && *e == '1' ? PCX_ALWAYS : PCX_RULE; } return m; }
typedef struct { int st; int64_t b, n; } pc_lean_t;   // a shard's lean record (pcx_rule.h): its state, and for PCX_LEAN its bytes and the list's count then
static pc_lean_t g_pc_lean[PC_SHARDS_MAX];
static int64_t g_pcx_nlist;   // the start-up list's whole count at this start (pcx_decide)
static void pcx_lean_path(char *p, size_t n) { snprintf(p, n, "%s.lean", g_pc_path); }
static void pcx_lean_read(void) {   // <generation>.lean: a line a shard, "s<i> pending" or "s<i> lean <bytes> <list count>"
    char p[700]; pcx_lean_path(p, sizeof p); FILE *f = fopen(p, "r"); if (!f) return;
    char line[128];
    while (fgets(line, sizeof line, f)) {
        int i; long long b = 0, n = 0; char st[16]; int k = sscanf(line, "s%d %15s %lld %lld", &i, st, &b, &n);
        if (k < 2 || i < 0 || i >= g_pc_n) continue;
        if (!strcmp(st, "pending")) g_pc_lean[i] = (pc_lean_t){PCX_PENDING, 0, 0};
        else if (!strcmp(st, "lean") && k == 4 && b > 0 && n > 0) g_pc_lean[i] = (pc_lean_t){PCX_LEAN, b, n};
    }
    fclose(f);
}
static void pcx_lean_write(void) {
    char p[700], t[720]; pcx_lean_path(p, sizeof p); snprintf(t, sizeof t, "%s.new", p); FILE *f = fopen(t, "w"); if (!f) return;
    for (int i = 0; i < g_pc_n; i++) {
        if (g_pc_lean[i].st == PCX_PENDING) fprintf(f, "s%d pending\n", i);
        else if (g_pc_lean[i].st == PCX_LEAN) fprintf(f, "s%d lean %lld %lld\n", i, (long long)g_pc_lean[i].b, (long long)g_pc_lean[i].n);
    }
    if (!fclose(f)) rename(t, p); else remove(t);
}
static void pcx_loaded(int i, int fresh) {   // pcache_load, for each shard once it is made
    if (!i) pcx_lean_read();
    char px[660]; pc_file_x(i, px, sizeof px);
    if (fresh) {   // started empty (a new generation, a file started anew or refused): what it gets is this generation's alone, lean once its first start-up list is done
        remove(px); g_pc_lean[i] = (pc_lean_t){PCX_PENDING, 0, 0}; pcx_lean_write(); return; }
    if (!pcx_mode()) { remove(px); return; }
    FILE *f = fopen(px, "rb"); if (!f) return;   // a lean copy an earlier start began: carried on
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); void *data = n > 0 ? malloc((size_t)n) : NULL;
    if (!data || fread(data, 1, (size_t)n, f) != (size_t)n) n = 0;
    fclose(f);
    VkPipelineCacheCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, .initialDataSize = (size_t)n, .pInitialData = n ? data : NULL};
    VkPipelineCache c = VK_NULL_HANDLE;
    if (n && vkCreatePipelineCache(g_vk.dev, &ci, NULL, &c) == VK_SUCCESS) { g_pcx[i] = c; g_pcx_saved[i] = (size_t)n; }
    else remove(px);
    free(data);
}
static void pcx_decide(int64_t n_list) {   // prewarm_thread, once the lists are read: which shards get a lean copy
    g_pcx_nlist = n_list;
    if (!g_pc_path[0]) return;
    int mode = pcx_mode();
    pthread_mutex_lock(&g_pc_mu);
    for (int i = 0; i < g_pc_n; i++) {
        if (!g_pcs[i]) continue;
        int64_t size = (int64_t)g_pcs_saved[i], dead = 0; const pc_lean_t *L = &g_pc_lean[i];
        if (g_pcx[i]) { LOG("[vk] pipeline cache: shard %d (%lld MB): its lean copy, begun at an earlier start (%zu MB so far), is carried on after the start-up list", i, (long long)(size >> 20), g_pcx_saved[i] >> 20); continue; }
        int want = pcx_want(size, L->st, L->b, L->n, n_list, g_pc_max, mode, &dead);
        char rec[96]; if (L->st == PCX_LEAN) snprintf(rec, sizeof rec, "lean at %lld MB with %lld in the list, %lld now", (long long)(L->b >> 20), (long long)L->n, (long long)n_list);
                      else snprintf(rec, sizeof rec, "%s", L->st == PCX_PENDING ? "started empty in this generation" : "no lean record: a file from before them");
        if (want) {
            VkPipelineCacheCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            if (vkCreatePipelineCache(g_vk.dev, &ci, NULL, &g_pcx[i]) != VK_SUCCESS) { g_pcx[i] = VK_NULL_HANDLE; want = 0; } else g_pcx_saved[i] = 0; }
        if (want || size > (64ll << 20)) LOG("[vk] pipeline cache: shard %d holds %lld MB, about %lld MB of it past what the start-up list makes (%s): %s", i, (long long)(size >> 20), (long long)(dead >> 20), rec,
                                             want ? (mode == PCX_ALWAYS ? "rebuilt beside (DM_VK_PC_COMPACT=1)" : "rebuilt beside from the list after it, while it serves (DM_VK_PC_COMPACT=0: never)") : "kept");
        if (!want && g_pc_over[i]) RED_ONCE(237, "pipeline cache: shard %d is past DM_VK_PC_MAX_MB (%lld MB) with what the start-up list makes: more shards (DM_VK_PC_SHARDS) would keep each under it", i, (long long)(g_pc_max >> 20));
    }
    pthread_mutex_unlock(&g_pc_mu);
}
// The start-up list's plan, before the seeds' markers are read (prewarm_thread): a shard whose lean copy was built from a list without the seeds (pcx_rule.h pcx_seed_stale)
// does not hold them, so their markers go and the list compiles them again; its lean record starts over, as a shard that started empty in this generation's does
// (lean once that list is done), or the rule would take the seeds' compiles for bytes past the list and rebuild the shard. gseed: the graphics seed's pipelines read
static void pcx_seed_check(size_t gseed) {
    if (!g_pc_path[0] || !gseed) return;
    int stale = 0; int64_t ln = 0;
    pthread_mutex_lock(&g_pc_mu);
    for (int i = 0; i < g_pc_n; i++) if (pcx_seed_stale(g_pc_lean[i].st, g_pc_lean[i].n, (int64_t)gseed)) { ln = g_pc_lean[i].n; stale = 1; }
    if (stale) for (int i = 0; i < g_pc_n; i++) g_pc_lean[i] = (pc_lean_t){PCX_PENDING, 0, 0};
    pthread_mutex_unlock(&g_pc_mu);
    if (!stale) return;
    char p[640]; snprintf(p, sizeof p, "%s.gseed1", g_pc_path); remove(p); snprintf(p, sizeof p, "%s.csseed1", g_pc_path); remove(p);
    pcx_lean_write();
    LOG("[RED] [vk] pipeline cache: a shard was rebuilt from a list of %lld pipelines, fewer than the graphics seed's %zu, so it does not hold the seeds: their markers removed, "
        "the start-up list compiles them again (a self test before 2026-12-16 emptied the game's cache so)", (long long)ln, gseed);
}
static void pcx_list_done(void) {   // the start-up list is done and saved: a shard that started empty in this generation holds its list alone
    if (!g_pc_path[0] || g_pcx_nlist <= 0) return;
    int any = 0; pthread_mutex_lock(&g_pc_mu);
    for (int i = 0; i < g_pc_n; i++) if (g_pc_lean[i].st == PCX_PENDING && g_pcs_saved[i]) { g_pc_lean[i] = (pc_lean_t){PCX_LEAN, (int64_t)g_pcs_saved[i], g_pcx_nlist}; any = 1; }
    pthread_mutex_unlock(&g_pc_mu);
    if (any) pcx_lean_write();
}
// The build. The lists are read again whole (the start-up list leaves out the seeds' compiled pipelines, and frees its records); each worker takes the next entry, compute
// first, as the start-up list does, and builds it into its shard's copy (t_pcx: pcache_shard gives the copy, lm_pipeline_lean), letting it go at once
static struct { const char *c; size_t cn; const uint8_t *g; size_t gn; _Atomic size_t next; _Atomic int built, found, none, other, bad; uint64_t t0; size_t tot; } g_px;
static void px_read_g(FILE *f, nvn_hmap *seen, uint8_t **all, size_t *n, size_t *cap) {   // a list's graphics records not seen yet (normalized as pw_read does; skipped ones left out)
    uint8_t r[PK_REC]; pk_head h;
    while (fread(r, PK_REC, 1, f) == 1) {
        memcpy(&h, r, sizeof h); if (h.magic != PK_MAGIC || h.size != PK_TAIL) break;
        pk_vin_norm(r);
        if (pk_skipped(r) || nvn_hm_get(seen, r)) continue;
        nvn_hm_put(seen, r, (void *)1);
        if (*n == *cap) { *cap = *cap ? *cap * 2 : 1024; *all = realloc(*all, *cap * PK_REC); }
        memcpy(*all + (*n)++ * PK_REC, r, PK_REC);
    }
}
static void px_read_c(FILE *f, nvn_hmap *seen, char **all, size_t *n, size_t *cap) {   // a list's compute keys not seen yet
    char line[64];
    while (fgets(line, sizeof line, f)) {
        if (strcspn(line, "\r\n") != 16) continue;
        line[16] = 0; if (nvn_hm_get(seen, line)) continue; nvn_hm_put(seen, line, (void *)1);
        if (*n == *cap) { *cap = *cap ? *cap * 2 : 256; *all = realloc(*all, *cap * 17); }
        memcpy(*all + (*n)++ * 17, line, 17);
    }
}
static int px_kernel(vshader *s) {   // a task / mesh shader's compute form (gfx_vk_meshemu.inc) → as px_one
    if (!s || !s->memu) return 0;
    const char *ck[4] = {s->key, NULL, NULL, NULL}; if (lfail_has('c', ck)) return 0;
    bk_lock_bg(); int ok = !s->memu->bad && memu_kernels() && memu_layout(s); pthread_mutex_unlock(&g_bk);
    if (!ok) return 0;
    VkPipeline p = VK_NULL_HANDLE; uint64_t ns = 0; VkResult r = memu_cpipe_make(s, &p, &ns);
    if (p) vkDestroyPipeline(g_vk.dev, p, NULL);
    return r == VK_SUCCESS ? t_pcx_res : -1;
}
static int px_c(const char *key) {   // a compute entry → 1 compiled, 2 found in the copy, 0 not made (its shard has no copy, or not a pipeline of this GPU), -1 failed
    char k17[17]; memcpy(k17, key, 16); k17[16] = 0; const char *ck[4] = {k17, NULL, NULL, NULL};
    if (lfail_has('c', ck)) return 0;
    vshader *s = sh_get(k17); if (!s) return 0;
    bk_lock_bg();
    int kern = s->memu && !g_mesh, need = !kern && s->stage == SH_CS && !s->memu && s->upsq < 3 && !ndve_left_out(s->key);
    if (need && !g_empty_dsl) { VkDescriptorSetLayoutCreateInfo ec = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; vkCreateDescriptorSetLayout(g_vk.dev, &ec, NULL, &g_empty_dsl); }
    pthread_mutex_unlock(&g_bk);
    if (kern) return px_kernel(s);
    if (!need) return 0;
    cpipe_t cp; memset(&cp, 0, sizeof cp);
    cpipe_t *r = cpipe_make(s, &cp, &s->mod); int res = r ? t_pcx_res : -1;
    if (cp.p) vkDestroyPipeline(g_vk.dev, cp.p, NULL); if (cp.pl) vkDestroyPipelineLayout(g_vk.dev, cp.pl, NULL);
    return res;
}
static int px_g(const uint8_t *r) {   // a graphics entry (as pw_one makes it) → as px_c
    pk_head h; int32_t z; rp_key rk;
    memcpy(&h, r, sizeof h); memcpy(&z, r + sizeof h, 4); memcpy(&rk, r + sizeof h + 4, sizeof rk);
    const char *hk[4]; for (int j = 0; j < 4; j++) { h.sh[j][16] = 0; hk[j] = h.sh[j][0] ? h.sh[j] : NULL; }
    if (lfail_has('g', hk)) return 0;
    pipe_key k; memset(&k, 0, sizeof k);
    for (int j = 0; j < 4; j++) if (h.sh[j][0]) { k.sh[j] = sh_get(h.sh[j]); if (!k.sh[j]) return 0; }
    bk_lock_bg();
    int slot, ok = 1, kern = 0;
    if (!pk_stages_ok(&k, &slot)) { if (!g_mesh && k.sh[0] && k.sh[0]->stage == SH_MS) kern = 1; else ok = 0; }   // a task / mesh entry: its shaders' compute forms
    if (ok && !kern) { k.z = z; k.rk = rk; k.rp = rp_get(&rk); memcpy((uint8_t *)&k + pk_tail_off(), r + sizeof h + 4 + sizeof rk, PK_TAIL); if (k.rp) pipe_prep(&k); else ok = 0; }
    pthread_mutex_unlock(&g_bk);
    if (!ok) return 0;
    if (kern) { int a = px_kernel(k.sh[0]), b = px_kernel(k.sh[2]);   // the task and the mesh kernel may be in different shards
                return a < 0 || b < 0 ? -1 : a == 1 || b == 1 ? 1 : a == 2 || b == 2 ? 2 : a == 0 || b == 0 ? 0 : 3; }
    pipe_t pp; memset(&pp, 0, sizeof pp); uint32_t ns, nva; VkPrimitiveTopology tp;
    VkResult pr = pipe_make_(&k, &pp, 0, &ns, &nva, &tp); int res = pr == VK_SUCCESS ? t_pcx_res : -1;
    if (pp.p) vkDestroyPipeline(g_vk.dev, pp.p, NULL); if (pp.pl) vkDestroyPipelineLayout(g_vk.dev, pp.pl, NULL);
    return res;
}
static void *px_worker(void *a) {
    int w = (int)(intptr_t)a;
    if (w) { char nm[16]; snprintf(nm, sizeof nm, "vk-pcx%d", w); pthread_setname_np(pthread_self(), nm); }
    setpriority(PRIO_PROCESS, (id_t)gettid(), 10); { void dm_android_host_thread_cpus(const char *who); dm_android_host_thread_cpus("pcx"); }   // the host's CPUs, not the fast cores
    t_pcx = 1; t_lm_bg = 1;   // (t_lm_bg: one large compile at a time, gfx_vk_lmod.inc lm_heavy_begin)
    for (;;) {
        while (pw_hot() || dm_thermal_now() >= PW_HOT) usleep(1000000);   // from Android's CRITICAL on, held whatever DM_VK_PREWARM_THERMAL says: the old cache serves play
                                                                          // meanwhile, so waiting costs nothing in play (unlike the start-up list's, pw_hot)
        for (uint64_t m; (m = ph_avail_mib()) && m < 2560 + 512ull * (uint64_t)w; ) usleep(500000);   // a compile takes hundreds of MB: only with memory to spare
        size_t i = atomic_fetch_add(&g_px.next, 1); if (i >= g_px.cn + g_px.gn) break;
        int r = i < g_px.cn ? px_c(g_px.c + i * 17) : px_g(g_px.g + (i - g_px.cn) * PK_REC);
        atomic_fetch_add(r == 1 ? &g_px.built : r == 2 ? &g_px.found : r == 0 ? &g_px.none : r == 3 ? &g_px.other : &g_px.bad, 1);
        if (r == 1) { bk_lock_bg(); pcache_made_n(t_lm_ns >= LM_LONG_NS ? PC_EVERY : 1); pthread_mutex_unlock(&g_bk); }   // the copy's file written as it grows (pcache_save_min)
        int dn = atomic_load(&g_px.built) + atomic_load(&g_px.found) + atomic_load(&g_px.none) + atomic_load(&g_px.other) + atomic_load(&g_px.bad);
        if (!(dn % 1000)) LOG("[vk] pipeline cache: lean copies %d of %zu (%d compiled, %d found in a copy, %d not made, %d another shard's, %d failed; %.0f s)", dn, g_px.tot,
                              atomic_load(&g_px.built), atomic_load(&g_px.found), atomic_load(&g_px.none), atomic_load(&g_px.other), atomic_load(&g_px.bad), (clock_gettime_nsec_np(CLOCK_MONOTONIC) - g_px.t0) / 1e9);
        usleep(1000);
    }
    t_pcx = 0; return NULL;
}
static void px_run(const char *c, size_t cn, const uint8_t *g, size_t gn, int nw) {   // the entries on nw workers, this thread the first
    g_px.c = c; g_px.cn = cn; g_px.g = g; g_px.gn = gn; atomic_store(&g_px.next, 0);
    pthread_t th[8]; int n = 0;
    for (int w = 1; w < nw && w < 8; w++) if (!pthread_create(&th[n], NULL, px_worker, (void *)(intptr_t)w)) n++;
    px_worker((void *)0);
    for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
}
int vk_pc_retire(VkDevice d, VkPipelineCache old, VkPipelineCache now);   // vk_driver.c
static void *px_thread(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk-pcx");
    // One worker by default: on the second Odin 3 (2026-12-13, 600 s each at the 30 fps cap) it added 1.8 W to play's 13.7 and two 2.65 W, the slowest 1 % of frames 24.1
    // and 24.0 fps against 24.8; two finish in about 48 minutes of play, one in about twice that, and nothing in play waits for it (the old cache serves meanwhile)
    int nw = 1; { const char *e = getenv("DM_VK_PC_COMPACT_THREADS"); if (e && *e) nw = atoi(e); } if (nw < 1) nw = 1; if (nw > 8) nw = 8;
    nvn_hmap gs = {.klen = PK_REC}, cs = {.klen = 16}; uint8_t *g = NULL; char *c = NULL; size_t gn = 0, gcap = 0, cn = 0, ccap = 0; FILE *f;
    const char *sd = getenv("DM_VK_PREWARM_SEED"), *csd = getenv("DM_VK_PREWARM_CS_SEED");
    if ((f = ck_open("r"))) { px_read_c(f, &cs, &c, &cn, &ccap); fclose(f); }
    if (csd && *csd && (f = fopen(csd, "r"))) { px_read_c(f, &cs, &c, &cn, &ccap); fclose(f); }
    if ((f = pk_open("rb"))) { px_read_g(f, &gs, &g, &gn, &gcap); fclose(f); }
    if (sd && *sd && (f = fopen(sd, "rb"))) { px_read_g(f, &gs, &g, &gn, &gcap); fclose(f); }
    char which[64] = ""; size_t wl = 0, was = 0, now = 0;
    for (int i = 0; i < g_pc_n; i++) if (g_pcx[i]) { wl += (size_t)snprintf(which + wl, sizeof which - wl, "%s%d", wl ? ", " : "", i); was += g_pcs_saved[i]; }
    g_px.t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC); g_px.tot = 0;
    LOG("[vk] pipeline cache: lean copies of shard %s built beside, one after the other, from the start-up list's %zu compute and %zu graphics pipelines, on %d worker%s "
        "(DM_VK_PC_COMPACT_THREADS)", which, cn, gn, nw, nw == 1 ? "" : "s");
    // One shard at a time (g_px_shard; the others' entries are passed over): each copy takes its shard's place and the cache it replaces is let go before the next copy grows,
    // so the build holds one copy beside the shards at most. Each pass runs the whole list as it is then, then what play listed meanwhile (it went into the cache in use),
    // which the list keeps for the shards after
    for (int s = 0; s < g_pc_n; s++) {
        if (!g_pcx[s]) continue;
        atomic_store(&g_px_shard, s); g_px.tot += cn + gn;
        int made0 = atomic_load(&g_px.built) + atomic_load(&g_px.found), miss0 = atomic_load(&g_px.none) + atomic_load(&g_px.bad);
        px_run(c, cn, g, gn, nw);
        size_t c0 = cn, g0 = gn;
        if ((f = ck_open("r"))) { px_read_c(f, &cs, &c, &cn, &ccap); fclose(f); }
        if ((f = pk_open("rb"))) { px_read_g(f, &gs, &g, &gn, &gcap); fclose(f); }
        if (cn > c0 || gn > g0) { g_px.tot += cn - c0 + gn - g0; LOG("[vk] pipeline cache: lean copy of shard %d: %zu compute and %zu graphics pipelines play listed meanwhile", s, cn - c0, gn - g0);
                                  px_run(c + c0 * 17, cn - c0, g + g0 * PK_REC, gn - g0, nw); }
        atomic_store(&g_px_shard, -1);
        int made = atomic_load(&g_px.built) + atomic_load(&g_px.found) - made0, miss = atomic_load(&g_px.none) + atomic_load(&g_px.bad) - miss0;
        if (!pcx_take(made, miss)) {   // a list this start cannot make is not what the shard holds (pcx_rule.h pcx_take): the shard stays, the copy goes
            char px[660]; pc_file_x(s, px, sizeof px);
            pthread_mutex_lock(&g_pc_mu); VkPipelineCache cp = g_pcx[s]; g_pcx[s] = VK_NULL_HANDLE; g_pcx_saved[s] = 0; pthread_mutex_unlock(&g_pc_mu);
            remove(px); if (cp) vkDestroyPipelineCache(g_vk.dev, cp, NULL);
            LOG("[RED] [vk] pipeline cache: shard %d's lean copy made %d of its list's pipelines and could not make %d: the shard kept (%zu MB), the copy dropped", s, made, miss, g_pcs_saved[s] >> 20);
            continue;
        }
        // done: the copy takes the shard's place, in its file and in memory; the cache it replaces is destroyed once no create that may hold it is in the driver (vk_pc_retire)
        char p[660], px[660]; pc_file(s, p, sizeof p); pc_file_x(s, px, sizeof px); size_t zero = 0;
        pthread_mutex_lock(&g_pc_mu);
        size_t old_b = g_pcs_saved[s], n = pc_write(g_pcx[s], p, &zero, 0); VkPipelineCache old = g_pcs[s], cp = g_pcx[s];
        if (n) {
            remove(px);
            __atomic_store_n(&g_pcs[s], cp, __ATOMIC_RELEASE);
            g_pcs_saved[s] = n; g_pcx[s] = VK_NULL_HANDLE; g_pcx_saved[s] = 0; g_pc_over[s] = 0; now += n;
            g_pc_lean[s] = (pc_lean_t){PCX_LEAN, (int64_t)n, (int64_t)(cn + gn)};
        }
        pthread_mutex_unlock(&g_pc_mu);
        if (!n) { RED_ONCE(238, "pipeline cache: shard %d's lean copy could not be written over its file: carried on at the next start", s); continue; }
        pcx_lean_write();
        int gone = vk_pc_retire(g_vk.dev, old, cp);
        LOG("[vk] pipeline cache: shard %d's lean copy took its place: %zu MB instead of %zu%s", s, n >> 20, old_b >> 20, gone ? "; the cache it replaced let go" : "; the cache it replaced kept until the app ends");
    }
    free(c); free(g); free(gs.keys); free(gs.vals); free(cs.keys); free(cs.vals);
    LOG("[vk] pipeline cache: lean copies done in %.0f s: %d compiled, %d found in a copy, %d not made, %d failed; the shards %zu MB instead of %zu",
        (clock_gettime_nsec_np(CLOCK_MONOTONIC) - g_px.t0) / 1e9, atomic_load(&g_px.built), atomic_load(&g_px.found), atomic_load(&g_px.none), atomic_load(&g_px.bad), now >> 20, was >> 20);
    return NULL;
}
static void pcx_start(void) {   // after the start-up list (pw_worker, prewarm_thread)
    static int started; if (started++) return;
    int any = 0; for (int i = 0; i < g_pc_n; i++) any |= g_pcx[i] != VK_NULL_HANDLE;
    if (!any) return;
    pthread_t th; if (!pthread_create(&th, NULL, px_thread, NULL)) pthread_detach(th);
}
