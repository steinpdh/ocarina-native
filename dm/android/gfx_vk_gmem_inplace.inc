// ---- Storage buffers bound in their placed pools (DM_VK_INPLACE) ----
// A storage buffer a shader only reads was copied into the arena once per chunk and compared whole with that copy at every later draw of the chunk (ucopy), unless the
// geometry cache kept it (sb_keep: up to 8 MB, and not written by the game in two frames running). Ocarina of Time's Kokiri Forest reads buffers the game writes every frame:
// on the Galaxy Z Fold 8 that compare was 83% of the replay thread (simpleperf: __memcmp_aarch64 under ucopy, stage_set's read-only storage buffer line), and the copies
// about 165 MB a second to the arena and as much again to the shadows. A placed pool's pages are the GPU's own memory (gfx_vk_gmem.inc), so such a buffer is bound as the
// piece's VkBuffer at its offset: no copy and no compare, and the GPU reads what the game wrote, as on the console.
// - The GPU reads it when it runs, not when the replay records. The game's own writes are ordered by its fences, which complete when the GPU has run the work before them
//   (mtl_sub_commit), as on the console. The replay's writes are not: it writes guest memory on the CPU while it records (uniform buffer updates, small copies and fills:
//   mem_view), and a draw recorded before that write and still to run would read the new bytes. So each page read in place keeps the chunk that last read it (gm_seg rd),
//   and a write by the replay to such a page waits for that chunk first (gm_ip_write: the chunk being recorded is submitted and waited for, one in flight waited for).
//   Write-backs, linear render targets' and large copies land in guest memory when their chunk completes, after everything recorded before them has run; a draw recorded
//   after them lands them first when it reads their range (draw_view), and a dispatch's pending write is bound on the GPU instead (sb_fwd), as before.
// - Not in place: a buffer in no placed piece (raw global memory off, a pool the game never took a buffer address in), one that crosses two pieces, and one at an offset
//   that is not a multiple of minStorageBufferOffsetAlignment. One the shader writes is in place too (gm_inplace_w, below).
// DM_VK_INPLACE=0 (env.txt): copied as before
static int ip_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_INPLACE"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_INPLACE=0: read-only storage buffers in placed pools are copied as before"); } return v; }
static uint64_t g_ip_binds, g_ip_bytes, g_ip_span, g_ip_unal, g_ip_wcur, g_ip_wfly, g_ip_wfree, g_ip_wnone;
static int g_ip_any;   // a buffer was bound in place (the replay's writes look only then)
static int gm_seg_at(uintptr_t a) {   // the piece holding a, or -1 (caller holds g_gm_mu)
    int lo = 0, hi = g_ngm - 1;
    while (lo <= hi) { int m = (lo + hi) / 2; if (a < g_gm[m].lo) hi = m - 1; else if (a >= g_gm[m].hi) lo = m + 1; else return m; }
    return -1;
}
// a read-only storage buffer [addr, addr + n): 1 with *b, *off, *range the piece's buffer to bind; 0: copy it as before. The replay's thread, under g_bk, with a chunk open
// al: the binding's offset alignment (a storage buffer's for gm_inplace; 4 for an indirect dispatch's arguments, vk_dispatch)
static int gm_inplace_al(uint64_t addr, size_t n, VkDeviceSize al, VkBuffer *b, VkDeviceSize *off, VkDeviceSize *range) {
    if (!n || n > g_vk.props.limits.maxStorageBufferRange || !C || (!g_ngm && !atomic_load(&g_lz_any)) || !ip_on() || !gm_on()) return 0;   // (nothing placed yet but chunked pools: a binding may place its chunks)
    static struct { uint64_t a, n, seq; } memo[512];   // the stamps already made by this chunk: a buffer is often bound by many draws of one chunk
    unsigned h = (unsigned)((addr >> 6) ^ (addr >> 17) ^ n) & 511;
    if (!al) al = 1;
    pthread_mutex_lock(&g_gm_mu);
    int i = gm_seg_at((uintptr_t)addr);
    if (i < 0) {   // in a chunked pool, its chunks not placed yet: placed now, for this binding (gfx_vk_gmem_lazy.inc)
        pthread_mutex_unlock(&g_gm_mu);
        if (!gm_lazy_bind(addr, n)) return 0;
        pthread_mutex_lock(&g_gm_mu);
        if ((i = gm_seg_at((uintptr_t)addr)) < 0) { pthread_mutex_unlock(&g_gm_mu); return 0; } }
    const gm_seg *s = &g_gm[i]; VkDeviceSize o = (VkDeviceSize)(addr - s->lo);
    if (addr + n > s->hi) { pthread_mutex_unlock(&g_gm_mu); g_ip_span++; gm_lazy_cross(addr); return 0; }   // (a chunked pool: made one allocation at the next submission, gfx_vk_gmem_lazy.inc)
    if (o % al) { pthread_mutex_unlock(&g_gm_mu); g_ip_unal++; return 0; }
    if (s->rd && !(memo[h].a == addr && memo[h].n == n && memo[h].seq == C->seq)) {
        uint64_t sq = C->seq; for (size_t p = (size_t)(o >> 12), e = (size_t)((o + n - 1) >> 12); p <= e; p++) s->rd[p] = sq;
        memo[h].a = addr; memo[h].n = n; memo[h].seq = sq;
    }
    VkDeviceSize r = (n + 15) & ~(VkDeviceSize)15; if (o + r > (VkDeviceSize)(s->hi - s->lo)) r = n;   // bound to the 16-byte range, as the copies are, within the piece
    *b = s->b; *off = o; *range = r;
    pthread_mutex_unlock(&g_gm_mu);
    g_ip_binds++; g_ip_bytes += n; g_ip_any = 1;
    return 1;
}
// A storage buffer the shader writes, in a placed pool: bound there too, with a write-back that copies nothing (wb_t inpl). CPU reads of its range wait for its chunk as they did
// for the copy's write-back (chunk_hits), a later dispatch reads it on the GPU from the piece (fwd_hit), and when the chunk completes its pages are prepared (chunk_done:
// counted as written, so a kept copy or a texture over them is made again, and writable). It was copied into the arena with a snapshot, and written back by comparing the
// two: in Kokiri Forest about 101 write-backs and 49 MB a frame, copied twice by the replay thread and compared by the completion thread (13.9 ms a frame).
// DM_VK_INPLACE_WRITE=0 (env.txt): written ones copied and written back as before
static int ip_w_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_INPLACE_WRITE"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_INPLACE_WRITE=0: written storage buffers are copied and written back as before"); } return v; }
static uint64_t g_ip_wbinds, g_ip_wbytes;
// DM_VK_UB_INPLACE=1 (env.txt; off by default): a game uniform buffer in a placed pool is bound there, as a read-only storage buffer is: no copy into the arena, no shadow and no
// compare (ucopy). The replay's own writes are ordered as for storage buffers (gm_ip_write: one to a page read in place waits for that chunk, so a buffer on a page the replay
// wrote lately, mvw_hit, is copied rather than made to wait). The game's are not: the GPU reads the buffer when the chunk runs, and Ocarina of Time, ahead of the replay,
// rewrites some uniform buffers before then, so only one the game has left alone is bound in place (ub_stable.h, below): DM_VK_UB_INPLACE_CHECK then found none of 1.7 million
// changed before their chunk completed, against 573 of 7.7 million when every buffer was bound in place. Off because in that game it saves nothing: most of its uniform buffers
// are written every frame, so only a few percent of its binds qualify, and the replay thread measured +0.6 +/- 0.6 ms a frame with it on (1.8 ms less with every buffer in place)
static int ub_inpl_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_UB_INPLACE"); v = e && *e == '1'; if (v) LOG("[vk] DM_VK_UB_INPLACE=1: uniform buffers in placed pools the game has left alone are bound in place"); } return v; }
static int mvw_hit(uint64_t a, uint64_t n);   // gfx_vk.c
static uint64_t g_ub_inpl, g_ub_inpl_mvw;   // uniform buffers bound in place; not, on a page the replay wrote lately
// DM_VK_UB_INPLACE_CHECK=1 (env.txt; a diagnostic, slow): each uniform buffer bound in place keeps its bytes at the bind (once a chunk per address and size), and the chunk compares
// them with guest memory when it completes, before its own writes land. One that changed was written while the chunk's draws could still read it, where a copy made at the bind
// would have kept the bytes it had then: counted, the first 8 logged
static int ub_inpl_check(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_UB_INPLACE_CHECK"); v = e && *e == '1'; if (v) LOG("[vk] DM_VK_UB_INPLACE_CHECK=1: uniform buffers bound in place are compared with their bytes at the bind when their chunk completes"); } return v; }
// DM_VK_SB_INPLACE_CHECK=1 (env.txt; a diagnostic, slow): the same for storage buffers a shader only reads, bound in place (gfx_vk_draw.inc stage_set). Its pages are also
// write-protected at the bind (the dirty tracker's stamp taken first), so a change is told apart by its writer: the CPU (the game, or the host before a write) faulted on
// them since the bind; else the GPU wrote them in place, in that chunk after the read or in a later chunk that had run by the time the completion thread compared (whose
// pages are marked written only when that chunk completes, after this one). Each address that changed is counted (the first 48: CPU and GPU changes apart, logged at the
// first of each kind with the shader that read it, the first changed byte and how many 4-byte words changed)
static int sb_inpl_check(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_SB_INPLACE_CHECK"); v = e && *e == '1'; if (v) LOG("[vk] DM_VK_SB_INPLACE_CHECK=1: storage buffers read in place are compared with their bytes at the bind when their chunk completes"); } return v; }
static _Atomic uint64_t g_ubk_n, g_ubk_diff, g_ubk_gone, g_sbk_n, g_sbk_diff, g_sbk_cpu;   // compared; changed; in no pool by then (not compared); storage buffers compared, changed, by the CPU
static struct { uint64_t a, n, cpu, gpu; const char *key; } g_sbk_at[48]; static int g_sbk_nat; static pthread_mutex_t g_sbk_mu = PTHREAD_MUTEX_INITIALIZER;
// The first CPU change of each address puts its span under the dirty tracker's watch (nvn_dirty_watch): each write fault there notes the address, the faulting
// instruction and its caller (x30) in a ring the stats line names by module (the first 64)
static struct { _Atomic uintptr_t a; uintptr_t pc, lr; } g_sbw[64]; static _Atomic int g_sbw_n, g_sbw_shown;
// Spans watched for the copies (cpw_copy, below): each fault notes the game's frame being made at the write; each copy of the buffer is then counted by how many
// frames past the one the replay records that write was made in (0 or less: the bytes of the frame being recorded or an earlier one; 1 or more, a later frame's,
// written before this one was recorded: the copy came too late as well)
uint64_t dm_nvn_frame_count(void);   // hle_nvn.c: the game's presents
// wseq: the last chunk that writes the span in place (gm_inplace_w); at each fault, whether that chunk had completed (fl), was submitted and still running (run), or not yet
// submitted (open): a GPU write still to land over the CPU's newer bytes. DM_VK_SB_WATCH_N=<bytes> (env.txt): only buffers of that size are watched
static struct { _Atomic uint64_t a, n, gf, wseq, fl, run, open, gap[4]; uint64_t d[4], copies; _Atomic uint64_t wf[8]; _Atomic unsigned nwf; uint64_t cf[8]; unsigned ncf; } g_cpww[8]; static _Atomic int g_cpww_n;
static size_t sbw_only(void) { static long v = -1; if (v < 0) { const char *e = getenv("DM_VK_SB_WATCH_N"); v = e ? atol(e) : 0; } return (size_t)v; }
static void sbw_wnote(uint64_t a, size_t n, uint64_t seq) {   // the replay thread: chunk seq writes [a, a + n) in place
    int nw = atomic_load(&g_cpww_n); if (nw > 8) nw = 8;
    for (int k = 0; k < nw; k++) { uint64_t wa = atomic_load(&g_cpww[k].a), wn = atomic_load(&g_cpww[k].n); if (a < wa + wn && wa < a + n) atomic_store(&g_cpww[k].wseq, seq); }
}
static void sbw_hook(uintptr_t a, void *uc) {
    { int nw = atomic_load(&g_cpww_n); if (nw > 8) nw = 8;
      for (int k = 0; k < nw; k++) { uint64_t wa = atomic_load(&g_cpww[k].a); if (a >= wa && a < wa + atomic_load(&g_cpww[k].n)) { atomic_store(&g_cpww[k].gf, dm_nvn_frame_count() + 1);
          uint64_t ws = atomic_load(&g_cpww[k].wseq), dn = atomic_load(&g_seq_done_a), sb = atomic_load(&g_seq_sub_a);
          { uint64_t f = dm_nvn_frame_count() + 1; unsigned j = atomic_load(&g_cpww[k].nwf); if (!j || atomic_load(&g_cpww[k].wf[(j - 1) & 7]) != f) { atomic_store(&g_cpww[k].wf[j & 7], f); atomic_store(&g_cpww[k].nwf, j + 1); } }   // the game frames that wrote it
          if (!ws || ws <= dn) atomic_fetch_add(&g_cpww[k].fl, 1);
          else { atomic_fetch_add(ws > sb ? &g_cpww[k].open : &g_cpww[k].run, 1); uint64_t g = ws - dn; atomic_fetch_add(&g_cpww[k].gap[g <= 1 ? 0 : g <= 3 ? 1 : g <= 8 ? 2 : 3], 1); } } } }
    int i = atomic_fetch_add(&g_sbw_n, 1); if (i >= 64) return;
    const ucontext_t *u = uc; g_sbw[i].pc = u ? (uintptr_t)u->uc_mcontext.pc : 0; g_sbw[i].lr = u ? (uintptr_t)u->uc_mcontext.regs[30] : 0; atomic_store(&g_sbw[i].a, a);
}
static void sbw_name(uintptr_t p, char *b, size_t n) {
    module_t *m = p ? module_of((const void *)p) : NULL;
    if (m) snprintf(b, n, "%s+%#llx", m->name, (unsigned long long)(p - (uintptr_t)m->base)); else snprintf(b, n, "%#llx", (unsigned long long)p);
}
// each record: the address, the size (top bit: a storage buffer), the reading shader's key (or NULL), the dirty tracker's stamp at the bind, then the bytes
static void ubk_note_(uint64_t addr, size_t n, int sb, const char *key) {
    static struct { uint64_t a, n, seq; } memo[1024]; unsigned h = (unsigned)((addr >> 4) ^ (addr >> 16) ^ n ^ (unsigned)sb) & 1023;
    if (memo[h].a == addr && memo[h].n == (n | (uint64_t)sb << 63) && memo[h].seq == C->seq) return;
    size_t need = C->nubk + 32 + ((n + 7) & ~(size_t)7);
    if (need > C->cubk) { size_t c = need * 2 > 65536 ? need * 2 : 65536; uint8_t *p = realloc(C->ubk, c); if (!p) return; C->ubk = p; C->cubk = c; }
    uint64_t st = 0; if (sb && nvn_dirty_tracked((const void *)(uintptr_t)addr, n)) { st = nvn_dirty_now(); nvn_dirty_protect((const void *)(uintptr_t)addr, n); }
    uint8_t *d = C->ubk + C->nubk; uint64_t nn = n | (uint64_t)sb << 63; memcpy(d, &addr, 8); memcpy(d + 8, &nn, 8); memcpy(d + 16, &key, 8); memcpy(d + 24, &st, 8);
    memcpy(d + 32, (const void *)(uintptr_t)addr, n); C->nubk = need;
    memo[h].a = addr; memo[h].n = nn; memo[h].seq = C->seq;
}
static void ubk_note(uint64_t addr, size_t n) { ubk_note_(addr, n, 0, NULL); }
static void ub_inpl_verify(chunk *c) {   // the completion thread, first in chunk_done
    for (size_t k = 0; k + 32 <= c->nubk;) { uint64_t a, nn, st; const char *key; memcpy(&a, c->ubk + k, 8); memcpy(&nn, c->ubk + k + 8, 8); memcpy(&key, c->ubk + k + 16, 8); memcpy(&st, c->ubk + k + 24, 8);
        int sb = (int)(nn >> 63); uint64_t n = nn & ~(1ull << 63); const uint8_t *was = c->ubk + k + 32;
        if (!mtl_addr(a, n, NULL, NULL)) atomic_fetch_add(&g_ubk_gone, 1);
        else if (atomic_fetch_add(sb ? &g_sbk_n : &g_ubk_n, 1), memcmp((const void *)(uintptr_t)a, was, n)) { uint64_t d = atomic_fetch_add(sb ? &g_sbk_diff : &g_ubk_diff, 1);
            if (!sb) { if (d < 8) LOG("[RED] [vk] DM_VK_UB_INPLACE_CHECK: the uniform buffer at %#llx (%llu bytes) bound in place in chunk %llu changed before the chunk completed", (unsigned long long)a, (unsigned long long)n, (unsigned long long)c->seq); }
            else { int cpu = st && nvn_dirty_since((const void *)(uintptr_t)a, n, st); if (cpu) atomic_fetch_add(&g_sbk_cpu, 1);
                pthread_mutex_lock(&g_sbk_mu); int i = 0; while (i < g_sbk_nat && (g_sbk_at[i].a != a || g_sbk_at[i].n != n)) i++;
                int first = 0; if (i == g_sbk_nat && i < 48) { g_sbk_at[i] = (typeof(g_sbk_at[0])){a, n, 0, 0, key}; g_sbk_nat++; }
                if (i < g_sbk_nat) { uint64_t *ct = cpu ? &g_sbk_at[i].cpu : &g_sbk_at[i].gpu; first = !*ct; ++*ct; }
                if (first && cpu) { nvn_dirty_watch_hook = sbw_hook; nvn_dirty_watch((const void *)(uintptr_t)a, n); }
                pthread_mutex_unlock(&g_sbk_mu);
                if (first) { const uint8_t *now = (const uint8_t *)(uintptr_t)a; uint64_t f0 = 0, words = 0; int f = 0;
                    for (uint64_t q = 0; q + 4 <= n; q += 4) if (memcmp(now + q, was + q, 4)) { if (!f) { f0 = q; f = 1; } words++; }
                    LOG("[RED] [vk] DM_VK_SB_INPLACE_CHECK: the storage buffer at %#llx (%llu bytes) shader %s read in place in chunk %llu changed before the chunk completed, %s: from byte %#llx, %llu of %llu words (presents %llu)",
                        (unsigned long long)a, (unsigned long long)n, key ? key : "?", (unsigned long long)c->seq, cpu ? "written by the CPU" : st ? "not by the CPU (the GPU)" : "untracked pages",
                        (unsigned long long)f0, (unsigned long long)words, (unsigned long long)(n / 4), (unsigned long long)atomic_load(&g_presents)); } } }
        k += 32 + ((n + 7) & ~7ull); }
    c->nubk = 0;
}
// Only a buffer the game has left alone is bound in place (ub_stable.h: its pages stamped and write-protected at its first bind, and none written for UBS_STABLE presents since).
// One the game rewrites every frame stays a copy, at a fault every UBS_BACKOFF presents
static const void *ubs_span(const void *a, size_t n) { return nvn_dirty_span(a, n); }
static uint64_t ubs_now(void) { return nvn_dirty_now(); }
static const ubs_ops g_ubs_ops = {ubs_span, ubs_now, nvn_dirty_protect_span, nvn_dirty_since_span};
enum { UBS_N = 16384 };
static ubs_ent g_ubs[UBS_N]; static uint64_t g_ubs_st[3];   // entries made, buffers found written, binds copied while still within UBS_STABLE
static int ub_inplace(uint64_t addr, size_t n, VkBuffer *b, VkDeviceSize *off, size_t *range) {
    if (!ub_inpl_on() || !n || n > g_vk.props.limits.maxUniformBufferRange) return 0;
    if (mvw_hit(addr, n)) { g_ub_inpl_mvw++; return 0; }
    if (!ubs_look(ubs_slot(g_ubs, UBS_N - 1, addr, n), &g_ubs_ops, addr, n, atomic_load(&g_presents), g_ubs_st)) return 0;
    VkDeviceSize r; if (!gm_inplace_al(addr, n, g_vk.props.limits.minUniformBufferOffsetAlignment, b, off, &r)) return 0;
    g_ip_binds--; g_ip_bytes -= n; g_ub_inpl++;   // (counted here, not as a storage buffer)
    if (ub_inpl_check()) ubk_note(addr, n);
    *range = r > g_vk.props.limits.maxUniformBufferRange ? n : (size_t)r;
    return 1;
}
static int gm_inplace(uint64_t addr, size_t n, VkBuffer *b, VkDeviceSize *off, VkDeviceSize *range) {
    return gm_inplace_al(addr, n, g_vk.props.limits.minStorageBufferOffsetAlignment, b, off, range);
}
// A read-only storage buffer the game's CPU writes is copied when the replay records the draw, not read in place. The GPU reads a buffer bound in place when its chunk
// runs, which here is a frame or more after the game recorded the draw (on the console, soon after it submitted), and Ocarina of Time's CPU rewrites some such buffers
// each frame for the next one: its tile depth ranges (main+0x345b70: memcpy of 9,248 bytes into a 14,720-byte buffer the light grid's compute shader c109d8aa reads, from
// byte 0x1550) landed under chunks still to run: on the Ice Cavern floor DM_VK_SB_INPLACE_CHECK found 68 binds read in place that the CPU changed before their chunk
// completed (these two and a 32 KB buffer shader 41b57274 reads). The copy keeps the bytes as they were when the draw was recorded, as on the Mac. (The floor's occasional
// flash is not this: it stays with the copy, open.) By the dirty tracker's CPU generations (nvn_dirty_cpu_first: write faults alone; the GPU's in-place writes are
// stamped without unprotecting their pages, gm_ip_done, so the CPU's next write still faults): a buffer's first bind stamps its pages and write-protects them. A CPU write
// since then makes it a copy only when it raced a read: when the CPU's first write after the stamp landed before the last chunk that read the buffer (rseq: every bind,
// copied or not) had completed (g_dgen, the generation its completion was seen at). One that raced is copied from then on and not stamped again: the races come and go
// with the replay's lag. One written after its readers stays in place and is stamped again at the next present, as is one whose pages a host write moved. Ocarina of Time
// rewrites most of the storage buffers it reads every frame, but after the GPU has read them: copying every one written cost the replay 10 ms a frame at Lake Hylia (3,600
// bindings a frame, 17 MB). With the rule the Ice Cavern floor's check found 6 binds in 725,470 read in place changed by the CPU before their chunk completed; stamping a
// buffer written after its readers again only after a wait, doubled at each such write in a row, let 82 in 786,246 through. A buffer over CPW_MAX bytes (64 KB) is never
// copied, and is neither looked at nor stamped: Ocarina of Time binds regions of 3 MB on average, whose scans over their pages and stamps (and the game's write faults on
// them) took the replay thread from 23.9 to 35.7 ms a frame at Lake Hylia (dm/android/sprof.c: nvn_dirty_cpu_first alone 23 % of its time). The buffers it races on are
// 14,720 and 32,768 bytes; with 1 MiB instead of 64 KB the floor's check found 7 binds changed against 4, Lake Hylia ran 26.3 fps against 26.8, with twice the copies and
// stamped pages. What that left, the game's write faults on buffers stamped again at every present, the plain copies below take away (cps_max). DM_VK_SB_CPU=0 (env.txt):
// every one read in place, as before
static int cpw_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_SB_CPU"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_SB_CPU=0: read-only storage buffers the CPU writes are read in place, as before"); } return v; }
enum { CPW_N = 8192 };
static size_t cpw_max(void) {   // CPW_MAX: 64 KB; DM_VK_SB_CPU_MAX=<bytes> (a test of what the larger ones cost and catch)
    static size_t v; if (!v) { const char *e = getenv("DM_VK_SB_CPU_MAX"); v = e && *e ? (size_t)strtoull(e, NULL, 0) : (size_t)1 << 16; if (!v) v = 1; if (e && *e) LOG("[vk] DM_VK_SB_CPU_MAX=%zu: read-only storage buffers larger than that are read in place", v); }
    return v;
}
#define CPW_MAX cpw_max()
// A buffer of up to 64 KB (cps_max: every one looked at) is copied once any CPU write to it was seen, before its readers completed or after, and the copy is a plain
// one (cpw_copy returns 2; stage_set copies it into the arena with no stamp, sbs_copy), so neither cpw_copy nor sb_keep / sb_copy stamps it again and the game's next writes
// to it do not fault. Stamped again at every present, the buffers Ocarina of Time writes after their readers cost it 1.25 million write faults in a run at Lake Hylia (290 a
// frame, and 560 mprotect calls, 2.5 ms on average and 13.6 at the 99th percentile): 26.75 fps, 1 % lows 21.3. Copied: 0.11 million faults (47 mprotect calls a frame,
// 0.29 ms), 27.41 fps, lows 24.4 (two runs each; 2.5 MB of copies a frame, two binds in three taking their chunk's copy again); copied at every bind 27.31 and 24.6, with
// 16 KB 27.27 and 23.7, with 4 KB 26.98 and 22.2. DM_VK_SB_CPU_SMALL=<bytes> sets the size; 0: copied only after a race, through sb_keep / sb_copy, as before
static size_t cps_max(void) {
    static size_t v = (size_t)-1; if (v == (size_t)-1) { const char *e = getenv("DM_VK_SB_CPU_SMALL"); v = e && *e ? (size_t)strtoull(e, NULL, 0) : (size_t)1 << 16;
        if (e && *e) LOG("[vk] DM_VK_SB_CPU_SMALL=%zu: read-only storage buffers of up to that size the CPU writes are copied, unstamped", v); }
    return v;
}
static uint64_t g_cps_set, g_cps_bind, g_cps_bytes;   // small buffers made copies after a write after their readers; their binds copied outright and bytes
// cw: the present a CPU write before its readers completed was first seen at (0: none; a copy from then on); pp: the present of the last stamp; lp: of the last look. Two ways per set, the least recently looked at replaced
// (buffers the game places anew every frame come and go; one it rewrites in place stays)
// rseq: the last chunk that bound it
typedef struct { uint64_t a, n, stamp, cw, pp, lp, rseq; const void *span; int on; } cpw_ent;
static cpw_ent g_cpw[CPW_N]; static uint64_t g_cpw_ent, g_cpw_cpu, g_cpw_race, g_cpw_copy, g_cpw_big, g_cpw_stamps, g_cpw_stsz[4], g_cpw_stpg; static int g_cpw_logged, g_cpw_logged_big;   // entries made; CPU writes seen; of them before a reader completed; binds copied; binds left in place for size; stamps by size (to 16 KB, 64 KB, 256 KB, 1 MiB) and their pages
// The generation chunk seq's completion was seen at (gfx_vk.c g_dgen); 0: not completed yet; 1: long completed (its slot taken by a later chunk)
static uint64_t cpw_done_gen(uint64_t seq) {
    if (!seq) return 1;
    if (seq > atomic_load(&g_seq_done_a)) return 0;
    unsigned i = (unsigned)(seq & (DGEN_N - 1)); uint64_t s1 = atomic_load(&g_dgen_seq[i]), g = atomic_load(&g_dgen[i]), s2 = atomic_load(&g_dgen_seq[i]);
    return s1 == seq && s2 == seq ? g : 1;
}
// 1: copy the read-only storage buffer [a, a + n) gm_inplace just bound in place (that binding is uncounted); 0: keep it in place
static int cpw_copy(uint64_t a, size_t n, const char *key) {
    if (!cpw_on()) return 0;
    if (n > CPW_MAX) { g_cpw_big++; return 0; }   // never copied: neither looked at nor stamped (see above)
    const void *src = (const void *)(uintptr_t)a; uint64_t pr = atomic_load(&g_presents);
    cpw_ent *w = &g_cpw[(unsigned)((a >> 4) ^ (a >> 19) ^ (uint64_t)n * 0x9e37u) & (CPW_N - 2)], *e = w->a == a && w->n == n ? w : &w[1];
    if (e->a != a || e->n != n) { e = w[0].lp <= w[1].lp ? w : &w[1]; *e = (cpw_ent){a, n, 0, 0, 0, 0, 0, nvn_dirty_span(src, n), 0}; g_cpw_ent++; }
    e->lp = pr;
    if (!e->span) return 0;
    uint64_t wg = e->on ? nvn_dirty_cpu_first(e->span, src, n, e->stamp) : 0;
    if (wg) {
        e->on = 0; g_cpw_cpu++;
        uint64_t dg = cpw_done_gen(e->rseq);
        if (!dg || wg < dg) {   // before the last chunk that read it had completed
            if (!e->cw) e->cw = pr ? pr : 1; g_cpw_race++;
            if (n >= 4096 ? g_cpw_logged_big++ < 8 : g_cpw_logged++ < 8) { LOG("[vk] read-only storage buffer at %#llx (%llu bytes) read in place was written by the CPU before chunk %llu reading it had %s: %s (present %llu; DM_VK_SB_CPU=0: in place)",
                (unsigned long long)a, (unsigned long long)n, (unsigned long long)e->rseq, dg ? "completed" : "run", "copied when draws are recorded", (unsigned long long)pr); }
        } else if (n <= cps_max() && !e->cw) { e->cw = pr ? pr : 1; g_cps_set++; }   // (after its readers: in place, stamped again below; a small one copied from now on)
    }
    int wk = -1;   // DM_VK_SB_INPLACE_CHECK: a buffer of 4 KB or more found written is watched (its faults timed by sbw_hook), and stamped again at every present
    if (sb_inpl_check() && e->cw && n >= 4096 && (!sbw_only() || n == sbw_only())) {
        int nw = atomic_load(&g_cpww_n); if (nw > 8) nw = 8;
        for (int k = 0; k < nw && wk < 0; k++) if (atomic_load(&g_cpww[k].a) == a && atomic_load(&g_cpww[k].n) == n) wk = k;
        if (wk < 0 && nw < 8) { wk = atomic_fetch_add(&g_cpww_n, 1); if (wk < 8) { atomic_store(&g_cpww[wk].n, n); atomic_store(&g_cpww[wk].a, a); nvn_dirty_watch_hook = sbw_hook; nvn_dirty_watch(src, n); } else wk = -1; }
    }
    if (wk >= 0 ? e->pp != pr : !e->on ? !e->cw && e->pp != pr : e->pp != pr && nvn_dirty_since_span(e->span, src, n, e->stamp)) {
        e->stamp = nvn_dirty_now(); nvn_dirty_protect_span(e->span, src, n); e->pp = pr; e->on = 1; g_cpw_stamps++;
        g_cpw_stsz[n <= 16384 ? 0 : n <= 65536 ? 1 : n <= 262144 ? 2 : 3]++; g_cpw_stpg += (((a + n + 4095) >> 12) - (a >> 12)); }   // (the stamp before the protect: a write after either moves past it)
    if (C && C->seq > e->rseq) e->rseq = C->seq;
    if (!e->cw) return 0;
    g_ip_binds--; g_ip_bytes -= n; g_cpw_copy++;
    if (wk >= 0) { uint64_t gf = atomic_load(&g_cpww[wk].gf); if (gf) { int64_t d = (int64_t)gf - (int64_t)(pr + 1); g_cpww[wk].d[d <= 0 ? 0 : d == 1 ? 1 : d == 2 ? 2 : 3]++;
            if (d >= 1) { static int nl; if (nl++ < 40) { char t[400]; size_t o = 0; unsigned j = atomic_load(&g_cpww[wk].nwf), q = g_cpww[wk].ncf;
                o += (size_t)snprintf(t + o, sizeof t - o, "its writes in game frames"); for (unsigned z = j > 8 ? j - 8 : 0; z < j; z++) o += (size_t)snprintf(t + o, sizeof t - o, " %llu", (unsigned long long)atomic_load(&g_cpww[wk].wf[z & 7]));
                o += (size_t)snprintf(t + o, sizeof t - o, "; its copies in replay frames"); for (unsigned z = q > 8 ? q - 8 : 0; z < q; z++) o += (size_t)snprintf(t + o, sizeof t - o, " %llu", (unsigned long long)g_cpww[wk].cf[z & 7]);
                LOG("[vk] DM_VK_SB_INPLACE_CHECK: copy of the buffer at %#llx for replay frame %llu (shader %s) holds the game's write of frame %llu; game frame now %llu; %s",
                    (unsigned long long)a, (unsigned long long)(pr + 1), key ? key : "?", (unsigned long long)gf, (unsigned long long)(dm_nvn_frame_count() + 1), t); } } }
          if (!g_cpww[wk].ncf || g_cpww[wk].cf[(g_cpww[wk].ncf - 1) & 7] != pr + 1) g_cpww[wk].cf[g_cpww[wk].ncf++ & 7] = pr + 1;
          g_cpww[wk].copies++; }   // (the replay records frame pr + 1)
    return n <= cps_max() ? 2 : 1;
}
// cpw_copy's 2: the buffer copied into the arena as it is now, with no stamp. A later bind in the same chunk takes that copy again unless the replay wrote guest memory on the
// CPU since (mem_view: uniform buffer updates, small copies and fills, which the commands order before the later draw) or waited for an NVN event or sync (mtl_queue_waited:
// the game may write what the draws after the wait read before it signals). The game's other writes in between are not looked for: its draws read the bytes of its
// submission, and the first bind's copy is the one nearer to it. Pending GPU writes over the range were bound on the GPU before this (sb_fwd)
typedef struct { uint64_t a, n, seq, rgen; VkBuffer b; VkDeviceSize off; } sbs_ent;
static sbs_ent g_sbs[2048]; static uint64_t g_cps_reuse;
static int sbs_copy(uint64_t a, size_t n, VkBuffer *b, VkDeviceSize *off) {
    sbs_ent *e = &g_sbs[(unsigned)((a >> 4) ^ (a >> 17) ^ (uint64_t)n * 0x9e37u) & 2047];
    if (C && e->a == a && e->n == n && e->seq == C->seq && e->rgen == g_rw_gen) { *b = e->b; *off = e->off; g_cps_reuse++; return 1; }
    size_t al = (n + 15) & ~(size_t)15; uint8_t *d = ar_alloc(al, b, off); if (!d) return 0;
    memcpy(d, (const void *)(uintptr_t)a, n); if (al > n) memset(d + n, 0, al - n);
    g_cps_bind++; g_cps_bytes += n;
    if (C) *e = (sbs_ent){a, n, C->seq, g_rw_gen, *b, *off};
    return 1;
}
static int gm_inplace_w(uint64_t addr, size_t n, int cs, VkBuffer *b, VkDeviceSize *off, VkDeviceSize *range) {
    if (!ip_w_on() || !gm_inplace(addr, n, b, off, range)) return 0;
    g_ip_binds--; g_ip_bytes -= n;   // (counted as written, not read)
    wb_t *w = wb_add(); if (!w) return 0;
    *w = (wb_t){0, (size_t)*off, n, 1, n, n, (uint8_t *)(uintptr_t)addr, NULL, cs}; w->ipb = *b; w->inpl = 1;
    if (sb_inpl_check() && nvn_dirty_tracked((const void *)(uintptr_t)addr, n)) { w->ipst = nvn_dirty_now(); nvn_dirty_protect((const void *)(uintptr_t)addr, n); }   // (gm_ip_done)
    if (sb_inpl_check()) sbw_wnote(addr, n, C->seq);
    if (cs) C->nfwd++; else C->nipw++;   // a draw's: read where it lies by a later dispatch (gfx_vk_draw.inc fwd_hit)
    C->ip_wr = 1; g_ip_wbinds++; g_ip_wbytes += n;
    return 1;
}
// A small buffer fill (nvnCommandBufferClearBuffer) over memory the GPU still writes in place (a storage buffer written in its placed pool, raw stores), recorded as a fill on
// the GPU in that pool, after a full barrier, instead of a fill on the CPU: the CPU's had to wait until the chunk holding the write completed (mem_view: the chunk submitted and
// waited for), which Ocarina of Time met once a frame in Kokiri Forest, about 10 ms of the replay thread's wall time a frame on a Galaxy Z Fold 8 with the GPU drained. Its
// entry is an in-place write-back as gm_inplace_w makes (CPU reads of the range wait for the chunk, later dispatches read it in the pool, and its pages count as written when the
// chunk completes). Only when every pending write over the range lands in place: one that lands from a copy afterwards (an arena write-back, a queued copy) would land over the
// GPU's fill, so the CPU waits for it and fills, as before. DM_VK_FILL_GPU=0 (env.txt): every small fill on the CPU, as before
static int fill_target(uintptr_t lo, uintptr_t hi, VkBuffer *b, VkDeviceSize *o);   // gfx_vk.c
static int fill_gpu_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_FILL_GPU"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_FILL_GPU=0: small buffer fills are made on the CPU"); } return v; }
static uint64_t g_fill_gpu, g_fill_arena;   // fills made on the GPU in place / in a write-back's arena copy
static int gm_fill_gpu(uint64_t dst, uint64_t n, uint32_t value) {
    if (!fill_gpu_on() || !n || ((dst | n) & 3) || vk_safe() || !cur()) return 0;
    VkBuffer b; VkDeviceSize off, rng;
    int k = fill_target((uintptr_t)dst, (uintptr_t)(dst + n), &b, &off);
    if (!k) return 0;   // nothing pending over it (the CPU fill waits for nothing), or a write the fill can't follow on the GPU
    if (k == 1) {   // in the write-back's arena copy, which lands it with the rest: the write-back already makes CPU reads of the range wait and later dispatches read the copy
        if (off & 3) return 0;
        VkCommandBuffer c = cb(); if (!c) return 0;   // (outside the pass; a run of dispatches closed)
        cb_barrier(); vkCmdFillBuffer(c, b, off, n, value); cb_barrier();
        g_fill_arena++; return 1; }
    if (!gm_on()) return 0;
    pthread_mutex_lock(&g_gm_mu); int placed = gm_seg_at((uintptr_t)dst) >= 0; pthread_mutex_unlock(&g_gm_mu);
    if (!placed) return 0;   // (a chunk's raw stores reach only placed memory: none is placed for the fill)
    if (!gm_inplace_al(dst, n, 4, &b, &off, &rng)) return 0;
    VkCommandBuffer c = cb(); if (!c) return 0;
    wb_t *w = wb_add(); if (!w) return 0;
    *w = (wb_t){0, (size_t)off, n, 1, n, n, (uint8_t *)(uintptr_t)dst, NULL, 1}; w->ipb = b; w->inpl = 1; C->nfwd++; C->ip_wr = 1;
    cb_barrier(); vkCmdFillBuffer(c, b, off, n, value); cb_barrier();
    g_fill_gpu++; return 1;
}
// The completion thread, for chunk c's write-back i written in place: its pages prepared, once per range in the chunk. Preparing costs a walk of every tracked range
// (nvn_dirty.c prep_write: thousands in Ocarina of Time, 98% of the completion thread on the Fold), and a buffer many draws write gets an entry for each
static _Atomic uint64_t g_ip_prep, g_ip_prep_dup;
// DM_VK_SB_INPLACE_CHECK: an in-place write whose pages the CPU wrote between its bind and its chunk's completion: the GPU's bytes may have landed over the CPU's newer
// ones (or the CPU's after the GPU's). Counted per address (the first 96), the first of each logged
static struct { uint64_t a, n, hits; const char *key; } g_ipww[96]; static int g_ipww_n; static _Atomic uint64_t g_ipww_all; static pthread_mutex_t g_ipww_mu = PTHREAD_MUTEX_INITIALIZER;
static void gm_ip_done(const chunk *c, int i) {
    const wb_t *w = &c->wb[i];
    for (int k = 0; k < i; k++) if (c->wb[k].inpl && c->wb[k].dst == w->dst && c->wb[k].row_bytes >= w->row_bytes) { atomic_fetch_add(&g_ip_prep_dup, 1); return; }
    if (w->ipst && nvn_dirty_cpu_since(NULL, w->dst, w->row_bytes, w->ipst)) {
        atomic_fetch_add(&g_ipww_all, 1); uint64_t a = (uint64_t)(uintptr_t)w->dst; int first = 0;
        pthread_mutex_lock(&g_ipww_mu); int k = 0; while (k < g_ipww_n && g_ipww[k].a != a) k++;
        if (k == g_ipww_n && k < 96) { g_ipww[k].a = a; g_ipww[k].n = w->row_bytes; g_ipww[k].hits = 0; g_ipww_n++; first = 1; }
        if (k < g_ipww_n) g_ipww[k].hits++;
        pthread_mutex_unlock(&g_ipww_mu);
        if (first) LOG("[RED] [vk] DM_VK_SB_INPLACE_CHECK: the CPU wrote the storage buffer at %#llx (%llu bytes) while chunk %llu, which writes it in place, was in flight (presents %llu)",
                       (unsigned long long)a, (unsigned long long)w->row_bytes, (unsigned long long)c->seq, (unsigned long long)atomic_load(&g_presents));
    }
    if (cpw_on()) nvn_dirty_gpu_writes(1);   // the GPU's write: its pages stay protected, so the CPU's next write still faults (cpw_copy)
    dm_guest_write_prepare(w->dst, w->row_bytes); atomic_fetch_add(&g_ip_prep, 1);
    nvn_dirty_gpu_writes(0);
}
// DM_VK_RAW_GMEM_WSYNC=1 (env.txt; a diagnostic): a raw load may read any placed page, at the GPU's time, so the replay's write to a placed page waits for every chunk still to
// run that bound the raw pool table, not only for those that read its pages in place (the timing hazard the reference entry lists as open)
static int gm_wsync(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_RAW_GMEM_WSYNC"); v = e && *e == '1'; if (v) LOG("[vk] DM_VK_RAW_GMEM_WSYNC=1: the replay's writes to placed pages wait for chunks that bound the raw pool table"); } return v; }
static uint64_t g_gm_wsyncs;   // writes that waited for a chunk that bound the table (g_gm_rd_seq: its last, gm_bind)
// The replay is about to write guest memory [lo, hi) on the CPU (mem_view): a chunk still to run that reads those pages in place runs first
static void gm_ip_write(uintptr_t lo, uintptr_t hi) {
    int ws = gm_wsync() && g_gm_rd_seq;
    if ((!g_ip_any && !ws) || hi <= lo) return;
    uint64_t need = 0;
    pthread_mutex_lock(&g_gm_mu);
    int a = 0, z = g_ngm; while (a < z) { int m = (a + z) / 2; if (g_gm[m].hi <= lo) a = m + 1; else z = m; }   // the first piece ending past lo
    if (ws && a < g_ngm && g_gm[a].lo < hi && g_gm_rd_seq > need) { need = g_gm_rd_seq; g_gm_wsyncs++; }
    for (int i = a; i < g_ngm && g_gm[i].lo < hi; i++) {
        const gm_seg *s = &g_gm[i]; if (!s->rd) continue;
        uintptr_t x = lo > s->lo ? lo : s->lo, y = hi < s->hi ? hi : s->hi;
        for (size_t p = (x - s->lo) >> 12, e = (y - 1 - s->lo) >> 12; p <= e; p++) if (s->rd[p] > need) need = s->rd[p];
    }
    pthread_mutex_unlock(&g_gm_mu);
    if (!need) { g_ip_wnone++; return; }
    pthread_mutex_lock(&g_cmu); uint64_t done = g_seq_done; pthread_mutex_unlock(&g_cmu);
    if (need <= done) { g_ip_wfree++; return; }
    if (C && need >= C->seq) { g_ip_wcur++; submit_wait(); }
    else { g_ip_wfly++; seq_wait(need); }
}
static void gm_ip_stat(void) {
    if (!g_ip_binds && !g_ip_wbinds && !g_ip_span && !g_ip_unal && !g_gm_wsyncs && !g_fill_gpu && !g_fill_arena && !g_ub_inpl && !g_cpw_ent) return;
    LOG("[vk] storage buffers bound in their placed pools: %llu read-only bindings (%llu MB read in place), %llu written ones (%llu MB), not in place %llu crossing two pieces, %llu at an offset not a multiple of %llu; "
        "the replay's CPU writes over pages read in place: %llu waited for the chunk being recorded, %llu for one in flight, %llu after it had run, %llu over none; written ranges prepared %llu, "
        "again in their chunk (skipped) %llu; writes over placed pages after a table binding (DM_VK_RAW_GMEM_WSYNC) %llu; small fills made on the GPU after pending writes: in place %llu, in a write-back's arena copy %llu (DM_VK_FILL_GPU); uniform buffers bound in place %llu, copied as on a page the replay wrote lately %llu, as written by the game %llu times, still young %llu (%llu tracked) (DM_VK_UB_INPLACE); DM_VK_UB_INPLACE_CHECK: %llu compared at their chunk's end, %llu changed, %llu in no pool by then (cumulative; gfx_vk_gmem_inplace.inc)",
        (unsigned long long)g_ip_binds, (unsigned long long)(g_ip_bytes >> 20), (unsigned long long)g_ip_wbinds, (unsigned long long)(g_ip_wbytes >> 20), (unsigned long long)g_ip_span, (unsigned long long)g_ip_unal,
        (unsigned long long)g_vk.props.limits.minStorageBufferOffsetAlignment, (unsigned long long)g_ip_wcur, (unsigned long long)g_ip_wfly, (unsigned long long)g_ip_wfree, (unsigned long long)g_ip_wnone,
        (unsigned long long)atomic_load(&g_ip_prep), (unsigned long long)atomic_load(&g_ip_prep_dup), (unsigned long long)g_gm_wsyncs, (unsigned long long)g_fill_gpu, (unsigned long long)g_fill_arena, (unsigned long long)g_ub_inpl, (unsigned long long)g_ub_inpl_mvw, (unsigned long long)g_ubs_st[1], (unsigned long long)g_ubs_st[2], (unsigned long long)g_ubs_st[0],
        (unsigned long long)atomic_load(&g_ubk_n), (unsigned long long)atomic_load(&g_ubk_diff), (unsigned long long)atomic_load(&g_ubk_gone));
    if (g_cpw_ent) LOG("[vk] read-only storage buffers the CPU writes (DM_VK_SB_CPU): %llu looked at, %llu CPU writes seen (%llu before a chunk reading the buffer had completed), %llu bindings copied instead of read in place, %llu left in place for size, %llu stamps (to 16 KB %llu, 64 KB %llu, 256 KB %llu, 1 MiB %llu; %llu pages); GPU writes stamped with their pages left protected %llu",
        (unsigned long long)g_cpw_ent, (unsigned long long)g_cpw_cpu, (unsigned long long)g_cpw_race, (unsigned long long)g_cpw_copy, (unsigned long long)g_cpw_big, (unsigned long long)g_cpw_stamps, (unsigned long long)g_cpw_stsz[0], (unsigned long long)g_cpw_stsz[1], (unsigned long long)g_cpw_stsz[2], (unsigned long long)g_cpw_stsz[3], (unsigned long long)g_cpw_stpg, (unsigned long long)nvn_dirty_gpu_marks());
    if (g_cps_set || g_cps_bind) LOG("[vk] small read-only storage buffers the CPU writes (DM_VK_SB_CPU_SMALL): %llu made copies after a write after their readers, %llu copies made unstamped (%llu MB), %llu bindings took their chunk's copy again",
        (unsigned long long)g_cps_set, (unsigned long long)g_cps_bind, (unsigned long long)(g_cps_bytes >> 20), (unsigned long long)g_cps_reuse);
    if (sb_inpl_check()) { char t[1600]; size_t o = 0; pthread_mutex_lock(&g_sbk_mu);
        for (int i = 0; i < g_sbk_nat && o + 120 < sizeof t; i++) o += (size_t)snprintf(t + o, sizeof t - o, "%s%#llx+%llu %s cpu %llu gpu %llu", i ? "; " : "", (unsigned long long)g_sbk_at[i].a, (unsigned long long)g_sbk_at[i].n,
                                                                         g_sbk_at[i].key ? g_sbk_at[i].key : "?", (unsigned long long)g_sbk_at[i].cpu, (unsigned long long)g_sbk_at[i].gpu);
        pthread_mutex_unlock(&g_sbk_mu); t[o] = 0;
        int sn = atomic_load(&g_sbw_n); if (sn > 64) sn = 64;
        for (int i = atomic_load(&g_sbw_shown); i < sn; i++) { uintptr_t wa = atomic_load(&g_sbw[i].a); if (!wa) break; char pc[96], lr[96]; sbw_name(g_sbw[i].pc, pc, sizeof pc); sbw_name(g_sbw[i].lr, lr, sizeof lr);
            int k = 0; while (k < g_sbk_nat && !(wa >= g_sbk_at[k].a && wa < g_sbk_at[k].a + g_sbk_at[k].n)) k++;
            LOG("[vk] DM_VK_SB_INPLACE_CHECK: write #%d to a watched buffer: %#llx (byte %#llx of the one at %#llx) from %s, called from %s", i + 1, (unsigned long long)wa,
                k < g_sbk_nat ? (unsigned long long)(wa - g_sbk_at[k].a) : 0ull, k < g_sbk_nat ? (unsigned long long)g_sbk_at[k].a : 0ull, pc, lr);
            atomic_store(&g_sbw_shown, i + 1); }
        { char t[4000]; size_t o = 0; pthread_mutex_lock(&g_ipww_mu);
          for (int k = 0; k < g_ipww_n && o + 60 < sizeof t; k++) o += (size_t)snprintf(t + o, sizeof t - o, "%s%#llx+%llu: %llu", k ? "; " : "", (unsigned long long)g_ipww[k].a, (unsigned long long)g_ipww[k].n, (unsigned long long)g_ipww[k].hits);
          pthread_mutex_unlock(&g_ipww_mu); t[o] = 0;
          LOG("[vk] DM_VK_SB_INPLACE_CHECK: in-place writes whose pages the CPU wrote while their chunk was in flight: %llu (cumulative): %s", (unsigned long long)atomic_load(&g_ipww_all), t); }
        { int nw = atomic_load(&g_cpww_n); if (nw > 8) nw = 8;
          for (int k = 0; k < nw; k++) LOG("[vk] DM_VK_SB_INPLACE_CHECK: copies of the CPU-written buffer at %#llx (%llu bytes): %llu, the last write before each by frames past the replay's: <=0 %llu, 1 %llu, 2 %llu, 3+ %llu; "
              "CPU writes after the last chunk writing it in place completed %llu, while it ran %llu, before it was submitted %llu (chunks ahead of the completed one: 1 %llu, 2-3 %llu, 4-8 %llu, 9+ %llu)",
              (unsigned long long)atomic_load(&g_cpww[k].a), (unsigned long long)atomic_load(&g_cpww[k].n), (unsigned long long)g_cpww[k].copies, (unsigned long long)g_cpww[k].d[0], (unsigned long long)g_cpww[k].d[1], (unsigned long long)g_cpww[k].d[2], (unsigned long long)g_cpww[k].d[3],
              (unsigned long long)atomic_load(&g_cpww[k].fl), (unsigned long long)atomic_load(&g_cpww[k].run), (unsigned long long)atomic_load(&g_cpww[k].open),
              (unsigned long long)atomic_load(&g_cpww[k].gap[0]), (unsigned long long)atomic_load(&g_cpww[k].gap[1]), (unsigned long long)atomic_load(&g_cpww[k].gap[2]), (unsigned long long)atomic_load(&g_cpww[k].gap[3])); }
        LOG("[vk] DM_VK_SB_INPLACE_CHECK: %llu storage buffers read in place compared when their chunk completed, %llu changed since the bind, %llu of them by the CPU (cumulative): %s",
            (unsigned long long)atomic_load(&g_sbk_n), (unsigned long long)atomic_load(&g_sbk_diff), (unsigned long long)atomic_load(&g_sbk_cpu), t); }
}
