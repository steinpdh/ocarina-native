// The command recorder: the replay's vkCmd* calls made on a thread of their own (included by gfx_vk.c before the rest of the replay, which then calls the rec_ wrappers
// below through the macros at the end of this file; front_android.c, another file, calls the driver directly).
// Why: the replay is one thread, and the Adreno driver's command recording was about a fifth of it. Breath of the Wild on a OnePlus Pad 3 (about 3,600 draws a frame, the
// replay 30.5 ms of CPU a frame): vkCmdDrawIndexed 9.9% of the replay thread, vkCmdBindDescriptorSets 8.2%, vkCmdBeginRenderPass 1.4%, and the binds, copies and dynamic
// state besides (simpleperf). Each wrapper copies its call's arguments, arrays and structures included, into a ring, and the recorder thread makes the calls in order on
// the same command buffers; it also ends each command buffer and submits it (rec_submit), so the replay never waits for it but once a frame, at the present (rec_drain).
// The idea is nx2android's (784c9d4, DM_VK_MT_REPLAY), written anew here. Measured there (with descriptor set reuse and 512 draws a chunk): the replay's CPU 30.7 → 24.2 ms
// a frame at 20 fps, and with DM_FPS_TARGET=30 a steady 30.0 fps (frame p95 38.4-38.9 ms, the replay 17.3-17.5 ms, NVN submit+present p95 28.3 ms) where without it the game
// ran at 29.2-29.6 (frame p95 41-44 ms). The recorder thread joins the frame's performance hint session (hint_note) with the threads it records for.
// Why it is safe:
//   - one producer: every vkCmd* of the replay is made under g_bk (the replay, and the CPU-side operations that record into the current chunk, take it), so the records of
//     one command buffer reach the ring in the order the replay made them, and the recorder makes them in that order
//   - vkEndCommandBuffer waits until the recorder has made every call before it (rec_drain), so a command buffer is whole before chunk_submit hands it to the queue, and the
//     completion thread's vkResetCommandPool (after the chunk's fence) never meets a recording in progress. Only the recorder touches a command buffer while the recorder is on
//   - what a call reads through its pointers is copied at the call; handles stay valid until the chunk completes (dead_add), long after the call is made. A descriptor set is
//     written before its bind is queued, and never again in that recording: by the recorder too, as a record ahead of the bind's (R_UPDDS, below), or on the replay
//     thread with DM_VK_REC_DESC=0
//   - a call with a pNext chain this file cannot copy is made directly, after a drain
// DM_VK_RECORDER=1 (env.txt, or a game's android_defaults.txt): on. Off by default (the calls are made on the replay thread, as before) until more games and devices have run it
#include <sched.h>
enum { RQ_SIZE = 8u << 20 };   // about 25,000 records a frame of 30 to 200 bytes: several frames' worth
enum { R_BEGINQ = 1, R_BEGINRP, R_BINDDS, R_BINDIB, R_BINDP, R_BINDVB, R_BLIT, R_CLRATT, R_CLRCOL, R_CLRDS, R_CPB2I, R_CPI, R_CPI2B, R_DISPATCH, R_DRAW, R_DRAWIDX, R_ENDQ, R_ENDRP,
       R_BARRIER, R_PUSH, R_RESETQ, R_RESOLVE, R_BLENDC, R_DBIAS, R_SCISSOR, R_SCMASK, R_SREF, R_SWMASK, R_VIEWPORT, R_TS, R_BEGINCB, R_ENDCB, R_SUBMIT, R_WRAP, R_CPB, R_UPDDS, R_DRAWMESH, R_DISPIND, R_DRAWIDXIND, R_FILLB, R_SETVI, R_BINDPW, R_SETEV, R_RESETEV, R_WAITEV, R_DISPBASE };
typedef struct { uint32_t fn, n; VkCommandBuffer cb; } rq_hdr;   // n: the record's bytes, header included, a multiple of 16
static uint8_t *g_rq;
static _Atomic uint64_t g_rq_w, g_rq_r;   // bytes written / made since the start (the ring offset is the count modulo RQ_SIZE)
static _Atomic int g_rq_csleep, g_rq_pwait;   // the recorder waits for records / the replay waits for room or for the ring to empty
static pthread_mutex_t g_rq_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_rq_cdata = PTHREAD_COND_INITIALIZER, g_rq_cspace = PTHREAD_COND_INITIALIZER;
static VkResult g_rq_end;   // the last vkEndCommandBuffer's result (the recorder's, read after rec_drain)
static uint64_t g_rq_records, g_rq_drains, g_rq_direct; static _Atomic uint64_t g_rq_waits_ns;   // records queued, drains, calls made directly (pNext); the replay's time waiting for the recorder
static void *rq_thread(void *arg);
static void hint_note(void);   // gfx_vk.c: the recorder is in the frame's performance hint session, with the threads it records for
static void gpu_fault_log(VkResult r);   // gfx_vk.c: what VK_EXT_device_fault says of a lost device, once
static VkResult submit_or_fence(VkCommandBuffer cb, VkFence f, const char *who, uint64_t *ts);   // gfx_vk.c: a submission whose fence reaches the queue even when its work is refused
// DM_VK_REC_LATE=1 (env.txt; off by default): the recorder makes a chunk's calls once the replay has queued all of them, up to its submission, instead of as they come. For
// filming the screen with one of Qualcomm's drivers after 512.800. With 512.891.17 on the Adreno 830, a picture now and then has a bright band of garbage over the 3D picture's
// first rows, but only while another program's work interrupts the game's on the GPU, as a screen recording's does (32 of about 1,800 pictures at 106 interruptions a
// second in Ocarina of Time's Hyrule Field; none of about 3,900 without the recording; 2026-12-24). Late it is rare (2 of about 7,700 filmed). Not the default: unlocked, 23 %
// of the pictures then stood on the screen for another time than the rest, against 11 %. What in the driver minds is open
static int rec_late(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_REC_LATE"); v = e && *e == '1'; if (v) LOG("[vk] DM_VK_REC_LATE=1: the recorder makes a chunk's calls once all of them are queued"); }
    return v;
}
static _Atomic uint64_t g_rq_lim;   // with it: the recorder goes this far (a count as g_rq_w's)
static uint64_t rq_end(void) { return rec_late() ? atomic_load(&g_rq_lim) : atomic_load(&g_rq_w); }
static int rec_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_RECORDER"); v = e && *e == '1';
        if (v) { rec_late(); g_rq = malloc(RQ_SIZE); pthread_t t; if (!g_rq || pthread_create(&t, NULL, rq_thread, NULL)) { free(g_rq); g_rq = NULL; v = 0; LOG("[RED] [vk] DM_VK_RECORDER=1: the recorder thread could not start"); }
                 else { pthread_detach(t); LOG("[vk] DM_VK_RECORDER=1: the vkCmd* calls are made on a recorder thread"); } } }
    return v;
}
static int rec_time_on(void);   // DM_VK_REC_TIME (below)
static _Atomic uint64_t g_rq_sig_ns;   // with DM_VK_REC_TIME: when the replay last signalled the sleeping recorder
static uint64_t g_rqw_h[5], g_rqw_ns, g_rqs_h[5], g_rqs_ns;   // the recorder's wakes after a signal and the submissions' lags (queued to made): < 0.1, 0.3, 1, 3 ms, more; their sums
static int rq_bin(uint64_t ns) { return ns < 100000 ? 0 : ns < 300000 ? 1 : ns < 1000000 ? 2 : ns < 3000000 ? 3 : 4; }
static uint64_t g_rq_wakes; static _Atomic uint64_t g_rq_sleeps;   // the replay's wakes of the recorder; the recorder's sleeps (the stats line)
static void rq_wake_c(void) { if (atomic_load(&g_rq_csleep)) { g_rq_wakes++; if (rec_time_on()) atomic_store(&g_rq_sig_ns, clock_gettime_nsec_np(CLOCK_MONOTONIC)); pthread_mutex_lock(&g_rq_mu); pthread_cond_signal(&g_rq_cdata); pthread_mutex_unlock(&g_rq_mu); } }
// The recorder's yields before it sleeps when the ring is empty. Each record found while yielding starts them again, so with records coming every few dozen microseconds it
// polled for the whole frame: sched_yield was 16 % of its CPU time with Ocarina of Time at Lake Hylia, 37 % with a slower replay (dm/android/sprof.c). Without the yields
// (the replay wakes it for a batch, RQ_BATCH, or a submission) it slept 2.6 times as often and the replay waited for it a third longer (0.06 ms a frame), for no
// measurable change: 26.66 and 26.8 fps, 10.8 and 11.3 W, against 26.7 and 26.8 fps, 11.9 and 10.5 W with them (Lake Hylia, the Odin 3, two runs each, 2026-12-03).
// DM_VK_REC_SPIN=<n> (env.txt): n yields (16 by default)
static int rq_spin(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_REC_SPIN"); v = e && *e ? atoi(e) : 16; if (v < 0) v = 0; if (e && *e) LOG("[vk] DM_VK_REC_SPIN=%d: the recorder yields that many times before it sleeps", v); } return v; }
static void rq_wait_until(uint64_t r_at_least) {   // the replay: until the recorder has made the records up to that count
    if (atomic_load(&g_rq_r) >= r_at_least) return;
    if (rec_late() && atomic_load(&g_rq_lim) < atomic_load(&g_rq_w)) { atomic_store(&g_rq_lim, atomic_load(&g_rq_w)); rq_wake_c(); }   // all that is queued, whole chunk or not
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    for (int i = 0; i < 200 && atomic_load(&g_rq_r) < r_at_least; i++) sched_yield();   // the recorder is usually a few records behind
    if (atomic_load(&g_rq_r) < r_at_least) {
        pthread_mutex_lock(&g_rq_mu); atomic_store(&g_rq_pwait, 1);
        while (atomic_load(&g_rq_r) < r_at_least) { if (atomic_load(&g_rq_csleep)) pthread_cond_signal(&g_rq_cdata); pthread_cond_wait(&g_rq_cspace, &g_rq_mu); }   // g_rq_mu held: signalled directly
        atomic_store(&g_rq_pwait, 0); pthread_mutex_unlock(&g_rq_mu); }
    atomic_fetch_add(&g_rq_waits_ns, clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0);
}
static void rec_drain(void) { if (g_rq) { g_rq_drains++; rq_wake_c(); rq_wait_until(atomic_load(&g_rq_w)); } }
// room for a record of n bytes (header included) → where to write it; rq_push publishes it
static uint8_t *rq_take(uint32_t fn, VkCommandBuffer cb, size_t n) {
    n = (n + 15) & ~(size_t)15;   // a multiple of the header's 16 bytes: what is left before the ring's end always holds a wrap record's header
    uint64_t w = atomic_load(&g_rq_w); size_t at = (size_t)(w % RQ_SIZE);
    if (at + n > RQ_SIZE) {   // the rest of the ring is a wrap record (at least 16 bytes: records are multiples of 16)
        rq_wait_until(w + (RQ_SIZE - at) + n > RQ_SIZE ? w + (RQ_SIZE - at) + n - RQ_SIZE : 0);
        rq_hdr *h = (rq_hdr *)(void *)(g_rq + at); h->fn = R_WRAP; h->n = (uint32_t)(RQ_SIZE - at); w += RQ_SIZE - at; atomic_store(&g_rq_w, w); at = 0; }
    rq_wait_until(w + n > RQ_SIZE ? w + n - RQ_SIZE : 0);
    rq_hdr *h = (rq_hdr *)(void *)(g_rq + at); h->fn = fn; h->n = (uint32_t)n; h->cb = cb;
    return g_rq + at;
}
// published; the recorder woken (when asleep) once RQ_BATCH bytes wait or at a submission: a wake per call cost a futex call each, and the recorder idling between them spun
enum { RQ_BATCH = 64u << 10 };
static void rq_push(const uint8_t *rec) {
    const rq_hdr *h = (const rq_hdr *)(const void *)rec; g_rq_records++;
    uint64_t w = atomic_load(&g_rq_w) + h->n; atomic_store(&g_rq_w, w);
    if (rec_late()) { if (h->fn == R_SUBMIT || h->fn == R_ENDCB || w - atomic_load(&g_rq_r) >= RQ_SIZE / 2) { atomic_store(&g_rq_lim, w); rq_wake_c(); } return; }   // (half the ring full: no waiting for the submission)
    if (h->fn == R_SUBMIT || h->fn == R_ENDCB || w - atomic_load(&g_rq_r) >= RQ_BATCH) rq_wake_c();
}
#define RQ_ARR(dst, p, cnt) do { if (cnt) memcpy(dst, p, (size_t)(cnt) * sizeof *(p)); dst += (size_t)(cnt) * sizeof *(p); } while (0)   // an array into the record, dst advanced
#define RQ_GET(src, T, cnt) ((const T *)(const void *)((src += (size_t)(cnt) * sizeof(T)) - (size_t)(cnt) * sizeof(T)))   // an array out of it, src advanced

// ---- The wrappers: with the recorder off, the driver directly ----
typedef struct { VkQueryPool p; uint32_t q; VkQueryControlFlags f; } a_beginq;
static void rec_vkCmdBeginQuery(VkCommandBuffer cb, VkQueryPool p, uint32_t q, VkQueryControlFlags f) {
    if (!rec_on()) { vkCmdBeginQuery(cb, p, q, f); return; }
    uint8_t *r = rq_take(R_BEGINQ, cb, sizeof(rq_hdr) + sizeof(a_beginq)); *(a_beginq *)(void *)(r + sizeof(rq_hdr)) = (a_beginq){p, q, f}; rq_push(r);
}
typedef struct { VkRenderPassBeginInfo bi; VkSubpassContents c; } a_beginrp;
static void rec_vkCmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo *bi, VkSubpassContents c) {
    if (!rec_on() || bi->pNext) { if (g_rq) { rec_drain(); g_rq_direct++; } vkCmdBeginRenderPass(cb, bi, c); return; }
    uint8_t *r = rq_take(R_BEGINRP, cb, sizeof(rq_hdr) + sizeof(a_beginrp) + bi->clearValueCount * sizeof(VkClearValue)), *d = r + sizeof(rq_hdr) + sizeof(a_beginrp);
    *(a_beginrp *)(void *)(r + sizeof(rq_hdr)) = (a_beginrp){*bi, c}; RQ_ARR(d, bi->pClearValues, bi->clearValueCount); rq_push(r);
}
typedef struct { VkPipelineBindPoint bp; VkPipelineLayout l; uint32_t first, n, ndyn; } a_bindds;
static void rec_vkCmdBindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout l, uint32_t first, uint32_t n, const VkDescriptorSet *s, uint32_t ndyn, const uint32_t *dyn) {
    if (!rec_on()) { vkCmdBindDescriptorSets(cb, bp, l, first, n, s, ndyn, dyn); return; }
    uint8_t *r = rq_take(R_BINDDS, cb, sizeof(rq_hdr) + sizeof(a_bindds) + n * sizeof *s + ndyn * sizeof *dyn), *d = r + sizeof(rq_hdr) + sizeof(a_bindds);
    *(a_bindds *)(void *)(r + sizeof(rq_hdr)) = (a_bindds){bp, l, first, n, ndyn}; RQ_ARR(d, s, n); RQ_ARR(d, dyn, ndyn); rq_push(r);
}
typedef struct { VkBuffer b; VkDeviceSize o; VkIndexType t; } a_bindib;
static void rec_vkCmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkIndexType t) {
    if (!rec_on()) { vkCmdBindIndexBuffer(cb, b, o, t); return; }
    uint8_t *r = rq_take(R_BINDIB, cb, sizeof(rq_hdr) + sizeof(a_bindib)); *(a_bindib *)(void *)(r + sizeof(rq_hdr)) = (a_bindib){b, o, t}; rq_push(r);
}
// A graphics pipeline still building on a builder (gfx_vk_draw.inc pipe_get's needed builds): the recorder waits for it at this record and binds it (apw_rec_wait). Its
// build failed: the graphics draws up to the next pipeline bind are left out (g_rq_nodraw), as the replay leaves out a draw whose pipeline failed. Only with the recorder on
static VkPipeline apw_rec_wait(void *w);   // gfx_vk_draw.inc
static int g_rq_nodraw;   // the recorder's: the last graphics pipeline bind's build failed
static uint64_t g_rq_nodraws;   // draws the recorder left out for it
typedef struct { void *w; } a_bindpw;
static void rec_bind_need(VkCommandBuffer cb, void *w) {
    uint8_t *r = rq_take(R_BINDPW, cb, sizeof(rq_hdr) + sizeof(a_bindpw)); *(a_bindpw *)(void *)(r + sizeof(rq_hdr)) = (a_bindpw){w}; rq_push(r);
}
typedef struct { VkPipelineBindPoint bp; VkPipeline p; } a_bindp;
static void rec_vkCmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    if (!rec_on()) { vkCmdBindPipeline(cb, bp, p); return; }
    uint8_t *r = rq_take(R_BINDP, cb, sizeof(rq_hdr) + sizeof(a_bindp)); *(a_bindp *)(void *)(r + sizeof(rq_hdr)) = (a_bindp){bp, p}; rq_push(r);
}
typedef struct { uint32_t first, n; } a_bindvb;
static void rec_vkCmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkBuffer *b, const VkDeviceSize *o) {
    if (!rec_on()) { vkCmdBindVertexBuffers(cb, first, n, b, o); return; }
    uint8_t *r = rq_take(R_BINDVB, cb, sizeof(rq_hdr) + sizeof(a_bindvb) + n * (sizeof *b + sizeof *o)), *d = r + sizeof(rq_hdr) + sizeof(a_bindvb);
    *(a_bindvb *)(void *)(r + sizeof(rq_hdr)) = (a_bindvb){first, n}; RQ_ARR(d, b, n); RQ_ARR(d, o, n); rq_push(r);
}
typedef struct { uint32_t nb, na; } a_setvi;
static void rec_set_vin(VkCommandBuffer cb, uint32_t nb, const VkVertexInputBindingDescription2EXT *b, uint32_t na, const VkVertexInputAttributeDescription2EXT *a) {   // vkCmdSetVertexInputEXT (gfx_vk.c g_set_vin)
    if (!rec_on()) { g_set_vin(cb, nb, b, na, a); return; }
    uint8_t *r = rq_take(R_SETVI, cb, sizeof(rq_hdr) + sizeof(a_setvi) + nb * sizeof *b + na * sizeof *a), *d = r + sizeof(rq_hdr) + sizeof(a_setvi);
    *(a_setvi *)(void *)(r + sizeof(rq_hdr)) = (a_setvi){nb, na}; RQ_ARR(d, b, nb); RQ_ARR(d, a, na); rq_push(r);
}
typedef struct { VkImage s; VkImageLayout sl; VkImage d; VkImageLayout dl; uint32_t n; VkFilter f; } a_blit;
static void rec_vkCmdBlitImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage dimg, VkImageLayout dl, uint32_t n, const VkImageBlit *rg, VkFilter f) {
    if (!rec_on()) { vkCmdBlitImage(cb, s, sl, dimg, dl, n, rg, f); return; }
    uint8_t *r = rq_take(R_BLIT, cb, sizeof(rq_hdr) + sizeof(a_blit) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_blit);
    *(a_blit *)(void *)(r + sizeof(rq_hdr)) = (a_blit){s, sl, dimg, dl, n, f}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { uint32_t na, nr; } a_clratt;
static void rec_vkCmdClearAttachments(VkCommandBuffer cb, uint32_t na, const VkClearAttachment *a, uint32_t nr, const VkClearRect *rc) {
    if (!rec_on()) { vkCmdClearAttachments(cb, na, a, nr, rc); return; }
    uint8_t *r = rq_take(R_CLRATT, cb, sizeof(rq_hdr) + sizeof(a_clratt) + na * sizeof *a + nr * sizeof *rc), *d = r + sizeof(rq_hdr) + sizeof(a_clratt);
    *(a_clratt *)(void *)(r + sizeof(rq_hdr)) = (a_clratt){na, nr}; RQ_ARR(d, a, na); RQ_ARR(d, rc, nr); rq_push(r);
}
typedef struct { VkImage i; VkImageLayout l; VkClearColorValue v; uint32_t n; } a_clrcol;
static void rec_vkCmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue *v, uint32_t n, const VkImageSubresourceRange *rg) {
    if (!rec_on()) { vkCmdClearColorImage(cb, i, l, v, n, rg); return; }
    uint8_t *r = rq_take(R_CLRCOL, cb, sizeof(rq_hdr) + sizeof(a_clrcol) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_clrcol);
    *(a_clrcol *)(void *)(r + sizeof(rq_hdr)) = (a_clrcol){i, l, *v, n}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { VkImage i; VkImageLayout l; VkClearDepthStencilValue v; uint32_t n; } a_clrds;
static void rec_vkCmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue *v, uint32_t n, const VkImageSubresourceRange *rg) {
    if (!rec_on()) { vkCmdClearDepthStencilImage(cb, i, l, v, n, rg); return; }
    uint8_t *r = rq_take(R_CLRDS, cb, sizeof(rq_hdr) + sizeof(a_clrds) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_clrds);
    *(a_clrds *)(void *)(r + sizeof(rq_hdr)) = (a_clrds){i, l, *v, n}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { VkBuffer s, d; uint32_t n; } a_cpb;
static void rec_vkCmdCopyBuffer(VkCommandBuffer cb, VkBuffer sb, VkBuffer db, uint32_t n, const VkBufferCopy *rg) {
    if (!rec_on()) { vkCmdCopyBuffer(cb, sb, db, n, rg); return; }
    uint8_t *r = rq_take(R_CPB, cb, sizeof(rq_hdr) + sizeof(a_cpb) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_cpb);
    *(a_cpb *)(void *)(r + sizeof(rq_hdr)) = (a_cpb){sb, db, n}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { VkBuffer b; VkImage i; VkImageLayout l; uint32_t n; } a_cpb2i;
static void rec_vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer b, VkImage i, VkImageLayout l, uint32_t n, const VkBufferImageCopy *rg) {
    if (!rec_on()) { vkCmdCopyBufferToImage(cb, b, i, l, n, rg); return; }
    uint8_t *r = rq_take(R_CPB2I, cb, sizeof(rq_hdr) + sizeof(a_cpb2i) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_cpb2i);
    *(a_cpb2i *)(void *)(r + sizeof(rq_hdr)) = (a_cpb2i){b, i, l, n}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { VkImage s; VkImageLayout sl; VkImage d; VkImageLayout dl; uint32_t n; } a_cpi;
static void rec_vkCmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage dimg, VkImageLayout dl, uint32_t n, const VkImageCopy *rg) {
    if (!rec_on()) { vkCmdCopyImage(cb, s, sl, dimg, dl, n, rg); return; }
    uint8_t *r = rq_take(R_CPI, cb, sizeof(rq_hdr) + sizeof(a_cpi) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_cpi);
    *(a_cpi *)(void *)(r + sizeof(rq_hdr)) = (a_cpi){s, sl, dimg, dl, n}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { VkImage i; VkImageLayout l; VkBuffer b; uint32_t n; } a_cpi2b;
static void rec_vkCmdCopyImageToBuffer(VkCommandBuffer cb, VkImage i, VkImageLayout l, VkBuffer b, uint32_t n, const VkBufferImageCopy *rg) {
    if (!rec_on()) { vkCmdCopyImageToBuffer(cb, i, l, b, n, rg); return; }
    uint8_t *r = rq_take(R_CPI2B, cb, sizeof(rq_hdr) + sizeof(a_cpi2b) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_cpi2b);
    *(a_cpi2b *)(void *)(r + sizeof(rq_hdr)) = (a_cpi2b){i, l, b, n}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { uint32_t x, y, z; } a_dispatch;
static void rec_vkCmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    if (!rec_on()) { vkCmdDispatch(cb, x, y, z); return; }
    uint8_t *r = rq_take(R_DISPATCH, cb, sizeof(rq_hdr) + sizeof(a_dispatch)); *(a_dispatch *)(void *)(r + sizeof(rq_hdr)) = (a_dispatch){x, y, z}; rq_push(r);
}
typedef struct { VkBuffer b; VkDeviceSize o, n; uint32_t v, pad; } a_fillb;   // a buffer fill on the GPU (gfx_vk_gmem_inplace.inc gm_fill_gpu)
static void rec_vkCmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize n, uint32_t v) {
    if (!rec_on()) { vkCmdFillBuffer(cb, b, o, n, v); return; }
    uint8_t *r = rq_take(R_FILLB, cb, sizeof(rq_hdr) + sizeof(a_fillb)); *(a_fillb *)(void *)(r + sizeof(rq_hdr)) = (a_fillb){b, o, n, v, 0}; rq_push(r);
}
// The indirect forms (a task or mesh draw in compute form, gfx_vk_meshemu.inc): the GPU reads their arguments from the buffer when the command runs, so the record
// is the buffer and the place in it. Made on the replay thread they went into the command buffer ahead of the binds queued for them, beside the recorder's own calls
typedef struct { VkBuffer b; VkDeviceSize o; } a_dispind;
static void rec_vkCmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o) {
    if (!rec_on()) { vkCmdDispatchIndirect(cb, b, o); return; }
    uint8_t *r = rq_take(R_DISPIND, cb, sizeof(rq_hdr) + sizeof(a_dispind)); *(a_dispind *)(void *)(r + sizeof(rq_hdr)) = (a_dispind){b, o}; rq_push(r);
}
typedef struct { uint32_t vc, ic, fv, fi; } a_draw;
static void rec_vkCmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    if (!rec_on()) { vkCmdDraw(cb, vc, ic, fv, fi); return; }
    uint8_t *r = rq_take(R_DRAW, cb, sizeof(rq_hdr) + sizeof(a_draw)); *(a_draw *)(void *)(r + sizeof(rq_hdr)) = (a_draw){vc, ic, fv, fi}; rq_push(r);
}
// vkCmdDrawMeshTasksEXT (gfx_vk_mesh.inc), which the device gives by name (gfx_vk.c g_draw_mesh): there is no name of the loader's to redirect, so the replay calls this
typedef struct { uint32_t x, y, z; } a_drawmesh;
static void rec_draw_mesh(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    if (!rec_on()) { g_draw_mesh(cb, x, y, z); return; }
    uint8_t *r = rq_take(R_DRAWMESH, cb, sizeof(rq_hdr) + sizeof(a_drawmesh)); *(a_drawmesh *)(void *)(r + sizeof(rq_hdr)) = (a_drawmesh){x, y, z}; rq_push(r);
}
typedef struct { uint32_t xc, ic, fx; int32_t vo; uint32_t fi; } a_drawidx;
static void rec_vkCmdDrawIndexed(VkCommandBuffer cb, uint32_t xc, uint32_t ic, uint32_t fx, int32_t vo, uint32_t fi) {
    if (!rec_on()) { vkCmdDrawIndexed(cb, xc, ic, fx, vo, fi); return; }
    uint8_t *r = rq_take(R_DRAWIDX, cb, sizeof(rq_hdr) + sizeof(a_drawidx)); *(a_drawidx *)(void *)(r + sizeof(rq_hdr)) = (a_drawidx){xc, ic, fx, vo, fi}; rq_push(r);
}
typedef struct { VkBuffer b; VkDeviceSize o; uint32_t n, stride; } a_drawidxind;
static void rec_vkCmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t stride) {
    if (!rec_on()) { vkCmdDrawIndexedIndirect(cb, b, o, n, stride); return; }
    uint8_t *r = rq_take(R_DRAWIDXIND, cb, sizeof(rq_hdr) + sizeof(a_drawidxind)); *(a_drawidxind *)(void *)(r + sizeof(rq_hdr)) = (a_drawidxind){b, o, n, stride}; rq_push(r);
}
typedef struct { VkQueryPool p; uint32_t q; } a_endq;
static void rec_vkCmdEndQuery(VkCommandBuffer cb, VkQueryPool p, uint32_t q) {
    if (!rec_on()) { vkCmdEndQuery(cb, p, q); return; }
    uint8_t *r = rq_take(R_ENDQ, cb, sizeof(rq_hdr) + sizeof(a_endq)); *(a_endq *)(void *)(r + sizeof(rq_hdr)) = (a_endq){p, q}; rq_push(r);
}
static void rec_vkCmdEndRenderPass(VkCommandBuffer cb) {
    if (!rec_on()) { vkCmdEndRenderPass(cb); return; }
    uint8_t *r = rq_take(R_ENDRP, cb, sizeof(rq_hdr)); rq_push(r);
}
typedef struct { VkPipelineStageFlags ss, ds; VkDependencyFlags df; uint32_t nm, nb, ni; } a_barrier;
static void rec_vkCmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags df, uint32_t nm, const VkMemoryBarrier *m,
                                     uint32_t nb, const VkBufferMemoryBarrier *b, uint32_t ni, const VkImageMemoryBarrier *im) {
    int chained = 0; for (uint32_t k = 0; k < nm; k++) chained |= m[k].pNext != NULL; for (uint32_t k = 0; k < nb; k++) chained |= b[k].pNext != NULL; for (uint32_t k = 0; k < ni; k++) chained |= im[k].pNext != NULL;
    if (!rec_on() || chained) { if (g_rq) { rec_drain(); g_rq_direct++; } vkCmdPipelineBarrier(cb, ss, ds, df, nm, m, nb, b, ni, im); return; }
    uint8_t *r = rq_take(R_BARRIER, cb, sizeof(rq_hdr) + sizeof(a_barrier) + nm * sizeof *m + nb * sizeof *b + ni * sizeof *im), *d = r + sizeof(rq_hdr) + sizeof(a_barrier);
    *(a_barrier *)(void *)(r + sizeof(rq_hdr)) = (a_barrier){ss, ds, df, nm, nb, ni}; RQ_ARR(d, m, nm); RQ_ARR(d, b, nb); RQ_ARR(d, im, ni); rq_push(r);
}
typedef struct { VkPipelineLayout l; VkShaderStageFlags st; uint32_t off, n; } a_push;
static void rec_vkCmdPushConstants(VkCommandBuffer cb, VkPipelineLayout l, VkShaderStageFlags st, uint32_t off, uint32_t n, const void *v) {
    if (!rec_on()) { vkCmdPushConstants(cb, l, st, off, n, v); return; }
    uint8_t *r = rq_take(R_PUSH, cb, sizeof(rq_hdr) + sizeof(a_push) + n), *d = r + sizeof(rq_hdr) + sizeof(a_push);
    *(a_push *)(void *)(r + sizeof(rq_hdr)) = (a_push){l, st, off, n}; RQ_ARR(d, (const uint8_t *)v, n); rq_push(r);
}
typedef struct { VkQueryPool p; uint32_t q, n; } a_resetq;
static void rec_vkCmdResetQueryPool(VkCommandBuffer cb, VkQueryPool p, uint32_t q, uint32_t n) {
    if (!rec_on()) { vkCmdResetQueryPool(cb, p, q, n); return; }
    uint8_t *r = rq_take(R_RESETQ, cb, sizeof(rq_hdr) + sizeof(a_resetq)); *(a_resetq *)(void *)(r + sizeof(rq_hdr)) = (a_resetq){p, q, n}; rq_push(r);
}
typedef struct { VkImage s; VkImageLayout sl; VkImage d; VkImageLayout dl; uint32_t n; } a_resolve;
static void rec_vkCmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage dimg, VkImageLayout dl, uint32_t n, const VkImageResolve *rg) {
    if (!rec_on()) { vkCmdResolveImage(cb, s, sl, dimg, dl, n, rg); return; }
    uint8_t *r = rq_take(R_RESOLVE, cb, sizeof(rq_hdr) + sizeof(a_resolve) + n * sizeof *rg), *d = r + sizeof(rq_hdr) + sizeof(a_resolve);
    *(a_resolve *)(void *)(r + sizeof(rq_hdr)) = (a_resolve){s, sl, dimg, dl, n}; RQ_ARR(d, rg, n); rq_push(r);
}
typedef struct { float c[4]; } a_blendc;
static void rec_vkCmdSetBlendConstants(VkCommandBuffer cb, const float c[4]) {
    if (!rec_on()) { vkCmdSetBlendConstants(cb, c); return; }
    uint8_t *r = rq_take(R_BLENDC, cb, sizeof(rq_hdr) + sizeof(a_blendc)); memcpy(r + sizeof(rq_hdr), c, sizeof(a_blendc)); rq_push(r);
}
typedef struct { float k, clamp, slope; } a_dbias;
static void rec_vkCmdSetDepthBias(VkCommandBuffer cb, float k, float clamp, float slope) {
    if (!rec_on()) { vkCmdSetDepthBias(cb, k, clamp, slope); return; }
    uint8_t *r = rq_take(R_DBIAS, cb, sizeof(rq_hdr) + sizeof(a_dbias)); *(a_dbias *)(void *)(r + sizeof(rq_hdr)) = (a_dbias){k, clamp, slope}; rq_push(r);
}
typedef struct { uint32_t first, n; } a_rects;   // scissors and viewports
static void rec_vkCmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkRect2D *s) {
    if (!rec_on()) { vkCmdSetScissor(cb, first, n, s); return; }
    uint8_t *r = rq_take(R_SCISSOR, cb, sizeof(rq_hdr) + sizeof(a_rects) + n * sizeof *s), *d = r + sizeof(rq_hdr) + sizeof(a_rects);
    *(a_rects *)(void *)(r + sizeof(rq_hdr)) = (a_rects){first, n}; RQ_ARR(d, s, n); rq_push(r);
}
static void rec_vkCmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkViewport *v) {
    if (!rec_on()) { vkCmdSetViewport(cb, first, n, v); return; }
    uint8_t *r = rq_take(R_VIEWPORT, cb, sizeof(rq_hdr) + sizeof(a_rects) + n * sizeof *v), *d = r + sizeof(rq_hdr) + sizeof(a_rects);
    *(a_rects *)(void *)(r + sizeof(rq_hdr)) = (a_rects){first, n}; RQ_ARR(d, v, n); rq_push(r);
}
typedef struct { VkStencilFaceFlags f; uint32_t v; } a_stencil;   // compare mask, reference, write mask
static void rq_stencil(uint32_t fn, VkCommandBuffer cb, VkStencilFaceFlags f, uint32_t v) {
    uint8_t *r = rq_take(fn, cb, sizeof(rq_hdr) + sizeof(a_stencil)); *(a_stencil *)(void *)(r + sizeof(rq_hdr)) = (a_stencil){f, v}; rq_push(r);
}
static void rec_vkCmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags f, uint32_t v) { if (!rec_on()) vkCmdSetStencilCompareMask(cb, f, v); else rq_stencil(R_SCMASK, cb, f, v); }
static void rec_vkCmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags f, uint32_t v) { if (!rec_on()) vkCmdSetStencilReference(cb, f, v); else rq_stencil(R_SREF, cb, f, v); }
static void rec_vkCmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags f, uint32_t v) { if (!rec_on()) vkCmdSetStencilWriteMask(cb, f, v); else rq_stencil(R_SWMASK, cb, f, v); }
typedef struct { VkPipelineStageFlagBits st; VkQueryPool p; uint32_t q; } a_ts;
static void rec_vkCmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits st, VkQueryPool p, uint32_t q) {
    if (!rec_on()) { vkCmdWriteTimestamp(cb, st, p, q); return; }
    uint8_t *r = rq_take(R_TS, cb, sizeof(rq_hdr) + sizeof(a_ts)); *(a_ts *)(void *)(r + sizeof(rq_hdr)) = (a_ts){st, p, q}; rq_push(r);
}
// The events of the NPU's hand-over (gfx_vk_npu.inc): set and reset by a stage; waited on with one memory barrier and no buffer or image barriers (anything else is made
// directly, after a drain)
typedef struct { VkEvent e; VkPipelineStageFlags st; } a_ev;
typedef struct { VkEvent e; VkPipelineStageFlags ss, ds; VkMemoryBarrier m; uint32_t nm; } a_wev;
typedef struct { uint32_t bx, by, bz, x, y, z; } a_dispbase;
static void rec_vkCmdDispatchBase(VkCommandBuffer cb, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x, uint32_t y, uint32_t z) {
    if (!rec_on()) { vkCmdDispatchBase(cb, bx, by, bz, x, y, z); return; }
    uint8_t *r = rq_take(R_DISPBASE, cb, sizeof(rq_hdr) + sizeof(a_dispbase)); *(a_dispbase *)(void *)(r + sizeof(rq_hdr)) = (a_dispbase){bx, by, bz, x, y, z}; rq_push(r);
}
static void rec_vkCmdSetEvent(VkCommandBuffer cb, VkEvent e, VkPipelineStageFlags st) {
    if (!rec_on()) { vkCmdSetEvent(cb, e, st); return; }
    uint8_t *r = rq_take(R_SETEV, cb, sizeof(rq_hdr) + sizeof(a_ev)); *(a_ev *)(void *)(r + sizeof(rq_hdr)) = (a_ev){e, st}; rq_push(r);
}
static void rec_vkCmdResetEvent(VkCommandBuffer cb, VkEvent e, VkPipelineStageFlags st) {
    if (!rec_on()) { vkCmdResetEvent(cb, e, st); return; }
    uint8_t *r = rq_take(R_RESETEV, cb, sizeof(rq_hdr) + sizeof(a_ev)); *(a_ev *)(void *)(r + sizeof(rq_hdr)) = (a_ev){e, st}; rq_push(r);
}
static void rec_vkCmdWaitEvents(VkCommandBuffer cb, uint32_t ne, const VkEvent *e, VkPipelineStageFlags ss, VkPipelineStageFlags ds, uint32_t nm, const VkMemoryBarrier *m,
                                uint32_t nb, const VkBufferMemoryBarrier *b, uint32_t ni, const VkImageMemoryBarrier *im) {
    if (!rec_on() || ne != 1 || nm > 1 || nb || ni || (nm && m->pNext)) { if (g_rq) { rec_drain(); g_rq_direct++; } vkCmdWaitEvents(cb, ne, e, ss, ds, nm, m, nb, b, ni, im); return; }
    uint8_t *r = rq_take(R_WAITEV, cb, sizeof(rq_hdr) + sizeof(a_wev)); a_wev *a = (a_wev *)(void *)(r + sizeof(rq_hdr));
    *a = (a_wev){*e, ss, ds, nm ? *m : (VkMemoryBarrier){0}, nm}; rq_push(r);
}
static VkResult rec_vkBeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *bi) {
    if (!rec_on() || bi->pNext || bi->pInheritanceInfo) { if (g_rq) { rec_drain(); g_rq_direct++; } return vkBeginCommandBuffer(cb, bi); }
    uint8_t *r = rq_take(R_BEGINCB, cb, sizeof(rq_hdr) + sizeof *bi); memcpy(r + sizeof(rq_hdr), bi, sizeof *bi); rq_push(r);
    return VK_SUCCESS;   // the replay never looks at it (cb())
}
// chunk_submit with the recorder on: the command buffer (VK_NULL_HANDLE: a chunk never begun, the fence alone) ended and submitted with its fence by the recorder, after
// every call queued before, so the queue gets the chunks in the order the replay closed them. The replay does not wait: the completion thread waits for the fence, which
// signals only once the recorder has submitted it. The front end blits a presented frame on the same queue, so mtl_present drains first (its chunks submitted before it)
// → the submission's ticket: the completion thread waits for it (rec_wait_submitted) before it waits for the fence, since a fence not yet submitted is not one to wait on
typedef struct { VkFence f; VkResult *res; uint64_t *ts, t_push; } a_submit;   // res: the chunk's sub_r, written before g_rq_subs_done counts the submission; ts: its t_sub (the profiled frame's timeline: 0-1 vkQueueSubmit, 2-3 vkEndCommandBuffer, 4 the recorder's last wake)
static uint64_t g_rq_subs_queued; static _Atomic uint64_t g_rq_subs_done; static _Atomic int g_rq_swait; static pthread_cond_t g_rq_csub = PTHREAD_COND_INITIALIZER;
static uint64_t rec_submit(VkCommandBuffer cb, VkFence f, VkResult *res, uint64_t *ts) {
    uint8_t *r = rq_take(R_SUBMIT, cb, sizeof(rq_hdr) + sizeof(a_submit)); *(a_submit *)(void *)(r + sizeof(rq_hdr)) = (a_submit){f, res, ts, rec_time_on() ? clock_gettime_nsec_np(CLOCK_MONOTONIC) : 0}; rq_push(r);
    return ++g_rq_subs_queued;
}
static void rec_wait_submitted(uint64_t ticket) {   // the completion thread: until the recorder has submitted that one
    if (!ticket || atomic_load(&g_rq_subs_done) >= ticket) return;
    pthread_mutex_lock(&g_rq_mu); atomic_store(&g_rq_swait, 1);
    while (atomic_load(&g_rq_subs_done) < ticket) pthread_cond_wait(&g_rq_csub, &g_rq_mu);
    atomic_store(&g_rq_swait, 0); pthread_mutex_unlock(&g_rq_mu);
}
static VkResult rec_vkEndCommandBuffer(VkCommandBuffer cb) {   // the command buffer whole when this returns: chunk_submit hands it to the queue next
    if (!rec_on()) return vkEndCommandBuffer(cb);
    uint8_t *r = rq_take(R_ENDCB, cb, sizeof(rq_hdr)); rq_push(r); rec_drain();
    return g_rq_end;
}

// A descriptor set's writes are made by the recorder as well: vkUpdateDescriptorSets was the replay thread's largest call into the driver once its copies were gone (Mario
// Kart World's race: 10.4 of the replay's 40 ms a frame on a OnePlus Pad 3 with raw global memory; 5.3 ms on a Galaxy S25 Edge with the recorder on, about 5,000 sets, 0.6
// packed and queued). The writes go into the ring packed (rec_desc.h), ahead of
// the set's bind, so the recorder writes a set before it binds it, as the replay did; every other write of the replay (transform feedback's bindings, the texture pool's
// set, the copies' and decodes' sets) takes the same road, so two writes of one set keep their order and never meet on two threads.
//   - A set's pool is reset or the set handed out again only once its chunk completed (ds_chunk_done), after the recorder submitted it, so after every write queued for it.
//   - The views, samplers and buffers a write names stay until their chunk completes, as for every queued call.
//   - The replay may take sets from a pool (vkAllocateDescriptorSets) while the recorder writes others of it: Vulkan asks for one thread at a time per set written and per
//     pool allocated from, not across the two.
//   - Writes this cannot pack (a pNext chain, copies between sets, more than a block holds) are made directly after a drain.
// DM_VK_REC_DESC=0 (env.txt): the writes stay on the replay thread, as before
static int rec_desc(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_REC_DESC"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_REC_DESC=0: descriptor sets are written on the replay thread"); } return v; }
static uint64_t g_rq_desc, g_rq_desc_direct;   // descriptor set writes queued / made directly after a drain
typedef struct { uint32_t n, pad; } a_updds;
static void rec_vkUpdateDescriptorSets(VkDevice dev, uint32_t nw, const VkWriteDescriptorSet *w, uint32_t nc, const VkCopyDescriptorSet *c) {
    if (!nw && !nc) return;
    if (!rec_on() || !rec_desc()) { vkUpdateDescriptorSets(dev, nw, w, nc, c); return; }
    size_t b = nc ? 0 : rd_size(nw, w);
    if (!b) { rec_drain(); g_rq_desc_direct++; vkUpdateDescriptorSets(dev, nw, w, nc, c); return; }
    uint8_t *r = rq_take(R_UPDDS, VK_NULL_HANDLE, sizeof(rq_hdr) + sizeof(a_updds) + b);
    *(a_updds *)(void *)(r + sizeof(rq_hdr)) = (a_updds){nw, 0}; rd_pack(r + sizeof(rq_hdr) + sizeof(a_updds), nw, w); rq_push(r); g_rq_desc++;
}

// ---- The recorder thread ----
static inline uint64_t tl_now(void);   // gfx_vk.c: the system counter (the timeline's clock)
static uint64_t g_rq_t_wake;   // tl_now() when the recorder last woke from its sleep (the profiled frame's timeline)
static void rq_make(const uint8_t *rec) {   // one record's call
    const rq_hdr *h = (const rq_hdr *)(const void *)rec; const uint8_t *s = rec + sizeof(rq_hdr); VkCommandBuffer cb = h->cb;
    switch (h->fn) {
        case R_BEGINQ: { const a_beginq *a = (const void *)s; vkCmdBeginQuery(cb, a->p, a->q, a->f); break; }
        case R_BEGINRP: { const a_beginrp *a = (const void *)s; VkRenderPassBeginInfo bi = a->bi; bi.pClearValues = bi.clearValueCount ? (const VkClearValue *)(const void *)(s + sizeof *a) : NULL; vkCmdBeginRenderPass(cb, &bi, a->c); break; }
        case R_BINDDS: { const a_bindds *a = (const void *)s; const uint8_t *p = s + sizeof *a; const VkDescriptorSet *ds = RQ_GET(p, VkDescriptorSet, a->n); const uint32_t *dy = RQ_GET(p, uint32_t, a->ndyn);
                         vkCmdBindDescriptorSets(cb, a->bp, a->l, a->first, a->n, ds, a->ndyn, a->ndyn ? dy : NULL); break; }
        case R_BINDIB: { const a_bindib *a = (const void *)s; vkCmdBindIndexBuffer(cb, a->b, a->o, a->t); break; }
        case R_BINDP: { const a_bindp *a = (const void *)s; vkCmdBindPipeline(cb, a->bp, a->p); if (a->bp == VK_PIPELINE_BIND_POINT_GRAPHICS) g_rq_nodraw = 0; break; }
        case R_BINDPW: { VkPipeline p = apw_rec_wait(((const a_bindpw *)(const void *)s)->w); g_rq_nodraw = !p; if (p) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p); break; }
        case R_BINDVB: { const a_bindvb *a = (const void *)s; const uint8_t *p = s + sizeof *a; const VkBuffer *b = RQ_GET(p, VkBuffer, a->n); const VkDeviceSize *o = RQ_GET(p, VkDeviceSize, a->n);
                         vkCmdBindVertexBuffers(cb, a->first, a->n, b, o); break; }
        case R_BLIT: { const a_blit *a = (const void *)s; vkCmdBlitImage(cb, a->s, a->sl, a->d, a->dl, a->n, (const VkImageBlit *)(const void *)(s + sizeof *a), a->f); break; }
        case R_CLRATT: { const a_clratt *a = (const void *)s; const uint8_t *p = s + sizeof *a; const VkClearAttachment *at = RQ_GET(p, VkClearAttachment, a->na); const VkClearRect *rc = RQ_GET(p, VkClearRect, a->nr);
                         vkCmdClearAttachments(cb, a->na, at, a->nr, rc); break; }
        case R_CLRCOL: { const a_clrcol *a = (const void *)s; vkCmdClearColorImage(cb, a->i, a->l, &a->v, a->n, (const VkImageSubresourceRange *)(const void *)(s + sizeof *a)); break; }
        case R_CLRDS: { const a_clrds *a = (const void *)s; vkCmdClearDepthStencilImage(cb, a->i, a->l, &a->v, a->n, (const VkImageSubresourceRange *)(const void *)(s + sizeof *a)); break; }
        case R_CPB: { const a_cpb *a = (const void *)s; vkCmdCopyBuffer(cb, a->s, a->d, a->n, (const VkBufferCopy *)(const void *)(s + sizeof *a)); break; }
        case R_CPB2I: { const a_cpb2i *a = (const void *)s; vkCmdCopyBufferToImage(cb, a->b, a->i, a->l, a->n, (const VkBufferImageCopy *)(const void *)(s + sizeof *a)); break; }
        case R_CPI: { const a_cpi *a = (const void *)s; vkCmdCopyImage(cb, a->s, a->sl, a->d, a->dl, a->n, (const VkImageCopy *)(const void *)(s + sizeof *a)); break; }
        case R_CPI2B: { const a_cpi2b *a = (const void *)s; vkCmdCopyImageToBuffer(cb, a->i, a->l, a->b, a->n, (const VkBufferImageCopy *)(const void *)(s + sizeof *a)); break; }
        case R_DISPATCH: { const a_dispatch *a = (const void *)s; vkCmdDispatch(cb, a->x, a->y, a->z); break; }
        case R_DISPIND: { const a_dispind *a = (const void *)s; vkCmdDispatchIndirect(cb, a->b, a->o); break; }
        case R_DRAW: { if (g_rq_nodraw) { g_rq_nodraws++; break; } const a_draw *a = (const void *)s; vkCmdDraw(cb, a->vc, a->ic, a->fv, a->fi); break; }
        case R_DRAWIDX: { if (g_rq_nodraw) { g_rq_nodraws++; break; } const a_drawidx *a = (const void *)s; vkCmdDrawIndexed(cb, a->xc, a->ic, a->fx, a->vo, a->fi); break; }
        case R_DRAWIDXIND: { if (g_rq_nodraw) { g_rq_nodraws++; break; } const a_drawidxind *a = (const void *)s; vkCmdDrawIndexedIndirect(cb, a->b, a->o, a->n, a->stride); break; }
        case R_SETVI: { const a_setvi *a = (const void *)s; const uint8_t *p = s + sizeof *a; const VkVertexInputBindingDescription2EXT *b = RQ_GET(p, VkVertexInputBindingDescription2EXT, a->nb);
                        const VkVertexInputAttributeDescription2EXT *at = RQ_GET(p, VkVertexInputAttributeDescription2EXT, a->na); g_set_vin(cb, a->nb, b, a->na, at); break; }
        case R_FILLB: { const a_fillb *a = (const void *)s; vkCmdFillBuffer(cb, a->b, a->o, a->n, a->v); break; }
        case R_DRAWMESH: { if (g_rq_nodraw) { g_rq_nodraws++; break; } const a_drawmesh *a = (const void *)s; g_draw_mesh(cb, a->x, a->y, a->z); break; }
        case R_ENDQ: { const a_endq *a = (const void *)s; vkCmdEndQuery(cb, a->p, a->q); break; }
        case R_ENDRP: vkCmdEndRenderPass(cb); break;
        case R_BARRIER: { const a_barrier *a = (const void *)s; const uint8_t *p = s + sizeof *a; const VkMemoryBarrier *m = RQ_GET(p, VkMemoryBarrier, a->nm);
                          const VkBufferMemoryBarrier *b = RQ_GET(p, VkBufferMemoryBarrier, a->nb); const VkImageMemoryBarrier *im = RQ_GET(p, VkImageMemoryBarrier, a->ni);
                          vkCmdPipelineBarrier(cb, a->ss, a->ds, a->df, a->nm, a->nm ? m : NULL, a->nb, a->nb ? b : NULL, a->ni, a->ni ? im : NULL); break; }
        case R_PUSH: { const a_push *a = (const void *)s; vkCmdPushConstants(cb, a->l, a->st, a->off, a->n, s + sizeof *a); break; }
        case R_RESETQ: { const a_resetq *a = (const void *)s; vkCmdResetQueryPool(cb, a->p, a->q, a->n); break; }
        case R_RESOLVE: { const a_resolve *a = (const void *)s; vkCmdResolveImage(cb, a->s, a->sl, a->d, a->dl, a->n, (const VkImageResolve *)(const void *)(s + sizeof *a)); break; }
        case R_BLENDC: { const a_blendc *a = (const void *)s; vkCmdSetBlendConstants(cb, a->c); break; }
        case R_DBIAS: { const a_dbias *a = (const void *)s; vkCmdSetDepthBias(cb, a->k, a->clamp, a->slope); break; }
        case R_SCISSOR: { const a_rects *a = (const void *)s; vkCmdSetScissor(cb, a->first, a->n, (const VkRect2D *)(const void *)(s + sizeof *a)); break; }
        case R_VIEWPORT: { const a_rects *a = (const void *)s; vkCmdSetViewport(cb, a->first, a->n, (const VkViewport *)(const void *)(s + sizeof *a)); break; }
        case R_SCMASK: { const a_stencil *a = (const void *)s; vkCmdSetStencilCompareMask(cb, a->f, a->v); break; }
        case R_SREF: { const a_stencil *a = (const void *)s; vkCmdSetStencilReference(cb, a->f, a->v); break; }
        case R_SWMASK: { const a_stencil *a = (const void *)s; vkCmdSetStencilWriteMask(cb, a->f, a->v); break; }
        case R_TS: { const a_ts *a = (const void *)s; vkCmdWriteTimestamp(cb, a->st, a->p, a->q); break; }
        case R_DISPBASE: { const a_dispbase *a = (const void *)s; vkCmdDispatchBase(cb, a->bx, a->by, a->bz, a->x, a->y, a->z); break; }
        case R_SETEV: { const a_ev *a = (const void *)s; vkCmdSetEvent(cb, a->e, a->st); break; }
        case R_RESETEV: { const a_ev *a = (const void *)s; vkCmdResetEvent(cb, a->e, a->st); break; }
        case R_WAITEV: { const a_wev *a = (const void *)s; vkCmdWaitEvents(cb, 1, &a->e, a->ss, a->ds, a->nm, a->nm ? &a->m : NULL, 0, NULL, 0, NULL); break; }
        case R_UPDDS: { const a_updds *a = (const void *)s; VkWriteDescriptorSet w[RD_MAX]; rd_unpack(s + sizeof *a, a->n, w); vkUpdateDescriptorSets(g_vk.dev, a->n, w, 0, NULL); break; }
        case R_BEGINCB: g_rq_nodraw = 0; vkBeginCommandBuffer(cb, (const VkCommandBufferBeginInfo *)(const void *)s); break;
        case R_ENDCB: g_rq_end = vkEndCommandBuffer(cb); break;
        case R_SUBMIT: { const a_submit *a = (const void *)s;
                         // a command buffer that did not end is not submitted: its fence goes alone, so the chunk still completes (its work dropped) and no wait hangs on it
                         if (a->t_push) { uint64_t d = clock_gettime_nsec_np(CLOCK_MONOTONIC) - a->t_push; g_rqs_h[rq_bin(d)]++; g_rqs_ns += d; }   // (DM_VK_REC_TIME)
                         if (a->ts) { a->ts[4] = g_rq_t_wake; a->ts[2] = tl_now(); }
                         if (cb) { VkResult e = vkEndCommandBuffer(cb); if (e != VK_SUCCESS) { RED_ONCE(150, "vkEndCommandBuffer failed on the recorder: %d (the chunk's work dropped)", e); if (e == VK_ERROR_DEVICE_LOST) gpu_fault_log(e); cb = VK_NULL_HANDLE; } }
                         if (a->ts) a->ts[3] = tl_now();
                         *a->res = submit_or_fence(cb, a->f, " on the recorder", a->ts);   // before the count below: the completion thread reads it once the submission is counted
                         atomic_fetch_add(&g_rq_subs_done, 1);
                         if (atomic_load(&g_rq_swait)) { pthread_mutex_lock(&g_rq_mu); pthread_cond_broadcast(&g_rq_csub); pthread_mutex_unlock(&g_rq_mu); }
                         break; }
        default: break;   // R_WRAP: nothing to make
    }
}
// DM_VK_REC_TIME=1 (env.txt): the recorder's time in each kind of call, summed, with the longest, in the stats line (rec_time_stat): which calls the driver is slow at.
// Two clock reads a call (about 40 ns each)
static const char *const g_rq_names[] = {"?", "BeginQuery", "BeginRenderPass", "BindDescriptorSets", "BindIndexBuffer", "BindPipeline", "BindVertexBuffers", "BlitImage",
    "ClearAttachments", "ClearColorImage", "ClearDepthStencilImage", "CopyBufferToImage", "CopyImage", "CopyImageToBuffer", "Dispatch", "Draw", "DrawIndexed", "EndQuery",
    "EndRenderPass", "PipelineBarrier", "PushConstants", "ResetQueryPool", "ResolveImage", "SetBlendConstants", "SetDepthBias", "SetScissor", "SetStencilCompareMask",
    "SetStencilReference", "SetStencilWriteMask", "SetViewport", "WriteTimestamp", "BeginCommandBuffer", "EndCommandBuffer", "submit", "wrap", "CopyBuffer",
    "UpdateDescriptorSets", "DrawMeshTasks", "DispatchIndirect", "DrawIndexedIndirect", "FillBuffer", "SetVertexInput", "BindPipeline (side build)", "SetEvent", "ResetEvent",
    "WaitEvents", "DispatchBase"};
enum { RQ_NT = (int)(sizeof g_rq_names / sizeof *g_rq_names) };
static uint64_t g_rqt_ns[RQ_NT], g_rqt_n[RQ_NT], g_rqt_max[RQ_NT];
// DM_VK_REC_TIME=1: each vkQueueSubmit of 1 ms or more (submit_or_fence) with its thread's CPU time and context switches in it: whether the driver spun, slept in the
// kernel (a voluntary switch) or lost its core (an involuntary one), and how many chunks were on the queue at its call (g_q_subs - g_q_done). A getrusage before each submission
static uint64_t g_ss_n, g_ss_wall, g_ss_cpu, g_ss_nvol, g_ss_ninv, g_ss_infl, g_ss_maxw, g_ss_maxc, g_ss_maxi, g_ss_h[4]; static long g_ss_maxv, g_ss_maxiv;
static int rec_time_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_REC_TIME"); v = e && *e == '1'; if (v) LOG("[vk] DM_VK_REC_TIME=1: the recorder's calls are timed"); } return v; }
static void rec_time_stat(void) {   // the calls that took longest in all, since the last line (racy reads of the recorder's sums: a diagnostic)
    if (!rec_time_on()) return;
    static uint64_t ns0[RQ_NT], n0[RQ_NT]; uint64_t d[RQ_NT], tot = 0; int ord[RQ_NT];
    for (int i = 0; i < RQ_NT; i++) { d[i] = g_rqt_ns[i] - ns0[i]; tot += d[i]; ord[i] = i; }
    for (int i = 1; i < RQ_NT; i++) for (int j = i; j > 0 && d[ord[j]] > d[ord[j - 1]]; j--) { int t = ord[j]; ord[j] = ord[j - 1]; ord[j - 1] = t; }
    char t[1200]; size_t o = 0;
    for (int k = 0; k < 12 && d[ord[k]]; k++) { int i = ord[k]; uint64_t n = g_rqt_n[i] - n0[i];
        o += (size_t)snprintf(t + o, sizeof t - o, "%s%s %.1f ms (%llu, %.1f us each, longest %.0f us)", k ? "; " : "", g_rq_names[i], d[i] / 1e6, (unsigned long long)n, n ? d[i] / 1e3 / (double)n : 0.0, g_rqt_max[i] / 1e3);
        if (o >= sizeof t) break; }
    LOG("[vk] DM_VK_REC_TIME: the recorder's calls since the last line, %.1f ms in all: %s", tot / 1e6, t);
    static uint64_t w0[5], s0[5], wn0, sn0; uint64_t nw = 0, ns = 0; for (int i = 0; i < 5; i++) { nw += g_rqw_h[i] - w0[i]; ns += g_rqs_h[i] - s0[i]; }
    LOG("[vk] DM_VK_REC_TIME: the recorder woken %llu times, %.0f us on average after the signal (under 0.1 ms %llu, 0.3 %llu, 1 %llu, 3 %llu, more %llu); %llu submissions made %.0f us on average after they were queued (%llu, %llu, %llu, %llu, %llu)",
        (unsigned long long)nw, nw ? (g_rqw_ns - wn0) / 1e3 / (double)nw : 0.0, (unsigned long long)(g_rqw_h[0] - w0[0]), (unsigned long long)(g_rqw_h[1] - w0[1]), (unsigned long long)(g_rqw_h[2] - w0[2]), (unsigned long long)(g_rqw_h[3] - w0[3]), (unsigned long long)(g_rqw_h[4] - w0[4]),
        (unsigned long long)ns, ns ? (g_rqs_ns - sn0) / 1e3 / (double)ns : 0.0, (unsigned long long)(g_rqs_h[0] - s0[0]), (unsigned long long)(g_rqs_h[1] - s0[1]), (unsigned long long)(g_rqs_h[2] - s0[2]), (unsigned long long)(g_rqs_h[3] - s0[3]), (unsigned long long)(g_rqs_h[4] - s0[4]));
    for (int i = 0; i < 5; i++) { w0[i] = g_rqw_h[i]; s0[i] = g_rqs_h[i]; } wn0 = g_rqw_ns; sn0 = g_rqs_ns;
    static uint64_t ss0[4], ssn0, ssw0, ssc0, ssv0, ssi0, ssf0; uint64_t sn = g_ss_n - ssn0;
    LOG("[vk] DM_VK_REC_TIME: %llu vkQueueSubmit calls of 1 ms or more (1-2 ms %llu, 2-4 %llu, 4-8 %llu, more %llu), %.2f ms on average, %.2f ms of it on the CPU; %llu of them slept "
        "in the kernel, %llu lost their core; %.1f chunks on the queue at their call; the longest %.2f ms (%.2f on the CPU, %ld voluntary and %ld involuntary switches, %llu chunks on the queue)",
        (unsigned long long)sn, (unsigned long long)(g_ss_h[0] - ss0[0]), (unsigned long long)(g_ss_h[1] - ss0[1]), (unsigned long long)(g_ss_h[2] - ss0[2]), (unsigned long long)(g_ss_h[3] - ss0[3]),
        sn ? (g_ss_wall - ssw0) / 1e6 / (double)sn : 0.0, sn ? (g_ss_cpu - ssc0) / 1e6 / (double)sn : 0.0, (unsigned long long)(g_ss_nvol - ssv0), (unsigned long long)(g_ss_ninv - ssi0),
        sn ? (double)(g_ss_infl - ssf0) / (double)sn : 0.0, g_ss_maxw / 1e6, g_ss_maxc / 1e6, g_ss_maxv, g_ss_maxiv, (unsigned long long)g_ss_maxi);
    for (int i = 0; i < 4; i++) ss0[i] = g_ss_h[i]; ssn0 = g_ss_n; ssw0 = g_ss_wall; ssc0 = g_ss_cpu; ssv0 = g_ss_nvol; ssi0 = g_ss_ninv; ssf0 = g_ss_infl; g_ss_maxw = 0;
    for (int i = 0; i < RQ_NT; i++) { ns0[i] = g_rqt_ns[i]; n0[i] = g_rqt_n[i]; g_rqt_max[i] = 0; }
}
static void *rq_thread(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk-record");
    { void dm_android_host_thread_cpus(const char *who); dm_android_host_thread_cpus("vk-record"); }   // its CPUs (plat_android.c: DM_HOST_CPUS, below the fastest cluster by default)
    void nvn_stage_thread(void); nvn_stage_thread();   // its CPU time a frame is a cost term of the unlocked pacer (hle_nvn.c ul_tick)
    for (;;) {
        uint64_t r = atomic_load(&g_rq_r);
        if (r == rq_end()) {   // nothing queued: wait for a record (the replay wakes it after each one, when it sleeps)
            int spun = 0, ns = rq_spin(); while (spun++ < ns && r == rq_end()) sched_yield();   // briefly: the replay wakes it for a batch or a submission
            if (r == rq_end()) { pthread_mutex_lock(&g_rq_mu); atomic_store(&g_rq_csleep, 1); atomic_fetch_add_explicit(&g_rq_sleeps, 1, memory_order_relaxed);
                while (r == rq_end()) pthread_cond_wait(&g_rq_cdata, &g_rq_mu);
                atomic_store(&g_rq_csleep, 0); pthread_mutex_unlock(&g_rq_mu); g_rq_t_wake = tl_now();
                uint64_t sg = atomic_exchange(&g_rq_sig_ns, 0); if (sg) { uint64_t d = clock_gettime_nsec_np(CLOCK_MONOTONIC) - sg; g_rqw_h[rq_bin(d)]++; g_rqw_ns += d; } }   // (DM_VK_REC_TIME)
            continue; }
        const uint8_t *rec = g_rq + (size_t)(r % RQ_SIZE);
        hint_note();
        if (rec_time_on()) { uint32_t fn = ((const rq_hdr *)(const void *)rec)->fn; uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC); rq_make(rec); uint64_t dt = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0;
            if (fn >= RQ_NT) fn = 0; g_rqt_ns[fn] += dt; g_rqt_n[fn]++; if (dt > g_rqt_max[fn]) g_rqt_max[fn] = dt; }
        else rq_make(rec);
        atomic_store(&g_rq_r, r + ((const rq_hdr *)(const void *)rec)->n);
        if (atomic_load(&g_rq_pwait)) { pthread_mutex_lock(&g_rq_mu); pthread_cond_signal(&g_rq_cspace); pthread_mutex_unlock(&g_rq_mu); }
    }
    return NULL;
}

// ---- The replay below calls the wrappers ----
#define vkCmdBeginQuery rec_vkCmdBeginQuery
#define vkCmdBeginRenderPass rec_vkCmdBeginRenderPass
#define vkCmdBindDescriptorSets rec_vkCmdBindDescriptorSets
#define vkCmdBindIndexBuffer rec_vkCmdBindIndexBuffer
#define vkCmdBindPipeline rec_vkCmdBindPipeline
#define vkCmdBindVertexBuffers rec_vkCmdBindVertexBuffers
#define vkCmdBlitImage rec_vkCmdBlitImage
#define vkCmdClearAttachments rec_vkCmdClearAttachments
#define vkCmdClearColorImage rec_vkCmdClearColorImage
#define vkCmdClearDepthStencilImage rec_vkCmdClearDepthStencilImage
#define vkCmdCopyBuffer rec_vkCmdCopyBuffer
#define vkCmdCopyBufferToImage rec_vkCmdCopyBufferToImage
#define vkCmdCopyImage rec_vkCmdCopyImage
#define vkCmdCopyImageToBuffer rec_vkCmdCopyImageToBuffer
#define vkCmdDispatch rec_vkCmdDispatch
#define vkCmdDispatchIndirect rec_vkCmdDispatchIndirect
#define vkCmdDraw rec_vkCmdDraw
#define vkCmdDrawIndexed rec_vkCmdDrawIndexed
#define vkCmdDrawIndexedIndirect rec_vkCmdDrawIndexedIndirect
#define vkCmdFillBuffer rec_vkCmdFillBuffer
#define vkCmdEndQuery rec_vkCmdEndQuery
#define vkCmdEndRenderPass rec_vkCmdEndRenderPass
#define vkCmdPipelineBarrier rec_vkCmdPipelineBarrier
#define vkCmdPushConstants rec_vkCmdPushConstants
#define vkCmdResetQueryPool rec_vkCmdResetQueryPool
#define vkCmdResolveImage rec_vkCmdResolveImage
#define vkCmdSetBlendConstants rec_vkCmdSetBlendConstants
#define vkCmdSetDepthBias rec_vkCmdSetDepthBias
#define vkCmdSetScissor rec_vkCmdSetScissor
#define vkCmdSetStencilCompareMask rec_vkCmdSetStencilCompareMask
#define vkCmdSetStencilReference rec_vkCmdSetStencilReference
#define vkCmdSetStencilWriteMask rec_vkCmdSetStencilWriteMask
#define vkCmdSetViewport rec_vkCmdSetViewport
#define vkCmdWriteTimestamp rec_vkCmdWriteTimestamp
#define vkCmdSetEvent rec_vkCmdSetEvent
#define vkCmdDispatchBase rec_vkCmdDispatchBase
#define vkCmdResetEvent rec_vkCmdResetEvent
#define vkCmdWaitEvents rec_vkCmdWaitEvents
#define vkUpdateDescriptorSets rec_vkUpdateDescriptorSets
#define vkBeginCommandBuffer rec_vkBeginCommandBuffer
#define vkEndCommandBuffer rec_vkEndCommandBuffer
