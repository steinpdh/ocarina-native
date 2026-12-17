// NVN2 task / mesh draws on a GPU without VK_EXT_mesh_shader (the stock Adreno 830 driver of a OnePlus Pad 3 has none: Ocarina of Time's depth prepass, main pass and
// foliage were all skipped there), included in gfx_vk.c after gfx_vk_mesh.inc. A draw becomes compute dispatches and an indexed draw, of the modules spv_meshemu.py makes
// from the translated kernels (<key>.cs.spv, a mesh shader's <key>.pvs.spv / .pvs.z.spv; res.json mesh_emu):
//   1. the task kernel, the draw's workgroups from its first: each writes its payload to taskout
//   2. meshlaunch.comp, one workgroup: the payloads' launch counts summed into the launch list, and the next two steps' indirect arguments
//   3. the mesh kernel, dispatched indirectly: each workgroup's records (one a vertex, or one a primitive corner when it has outputs per primitive) to vtx, its indices to idx
//   4. the program's fragment shader under the mesh shader's pass-through vertex shader (record gl_VertexIndex from vtx): an indexed indirect draw
// Without a task shader, 1 and 2 are left out: the mesh kernel runs count workgroups from first and the draw is count * ipw indices, both direct. An indirect draw's
// {count, first} record is read on the CPU first (gfx_vk_mesh.inc vk_mesh_draw), so every count is known here. The buffers are ranges of one GPU-only arena that every
// draw uses from its start: each step ends in a full barrier (cb_barrier) and a draw's pass ends before the next draw's dispatches (rp_end), so the outputs a draw read
// are finished with when the next one writes them. A draw larger than the arena goes in parts: without a task by workgroups, with one by task workgroups, a part's mesh
// workgroups up to DM_VK_MESH_MAX (the launches past it are dropped). The kernels' own bindings are the host's task and mesh stages', as gfx_vk_mesh.inc binds them
// (stage_set), at set 0; the emulation's buffers are set 1 (spv_meshemu.MESH_SET); the pass-through vertex shader's vtx is its set 0.
// The same design as DeathKhan's nx2android fork's mesh emulation (github.com/DeathKhan/nx2android: 1f7e70b, 0e3285b, defd439), written anew for this replay.
// DM_VK_MESH_EMU=0 (env.txt): the draws are skipped, as before. DM_VK_MESH_ARENA_MB (default 64), DM_VK_MESH_MAX (default 4096)
static const uint32_t MESHLAUNCH[] = {
#include "shaders/meshlaunch_comp.inc"
};
enum { ME_HDR = 16, ME_PC = 12, ME_ALIGN = 256, ME_KBIND = 100 };   // ME_KBIND: the kernels' set 1 bindings, 100 to 103 (spv_meshemu.B_TASKOUT ...)   // launch list words before its entries (spv_meshemu.HDR); push constant bytes {first, base, count} (count: a packed kernel's)
// pack (res.json mesh_emu): the shader's workgroups in one of the kernel's (spv_meshemu.PACK: two of 32 threads in a 64-lane Adreno wave, where one left half of it idle). The
// kernel is dispatched ceil(count / pack) workgroups and told count (push constant word 2; a task-launched mesh kernel reads it from the launch list's word 3, which
// meshlaunch.comp writes); a half past the count only takes the barriers. The slots, and so the arena's ranges and the draw's indices, are the shader's workgroups as before
typedef struct memu_t { int task, pay, threads, nrec, nout, ipw, verts, pack, recw, corners, locs; VkPipeline p; VkPipelineLayout pl; int bad; vshader *pvs; const char *key;
                        int queued; int bgdone; VkPipeline bgp; uint64_t bgns; } memu_t;   // queued: its pipeline is being built in the background (the replay's); bgdone, bgp, bgns: that build's result, under g_me_mu (memu_cpipe)
static struct { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; int bad; } g_me;
static vshader g_me_kset, g_me_lset;   // their layouts alone, for ds_get's sets kept by each chunk: the kernels' set 1 (four buffers), meshlaunch.comp's set (two)
static VkDescriptorSetLayout g_me_vdsl;   // the pass-through vertex shaders' set: vtx
static VkPipeline g_me_launch; static VkPipelineLayout g_me_lpl; static int g_me_kbad;
static uint64_t g_me_draws, g_me_parts, g_me_skipped, g_me_left, g_me_kpipes, g_me_kbg, g_me_kcached;
// Why a draw was skipped (the stats line): a shader missing; no compute form or pass-through vertex shader; no task shader's compute form; no arena or kernels; its pass;
// a kernel's pipeline failed; too large for the arena; a kernel's or the launch's recording; the indexed draw (its graphics pipeline, descriptors or pass: memu_draw)
enum { MS_SHADER, MS_FORM, MS_TASK, MS_ARENA, MS_PASS, MS_KPIPE, MS_SIZE, MS_REC, MS_DRAW, MS_N };
static uint64_t g_me_why[MS_N];
#define ME_SKIP(w) (g_me_why[w]++, g_me_skipped++)   // draws, their parts, skipped; left out while a kernel's pipeline was built; kernel pipelines made, of them in the background / from the driver's cache at once
static _Atomic uint64_t g_me_kpipe_ns;
static int memu_on(void) { static int on = -1; if (on < 0) { const char *e = getenv("DM_VK_MESH_EMU"); on = !(e && *e == '0'); } return on && !g_mesh; }
static int memu_facts(vshader *s, const jv *e) {   // res.json mesh_emu (null: spv_meshemu.py could not make the compute form)
    if (!e || js_int(e, "pay", 0) <= 0) return 0;
    memu_t *m = calloc(1, sizeof *m); if (!m) return 0;
    m->pay = js_int(e, "pay", 1); m->threads = js_int(e, "threads", 32); m->task = js_int(e, "task", 0);
    m->nrec = js_int(e, "nrec", 0); m->nout = js_int(e, "nout", 0); m->ipw = js_int(e, "ipw", 0); m->verts = js_int(e, "verts", 3);
    m->key = s->key;   // the mesh or task shader's, for a profiled frame's passes (memu_draw)
    m->recw = js_int(e, "recw", 0); m->corners = s->io_prim != 0;   // a record's words; records a primitive corner (outputs per primitive), else vertices in blocks (memu_check)
    m->locs = js_int(e, "locs", 0);   // the locations it writes, a bit each (memu_pos_at)
    m->pack = js_int(e, "pack", 1); if (m->pack < 1 || m->pack > 4) { free(m); return 0; }   // the kernel was built for its pack: another can't be dispatched
    if (s->stage == SH_MS && (m->nrec <= 0 || m->nout <= 0 || m->ipw <= 0)) { free(m); return 0; }
    s->memu = m; return 1;
}
static VkDescriptorSetLayout memu_dsl(uint32_t n, uint32_t base, VkShaderStageFlags st) {   // n storage buffers at bindings base to base + n - 1
    VkDescriptorSetLayoutBinding b[4]; for (uint32_t i = 0; i < n; i++) b[i] = (VkDescriptorSetLayoutBinding){base + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, st, NULL};
    VkDescriptorSetLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = n, .pBindings = b}; VkDescriptorSetLayout l;
    return vkCreateDescriptorSetLayout(g_vk.dev, &lc, NULL, &l) == VK_SUCCESS ? l : VK_NULL_HANDLE;
}
// A pass-through vertex shader's key: its mesh shader's with each hex digit moved to 'g'..'v'. The pipeline list (prewarm_thread) records a pipeline's shaders by key and
// makes them again with sh_get, which takes this key back to the mesh shader's pass-through vertex shader; under the mesh shader's own key it made the compute form, which
// as a vertex stage crashed Qualcomm's vkCreateGraphicsPipelines at the next start (OnePlus Pad 3, Adreno 830)
static void memu_pvs_key(const char *mk, char *out) { for (int i = 0; i < 16; i++) { char c = mk[i]; out[i] = (char)('g' + (c <= '9' ? c - '0' : c - 'a' + 10)); } out[16] = 0; }
static vshader *memu_pvs_get(const char *key) {
    char mk[17]; for (int i = 0; i < 16; i++) { int d = key[i] - 'g'; if (d < 0 || d > 15) return NULL; mk[i] = (char)(d < 10 ? '0' + d : 'a' + d - 10); } mk[16] = 0;
    vshader *ms = sh_get(mk); return ms && ms->memu ? ms->memu->pvs : NULL;
}
static vshader *memu_pvs(const vshader *ms) {   // a mesh shader's pass-through vertex shader, as a vertex shader the pipelines take (pipe_get)
    vshader *v = calloc(1, sizeof *v); if (!v) return NULL;
    memu_pvs_key(ms->key, v->key); v->stage = SH_VS; v->vkstage = VK_SHADER_STAGE_VERTEX_BIT; v->set = 0; v->vid = 1;
    char p[700]; int b0 = 0; snprintf(p, sizeof p, "%s/%s.pvs.spv", g_spv_dir, ms->key); v->mod = sh_module(v, p, &b0);
    { size_t nw = 0; uint32_t *w = spv_read(p, &nw); if (w) { spv_io(w, nw, &v->io_in, &v->io_out); free(w); } }
    snprintf(p, sizeof p, "%s/%s.pvs.z.spv", g_spv_dir, ms->key); v->modz = sh_module(v, p, &b0);
    if (!g_me_vdsl) g_me_vdsl = memu_dsl(1, 0, VK_SHADER_STAGE_VERTEX_BIT);
    v->dsl = g_me_vdsl; v->ndesc = 1;
    if (!v->mod || !v->dsl) { RED_ONCE(181, "mesh shader %s: no pass-through vertex shader (.pvs.spv): its draws are skipped", ms->key); free(v); return NULL; }
    v->ok = 1; return v;
}
static int memu_ready(vshader *s) { return s->stage != SH_MS || (s->memu->pvs = memu_pvs(s)) != NULL; }
// DM_VK_MESH_NODRAW=1 (env.txt, a test): a part's kernels run, its indexed draw is left out (which of the two the GPU faults on); =<key>[,<key>...]: those mesh shaders' only
static int memu_nodraw(const char *key) {
    static int n = -1; static char keys[16][17]; static int all;
    if (n < 0) { n = 0; const char *e = getenv("DM_VK_MESH_NODRAW"); all = e && !strcmp(e, "1");
        while (e && !all && *e && n < 16) { size_t l = strcspn(e, ", "); if (l == 16) { memcpy(keys[n], e, 16); keys[n++][16] = 0; } e += l; while (*e == ',' || *e == ' ') e++; }
        if (all || n) LOG("[vk] DM_VK_MESH_NODRAW: the indexed draws of %s left out, their kernels run (a test)", all ? "every task / mesh draw" : "the mesh shaders named"); }
    if (all) return 1; for (int i = 0; i < n; i++) if (!memcmp(keys[i], key, 16)) return 1; return 0;
}
// DM_VK_MESH_GROUP_DIAG=<bits> (env.txt; a test of the mesh groups, gfx_vk_meshemu.inc below): 1 a full barrier after every dispatch of a group, 2 a task part in a group
// of its own, 4 the pool zeroed when it is made, 8 a MB left free after each part in the pool, 16 the arena's, the task arenas' and the pool's GPU addresses logged
static int mg_diag(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_MESH_GROUP_DIAG"); v = e ? atoi(e) : 0; if (v) LOG("[vk] DM_VK_MESH_GROUP_DIAG=%d: mesh groups under test", v); } return v; }
static void mg_addr(const char *what, VkBuffer b, VkDeviceSize n) {
    if (!(mg_diag() & 16) || !g_gm_bda) return;
    VkBufferDeviceAddressInfo i = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b}; VkDeviceAddress a = g_gm_bda(g_vk.dev, &i);
    LOG("[vk] mesh groups: %s at device %#llx-%#llx", what, (unsigned long long)a, (unsigned long long)(a + n));
}
static int memu_arena(void) {
    if (g_me.b || g_me.bad) return !g_me.bad;
    g_me.bad = 1; const char *e = getenv("DM_VK_MESH_ARENA_MB"); VkDeviceSize mb = e && atoi(e) > 0 ? (VkDeviceSize)atoi(e) : 64;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = mb << 20, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
               | VK_BUFFER_USAGE_TRANSFER_DST_BIT};   // (transfer: memu_tr_slot's copy, memu_fill)
    if (mg_diag() & 16) bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT_KHR;
    if (vkCreateBuffer(g_vk.dev, &bi, NULL, &g_me.b) != VK_SUCCESS) { g_me.b = VK_NULL_HANDLE; RED_ONCE(182, "task / mesh draws in compute form: no arena buffer: skipped"); return 0; }
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(g_vk.dev, g_me.b, &rq);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = rq.size, .memoryTypeIndex = vkb_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VkMemoryAllocateFlagsInfo fi = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT_KHR}; if (mg_diag() & 16) ai.pNext = &fi;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g_vk.dev, &ai, NULL, &g_me.m) != VK_SUCCESS || vkBindBufferMemory(g_vk.dev, g_me.b, g_me.m, 0) != VK_SUCCESS) {
        vkDestroyBuffer(g_vk.dev, g_me.b, NULL); g_me.b = VK_NULL_HANDLE; RED_ONCE(182, "task / mesh draws in compute form: no arena memory: skipped"); return 0; }
    g_me.size = mb << 20; g_me.bad = 0; mg_addr("the compute form's arena", g_me.b, g_me.size);
    LOG("[vk] task / mesh draws in compute form (no VK_EXT_mesh_shader): a %llu MB arena for their outputs (DM_VK_MESH_ARENA_MB)", (unsigned long long)mb);
    return 1;
}
static int memu_kernels(void) {   // the emulation's set layouts and meshlaunch.comp
    if (g_me_launch || g_me_kbad) return !g_me_kbad;
    g_me_kbad = 1;
    g_me_kset.dsl = memu_dsl(4, ME_KBIND, VK_SHADER_STAGE_COMPUTE_BIT); g_me_kset.ndesc = 4; g_me_kset.ok = 1; memcpy(g_me_kset.key, "mesh-emu-kernel", 16);
    g_me_lset.dsl = memu_dsl(2, 0, VK_SHADER_STAGE_COMPUTE_BIT); g_me_lset.ndesc = 2; g_me_lset.ok = 1; memcpy(g_me_lset.key, "mesh-emu-launch", 16);
    if (!g_empty_dsl) { VkDescriptorSetLayoutCreateInfo ec = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; vkCreateDescriptorSetLayout(g_vk.dev, &ec, NULL, &g_empty_dsl); }
    if (!g_me_kset.dsl || !g_me_lset.dsl || !g_empty_dsl) return 0;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 20};   // meshlaunch.comp's {ntask, pay, cap, ipw, pack}
    VkPipelineLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_me_lset.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof MESHLAUNCH, .pCode = MESHLAUNCH}; VkShaderModule sm;
    if (vkCreatePipelineLayout(g_vk.dev, &lc, NULL, &g_me_lpl) != VK_SUCCESS || vkCreateShaderModule(g_vk.dev, &mc, NULL, &sm) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo pc = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g_me_lpl,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"}};
    VkResult r = vkCreateComputePipelines(g_vk.dev, pcache(), 1, &pc, NULL, &g_me_launch); vkDestroyShaderModule(g_vk.dev, sm, NULL);
    if (r != VK_SUCCESS) { g_me_launch = VK_NULL_HANDLE; return 0; }
    g_me_kbad = 0; return 1;
}
// A task or mesh kernel's compute pipeline: its own set, the emulation's, the pool set when it reads the pool. The compile is the driver's on a module of 100 to 560 KB,
// and Samsung's Xclipse 950 compiler takes 2 to 11 s on the larger ones: on a Galaxy Z Flip 7 Kokiri Forest's first frame made 31 of them in 52 s on the replay thread,
// the game waiting. So:
// - a kernel the driver's cache has is taken from it at once, where modules are identifiers (g_smid): asked for by the identifier, as lm_pipeline's first step, which
//   answers without a compile (43 of the forest's in 8 ms on a warm start);
// - one that needs a compile is built in the background, on the threads that build graphics pipelines met for the first time, and its draws are left out until it exists;
// - where a graphics pipeline builds at once instead (apipe_ok says no: a target not drawn every frame, whose one drawing would be lost for good), the replay waits for
//   the build, but for all kernels together at most ME_WAIT_NS a present. A small kernel (70 to 210 ms on the Flip) is there in time and drawn; a new scene's large ones
//   arrive over the next seconds instead of stopping the game for all of them, and a target drawn only once loses those, on a cold cache only.
// DM_VK_ASYNC_PIPE=0, or the queue full: compiled at once, as before. → 1 ready, 0 none (failed), -1 being built
#define ME_WAIT_NS 500000000ull
static uint64_t g_me_wait_ns, g_me_wait_frame;   // what the present g_me_wait_frame has waited for kernels' builds
static pthread_mutex_t g_me_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_me_cv = PTHREAD_COND_INITIALIZER;   // a background build's result (memu_t bgdone, bgp, bgns)
static VkResult memu_cpipe_make(vshader *s, VkPipeline *out, uint64_t *ons) {   // with or without the replay's lock: the layout is made, the module is the shader's lmod
    memu_t *m = s->memu;
    VkComputePipelineCreateInfo pc = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = m->pl,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"}};   // its module: lm_pipeline
    const char *pbk[4] = {s->key, NULL, NULL, NULL};
    pk_guard(); if (pgd_skipped('k', pbk)) { *out = VK_NULL_HANDLE; *ons = 0; return VK_ERROR_INITIALIZATION_FAILED; }   // its build crashed an earlier start (memu_cpipe_done: its draws skipped)
    int pb = pb_begin('k', pbk, 0, 0, 0, 0); pgd_test_crash('k', pbk); uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    VkResult r = lm_pipeline(NULL, &pc, &pc.stage, &s->mod, 1, out); pb_end(pb);
    uint64_t ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0; if (!t_pcx) atomic_fetch_add(&g_me_kpipe_ns, ns); *ons = ns;   // (a lean copy's build: gfx_vk_pcx.inc)
    if (r != VK_SUCCESS) { *out = VK_NULL_HANDLE; static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) LOG("[RED] [vk] compute form of task / mesh shader %s: pipeline failed (VkResult %d): its draws are skipped", s->key, r);
                             vk_start_pipe_failed(s->key, NULL); }   // the start record's count, as a compute pipeline's (vk_start.c): a kernel is made once, so it counts once
    else if (!t_pcx) { static _Atomic int n; int k = atomic_fetch_add(&n, 1); if (k < 4 || ns > 500000000ull) LOG("[vk] compute form of task / mesh shader %s: pipeline made in %.1f ms", s->key, ns / 1e6); }
    return r;
}
static int memu_cpipe_cached(vshader *s, VkPipeline *out) {   // the pipeline from the driver's cache by the module's identifier, without a compile
    lmod *l = s->mod, *t = atomic_load(&l->lite); memu_t *m = s->memu; if (t) l = t;   // (its twin without spv_gmcache, once the driver refused it with it: lm_retry)
    if (!g_smid || !l->idn || atomic_load(&l->m)) return 0;
    VkPipelineShaderStageModuleIdentifierCreateInfoEXT sid = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT, .identifierSize = l->idn, .pIdentifier = l->id};
    VkComputePipelineCreateInfo pc = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT, .layout = m->pl,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &sid, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main"}};
    if (vkCreateComputePipelines(g_vk.dev, pcache_lm(&l, 1), 1, &pc, NULL, out) == VK_SUCCESS) return 1;   // the shard lm_pipeline makes it in
    *out = VK_NULL_HANDLE; return 0;
}
static void memu_cpipe_done(vshader *s, VkPipeline p, uint64_t ns) {   // under g_bk
    memu_t *m = s->memu; m->queued = 0;
    if (p) { m->p = p; g_me_kpipes++; pcache_made_n(ns > 250000000ull ? PC_EVERY : 1); }   // (a long compile asks for the driver's cache file to be written: pcache_made_n)
    else { m->bad = 1; const char *ck[4] = {s->key, NULL, NULL, NULL}; lfail_add('c', ck); }   // the start-up list leaves it out from the next start on (lfail_load)
}
static void memu_cpipe_bg(vshader *s) {   // an apipe thread (gfx_vk_draw.inc apipe_thread). Its result is handed over under g_me_mu, not the replay's lock, which the replay holds while it waits
    VkPipeline p = VK_NULL_HANDLE; uint64_t ns = 0; memu_cpipe_make(s, &p, &ns); memu_t *m = s->memu;
    pthread_mutex_lock(&g_me_mu); m->bgp = p; m->bgns = ns; m->bgdone = 1; pthread_cond_broadcast(&g_me_cv); pthread_mutex_unlock(&g_me_mu);
}
static int memu_cpipe_take(vshader *s) {   // under g_bk: the background build's result, when it is there → 1 ready, 0 failed, -1 still being built
    memu_t *m = s->memu;
    pthread_mutex_lock(&g_me_mu); int done = m->bgdone; VkPipeline p = m->bgp; uint64_t ns = m->bgns; pthread_mutex_unlock(&g_me_mu);
    if (!done) return -1;
    memu_cpipe_done(s, p, ns); g_me_kbg++; return m->p ? 1 : 0;
}
static int memu_layout(vshader *s) {   // under g_bk: the kernel's pipeline layout, once → 0 when it cannot be made (the kernel is then bad)
    memu_t *m = s->memu; if (m->pl) return 1;
    VkDescriptorSetLayout sl[SPV_NOPTR_SET + 1] = {s->dsl, g_me_kset.dsl, g_empty_dsl, g_empty_dsl, s->pool ? g_pool_dsl : g_empty_dsl, g_empty_dsl}; uint32_t nsl = s->pool ? POOL_SET + 1 : 2;
    if (s->gm && g_gm_np && !gm_np_layout(sl, &nsl, g_empty_dsl)) { m->bad = 1; return 0; }   // raw memory through the pools' descriptor array, as cpipe_make (gfx_vk_gmem_noptr.inc)
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, ME_PC};
    VkPipelineLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = nsl, .pSetLayouts = sl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(g_vk.dev, &lc, NULL, &m->pl) != VK_SUCCESS) { m->pl = VK_NULL_HANDLE; m->bad = 1; return 0; }
    return 1;
}
// The start-up list's task / mesh pipelines on a GPU without VK_EXT_mesh_shader (pw_one, which left them out before): the compute forms of their task and mesh shaders built now,
// as a background build is (memu_cpipe_bg: the replay takes the result at the kernel's first draw), so a scene's first frames find them made, or in the driver's cache. Made in
// play instead, a new cache's kernels took 2 to 4 s each on the Odin 3 and the replay waited for them up to ME_WAIT_NS a present: frames of half a second for half a minute
// after a place change (2026-12-02, the first session on a new cache generation). keep 0 (the compute seed's every kernel, pw_cs_one): compiled into the driver's cache and let go,
// so a draw makes it from there by its identifier (memu_cpipe_cached, about 0.2 ms) and 520 kernels kept made cost no memory. → 1 built, 0 not needed (made, bad, being built)
// or not possible
// A kernel whose compile failed at an earlier start with this driver and host build (lfail1, recorded by memu_cpipe_done and below) is left out: Ocarina of Time's model mesh
// shaders 976d6a27ba1e8925 and e9db800a4acc9aec failed on Qualcomm's compiler at every start, 2.6 to 6 s of a worker each (60 s alone), and their draws in play still try them
static int memu_prewarm(vshader *s, int keep) {   // without g_bk
    if (!s || !s->memu) return 0;
    const char *ck[4] = {s->key, NULL, NULL, NULL};
    if (lfail_has('c', ck)) return 0;
    bk_lock_bg();
    memu_t *m = s->memu; int need = !m->p && !m->bad && !m->queued && memu_kernels() && memu_layout(s);
    if (need && keep) { m->queued = 1; pthread_mutex_lock(&g_me_mu); m->bgdone = 0; pthread_mutex_unlock(&g_me_mu); }
    if (need && !keep) { VkPipeline p = VK_NULL_HANDLE; if (memu_cpipe_cached(s, &p)) { vkDestroyPipeline(g_vk.dev, p, NULL); need = 0; } }   // in the cache already
    pthread_mutex_unlock(&g_bk);
    if (!need) return 0;
    if (keep) { memu_cpipe_bg(s); return 1; }
    VkPipeline p = VK_NULL_HANDLE; uint64_t ns = 0;
    if (memu_cpipe_make(s, &p, &ns) == VK_SUCCESS && p) { vkDestroyPipeline(g_vk.dev, p, NULL); bk_lock_bg(); pcache_made_n(ns > 250000000ull ? PC_EVERY : 1); pthread_mutex_unlock(&g_bk); return 1; }
    bk_lock_bg(); lfail_add('c', ck); pthread_mutex_unlock(&g_bk);
    return 0;
}
static int memu_cpipe(vshader *s) {   // under g_bk; never waits
    memu_t *m = s->memu; if (m->p) return 1; if (m->bad) return 0; if (m->queued) return memu_cpipe_take(s);
    if (!memu_layout(s)) return 0;
    { VkPipeline p = VK_NULL_HANDLE; if (memu_cpipe_cached(s, &p)) { memu_cpipe_done(s, p, 0); g_me_kcached++; return 1; } }
    if (apipe_any()) { m->queued = 1; if (apipe_queue(NULL, NULL, s)) return -1; m->queued = 0; }   // (a full queue: built now)
    VkPipeline p = VK_NULL_HANDLE; uint64_t ns = 0; memu_cpipe_make(s, &p, &ns); memu_cpipe_done(s, p, ns);
    return m->p ? 1 : 0;
}
static int memu_cpipe_wait(vshader *s) {   // under g_bk: waits for a kernel's background build while the present has some of ME_WAIT_NS left → as memu_cpipe_take
    memu_t *m = s->memu; uint64_t fr = atomic_load(&g_presents); if (fr != g_me_wait_frame) { g_me_wait_frame = fr; g_me_wait_ns = 0; }
    if (g_me_wait_ns < ME_WAIT_NS) {
        uint64_t left = ME_WAIT_NS - g_me_wait_ns, t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);   // (pthread_cond_timedwait's clock)
        ts.tv_nsec += (long)(left % 1000000000ull); ts.tv_sec += (time_t)(left / 1000000000ull); if (ts.tv_nsec >= 1000000000L) { ts.tv_nsec -= 1000000000L; ts.tv_sec++; }
        pthread_mutex_lock(&g_me_mu); while (!m->bgdone && !pthread_cond_timedwait(&g_me_cv, &g_me_mu, &ts)) {} pthread_mutex_unlock(&g_me_mu);
        g_me_wait_ns += clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0;
    }
    return memu_cpipe_take(s);
}
// a set of l's layout over n ranges of buffer b (the arena, or a mesh group's pool) at bindings base on, from the current chunk
static VkDescriptorSet memu_set_b(vshader *l, uint32_t n, uint32_t base, VkBuffer b, const VkDeviceSize *off, const VkDeviceSize *len) {
    VkDescriptorSet set = ds_get(l, 0); if (!set) return VK_NULL_HANDLE;
    VkDescriptorBufferInfo bi[4]; VkWriteDescriptorSet w[4];
    for (uint32_t i = 0; i < n; i++) { bi[i] = (VkDescriptorBufferInfo){b, off[i], len[i]};
        w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = base + i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]}; }
    vkUpdateDescriptorSets(g_vk.dev, n, w, 0, NULL); return set;
}
static VkDescriptorSet memu_set(vshader *l, uint32_t n, uint32_t base, const VkDeviceSize *off, const VkDeviceSize *len) { return memu_set_b(l, n, base, g_me.b, off, len); }   // over arena ranges
// one dispatch of a task or mesh kernel over the arena ranges r[4] (taskout, launch, vtx, idx): groups workgroups, or (0) the launch list header's counts at ind, at most
// `most`. A kernel whose shared memory is past the GPU's limit has it in a storage buffer (spv_tgspill, s->tgs), a region a workgroup, which stage_set sizes by g_cdim
// and takes from the compute form's arena at spill (g_tgs_b): scratch for this dispatch alone, where the chunk's arena would keep it for every dispatch of the chunk
static int memu_kernel(vshader *s, const prog_t *pr, int pst, const VkDeviceSize r[8], uint32_t first, uint32_t groups, VkDeviceSize ind, uint32_t most, VkDeviceSize spill) {
    VkDescriptorSet set, es; uint32_t dyn[18]; int ok;
    g_cdim[0] = groups ? groups : most; g_cdim[1] = g_cdim[2] = 1;
    g_tgs_b = s->tgs ? g_me.b : VK_NULL_HANDLE; g_tgs_off = spill;
    for (int t = 0;; t++) {   // as vk_dispatch: the set taken again when a sync inside stage_set closed the chunk it came from
        g_bind_bad = 0; if (!cur()) return 0; uint64_t dseq = C->seq; int got = stage_set(s, 0, &set, dyn, pr, pst, 0, dseq); ok = got && !g_bind_bad;
        if (got || !ds_moved(dseq)) break;
        if (ds_again(t, 2)) return 0;
    }
    g_tgs_b = VK_NULL_HANDLE;
    if (!ok || !(es = memu_set(&g_me_kset, 4, ME_KBIND, r, r + 4))) return 0;
    VkCommandBuffer c = cb(); if (!c) return 0;
    cb_barrier();
    memu_t *m = s->memu; uint32_t pc[3] = {first, 0, groups}, wg = groups ? (groups + (uint32_t)m->pack - 1) / (uint32_t)m->pack : 0;   // packed: ceil(count / pack) workgroups, told count
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m->p);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m->pl, 0, 1, &set, s->ndyn, dyn);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m->pl, 1, 1, &es, 0, NULL);
    if (s->pool && !pool_bind(c, VK_PIPELINE_BIND_POINT_COMPUTE, m->pl)) return 0;
    if (s->gm && g_gm_np) gm_np_bind(c, VK_PIPELINE_BIND_POINT_COMPUTE, m->pl);   // raw memory's pools as a descriptor array (gfx_vk_gmem_noptr.inc)
    vkCmdPushConstants(c, m->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, ME_PC, pc);
    // a profiled frame's record and the breadcrumbs, as vk_dispatch's: the kernel by its key, x its workgroups (an indirect dispatch: the most it runs, z 0)
    uint32_t g[3] = {groups ? wg : (most + (uint32_t)m->pack - 1) / (uint32_t)m->pack, 1, groups ? 1 : 0}; int pr_i = -1;
    if (prof_on() && C->pq && C->npq + 2 <= 512 && g_nprof < 1024) { prof_rec *q = &g_prof[pr_i = g_nprof++]; memset(q, 0, sizeof *q); q->c = C; q->cseq = C->seq; q->ncolor = -1; q->w = g[0]; q->h = g[1]; q->draws = (int)g[2]; q->seq = g_prof_seq++; q->bigfs = s->key;
        q->s0 = C->npq++; vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, C->pq, (uint32_t)q->s0); }
    uint32_t bcid = bc_on() ? bc_begin(c, s->key, g, C->seq) : 0;   // DM_VK_BC (gfx_vk_bc.inc)
    if (groups) vkCmdDispatch(c, wg, 1, 1); else vkCmdDispatchIndirect(c, g_me.b, ind);
    bc_end(c, bcid); crumb(groups ? 'c' : 'C', s->key, NULL, g[0], groups ? 1 : 0);   // (gpu_slow names it)
    if (pr_i >= 0) { g_prof[pr_i].s1 = C->npq++; vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, C->pq, (uint32_t)g_prof[pr_i].s1); }
    cb_barrier(); g_dispatches++; C->ndraw++;
    return 1;
}
// a profiled frame's record (prof_now) over the emulation's own dispatches, as memu_kernel's for the kernels: name, x its workgroups → the record, -1 none
static int memu_prof_begin(VkCommandBuffer c, const char *name, uint32_t groups) {
    if (!(prof_on() && C->pq && C->npq + 2 <= 512 && g_nprof < 1024)) return -1;
    int i = g_nprof++; prof_rec *q = &g_prof[i]; memset(q, 0, sizeof *q); q->c = C; q->cseq = C->seq; q->ncolor = -1; q->w = groups; q->h = 1; q->draws = 1; q->seq = g_prof_seq++; q->bigfs = name;
    q->s0 = C->npq++; vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, C->pq, (uint32_t)q->s0); return i;
}
static void memu_prof_end(VkCommandBuffer c, int i) { if (i >= 0) { g_prof[i].s1 = C->npq++; vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, C->pq, (uint32_t)g_prof[i].s1); } }
static int memu_launch(const VkDeviceSize r[8], uint32_t ntask, const memu_t *ts, const memu_t *ms, uint32_t cap) {   // meshlaunch.comp over taskout and launch
    if (!cur()) return 0;
    VkDescriptorSet set = memu_set(&g_me_lset, 2, 0, r, r + 4); VkCommandBuffer c = cb(); if (!set || !c) return 0;
    uint32_t pc[5] = {ntask, (uint32_t)ts->pay, cap, (uint32_t)ms->ipw, (uint32_t)ms->pack};   // pack: the mesh kernel's (its dispatch ceil(launches / pack), word 3 the launches)
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_launch); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_lpl, 0, 1, &set, 0, NULL);
    int pi = memu_prof_begin(c, "meshlaunch", 1);
    vkCmdPushConstants(c, g_me_lpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc); vkCmdDispatch(c, 1, 1, 1); memu_prof_end(c, pi); cb_barrier(); g_dispatches++; crumb('c', "meshlaunch", NULL, 1, 1);
    return 1;
}
// The index list compacted (meshcompact.comp): a part's indexed draw reads its live primitives alone, in order, from the compacted range, its arguments from the counts
// range (cnt: the draw's arguments, the copy's dispatch, 64 words on a count a launch). Every launch's block holds its live corners and then DEAD to its end: Ocarina of
// Time's parts are mostly DEAD (its foliage's 87 % of corners), which the GPU fetched, ran the vertex shader for (once: they are one index) and discarded as primitives
// outside the clip volume, every one. DM_VK_MESH_COMPACT=0 (env.txt): the whole blocks drawn, as before; =2 the kernels run and the whole blocks are drawn (a control).
// The three steps in one workgroup's dispatch measured slower: 43 us a part against 15 (Zora's Domain, the Odin 3). The steps cost their latency (a dispatch, its dependent
// loads, the barrier), not their work, so the counts are summed within their workgroups as they are found and the copy adds the workgroups' totals before its own (modes 3
// and 4): two steps, where the sum in one workgroup was a third; a part of more launches than the counts range's header holds totals for takes the three. =3: three always
static const uint32_t MESHCOMPACT[] = {
#include "shaders/meshcompact_comp.inc"
};
static VkPipeline g_me_cmp; static VkPipelineLayout g_me_cmpl; static int g_me_cmpbad;
static int memu_compact_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_MESH_COMPACT"); v = e && *e == '0' ? 0 : e && *e == '2' ? 2 : e && *e == '3' ? 3 : 1;
    LOG("[vk] task / mesh draws in compute form: index lists %s (DM_VK_MESH_COMPACT)", v == 1 ? "compacted to their live primitives in two steps" : v == 3 ? "compacted to their live primitives in three steps, as before"
        : v == 2 ? "compacted, the whole lists drawn (a control)" : "drawn whole, dead primitives included"); } return v; }
// The word offset in vtx at which vertex 0's position starts, for a part whose records start at word vtx: a record's words are its components in the order of the shader's
// output attributes (spv_meshemu.planes), the point size (attribute 0x6c) before the position (0x70) where the shader writes one: the record's outputs past the position
// and its locations (nout, locs)
static int memu_pos_pre(const memu_t *m) { return m->nout - __builtin_popcount((unsigned)m->locs) - 1 == 1; }   // the records' words before the position: a point size
static uint32_t memu_pos_at(const memu_t *m, uint32_t vtx) { return vtx + (memu_pos_pre(m) ? (m->corners ? (uint32_t)m->ipw : 32u) : 0u); }
static int memu_cmp_ready(void) {   // meshcompact.comp's pipeline, made at the first part that compacts → 0: index lists drawn whole
    if (!memu_compact_on() || g_me_cmpbad) return 0;
    if (!g_me_cmp) {
        g_me_cmpbad = 1;
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 36};   // {mode, hdr, n, ipw, verts, src, dst, cnt, cap}
        VkPipelineLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_me_lset.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
        VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof MESHCOMPACT, .pCode = MESHCOMPACT}; VkShaderModule sm;
        if (vkCreatePipelineLayout(g_vk.dev, &lc, NULL, &g_me_cmpl) != VK_SUCCESS || vkCreateShaderModule(g_vk.dev, &mc, NULL, &sm) != VK_SUCCESS) {
            LOG("[RED] [vk] meshcompact.comp: no pipeline layout or module: index lists drawn whole"); return 0; }
        VkComputePipelineCreateInfo pc = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g_me_cmpl,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"}};
        VkResult rr = vkCreateComputePipelines(g_vk.dev, pcache(), 1, &pc, NULL, &g_me_cmp); vkDestroyShaderModule(g_vk.dev, sm, NULL);
        if (rr != VK_SUCCESS) { g_me_cmp = VK_NULL_HANDLE; LOG("[RED] [vk] meshcompact.comp's pipeline failed (VkResult %d): index lists drawn whole", rr); return 0; }
        g_me_cmpbad = 0;
    }
    return 1;
}
static int memu_compact(const memu_t *m, const VkDeviceSize r[8], uint32_t n, uint32_t cap, VkDeviceSize dst, VkDeviceSize cnt) {   // outside a pass, after the barrier that ended the
    // mesh kernel → 1 done. n: a part without a task's launches (0: the launch list's word 3), cap: the most launches
    if (!memu_cmp_ready()) return 0;
    if (!cur()) return 0;
    VkDeviceSize all[2] = {0, 0}, len[2] = {VK_WHOLE_SIZE, VK_WHOLE_SIZE};
    VkDescriptorSet set = memu_set(&g_me_lset, 2, 0, all, len); VkCommandBuffer c = cb(); if (!set || !c) return 0;
    uint32_t pc[9] = {0, n ? UINT32_MAX : (uint32_t)(r[1] / 4), n, (uint32_t)m->ipw, (uint32_t)(m->verts > 0 ? m->verts : 1), (uint32_t)(r[3] / 4), (uint32_t)(dst / 4),
                      (uint32_t)(cnt / 4), n ? n : cap};
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_cmp); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_cmpl, 0, 1, &set, 0, NULL);
    uint32_t g0 = ((n ? n : cap) + 255) / 256;
    // between the steps a compute-to-compute barrier (the next step's reads, its indirect dispatch's arguments), not cb_barrier's ALL_COMMANDS one
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    VkPipelineStageFlags cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ci = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    int pi = memu_prof_begin(c, "meshcompact", g0);
    if (memu_compact_on() != 3 && g0 <= 56) {   // two steps (meshcompact.comp modes 3 and 4): a workgroup's total in each of the counts range's words 8 to 63
        pc[0] = 3; vkCmdPushConstants(c, g_me_cmpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc); vkCmdDispatch(c, g0, 1, 1); vkCmdPipelineBarrier(c, cs, ci, 0, 1, &mb, 0, NULL, 0, NULL);   // the counts, their places in each workgroup
        pc[0] = 4; vkCmdPushConstants(c, g_me_cmpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc); vkCmdDispatchIndirect(c, g_me.b, cnt + 20); memu_prof_end(c, pi); cb_barrier();   // the copy, the draw's corners
        g_dispatches += 2; crumb('c', "meshcompact", NULL, g0, 1);
        return 1;
    }
    vkCmdPushConstants(c, g_me_cmpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc); vkCmdDispatch(c, g0, 1, 1); vkCmdPipelineBarrier(c, cs, ci, 0, 1, &mb, 0, NULL, 0, NULL);   // the counts
    pc[0] = 1; vkCmdPushConstants(c, g_me_cmpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc); vkCmdDispatch(c, 1, 1, 1); vkCmdPipelineBarrier(c, cs, ci, 0, 1, &mb, 0, NULL, 0, NULL);   // their places, the arguments
    pc[0] = 2; vkCmdPushConstants(c, g_me_cmpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc); vkCmdDispatchIndirect(c, g_me.b, cnt + 20); memu_prof_end(c, pi); cb_barrier();   // the copy
    g_dispatches += 3; crumb('c', "meshcompact", NULL, g0, 1);
    return 1;
}
// DM_VK_MESH_TRACE=1 (env.txt): each part's launch list header (its mesh dispatch and indexed draw arguments, as meshlaunch.comp wrote them) copied, once the mesh kernel
// ran, into a host-visible ring of ME_TR_N slots, which gpu_slow prints beside the part's crumb when a submission hangs or the device is lost. A slot is filled with
// 0xdeaddead first: one the GPU never reached reads so.
// DM_VK_MESH_CHECK=1 (implies the trace): then meshcheck.comp reads what the part's indexed draw is about to read, every index and its vertex's position, and counts into
// the slot's words 16 on: dead corners, indices past the part's records, positions never written (=2 only: the vertex records are filled with ME_FILL before the mesh kernel,
// which changes what an unwritten vertex holds: a test, not for play), NaN, infinity, the largest |component|, w <= 0, |w| < 1e-6, components past 1e6, live corners.
// memu_tr_scan reads each slot back eight presents later and logs a part whose header or counts are wrong ([RED] [vk] mesh check), with a summary every 30 s: in play
// the log says which draw went wrong before anything hangs
enum { ME_TR_N = 16384, ME_TR_W = 12, ME_TR_S = 32, ME_TR_C = 16 };   // slots; header words copied; words a slot; the check's counters from
#define ME_FILL 0x7fc0deadu
static const uint32_t MESHCHECK[] = {
#include "shaders/meshcheck_comp.inc"
};
typedef struct { const char *ms, *fs; uint64_t present; uint32_t n, cap, ipw, direct; } me_tr_meta;
static struct { VkBuffer b; VkDeviceMemory m; uint32_t *p; uint32_t next, chk; int bad; me_tr_meta *meta; VkPipeline cp; VkPipelineLayout cpl; int cbad;
                uint64_t checked, bad_parts, next_sum, sum_checked, sum_bad; int logged; } g_me_tr;
static int memu_check_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_MESH_CHECK"); v = e && (*e == '1' || *e == '2') ? *e - '0' : 0;
    if (v) LOG("[vk] DM_VK_MESH_CHECK=%d: every task / mesh draw part's indices and positions checked on the GPU%s", v, v == 2 ? ", vertex records filled first (unwritten ones show; a test)" : ""); } return v; }
static int memu_tr_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_MESH_TRACE"); v = (e && *e == '1') || memu_check_on(); if (v) LOG("[vk] DM_VK_MESH_TRACE: task / mesh draws' launch list headers kept for a hang's report"); } return v; }
static void memu_tr_scan(void);
static uint32_t memu_tr_slot(VkDeviceSize launch, int hdr, const char *ms, const char *fs, uint32_t n, uint32_t cap, uint32_t ipw) {   // → the slot + 1, 0 none; outside a pass,
    // after the barrier that ended the mesh kernel. hdr 0: a part without a task (no launch list)
    if (!memu_tr_on() || g_me_tr.bad) return 0;
    if (!g_me_tr.b) {
        g_me_tr.bad = 1;
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)ME_TR_N * ME_TR_S * 4, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
        if (!(g_me_tr.meta = calloc(ME_TR_N, sizeof *g_me_tr.meta)) || vkCreateBuffer(g_vk.dev, &bi, NULL, &g_me_tr.b) != VK_SUCCESS) { g_me_tr.b = VK_NULL_HANDLE; return 0; }
        VkMemoryRequirements rq; vkGetBufferMemoryRequirements(g_vk.dev, g_me_tr.b, &rq);
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = rq.size, .memoryTypeIndex = vkb_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        void *mp = NULL;
        if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g_vk.dev, &ai, NULL, &g_me_tr.m) != VK_SUCCESS || vkBindBufferMemory(g_vk.dev, g_me_tr.b, g_me_tr.m, 0) != VK_SUCCESS
            || vkMapMemory(g_vk.dev, g_me_tr.m, 0, VK_WHOLE_SIZE, 0, &mp) != VK_SUCCESS) { vkDestroyBuffer(g_vk.dev, g_me_tr.b, NULL); g_me_tr.b = VK_NULL_HANDLE; return 0; }
        g_me_tr.p = mp; g_me_tr.bad = 0;
    }
    VkCommandBuffer c = cb(); if (!c) return 0;
    memu_tr_scan();
    uint32_t s = g_me_tr.next++ % ME_TR_N; uint32_t *w = g_me_tr.p + s * ME_TR_S;
    for (int i = 0; i < ME_TR_C; i++) w[i] = 0xdeaddeadu;
    for (int i = ME_TR_C; i < ME_TR_S; i++) w[i] = 0;
    g_me_tr.meta[s] = (me_tr_meta){ms, fs, atomic_load(&g_presents), n, cap, ipw, !hdr};
    if (hdr) { VkBufferCopy r = {launch, (VkDeviceSize)s * ME_TR_S * 4, ME_TR_W * 4}; vkCmdCopyBuffer(c, g_me.b, g_me_tr.b, 1, &r); }
    else { w[0] = w[4] = 0; }   // (no header: "copied")
    return s + 1;
}
static void memu_fill(const VkDeviceSize r[8]) {   // DM_VK_MESH_CHECK=2: the vertex records filled before the mesh kernel; outside a pass, after the barrier that ended the
    // dispatch before (a task kernel's shared memory lies there), before memu_kernel's leading barrier
    if (memu_check_on() != 2) return;
    VkCommandBuffer c = cb(); if (c) vkCmdFillBuffer(c, g_me.b, r[2], r[6], ME_FILL);
}
static void memu_check(const memu_t *m, const VkDeviceSize r[8], uint32_t trs, uint32_t cap, uint32_t direct_n) {   // after memu_tr_slot: meshcheck.comp over the part
    if (!trs || !memu_check_on() || g_me_tr.cbad) return;
    if (!m->recw || m->recw < 4 + memu_pos_pre(m)) return;   // (no position words to read)
    if (!g_me_tr.cp) {
        g_me_tr.cbad = 1;
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 40};
        VkPipelineLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_me_lset.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
        VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof MESHCHECK, .pCode = MESHCHECK}; VkShaderModule sm;
        if (vkCreatePipelineLayout(g_vk.dev, &lc, NULL, &g_me_tr.cpl) != VK_SUCCESS || vkCreateShaderModule(g_vk.dev, &mc, NULL, &sm) != VK_SUCCESS) { LOG("[RED] [vk] DM_VK_MESH_CHECK: no pipeline layout or module: off"); return; }
        VkComputePipelineCreateInfo pc = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g_me_tr.cpl,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"}};
        VkResult rr = vkCreateComputePipelines(g_vk.dev, pcache(), 1, &pc, NULL, &g_me_tr.cp); vkDestroyShaderModule(g_vk.dev, sm, NULL);
        if (rr != VK_SUCCESS) { g_me_tr.cp = VK_NULL_HANDLE; LOG("[RED] [vk] DM_VK_MESH_CHECK: meshcheck.comp's pipeline failed (VkResult %d): off", rr); return; }
        g_me_tr.cbad = 0;
    }
    if (!cur()) return;
    VkDescriptorSet set = ds_get(&g_me_lset, 0); VkCommandBuffer c = cb(); if (!set || !c) return;
    VkDescriptorBufferInfo bi[2] = {{g_me.b, 0, VK_WHOLE_SIZE}, {g_me_tr.b, 0, VK_WHOLE_SIZE}}; VkWriteDescriptorSet w[2];
    for (uint32_t i = 0; i < 2; i++) w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    vkUpdateDescriptorSets(g_vk.dev, 2, w, 0, NULL);
    uint32_t pc[10] = {memu_pos_at(m, (uint32_t)(r[2] / 4)), (uint32_t)(r[3] / 4), direct_n ? UINT32_MAX : (uint32_t)(r[1] / 4), (uint32_t)m->ipw, (uint32_t)m->nrec, cap,
                       (uint32_t)m->recw * (m->corners ? (uint32_t)m->ipw : 32u), (trs - 1) * ME_TR_S + ME_TR_C, (uint32_t)m->corners, direct_n};
    uint64_t tot = (uint64_t)cap * (uint32_t)m->ipw; uint32_t groups = (uint32_t)((tot + 255) / 256); if (groups > 4096) groups = 4096;   // (the shader loops over the rest)
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_tr.cp); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_tr.cpl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(c, g_me_tr.cpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc); vkCmdDispatch(c, groups, 1, 1); cb_barrier(); g_dispatches++;
}
static const char *const ME_CK[10] = {"dead corners", "indices past the records", "never written", "NaN", "infinite", "largest |component|", "w <= 0", "|w| < 1e-6", "past 1e6", "live corners"};
static int memu_tr_line(uint32_t s, char *o, size_t on) {   // a slot's header and counts as text → 1 when something in it is wrong
    const volatile uint32_t *w = g_me_tr.p + s * ME_TR_S; const me_tr_meta *mt = &g_me_tr.meta[s]; int bad = 0; size_t k = 0;
    #define AP(...) do { int q_ = snprintf(o + k, k < on ? on - k : 0, __VA_ARGS__); if (q_ > 0) k += (size_t)q_; } while (0)
    if (!mt->direct) {
        uint32_t m = w[3]; AP("launch list: mesh dispatch %u x %u x %u, %u launches; indexed draw %u indices x %u instances from %u, vertex offset %d, instance %u; %u launches past the list",
                             w[0], w[1], w[2], w[3], w[4], w[5], w[6], (int32_t)w[7], w[8], w[9]);
        if (w[9]) { bad = 1; AP(" (dropped: DM_VK_MESH_MAX or the arena)"); }
        if (m > mt->cap || w[4] != m * mt->ipw || w[5] != 1 || w[6] || w[7] || w[8]) { bad = 1; AP(" [the arguments disagree: cap %u, %u indices a launch]", mt->cap, mt->ipw); }
    } else AP("%u workgroups, no task", mt->n);
    if (memu_check_on()) {
        const volatile uint32_t *c = w + ME_TR_C; union { uint32_t u; float f; } mx = {c[5]};
        AP("; checked: %u live corners, %u dead", c[9], c[0]);
        for (int i = 1; i < 9; i++) { if (i == 5 || !c[i]) continue; AP(", %s %u", ME_CK[i], c[i]); if (i <= 4 || i == 8) bad = 1; }
        AP(", largest |component| %g", (double)mx.f);
    }
    #undef AP
    return bad;
}
static void memu_tr_scan(void) {   // the replay thread: slots eight presents old are read back (memu_tr_line); a wrong one is logged, the first 40, then a count every 30 s
    uint64_t now = atomic_load(&g_presents);
    while (g_me_tr.chk != g_me_tr.next) {
        uint32_t s = g_me_tr.chk % ME_TR_N; const me_tr_meta *mt = &g_me_tr.meta[s];
        if (mt->present + 8 > now) break;
        g_me_tr.chk++;
        const volatile uint32_t *w = g_me_tr.p + s * ME_TR_S;
        if (w[0] == 0xdeaddeadu && w[4] == 0xdeaddeadu) continue;   // never copied: its submission was not run (or not yet)
        char t[700]; int bad = memu_tr_line(s, t, sizeof t);
        g_me_tr.checked++; g_me_tr.sum_checked++;
        if (bad) { g_me_tr.bad_parts++; g_me_tr.sum_bad++;
            if (g_me_tr.logged < 40) { g_me_tr.logged++; LOG("[RED] [vk] mesh check: present %llu, mesh %s fragment %s: %s", (unsigned long long)mt->present, mt->ms, mt->fs ? mt->fs : "-", t); } }
    }
    uint64_t tn = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    if (tn >= g_me_tr.next_sum) {
        if (g_me_tr.next_sum) LOG("[vk] mesh check: %llu parts read back in the last 30 s, %llu of them wrong (%llu and %llu since the start)", (unsigned long long)g_me_tr.sum_checked,
                                  (unsigned long long)g_me_tr.sum_bad, (unsigned long long)g_me_tr.checked, (unsigned long long)g_me_tr.bad_parts);
        g_me_tr.next_sum = tn + 30000000000ull; g_me_tr.sum_checked = g_me_tr.sum_bad = 0;
    }
}
static void memu_tr_print(uint32_t s) {   // gpu_slow: the slot of a hung or lost submission's part
    if (!g_me_tr.p || s >= ME_TR_N) return;
    const volatile uint32_t *w = g_me_tr.p + s * ME_TR_S;
    if (w[0] == 0xdeaddeadu && w[4] == 0xdeaddeadu) { LOG("[vk]      its launch list header: never copied (the GPU did not get there)"); return; }
    char t[700]; memu_tr_line(s, t, sizeof t); LOG("[vk]      %s", t);
}
// the draw of a part: the fragment shader under the pass-through vertex shader, nidx indices (0: the launch list header's draw arguments)
static int memu_draw(memu_t *m, vshader *fs, const prog_t *fpr, int fpst, const VkDeviceSize r[8], uint32_t nidx, VkDeviceSize ioff, VkDeviceSize args) {   // ioff: the index list's
    // offset (r[3], or the compacted list); args: an indirect draw's arguments (nidx 0: the launch list's words 4-8, or the compacted list's)
    pipe_key k; memset(&k, 0, sizeof k); k.sh[0] = m->pvs; k.sh[1] = fs;
    if (!rp_prepare_(0)) { g_drop[1]++; return 0; }
    g_drawing = 1;
    pipe_key_build(&k, m->verts == 3 ? 4 : m->verts == 2 ? 1 : 0);   // NVN's triangles, lines, points
    g_pg_need = 1; pipe_t *pp = pipe_get(&k); g_pg_need = 0;   // (one still building: bound by the recorder, bf_pipeline_need)
    if (!pp) { g_drop[2]++; return 0; }
    VkDescriptorSet fset = VK_NULL_HANDLE, vset; uint32_t dyn[18];
    dsf_begin(1);   // its textures may name the pass's depth attachment (gfx_vk_dsfeed.inc)
    for (int t = 0;; t++) {
        g_bind_bad = 0; if (!cur()) { g_drop[3]++; return 0; }
        uint64_t dseq = C->seq;
        if (!fs || stage_set(fs, 0, &fset, dyn, fpr, fpst, 0, dseq)) break;
        if (!ds_moved(dseq) || ds_again(t, 0)) { g_drop[3]++; return 0; }
    }
    if (g_bind_bad) { g_drop[4]++; return 0; }
    if (!(vset = memu_set(m->pvs, 1, 0, r + 2, r + 6))) { g_drop[3]++; return 0; }
    dsf_start();
    if (!rp_start()) { g_drop[5]++; return 0; }
    VkCommandBuffer c = C->cb;
    occl_begin();
    pp->last = atomic_load(&g_presents); pp->seq = C->seq;   // (gfx_vk_pheavy.inc)
    if (pp->p) bf_pipeline(c, pp->p); else bf_pipeline_need(c, pp->apw);
    vin_set(c, m->pvs);   // no attribute: an empty vertex input (g_vin_dyn)
    if (pp->alpha) vkCmdPushConstants(c, pp->pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof D.alpha_ref, &D.alpha_ref);   // the alpha test's reference, as vk_draw_
    if (pp->lbpc) { int32_t b0 = 0; vkCmdPushConstants(c, pp->pl, pp->lbpc, SPV_LBASE_PC, 4, &b0); }   // the layer base: none, as vk_draw_ (spv_fit_lbase)
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pp->pl, 0, 1, &vset, 0, NULL);
    if (fs) vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pp->pl, (uint32_t)(fs->set & 3), 1, &fset, fs->ndyn, dyn);
    if (fs && fs->pool && !pool_bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pp->pl)) { g_drop[3]++; return 0; }
    if (fs && fs->gm && g_gm_np) gm_np_bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pp->pl);   // (gfx_vk_gmem_noptr.inc)
    VkViewport v; VkRect2D sc; draw_dyn_state(c, &v, &sc, 0); (void)v; (void)sc;
    bf_ibuf(c, g_me.b, ioff, VK_INDEX_TYPE_UINT32);
    if (nidx) vkCmdDrawIndexed(c, nidx, 1, 0, 0, 0); else vkCmdDrawIndexedIndirect(c, g_me.b, args, 1, 20);
    g_draws++; C->ndraw++; dsf_end();
    if (g_prof_cur >= 0) { prof_rec *pr = &g_prof[g_prof_cur]; pr->draws++; if (!pr->bigvs) { pr->bigvs = m->key; pr->bigfs = fs ? fs->key : NULL; } }   // a pass of mesh draws alone: named by its first (its vertices unknown here)
    return 1;
}
static VkDeviceSize me_up(VkDeviceSize n) { return (n + ME_ALIGN - 1) & ~(VkDeviceSize)(ME_ALIGN - 1); }
// A mesh workgroup's vertex records in vtx, in bytes: recw words a record (spv_meshemu.planes: the components the SPH writes), nrec records. In blocks the pass-through vertex
// shader reads vertex v of workgroup s from block (s * nrec + v) / 32 of recw * 32 words, and the kernel writes its blocks from s * area: the same words when nrec is a
// multiple of 32 (every Ocarina of Time mesh shader's); corners: recw * ipw words. Otherwise, or a res.json without recw: nout vec4s a record, as before (more than enough)
static VkDeviceSize memu_vrec(const memu_t *m) {
    if (m->recw > 0 && m->recw <= m->nout * 4 && (m->corners || m->nrec % 32 == 0)) return (VkDeviceSize)m->nrec * (VkDeviceSize)m->recw * 4;
    return (VkDeviceSize)m->nrec * m->nout * 16;
}
// ---------------- Mesh groups: consecutive task / mesh draws recorded together ----------------
// Each part above is its steps one after another, a full barrier between them, then a pass of its one draw: the GPU runs a part's few small dispatches alone and drains
// after each. Ocarina of Time's save scene at Hyrule Castle (the mac1122 save, the Odin 3) makes 89 parts a frame, 63 of them task parts of 1 to 5 task workgroups, about
// 108 us each of which the work is a small share, 13.5 ms of the 35 ms frame in all; the GPU overlaps dispatches that no barrier separates (two dispatches of 13
// workgroups: 17 us apart with a barrier each, 4 without). So the parts of consecutive draws are bound as they come (their descriptor sets, uniform copies, pipelines and
// dynamic state, each at its draw's own time, from the state then) and recorded together once something else is recorded: the kernels of every part, one barrier, the
// task part's launch and mesh kernel, the compactions, then one pass of all the draws, in their order, each inside the occlusion query it was in.
// A part's room is never less than the serial path's, so a group drops no launch the serial path would make: a part without a task has exactly its workgroups' room, in a
// pool of its own (DM_VK_MESH_POOL_MB, 32 by default); a task part, whose launches only the GPU knows, takes the arena as the serial path lays it out, so a group holds one.
// A draw goes alone (the serial path, the group recorded first) when it takes more than one part, when a stage writes memory or samples one of the
// pass's targets (the serial path ran each part's kernels after the draws before it), when its pass is not a plain one (layered, linear, BC or layer scratch targets), and
// when the depth attachment it samples needs a copy. A group is recorded before any op other than state, counters and render conditions (mg_op_keeps), before anything
// else records into the chunk (cb), before the chunk is submitted, and when a draw cannot join it. DM_VK_MESH_GROUP=0 (env.txt): every part alone, as before
enum { MG_MAX = 64 };
enum { MGW_WRITES, MGW_PARTS, MGW_SIZE, MGW_PASS, MGW_FEED, MGW_DSF, MGW_PREP, MGW_STEPS, MGW_N };   // why a draw went alone
static const char *const MG_WHY[MGW_N] = {"a stage writes memory", "more than one part", "past the pool", "its pass", "samples its targets", "depth copies", "its bindings",
                                            "a kernel's table searches written out"};
typedef struct { VkPipeline p; VkPipelineLayout pl; VkDescriptorSet set, es, ps; uint32_t dyn[18], ndyn, pc[3], wg, gx; int gm; VkBuffer ib; VkDeviceSize ind; const char *key; } mg_k;   // a kernel's dispatch
typedef struct {
    memu_t *m; vshader *ms, *fs, *ts; int ai; VkBuffer b; VkDeviceSize r[8], base, end, ioff, args; uint32_t n, cap, nidx, lpc[5], cpc[9], cg0; int cmp;
    mg_k tk, mk; VkDescriptorSet ls, cs;   // the task kernel (a task part), the mesh kernel; meshlaunch.comp's and meshcompact.comp's sets
    pipe_t *pp; VkDescriptorSet vset, fset, fps; uint32_t fdyn[18], fndyn; int fgm, dsw, qb, qe; float alpha; dyn_v dv; VkQueryControlFlags qf;
    VkPipeline vp; VkPipelineLayout vpl; int valpha; VkShaderStageFlags vlbpc; void *apw;   // the draw's pipeline as pipe_get gave it (pp is shared: a failed build zeroes it,
    // apw_take), or its build still running, which the part holds a reference to from when it joins the group until the group is recorded (the recorder binds it, bf_pipeline_need)
} mg_part;
static struct { mg_part p[MG_MAX], t; int n; uint32_t amask; VkDeviceSize used; uint64_t seq; p_set_rt rt; VkRenderPass rp; VkFramebuffer fb; __typeof__(P) pass;
                VkBuffer b; VkDeviceMemory mem; VkDeviceSize size; int bad; } g_mg;
static uint64_t g_mg_groups, g_mg_parts, g_mg_alone, g_mg_why[MGW_N], g_mg_fl[4], g_mg_swap, g_mg_lost;
static int mg_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_MESH_GROUP"); v = !(e && *e == '0') && !vk_safe();
        if (v && (memu_tr_on() || memu_compact_on() == 2 || bc_on() || getenv("DM_VK_MESH_NODRAW") || !tex_once())) { v = 0; LOG("[vk] mesh groups off: a task / mesh diagnostic is on"); }
        else if (!v) LOG("[vk] DM_VK_MESH_GROUP=0: every task / mesh draw part recorded alone, as before"); }
    return v && !dump_on() && !rdump_on();
}
static int mg_pool(void) {   // the parts without a task's pool, made at the first group
    if (g_mg.b || g_mg.bad) return !g_mg.bad;
    g_mg.bad = 1; const char *e = getenv("DM_VK_MESH_POOL_MB"); VkDeviceSize mb = e && *e ? (VkDeviceSize)atoi(e) : 32; if (!mb) return 0;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = mb << 20, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT};
    if (mg_diag() & 16) bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT_KHR;
    if (mg_diag() & 4) bi.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(g_vk.dev, &bi, NULL, &g_mg.b) != VK_SUCCESS) { g_mg.b = VK_NULL_HANDLE; RED_ONCE(185, "mesh groups: no pool buffer: draws without a task go alone"); return 0; }
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(g_vk.dev, g_mg.b, &rq);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = rq.size, .memoryTypeIndex = vkb_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VkMemoryAllocateFlagsInfo fi = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT_KHR}; if (mg_diag() & 16) ai.pNext = &fi;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g_vk.dev, &ai, NULL, &g_mg.mem) != VK_SUCCESS || vkBindBufferMemory(g_vk.dev, g_mg.b, g_mg.mem, 0) != VK_SUCCESS) {
        vkDestroyBuffer(g_vk.dev, g_mg.b, NULL); g_mg.b = VK_NULL_HANDLE; RED_ONCE(185, "mesh groups: no pool memory: draws without a task go alone"); return 0; }
    g_mg.size = mb << 20; g_mg.bad = 0; mg_addr("the pool", g_mg.b, g_mg.size);
    if (mg_diag() & 4) { VkCommandBuffer c = cb(); if (c) { vkCmdFillBuffer(c, g_mg.b, 0, VK_WHOLE_SIZE, 0); cb_barrier(); } }
    LOG("[vk] mesh groups: a %llu MB pool for the outputs of draws without a task shader (DM_VK_MESH_POOL_MB)", (unsigned long long)mb);
    return 1;
}
// DM_VK_MESH_TASK_ARENAS=<n> (env.txt): a group holds up to n task parts, each in an arena of its own the size of the compute form's (DM_VK_MESH_ARENA_MB), the others
// made at their first use: n - 1 more arenas of GPU memory. By default MG_TASKS_BIG on a device with MG_TASKS_GIB of RAM or more, else 1: in Ocarina of Time's save
// scene on the Odin 3 (14.8 GiB, Qualcomm's driver) one took the GPU from 34.5-34.6 ms a frame to 34.0-34.2, four to 32.1-32.3 and eight to 31.6 (p90 32.2 at the
// 4-refresh hold against 32.7-32.8 with four, where 30 fps needs 32.4), for 448 MB more (MemAvailable 3.7 GB at least, against 4.1 without); a phone with less is short
// of memory for the game already (its texture pools go to a file there, gfx_vk_fileback.inc FB_AUTO_GIB)
enum { MG_TASKS_GIB = 14, MG_TASKS_BIG = 8 };
static int mg_tasks(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_VK_MESH_TASK_ARENAS");
        if (e && *e) v = atoi(e) > 1 ? atoi(e) : 1;
        else { int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC); char b[256] = ""; ssize_t n = fd >= 0 ? read(fd, b, sizeof b - 1) : -1; if (fd >= 0) close(fd); if (n > 0) b[n] = 0;
               const char *m = strstr(b, "MemTotal:"); uint64_t kb = m ? strtoull(m + 9, NULL, 10) : 0; v = kb >= (uint64_t)MG_TASKS_GIB << 20 ? MG_TASKS_BIG : 1;
               LOG("[vk] mesh groups: %.1f GiB of RAM: up to %d task part%s a group (DM_VK_MESH_TASK_ARENAS; %d from %d GiB)", kb / 1048576.0, v, v > 1 ? "s" : "", MG_TASKS_BIG, MG_TASKS_GIB); }
        if (v > 8) v = 8;
        if (v > 1 && e && *e) LOG("[vk] mesh groups: up to %d task parts a group, each in an arena of its own (DM_VK_MESH_TASK_ARENAS)", v); }
    return v;
}
static struct { VkBuffer b; VkDeviceMemory m; int bad; } g_mg_ar[8];
static VkBuffer mg_arena(int i) {   // task arena i: 0 the compute form's own (memu_arena), the others as large → VK_NULL_HANDLE none
    if (!i) return g_me.b;
    if (g_mg_ar[i].b || g_mg_ar[i].bad) return g_mg_ar[i].b;
    g_mg_ar[i].bad = 1;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = g_me.size, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT};
    if (mg_diag() & 16) bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT_KHR;
    VkBuffer b; if (vkCreateBuffer(g_vk.dev, &bi, NULL, &b) != VK_SUCCESS) { RED_ONCE(188, "mesh groups: no buffer for a task arena: fewer task parts a group"); return VK_NULL_HANDLE; }
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(g_vk.dev, b, &rq);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = rq.size, .memoryTypeIndex = vkb_mem_type(rq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    VkMemoryAllocateFlagsInfo fi = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT_KHR}; if (mg_diag() & 16) ai.pNext = &fi;
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(g_vk.dev, &ai, NULL, &g_mg_ar[i].m) != VK_SUCCESS || vkBindBufferMemory(g_vk.dev, b, g_mg_ar[i].m, 0) != VK_SUCCESS) {
        vkDestroyBuffer(g_vk.dev, b, NULL); RED_ONCE(188, "mesh groups: no memory for a task arena: fewer task parts a group"); return VK_NULL_HANDLE; }
    g_mg_ar[i].b = b; g_mg_ar[i].bad = 0; mg_addr("a task arena", b, g_me.size); return b;
}
// occl_end while a group is pending: the query open since its last draw ends after that draw
static void mg_occl_end(void) { if (g_q_act >= 0 && g_mg.n) g_mg.p[g_mg.n - 1].qe = g_q_act; g_q_act = -1; }
// the op leaves a pending group as it is: state the group's draws took their copies of, counters and conditions kept on the CPU (samples-passed reports: their query
// ends after the group's last draw, mg_occl_end), task / mesh draws, which join it or record it first themselves (mg_try)
static int mg_op_keeps(const op_hdr *h, const uint8_t *a) {
    switch (h->op) {
        case OP_JUMP: case OP_UPDATE_UB: case OP_RESET_COUNTER: case OP_RENDER_COND: case OP_SCISSOR: case OP_VP_SWIZZLE: case OP_BEGIN: return 1;
        case OP_REPORT_COUNTER: { uint64_t t; memcpy(&t, a, 8); return t == NVN_COUNTER_TYPE_SAMPLES_PASSED; }
        case OP_DRAW: { p_draw t; const p_draw *dw = draw_rec(a, h->size, &t); return dw->prim == DM_PRIM_MESH_TASKS && !g_mesh; }
        default: return draw_state_is(h->op);
    }
}
static void mg_kemit(VkCommandBuffer c, const mg_k *k) {   // as memu_kernel records it, without its barriers (but one before it when it and another since the last use scratch memory)
    cs_scratch_order(k->p);
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, k->p);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, k->pl, 0, 1, &k->set, k->ndyn, k->dyn);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, k->pl, 1, 1, &k->es, 0, NULL);
    if (k->ps) { vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, k->pl, POOL_SET, 1, &k->ps, 0, NULL); g_pool_draws++; }   // (pool_bind)
    if (k->gm) gm_np_bind(c, VK_PIPELINE_BIND_POINT_COMPUTE, k->pl);
    vkCmdPushConstants(c, k->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, ME_PC, k->pc);
    if (k->wg) vkCmdDispatch(c, k->wg, 1, 1); else vkCmdDispatchIndirect(c, k->ib, k->ind);
    crumb(k->wg ? 'c' : 'C', k->key, NULL, k->gx, k->wg ? 1 : 0); g_dispatches++; C->ndraw++;
}
static void mg_unref(int n) { for (int i = 0; i < n; i++) if (g_mg.p[i].apw) { apw_unref(g_mg.p[i].apw); g_mg.p[i].apw = NULL; } }   // the parts' pending builds let go
static void mg_emit(int n) {
    VkCommandBuffer c = cb();   // (g_mg_emit: no flush again)
    if (!c || C->seq != g_mg.seq) { g_mg_lost += (uint64_t)n; mg_unref(n); RED_ONCE(186, "mesh groups: a group's chunk was gone when it was recorded: its %d draws dropped", n); return; }
    cb_barrier();   // after everything before: the passes before read the arena and the pool
    int nt = 0; for (int i = 0; i < n; i++) nt += g_mg.p[i].ts != NULL;
    int pi = memu_prof_begin(c, "mesh group kernels", (uint32_t)n);   // the task part's task kernel, the other parts' mesh kernels
    int d1 = mg_diag() & 1;
    for (int i = 0; i < n; i++) { mg_part *p = &g_mg.p[i]; mg_kemit(c, p->ts ? &p->tk : &p->mk); if (d1) cb_barrier(); }
    memu_prof_end(c, pi); cb_barrier();
    if (nt) {   // the task parts' launch lists, then their mesh kernels
        pi = memu_prof_begin(c, "meshlaunch", (uint32_t)nt);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_launch);
        for (int i = 0; i < n; i++) { mg_part *tp = &g_mg.p[i]; if (!tp->ts) continue;
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_lpl, 0, 1, &tp->ls, 0, NULL);
            vkCmdPushConstants(c, g_me_lpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof tp->lpc, tp->lpc); cs_scratch_order(g_me_launch); vkCmdDispatch(c, 1, 1, 1); g_dispatches++; crumb('c', "meshlaunch", NULL, 1, 1); if (d1) cb_barrier(); }
        memu_prof_end(c, pi); cb_barrier();
        pi = memu_prof_begin(c, "mesh group tasks' mesh kernels", (uint32_t)nt);
        for (int i = 0; i < n; i++) if (g_mg.p[i].ts) { mg_kemit(c, &g_mg.p[i].mk); if (d1) cb_barrier(); }
        memu_prof_end(c, pi); cb_barrier();
    }
    int ncmp = 0; for (int i = 0; i < n; i++) ncmp += g_mg.p[i].cmp;
    if (ncmp) {   // memu_compact's three steps, each over every part that compacts
        VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        VkPipelineStageFlags cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ci = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
        pi = memu_prof_begin(c, "meshcompact", (uint32_t)ncmp);
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_cmp);
        for (uint32_t mode = 0; mode < 3; mode++) {
            for (int i = 0; i < n; i++) { mg_part *p = &g_mg.p[i]; if (!p->cmp) continue;
                p->cpc[0] = mode; vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_me_cmpl, 0, 1, &p->cs, 0, NULL);
                vkCmdPushConstants(c, g_me_cmpl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p->cpc, p->cpc); cs_scratch_order(g_me_cmp);
                if (mode == 0) vkCmdDispatch(c, p->cg0, 1, 1); else if (mode == 1) vkCmdDispatch(c, 1, 1, 1); else vkCmdDispatchIndirect(c, p->b, p->args + 20);
                g_dispatches++; if (mode == 2) crumb('c', "meshcompact", NULL, p->cg0, 1); if (d1) cb_barrier(); }
            if (mode < 2) vkCmdPipelineBarrier(c, cs, ci, 0, 1, &mb, 0, NULL, 0, NULL);
        }
        memu_prof_end(c, pi); cb_barrier();
    }
    if (!rp_start()) {   // the draws dropped; their queries still begun and ended (outside a pass: no samples), so that every query the chunk took is read back
        g_drop[5] += (uint64_t)n; g_mg_lost += (uint64_t)n; c = C->cb;
        for (int i = 0; i < n; i++) { mg_part *p = &g_mg.p[i]; ME_SKIP(MS_DRAW);
            if (p->qb >= 0) vkCmdBeginQuery(c, C->qp, (uint32_t)p->qb, p->qf);
            if (p->qe >= 0) vkCmdEndQuery(c, C->qp, (uint32_t)p->qe); }
        if (g_q_act >= 0) { vkCmdEndQuery(c, C->qp, (uint32_t)g_q_act); g_q_act = -1; }
        mg_unref(n); return; }
    for (int i = 0; i < n; i++) {   // memu_draw's bindings and draw, from what each draw took
        mg_part *p = &g_mg.p[i]; memu_t *m = p->m; pipe_t *pp = p->pp; c = C->cb;
        if (p->qb >= 0) vkCmdBeginQuery(c, C->qp, (uint32_t)p->qb, p->qf);
        if (pp->p == p->vp) { pp->last = atomic_load(&g_presents); pp->seq = C->seq; }   // (gfx_vk_pheavy.inc)
        if (p->vp) bf_pipeline(c, p->vp); else { bf_pipeline_need(c, p->apw); apw_unref(p->apw); p->apw = NULL; }   // (the recorder took its own reference)
        vin_set(c, m->pvs);
        VkPipelineLayout pl = p->vpl;
        if (p->valpha) vkCmdPushConstants(c, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof p->alpha, &p->alpha);
        if (p->vlbpc) { int32_t b0 = 0; vkCmdPushConstants(c, pl, p->vlbpc, SPV_LBASE_PC, 4, &b0); }
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &p->vset, 0, NULL);
        if (p->fs) vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, (uint32_t)(p->fs->set & 3), 1, &p->fset, p->fndyn, p->fdyn);
        if (p->fps) { vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, POOL_SET, 1, &p->fps, 0, NULL); g_pool_draws++; }   // (pool_bind)
        if (p->fgm) gm_np_bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, pl);
        draw_dyn_put(c, &p->dv);
        bf_ibuf(c, p->b, p->ioff, VK_INDEX_TYPE_UINT32);
        if (p->nidx) vkCmdDrawIndexed(c, p->nidx, 1, 0, 0, 0); else vkCmdDrawIndexedIndirect(c, p->b, p->args, 1, 20);
        g_draws++; C->ndraw++; if (p->dsw > 0) P.dwrote = 1;   // (dsf_end)
        if (g_prof_cur >= 0) { prof_rec *pr = &g_prof[g_prof_cur]; pr->draws++; if (!pr->bigvs) { pr->bigvs = m->key; pr->bigfs = p->fs ? p->fs->key : NULL; } }
        crumb('M', p->ms->key, p->fs ? p->fs->key : NULL, p->n, 0);
        if (p->qe >= 0) vkCmdEndQuery(c, C->qp, (uint32_t)p->qe);
        g_me_parts++; g_me_draws++;
    }
}
// the pending group recorded. why: 0 an op, 1 another recording (cb), 2 the chunk's submission, 3 a draw that could not join it
static void mg_flush(int why) {
    if (!g_mg_pend || g_mg_emit) return;
    g_mg_emit = 1; g_mg_fl[why & 3]++;
    // The group's own pass when the pass now is another: a draw that could not join prepared other targets, or rp_prepare_ is resolving the targets again (it cleared P's,
    // and vt_destroy is about to free one of the group's: mg_holds)
    int n = g_mg.n, swap = P.rp != g_mg.rp || P.fb != g_mg.fb || P.dv != g_mg.pass.dv || memcmp(P.cv, g_mg.pass.cv, sizeof P.cv);
    static __typeof__(P) now;   // (the pass now: back after the group's)
    lsc_pend_t lsc[8]; __typeof__(g_bcrt_pend) bcrt;
    if (swap) { g_mg_swap++;
        now = P; P = g_mg.pass; memcpy(lsc, g_lsc_pend, sizeof lsc); memset(g_lsc_pend, 0, sizeof g_lsc_pend); memcpy(&bcrt, g_bcrt_pend, sizeof bcrt); memset(g_bcrt_pend, 0, sizeof g_bcrt_pend); }
    mg_emit(n);
    if (swap) { rp_end(); g_mg.pass = P; P = now; memcpy(g_lsc_pend, lsc, sizeof lsc); memcpy(g_bcrt_pend, &bcrt, sizeof bcrt); }
    g_mg.n = 0; g_mg.amask = 0; g_mg.used = 0; g_mg_pend = 0; g_mg_emit = 0;
}
// vt_destroy: v is one of the pending group's targets (its copy of the pass names it): the group is recorded first (gfx_vk.c)
static int mg_holds(const void *v) {
    if (!g_mg_pend || g_mg_emit) return 0;
    if (g_mg.pass.dv == v) return 1;
    for (int i = 0; i < 8; i++) if (g_mg.pass.cv[i] == v) return 1;
    return 0;
}
// a kernel's dispatch bound, as memu_kernel binds it (its sets from the chunk of seq)
static int mg_kprep(mg_k *k, vshader *s, const prog_t *pr, int pst, VkBuffer b, const VkDeviceSize r[8], uint32_t first, uint32_t groups, VkDeviceSize ind, uint32_t most,
                    VkDeviceSize spill, uint64_t seq) {
    memu_t *m = s->memu;
    g_cdim[0] = groups ? groups : most; g_cdim[1] = g_cdim[2] = 1;
    g_tgs_b = s->tgs ? b : VK_NULL_HANDLE; g_tgs_off = spill;
    g_bind_bad = 0; int got = cur() && stage_set(s, 0, &k->set, k->dyn, pr, pst, 0, seq);
    g_tgs_b = VK_NULL_HANDLE;
    if (!got || g_bind_bad || !C || C->seq != seq || !(k->es = memu_set_b(&g_me_kset, 4, ME_KBIND, b, r, r + 4))) return 0;
    k->ps = VK_NULL_HANDLE; if (s->pool) { if (!pool_pick() || C->seq != seq) return 0; k->ps = g_pbind_set; }   // the chunk's pool set, bound when the group is recorded
    k->p = m->p; k->pl = m->pl; k->ndyn = (uint32_t)s->ndyn; k->gm = s->gm && g_gm_np; k->ib = b; k->ind = ind; k->key = s->key;
    k->pc[0] = first; k->pc[1] = 0; k->pc[2] = groups; k->wg = groups ? (groups + (uint32_t)m->pack - 1) / (uint32_t)m->pack : 0;
    k->gx = groups ? k->wg : (most + (uint32_t)m->pack - 1) / (uint32_t)m->pack;
    return 1;
}
// the part of a draw of count workgroups from first laid out (a task part in the arena as the serial path lays it out, else at base in the pool) and bound
static int mg_prep(mg_part *p, int ai, const p_draw *dw, memu_t *m, vshader *ms, vshader *fs, vshader *ts, const prog_t *const ppr[3], const int pst[3], VkDeviceSize vrec, VkDeviceSize per,
                   VkDeviceSize usable, uint32_t cap_max, int cmp, uint64_t seq) {
    memset(p, 0, sizeof *p); p->ai = ai; p->m = m; p->ms = ms; p->fs = fs; p->ts = ts; p->qb = p->qe = -1;
    uint32_t n = (uint32_t)dw->count, first = (uint32_t)dw->first, cap; VkDeviceSize *r = p->r;
    if (ts) {
        if (!(p->b = mg_arena(ai))) return 0;
        p->base = 0; r[4] = me_up((VkDeviceSize)n * ts->memu->pay * 4);
        uint64_t room = (usable - r[4] - ME_HDR * 4) / per; cap = room < cap_max ? (uint32_t)room : cap_max; if (cap > 65535) cap = 65535;
        r[5] = me_up(((VkDeviceSize)ME_HDR + 2ull * cap) * 4);
    } else { p->b = g_mg.b; p->base = g_mg.used; cap = n; r[4] = r[5] = ME_ALIGN; }
    r[6] = (VkDeviceSize)cap * vrec; r[7] = (VkDeviceSize)cap * m->ipw * 4;
    r[0] = p->base; r[1] = me_up(r[0] + r[4]); r[2] = me_up(r[1] + r[5]); r[3] = me_up(r[2] + r[6]);
    VkDeviceSize sp = me_up(r[3] + r[7]), cidx = me_up(sp + (VkDeviceSize)cap * ms->tgs), cnt = me_up(cidx + r[7]);
    p->end = me_up(cnt + (64ull + cap) * 4); p->cap = cap; p->n = n;
    if (ts) {
        if (!mg_kprep(&p->tk, ts, ppr[2], pst[2], p->b, r, first, n, 0, n, r[2], seq)) return 0;
        if (!(p->ls = memu_set_b(&g_me_lset, 2, 0, p->b, r, r + 4))) return 0;
        p->lpc[0] = n; p->lpc[1] = (uint32_t)ts->memu->pay; p->lpc[2] = cap; p->lpc[3] = (uint32_t)m->ipw; p->lpc[4] = (uint32_t)m->pack;
        if (!mg_kprep(&p->mk, ms, ppr[0], pst[0], p->b, r, 0, 0, r[1], cap, sp, seq)) return 0;
    } else if (!mg_kprep(&p->mk, ms, ppr[0], pst[0], p->b, r, first, n, 0, n, sp, seq)) return 0;
    p->cmp = cmp == 1 && (ts || n) && memu_cmp_ready();
    if (p->cmp) {
        VkDeviceSize all[2] = {0, 0}, len[2] = {VK_WHOLE_SIZE, VK_WHOLE_SIZE};
        if (!(p->cs = memu_set_b(&g_me_lset, 2, 0, p->b, all, len))) return 0;
        uint32_t pc[9] = {0, ts ? (uint32_t)(r[1] / 4) : UINT32_MAX, ts ? 0 : n, (uint32_t)m->ipw, (uint32_t)(m->verts > 0 ? m->verts : 1), (uint32_t)(r[3] / 4), (uint32_t)(cidx / 4),
                          (uint32_t)(cnt / 4), ts ? cap : n};
        memcpy(p->cpc, pc, sizeof pc); p->cg0 = ((ts ? cap : n) + 255) / 256;
    }
    p->nidx = p->cmp || ts ? 0 : n * (uint32_t)m->ipw; p->ioff = p->cmp ? cidx : r[3]; p->args = p->cmp ? cnt : r[1] + 16;
    // the draw, as memu_draw binds it
    pipe_key k; memset(&k, 0, sizeof k); k.sh[0] = m->pvs; k.sh[1] = fs;
    if (!rp_prepare_(0)) return 0;
    g_drawing = 1;
    pipe_key_build(&k, m->verts == 3 ? 4 : m->verts == 2 ? 1 : 0);
    g_pg_need = 1; p->pp = pipe_get(&k); g_pg_need = 0; if (!p->pp) return 0;
    p->pp->last = atomic_load(&g_presents); p->pp->seq = seq;   // in use from here (gfx_vk_pheavy.inc)
    p->vp = p->pp->p; p->vpl = p->pp->pl; p->valpha = p->pp->alpha; p->vlbpc = p->pp->lbpc; p->apw = p->vp ? NULL : p->pp->apw;
    if (!p->vp && !p->apw) return 0;
    dsf_begin(1); p->dsw = g_dsf_dsw;
    g_bind_bad = 0; if (fs && (!cur() || !stage_set(fs, 0, &p->fset, p->fdyn, ppr[1], pst[1], 0, seq))) return 0;
    if (g_bind_bad || !C || C->seq != seq || !(p->vset = memu_set_b(m->pvs, 1, 0, p->b, r + 2, r + 6))) return 0;
    if (fs && fs->pool) { if (!pool_pick() || C->seq != seq) return 0; p->fps = g_pbind_set; }
    p->fndyn = fs ? (uint32_t)fs->ndyn : 0; p->fgm = fs && fs->gm && g_gm_np;
    p->alpha = D.alpha_ref; draw_dyn_get(&p->dv, 0);
    return 1;
}
// a texture or image a stage of the draw reads (as stage_textures kept them, g_tc) is one of the prepared pass's targets
static int mg_feeds(void) {
    for (int k = 0; k < 5; k++) { const tc_stage *t = &g_tc[k]; if (!t->s) continue;
        for (int i = 0; i < t->n; i++) { const vtex *v = t->e[i].v; if (!v) continue;
            if (v == P.dv) return 1;
            for (int j = 0; j < 8; j++) if (v == P.cv[j]) return 1; } }
    return 0;
}
static int mg_plain(void) {   // the prepared pass: one layer, no linear, BC-shadowed or scratch-layer target
    if (P.layered || P.layers > 1) return 0;
    for (int i = 0; i < 8; i++) {
        if (g_bcrt_pend[i].sh || g_lsc_pend[i].sc || P.snap[i]) return 0;
        if (P.cv[i] && (P.cv[i]->desc.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) return 0;
    }
    return 1;
}
// A kernel whose module still searches the pool table in 13 steps written out (lmod steps: DM_SPV_GMLOOP=0, a twin made after the driver refused the rewritten module,
// or a search spv_gmloop could not rewrite) is never run beside another part's: on the Odin 3 (Adreno 830, Qualcomm's driver 0.800.72) groups of such kernels lost the
// GPU as Ocarina of Time's save loaded (a read of an unmapped address, a 2 s timeout) in 8 of 22 runs on 2026-12-04 and again on 2026-12-07 (3 of 7, 5 of 10 with
// the patch's later fixes), and with the searches as loops (spv_gmloop, 5e0e8ced) in none of 22; the same build with DM_SPV_GMLOOP=0 lost it in its first run. The
// group's first kernels were 73dc0b90c4082e43 (74,963 instructions with the steps, 35,712 with the loop), eed1add7c89f5d34 and 17c8ab6419068d4b. Why overlapping
// kernels that size fault is not known (no GPC error, the hung command buffer not in the KGSL snapshot)
static int mg_steps(const vshader *s) { if (!s || !s->mod) return 0; lmod *l = s->mod, *t = atomic_load(&l->lite); if (t) l = t; return l->steps; }
// vk_memu_draw_, after the draw's syncs and its kernels' pipelines, its pass prepared: → 1 the draw is in the pending group, 0 it goes alone (any pending group recorded first)
static int mg_try(const p_draw *dw, memu_t *m, vshader *ms, vshader *fs, vshader *ts, const prog_t *const ppr[3], const int pst[3], VkDeviceSize vrec, VkDeviceSize per,
                  VkDeviceSize usable, uint32_t tmax, uint32_t cap_max, int cmp) {
    if (!mg_on()) { mg_flush(3); return 0; }
    int why = -1; vshader *st[3] = {ms, fs, ts};
    for (int k = 0; k < 3; k++) if (st[k] && rd_writes(st[k])) why = MGW_WRITES;
    uint32_t n = (uint32_t)dw->count; VkDeviceSize need = 0;
    if (why < 0) {   // one part, as the serial path would make it
        VkDeviceSize r4 = ts ? me_up((VkDeviceSize)n * ts->memu->pay * 4) : ME_ALIGN;
        uint64_t room = (usable - r4 - (ts ? ME_HDR * 4 : ME_ALIGN)) / per; uint32_t cap = room < cap_max ? (uint32_t)room : cap_max; if (cap > 65535) cap = 65535;
        if (!cap || (ts ? n > tmax : n > cap)) why = MGW_PARTS;
        else if (!ts) {   // the pool's room for it, as mg_prep lays it out
            VkDeviceSize a = me_up(ME_ALIGN) + me_up(ME_ALIGN), r6 = (VkDeviceSize)n * vrec, r7 = (VkDeviceSize)n * m->ipw * 4;
            need = me_up(me_up(me_up(me_up(a + r6) + r7) + (VkDeviceSize)n * ms->tgs) + r7) + me_up((64ull + n) * 4) + ME_ALIGN;
            if (!mg_pool() || need > g_mg.size) why = MGW_SIZE;
        }
    }
    if (why < 0 && (mg_steps(ms) || mg_steps(ts))) why = MGW_STEPS;
    if (why < 0 && !mg_plain()) why = MGW_PASS;
    if (why < 0 && (mg_feeds() || ms->pool || (ts && ts->pool))) why = MGW_FEED;   // (a kernel reading the texture pool by ID may read a target an earlier draw of the group writes)
    if (why >= 0) { g_mg_why[why]++; g_mg_alone++; mg_flush(3); return 0; }
    if (g_mg_pend && (g_mg.n == MG_MAX || (!ts && g_mg.used + need > g_mg.size))) mg_flush(3);
    if ((mg_diag() & 2) && g_mg_pend && (ts || g_mg.amask)) mg_flush(3);   // (DM_VK_MESH_GROUP_DIAG 2: a task part alone)
    int ai = 0;   // a task part's arena: the first the pending group has not taken
    if (ts && g_mg_pend) { while (ai < mg_tasks() && (g_mg.amask >> ai & 1)) ai++;
        if (ai == mg_tasks() || !mg_arena(ai)) { mg_flush(3); ai = 0; } }
    uint64_t dsf0 = g_dsf_copies + g_dsf_reuse + g_dsf_rsplit + g_dsf_wsplit + g_dsf_direct;
    mg_part *p = &g_mg.t;
    for (int t = 0;; t++) {
        // the serial path's rp_end before a part's kernels (in a group the pass is not begun), and the chunk's recording opened: opening it resets the query count occl_take takes from
        if (!g_mg_pend && !cb()) { g_mg_why[MGW_PREP]++; g_mg_alone++; return 0; }
        tc_clear();
        if (!cur()) { g_mg_why[MGW_PREP]++; g_mg_alone++; mg_flush(3); return 0; }
        uint64_t seq = C->seq;
        int ok = mg_prep(p, ai, dw, m, ms, fs, ts, ppr, pst, vrec, per, usable, cap_max, cmp, seq);
        if (ok && C && C->seq == seq) break;
        if (!t && (!C || C->seq != seq)) continue;   // a sync closed the chunk its sets came from: bound again from the next (as memu_kernel)
        g_mg_why[MGW_PREP]++; g_mg_alone++; mg_flush(3); return 0;   // the serial path makes it, or fails as it would have
    }
    if (g_dsf_read || g_dsf_copies + g_dsf_reuse + g_dsf_rsplit + g_dsf_wsplit + g_dsf_direct != dsf0 || !mg_plain()) {
        g_mg_why[MGW_DSF]++; g_mg_alone++; mg_flush(3); return 0; }
    if (g_mg_pend && (P.rp != g_mg.rp || P.fb != g_mg.fb)) mg_flush(3);   // (another pass: mg_flush records the group in its own)
    if (g_mg_pend) { if (g_q_act >= 0) g_mg.p[g_mg.n - 1].qe = g_q_act; g_q_act = -1; }   // the serial path's rp_end before this part's kernels: the query of the draw before ends
    p->qb = occl_take(&p->qf);
    if (!g_mg_pend) { g_mg.n = 0; g_mg.amask = 0; g_mg.used = 0; g_mg.seq = C->seq; memcpy(&g_mg.rt, &R.rt, sizeof R.rt); g_mg.rp = P.rp; g_mg.fb = P.fb; g_mg.pass = P; g_mg_pend = 1;
        if (!g_mg_groups++) LOG("[vk] mesh groups: the first, from task %s mesh %s fragment %s (DM_VK_MESH_GROUP=0: every part alone)", ts ? ts->key : "-", ms->key, fs ? fs->key : "-"); }
    if (!ts && p->end > g_mg.used) g_mg.used = p->end + ((mg_diag() & 8) ? (VkDeviceSize)1 << 20 : 0);   // (laid out before a recording flushed the group: kept clear of it)
    if (ts) g_mg.amask |= 1u << p->ai;   // (kept by its part when a recording flushed the group it was laid out for)
    if (p->apw) atomic_fetch_add(&((apw_t *)p->apw)->refs, 1);   // (held until the group is recorded: mg_emit, mg_unref)
    g_mg.p[g_mg.n++] = *p; g_mg_parts++;
    return 1;
}
static void mg_stats(void) {
    if (!g_mg_groups && !g_mg_alone) return;
    char w[400]; size_t o = 0; w[0] = 0;
    for (int i = 0; i < MGW_N; i++) if (g_mg_why[i] && o < sizeof w) o += (size_t)snprintf(w + o, sizeof w - o, "%s%s %llu", o ? ", " : "", MG_WHY[i], (unsigned long long)g_mg_why[i]);
    LOG("[vk] mesh groups: %llu draws in %llu groups, %llu alone (%s); recorded before an op %llu, another recording %llu, a submission %llu, a draw %llu times; %llu passes swapped, %llu draws lost (cumulative; DM_VK_MESH_GROUP)",
        (unsigned long long)g_mg_parts, (unsigned long long)g_mg_groups, (unsigned long long)g_mg_alone, o ? w : "none", (unsigned long long)g_mg_fl[0], (unsigned long long)g_mg_fl[1],
        (unsigned long long)g_mg_fl[2], (unsigned long long)g_mg_fl[3], (unsigned long long)g_mg_swap, (unsigned long long)g_mg_lost);
}
static int vk_memu_draw_(const p_draw *dw) {
    if (!g_d_init) draw_state_reset();
    vshader *sh[3] = {0}; int pst[3] = {-1, -1, -1}; const prog_t *ppr[3] = {0};
    const prog_t *src[3] = {D.bst[4], D.bst[1], D.bst[3]}; const int want[3] = {SH_MS, SH_PS, SH_TK};   // mesh, fragment, task (gfx_vk_mesh.inc's order)
    for (int q = 0; q < 3; q++) { const prog_t *pr = src[q]; if (!pr) continue;
        for (unsigned i = 0; i < pr->nstage && i < 6; i++) {
            uint8_t key[8]; char hx[17]; if (!prog_key(pr, i, key)) continue; key_hex(key, hx);
            vshader *s = sh_get(hx); if (!s) { g_drop[0]++; ME_SKIP(MS_SHADER); return 0; }
            if (s->stage != want[q]) continue;
            sh[q] = s; pst[q] = (int)i; ppr[q] = pr; break;
        } }
    vshader *ms = sh[0], *fs = sh[1], *ts = sh[2];
    if (rdump_on()) LOG("[rdump] present %llu after pass %d: mesh draw %s fs %s task %s count %d first %d", (unsigned long long)atomic_load(&g_presents) + 1, g_rd_passes,
                        ms ? ms->key : "-", fs ? fs->key : "-", ts ? ts->key : "-", dw->count, dw->first);   // DM_VK_RDUMP: which mesh draws, with what counts
    if (!ms) { RED_ONCE(160, "DrawMeshTasks with no mesh shader bound: draw skipped"); return 0; }
    memu_t *m = ms->memu; if (!m || !m->pvs) { ME_SKIP(MS_FORM); return 0; }
    if (m->task && (!ts || !ts->memu)) { RED_ONCE(180, "mesh shader %s takes a task shader's payload, and its program has no task shader in compute form: draw skipped", ms->key); ME_SKIP(MS_TASK); return 0; }
    if (!m->task) ts = NULL;
    if (!memu_arena() || !memu_kernels()) { g_drop[2]++; ME_SKIP(MS_ARENA); return 0; }
    { vshader *vw[4] = {ms, fs, ts, NULL}; draw_view(vw, NULL, 0);   // what the stages read of guest memory: pending GPU writes to it land first
      for (int i = 0; i < 3; i++) if (vw[i]) stage_textures(vw[i]);
      if (ms->pool || (fs && fs->pool) || (ts && ts->pool)) pool_sync(); }
    {   // the kernels' pipelines (memu_cpipe): from the driver's cache, else built in the background and the draw left out meanwhile; on a target a graphics pipeline would
        // build at once for (apipe_ok, on the draw's pass), waited for within the present's budget
        if (g_mg_pend && memcmp(&R.rt, &g_mg.rt, sizeof R.rt)) mg_flush(3);   // (other targets: the pending group's pass first)
        if (!rp_prepare_(0)) { g_drop[1]++; ME_SKIP(MS_PASS); return 0; }
        pipe_key ak; memset(&ak, 0, sizeof ak); int bg = apipe_ok(&ak);
        int km = memu_cpipe(ms), kt = ts ? memu_cpipe(ts) : 1;   // (both asked for first, so both build at once)
        if (!bg) { if (km < 0) km = memu_cpipe_wait(ms); if (kt < 0) kt = memu_cpipe_wait(ts); }
        if (!km || !kt) { g_drop[2]++; ME_SKIP(MS_KPIPE); return 0; }
        if (km < 0 || kt < 0) { g_me_left++; return 1; }
    }
    // A part's room. Each mesh workgroup takes its vertex records (memu_vrec), its indices and its shared memory when that is in a storage buffer (memu_kernel); a task part
    // first takes its payloads, at most a quarter of the arena, and its launch list, 8 bytes a mesh workgroup. Half the arena was kept for the payloads and every record
    // was nout * 16 bytes: Ocarina of Time's grass (nout 8, recw 21: 12288 bytes a workgroup where it writes 8064) got 2621 mesh workgroups a part, its 1.8 MB of payloads
    // in a 32 MB half, and in Hyrule Field it asks for up to 6537: the rest, more than half its blades, were dropped every frame (DM_VK_MESH_CHECK's launches past the list)
    static uint32_t cap_max; if (!cap_max) { const char *e = getenv("DM_VK_MESH_MAX"); cap_max = e && atoi(e) > 0 ? (uint32_t)atoi(e) : 65535; }
    int cmp = memu_compact_on();   // (memu_compact: room for the compacted list, as long as the index range)
    VkDeviceSize vrec = memu_vrec(m), per = me_up(vrec) + me_up((VkDeviceSize)m->ipw * 4) * (cmp ? 2 : 1) + (cmp ? 4 : 0) + ms->tgs + (ts ? 8 : 0);
    VkDeviceSize usable = g_me.size - 16 * ME_ALIGN;   // (the ranges' alignment)
    uint32_t tmax = 0;
    if (ts) { uint64_t t = (usable / 4) / ((VkDeviceSize)ts->memu->pay * 4); tmax = t > 65535 ? 65535 : (uint32_t)t;
        if (ts->tgs && (usable / 2) / ts->tgs < tmax) tmax = (uint32_t)((usable / 2) / ts->tgs);   // its shared memory in a storage buffer: from vtx on, before the mesh kernel writes there
        if (!tmax) { RED_ONCE(183, "task shader %s: its payloads or its shared memory exceed the arena (DM_VK_MESH_ARENA_MB): draw skipped", ts->key); ME_SKIP(MS_SIZE); return 0; } }
    if (mg_try(dw, m, ms, fs, ts, ppr, pst, vrec, per, usable, tmax, cap_max, cmp)) return 1;   // in the pending mesh group (above), else alone
    uint32_t first = (uint32_t)dw->first, left = (uint32_t)dw->count, cap = 0, cap1 = 0;
    while (left) {
        uint32_t n = ts ? (left < tmax ? left : tmax) : 0;
        VkDeviceSize r[8]; r[4] = ts ? me_up((VkDeviceSize)n * ts->memu->pay * 4) : ME_ALIGN;   // the arena's ranges, offsets then lengths: taskout, launch, vtx, idx
        uint64_t room = (usable - r[4] - (ts ? ME_HDR * 4 : ME_ALIGN)) / per; cap = room < cap_max ? (uint32_t)room : cap_max; if (cap > 65535) cap = 65535;
        if (!cap) { RED_ONCE(183, "mesh shader %s: one workgroup's outputs exceed the arena (DM_VK_MESH_ARENA_MB): draw skipped", ms->key); ME_SKIP(MS_SIZE); return 0; }
        if (!ts) n = left < cap ? left : cap;
        if (!cap1) cap1 = cap;
        r[5] = ts ? me_up(((VkDeviceSize)ME_HDR + 2ull * cap) * 4) : ME_ALIGN; r[6] = (VkDeviceSize)cap * vrec; r[7] = (VkDeviceSize)cap * m->ipw * 4;
        r[0] = 0; r[1] = me_up(r[0] + r[4]); r[2] = me_up(r[1] + r[5]); r[3] = me_up(r[2] + r[6]);
        VkDeviceSize sp = me_up(r[3] + r[7]);   // the mesh kernel's shared memory, when it is in a storage buffer; the task kernel's lies where vtx will be
        VkDeviceSize cidx = me_up(sp + (VkDeviceSize)cap * ms->tgs), cnt = me_up(cidx + r[7]);   // the compacted list, past the mesh kernel's shared memory; its counts
        rp_end(); tc_clear();
        uint32_t trs = 0; int cmpd = 0;
        if (ts) {
            if (!memu_kernel(ts, ppr[2], pst[2], r, first, n, 0, n, r[2]) || !memu_launch(r, n, ts->memu, m, cap)) { ME_SKIP(MS_REC); return 0; }
            memu_fill(r);
            if (!memu_kernel(ms, ppr[0], pst[0], r, 0, 0, r[1], cap, sp)) { ME_SKIP(MS_REC); return 0; }
            trs = memu_tr_slot(r[1], 1, ms->key, fs ? fs->key : NULL, n, cap, (uint32_t)m->ipw); memu_check(m, r, trs, cap, 0);
            cmpd = cmp && memu_compact(m, r, 0, cap, cidx, cnt) && cmp != 2;
        } else {
            memu_fill(r);
            if (!memu_kernel(ms, ppr[0], pst[0], r, first, n, 0, n, sp)) { ME_SKIP(MS_REC); return 0; }
            trs = memu_tr_slot(0, 0, ms->key, fs ? fs->key : NULL, n, n, (uint32_t)m->ipw); memu_check(m, r, trs, n, n);
            cmpd = cmp && n && memu_compact(m, r, n, n, cidx, cnt) && cmp != 2;
        }
        if (memu_nodraw(ms->key)) { first += n; left -= n; g_me_parts++; continue; }
        uint32_t nidx = cmpd || ts ? 0 : n * (uint32_t)m->ipw;   // 0: an indirect draw (memu_draw's args)
        if (!memu_draw(m, fs, ppr[1], pst[1], r, nidx, cmpd ? cidx : r[3], cmpd ? cnt : r[1] + 16)) { ME_SKIP(MS_DRAW); return 0; }
        crumb('M', ms->key, fs ? fs->key : NULL, n, trs);   // (gpu_slow names it, with the header: memu_tr_print)
        if (rdump_mesh_split()) { rdump_note_draw(ms->key, fs ? fs->key : NULL); rp_end(); }   // DM_VK_RDUMP_MESH: this draw's result a row of its own
        first += n; left -= n; g_me_parts++;
    }
    g_me_draws++;
    if (g_me_draws == 1) LOG("[vk] task / mesh draws in compute form: first draw, task %s mesh %s fragment %s, %d workgroups from %d (a part's most mesh workgroups %u)",
                             ts ? ts->key : "-", ms->key, fs ? fs->key : "-", dw->count, dw->first, cap1);
    if (dump_on()) LOG("[dump] pass %d draw %llu: task %s mesh %s fs %s in compute form, %d workgroups from %d", g_dump_pass + 1, (unsigned long long)g_draws,
                       ts ? ts->key : "-", ms->key, fs ? fs->key : "-", dw->count, dw->first);
    return 1;
}
