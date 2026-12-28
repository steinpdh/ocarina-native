// ---------------- Shader modules made when a pipeline needs them (VK_EXT_shader_module_identifier) ----------------
// Samsung's Xclipse 950 driver does a compile's work in vkCreateShaderModule: 0.8-0.9 ms a module against about 0.1 on the Adreno 830, and its pipeline cache does
// not keep that work. Brilliant Diamond's 8,844 modules took 6-10 s of every start on a Galaxy Z Flip 7 (its first frame at 10-12 s, 3-4 on the Pad 3), while its
// 2,982 pipelines came out of the cache in 0.2-0.4 s. With VK_EXT_shader_module_identifier (and pipeline creation cache control) a module is only its identifier,
// a hash of its code (0.005 ms there), until a pipeline needs it: a pipeline is asked for from the identifiers first, with
// VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, which the driver's cache serves (2 ms) or answers VK_PIPELINE_COMPILE_REQUIRED (0.02 ms). Only then are
// its modules made, from the files again through the same rewrites, and the pipeline compiled as before. The SPIR-V is not kept meanwhile (Brilliant Diamond's
// modules are about 28 KB each). Without the extension, or with DM_VK_MODULE_ID=0 (env.txt), every module is made at once, as before
typedef struct { uint32_t set; int n; uint16_t b[SPV_BILIN_MAX]; } lm_bl;   // a fragment shader's samples of these bindings filtered by the shader (spv_bilin.h; n 0: none)
typedef struct lmod { _Atomic(VkShaderModule) m; uint32_t miss, idn, nw; int alpha, tff; uint64_t e5; lm_bl bl; const spv_bmap *bm; uint8_t nogmc, gmc, steps, bz; _Atomic(struct lmod *) lite, bzt; uint8_t id[VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT]; char path[]; } lmod;   // nw: its code's 32-bit words as made (lm_heavy_begin); nogmc: made without spv_gmcache and spv_gmloop (lm_retry); gmc: one of them rewrote it; steps: its pool table searches written out (t_lm_steps); lite: its twin without them, which pipelines take once one was refused with it (lm_retry); miss: ps_variant's (0: the file as it is); alpha: spv_alpha.h's test added to the code; tff: 1 the vertex shader wrapped for the fragment-stage capture (spv_tffrag.h), 2 the vertex shader made a fragment shader over points (spv_vsfrag.h), 3 the vertex shader without its memory writes (spv_nostore.h), 4 both 1 and 3; bl: spv_bilin's bindings (gfx_vk_bilin.inc ps_bl_mod); bz: spv_bzero's wrapper in the code (NVIDIA's blend rule), bzt: the twin with it (lm_bz_twin)
static int lfail_has(char kind, const char *const sh[4]); static void lfail_add(char kind, const char *const sh[4]);   // gfx_vk_draw.inc: records of earlier starts (lfail1)
static _Atomic uint64_t g_lm_ids, g_lm_hit, g_lm_miss;   // modules known by their identifier; pipelines the driver's cache gave for identifiers; pipelines that needed modules after all
static __thread int t_pool_info;   // what spv_pool did to the modules lm_code made since sh_get cleared it
static __thread int t_harr_info;   // what spv_harr did to them (SPV_HARR_SHRUNK, SPV_HARR_FAIL), the same way
// The module's code as it is made (to free): the file, a vertex or fragment shader's attribute arrays split (spv_inarr); a fragment shader variant's unwritten inputs made constants (spv_drop_inputs), else the vertex pipeline's
// storage made read-only where the GPU needs it (spv_readonly); then physical pointers through the pools' array where the driver refuses them (gm_np_code), the pool set (spv_pool_fit), arrays longer than stage_set writes (spv_fit_harr), a kernel's warp as its workgroup (spv_fit_wg32), the subgroup rewrites (spv_fit) and, last, the set's binding numbers compacted (spv_bind.h). first: the module's first
// making, which tells *b0, logs and dumps (made again for a pipeline, it says nothing new)
static __thread int t_lm_bz;   // the module lm_code makes next takes spv_bzero's wrapper (lm_bz_twin; lm_module and lm_retry make a module again as it was made)
static uint32_t *lm_code(const char *path, uint32_t miss, int alpha, int tff, uint64_t e5, const lm_bl *bl, const spv_bmap *bm, int first, int *b0, size_t *onw) {
    size_t n = 0; uint32_t *code = spv_read(path, &n); if (!code) return NULL;
    uint32_t *ia = NULL; size_t ian = spv_fit_inarr(code, n, path, &ia); if (ian) { free(code); code = ia; n = ian; }   // first: a shader's attribute arrays become an input per location, which spv_drop_inputs can then drop one by one
    if (tff == 2) {   // the vertex shader as a fragment shader (spv_vsfrag.h), after the attribute split and before the rewrites below, so the rewrites below see a fragment shader: spv_readonly, spv_fit_vsinit and spv_fit_precise leave it alone
        size_t cap = n + 3 * 32 + 64, k = 0; uint32_t *o = malloc(cap * 4), *s = malloc(2 * (size_t)code[3] * 4); spv_vsf_io io;
        if (o && s) k = spv_vsf_fs(code, n, s, o, cap, &io);
        free(s); free(code);
        if (!k) { free(o); if (first) LOG("[RED] [vk] %s: an input that is neither a vertex attribute nor a built-in a fragment shader can be handed, so its memory writes cannot run in the fragment stage", path); return NULL; }
        code = o; n = k;
        const char *d = getenv("DM_DUMP_DIR");   // for spirv-val
        if (first && d) { char q[700]; mkdir(d, 0777); const char *b = strrchr(path, '/'); snprintf(q, sizeof q, "%s/vsf_%.16s.fs.spv", d, b ? b + 1 : path); FILE *f = fopen(q, "wb"); if (f) { fwrite(code, 4, n, f); fclose(f); } }
    }
    if (tff == 1 || tff == 4) {   // first, so the rewrites below see the wrapper as any other code
        size_t cap = n + 400, k = 0; uint32_t *o = malloc(cap * 4);
        if (o) k = spv_tff_vs(code, n, o, cap);
        free(code);
        if (!k) { free(o); if (first) LOG("[RED] [vk] %s: no vec4 position to place, so its transform feedback cannot be captured in the fragment stage", path); return NULL; }
        code = o; n = k;
        const char *d = getenv("DM_DUMP_DIR");   // for spirv-val
        if (first && d) { char q[700]; mkdir(d, 0777); const char *b = strrchr(path, '/'); snprintf(q, sizeof q, "%s/tff_%.16s.vs.spv", d, b ? b + 1 : path); FILE *f = fopen(q, "wb"); if (f) { fwrite(code, 4, n, f); fclose(f); } }
    }
    if (e5) {   // a compute variant whose storage images at these bindings are E5B9G9R9 textures bound through R32_UINT views (spv_e5.h): RGB9E5 packed and unpacked by the shader
        uint32_t *s = malloc(5 * (size_t)code[3] * 4), *o = NULL; size_t need = 0, k = 0; int what = 0;
        if (s) { spv_e5(code, n, e5, s, NULL, 0, &need, &what); if (need && (o = malloc(need * 4))) k = spv_e5(code, n, e5, s, o, need, &need, &what); }
        free(s); free(code);
        if (!k) { free(o); if (first) LOG("[RED] [vk] %s: its storage image at binding mask %#llx is an E5B9G9R9 texture, and spv_e5 cannot rewrite the shader for it (%s): its dispatches are skipped", path, (unsigned long long)e5, what == SPV_E5_KEPT ? "another use of the image" : "no such image"); return NULL; }
        code = o; n = k;
        if (first) LOG("[vk] %s: its storage images at binding mask %#llx are E5B9G9R9 textures: stored through R32_UINT views, RGB9E5 packed by the shader (spv_e5)", path, (unsigned long long)e5);
    }
    if (miss) {
        size_t on = 0; uint32_t *v = spv_drop_inputs(code, n, miss, &on); free(code); if (!v) return NULL; code = v; n = on;
        const char *d = getenv("DM_DUMP_DIR");   // for spirv-val
        if (first && d) { char q[700]; mkdir(d, 0777); const char *b = strrchr(path, '/'); snprintf(q, sizeof q, "%s/var_%.16s_%x.spv", d, b ? b + 1 : path, miss); FILE *f = fopen(q, "wb"); if (f) { fwrite(code, 4, n, f); fclose(f); } }
    } else {
        if (b0) *b0 |= spv_b0_used(code, n);
        if (tff == 3 || tff == 4) {   // its writes made by its fragment form first (gfx_vk_draw.inc vsw_pre): the draw's own module without them, as a GPU without vertex-stage stores takes it
            uint32_t *s = malloc(2 * (size_t)code[3] * 4), *o = malloc(n * 4); size_t on = 0; int dr = 0;
            if (s && o) on = spv_nostore(code, n, s, o, n, &dr);
            if (on) { free(code); code = o; n = on; o = NULL; } else if (first) LOG("[RED] [vk] %s: its memory writes cannot be taken out (an atomic on an image texel or an atomic flag): its rasterized draws keep them", path);
            free(s); free(o);
        }
        if (!g_vk_feat.vertexPipelineStoresAndAtomics) {   // the Mali-G76: the vertex pipeline's storage resources must be NonWritable (spv_readonly.h)
            size_t cap = n + 3 * (size_t)code[3], on = 0; int wr = 0;
            uint32_t *s = malloc(2 * (size_t)code[3] * 4), *o = malloc(cap * 4);
            if (s && o && (on = spv_readonly(code, n, s, o, cap, &wr))) { free(code); code = o; n = on; o = NULL; }
            if (wr && first) LOG("[RED] [vk] %s writes %d storage resource(s) from the vertex pipeline: the GPU has no vertexPipelineStoresAndAtomics, the driver may refuse it", path, wr);
            free(s); free(o);
        }
    }
    uint32_t *nph = NULL; size_t nphn = spv_fit_nophys(code, n, path, &nph); if (nphn) { free(code); code = nph; n = nphn; }   // raw memory off: no physical pointer read (spv_nophys.h)
    uint32_t *gp = NULL; size_t gpn = spv_fit_gmpage(code, n, path, &gp); if (gpn) { free(code); code = gp; n = gpn; }   // raw memory helpers read the page map before they search (spv_gmpage.h)
    uint32_t *gc = NULL; size_t gcn = spv_fit_gmcache(code, n, path, &gc); if (gcn) { free(code); code = gc; n = gcn; }   // raw memory helpers' last entry kept in private words (spv_gmcache.h)
    uint32_t *gl = NULL; size_t gln = spv_fit_gmloop(code, n, path, &gl); if (gln) { free(code); code = gl; n = gln; }   // after them: the helpers' searches as loops (spv_gmloop.h)
    uint32_t *np = NULL; size_t npn = gm_np_code(code, n, path, first, &np); if (npn) { free(code); code = np; n = npn; }   // raw memory without physical pointers (spv_noptr.h)
    uint32_t *vi = NULL; size_t vn = spv_fit_vsinit(code, n, path, &vi); if (vn) { free(code); code = vi; n = vn; }   // vertex outputs start as (0,0,0,1)
    uint32_t *pf = NULL; size_t pn = spv_pool_fit(code, n, path, &pf); if (pn) { free(code); code = pf; n = pn; }   // the texture pool by ID moved into the pool set
    uint32_t *ha = NULL; size_t hn = spv_fit_harr(code, n, path, &ha); if (hn) { free(code); code = ha; n = hn; }   // arrays past what stage_set writes shortened to it
    uint32_t *wg = NULL; size_t wgn = spv_fit_wg32(code, n, path, &wg); if (wgn) { free(code); code = wg; n = wgn; }   // a task / mesh kernel's warp as its workgroup (spv_wg32.h)
    uint32_t *fit = NULL; size_t fn = spv_fit(code, n, path, &fit); if (fn) { free(code); code = fit; n = fn; }
    uint32_t *sx = NULL; size_t sxn = spv_fit_shx(code, n, path, &sx); if (sxn) { free(code); code = sx; n = sxn; }   // after the subgroup rewrites: shuffles as ShuffleXor where the compiler crashes on them
    uint32_t *fs = NULL; size_t fsn = spv_fit_fsum(code, n, path, &fs); if (fsn) { free(code); code = fs; n = fsn; }   // after the subgroup rewrites: float atomic adds summed across the subgroup (spv_fsum.h)
    uint32_t *bc = NULL; size_t bcn = spv_fit_bcast(code, n, path, &bc); if (bcn) { free(code); code = bc; n = bcn; }   // before it: fixed-lane shuffles as broadcasts, on a driver that gets it wrong (spv_bcast.h)
    uint32_t *sl = NULL; size_t sln = spv_fit_shlds(code, n, path, &sl); if (sln) { free(code); code = sl; n = sln; }   // after them: a compute module's shuffles through workgroup memory where each is a loop (spv_shlds.h)
    t_wg32 = 0;
    uint32_t *ly = NULL; size_t ln = spv_fit_layer(code, n, path, &ly); if (ln) { free(code); code = ly; n = ln; }
    uint32_t *lb = NULL; size_t lbn = tff == 1 || tff == 2 || tff == 4 || alpha ? 0 : spv_fit_lbase(code, n, path, &lb); if (lbn) { free(code); code = lb; n = lbn; }   // the layer less or plus a base (not in the capture's wrapper, nor beside the alpha test's push constant)
    uint32_t *ts = NULL; size_t tn = spv_fit_tgs(code, n, path, &ts); if (tn) { free(code); code = ts; n = tn; }   // shared memory past the GPU's limit (spv_tgspill)
    uint32_t *pr = NULL; size_t prn = spv_fit_precise(code, n, path, &pr); if (prn) { free(code); code = pr; n = prn; }   // FMUL and FADD unfused where vertices are placed
    uint32_t *ga = NULL; size_t gan = spv_fit_gather(code, n, path, &ga); if (gan) { free(code); code = ga; n = gan; }   // gathers at the footprint Maxwell picks (spv_gather.h)
    uint32_t *no = NULL; size_t non = spv_fit_negoff(code, n, path, &no); if (non) { free(code); code = no; n = non; }   // word addresses with 0x3fffffff as -1, where the compiler drops the wrap (spv_negoff.h)
    uint32_t *sk = NULL; size_t skn = spv_fit_sink(code, n, path, &sk); if (skn) { free(code); code = sk; n = skn; }   // a task / mesh kernel's raw loads moved down to their first use, after every rewrite of the code (spv_sink.h)
    if (t_lm_bz) {   // NVIDIA's blend rule in a wrapper entry point (spv_bzero.h), before the alpha test wraps it; a shader it does not apply to is no module (lm_bz_twin)
        size_t cap = n + SPV_BZ_EXTRA; uint32_t *o = malloc(cap * 4), locs = 0;
        size_t on = o ? spv_bzero(code, n, o, cap, &locs) : 0;
        free(code); if (!on) { free(o); return NULL; }
        code = o; n = on;
    }
    if (alpha) {   // NVN's alpha test, run in a wrapper entry point (spv_alpha.h); a shader it does not apply to is no module
        size_t cap = n + 256; uint32_t *o = malloc(cap * 4), fn_id = 0;
        size_t on = o ? spv_alpha(code, n, o, cap, &fn_id) : 0;
        free(code);
        if (!on) { free(o); if (first) LOG("[RED] [vk] fragment shader %s: an alpha test is set, but the shader has no float vec4 colour 0 to test (an integer target or no such output): the draw keeps the shader as it is", path); return NULL; }
        code = o; n = on;
    }
    if (bm) spv_bind_remap(code, n, bm);   // last, so every rewrite above saw the numbers the file has (spv_bind.h; sh_get gave the layout the same map)
    if (bl && bl->n) {   // after it: the slots' binding numbers are the layout's (sh_get remapped them); a variant only ps_bl_mod asks for, so none is made without its gathers
        size_t need = 0; int left = 0; spv_bilin(code, n, bl->set, bl->b, bl->n, NULL, 0, &need, &left);
        uint32_t *o = need ? malloc(need * 4) : NULL; size_t k = o ? spv_bilin(code, n, bl->set, bl->b, bl->n, o, need, NULL, NULL) : 0;
        free(code); if (!k) { free(o); return NULL; }
        if (left && first) LOG("[RED] [vk] %s: %d sample(s) of its textures this GPU doesn't filter linearly are left nearest (projective, or an operand spv_bilin doesn't take)", path, left);
        code = o; n = k;
    }
    *onw = n; return code;
}
static VkShaderModule lm_create(const uint32_t *code, size_t nw, const char *what) {
    VkShaderModule m = VK_NULL_HANDLE; VkShaderModuleCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = nw * 4, .pCode = code};
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    if (vkCreateShaderModule(g_vk.dev, &ci, NULL, &m) != VK_SUCCESS) { LOG("[RED] [vk] shader module %s refused by the driver", what); m = VK_NULL_HANDLE; }
    atomic_fetch_add(&g_mod_ns, clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0); atomic_fetch_add(&g_mod_made, 1);
    return m;
}
// The module of a .spv file (and a fragment shader's variant): its identifier where the GPU takes identifiers, else made now. NULL: no file, or the driver refused it
static int pw_worker_of(int tid); int vk_prewarm_state(void);   // gfx_vk_draw.inc
static _Atomic int g_lm_play; static _Atomic uint64_t g_lm_play_ns;   // modules made outside the start-up list's workers once it is done, and their time (lm_play_note)
// DM_VK_MOD_DUMP=<folder> (env.txt): each module's code as the driver gets it (after lm_code's rewrites), written once to <folder>/<file>[.m<inputs dropped>.a<alpha>.t<form>[.z]],
// for the device compile tool (dm/android/tools/vkc); DM_VK_MOD_DUMP_MATCH=<text>: only files whose name holds it (".cs.spv": the task / mesh shaders' compute forms)
static void lm_dump(const char *path, uint32_t miss, int alpha, int tff, const uint32_t *code, size_t n) {
    static int on = -1; static const char *dir, *match;
    if (on < 0) { dir = getenv("DM_VK_MOD_DUMP"); match = getenv("DM_VK_MOD_DUMP_MATCH"); on = dir && *dir; if (on) { mkdir(dir, 0777); LOG("[vk] DM_VK_MOD_DUMP: modules as made go to %s%s%s", dir, match ? ", those named with " : "", match ? match : ""); } }
    if (!on) return;
    const char *b = strrchr(path, '/'); b = b ? b + 1 : path;
    if (match && !strstr(b, match)) return;
    char f[768]; if (miss || alpha || tff || t_lm_bz) snprintf(f, sizeof f, "%s/%s.m%x.a%d.t%d%s", dir, b, miss, alpha, tff, t_lm_bz ? ".z" : ""); else snprintf(f, sizeof f, "%s/%s", dir, b);
    int fd = open(f, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666); if (fd < 0) return;
    ssize_t w = write(fd, code, n * 4); (void)w; close(fd);
}
// DM_VK_MOD_LOAD=<folder> (env.txt, a test): a module whose file is in the folder, named as DM_VK_MOD_DUMP names it, is taken from there in place of lm_code's output, so a
// rewrite tried offline on dumped modules is measured in the game without a new build. code: lm_code's output (freed when replaced) → the code to use, *n its words
static uint32_t *lm_load(const char *path, uint32_t miss, int alpha, int tff, uint32_t *code, size_t *n) {
    static int on = -1; static const char *dir;
    if (on < 0) { dir = getenv("DM_VK_MOD_LOAD"); on = dir && *dir; if (on) LOG("[vk] DM_VK_MOD_LOAD: modules in %s replace the ones made (a test)", dir); }
    if (!on || !code) return code;
    const char *b = strrchr(path, '/'); b = b ? b + 1 : path;
    char f[768]; if (miss || alpha || tff || t_lm_bz) snprintf(f, sizeof f, "%s/%s.m%x.a%d.t%d%s", dir, b, miss, alpha, tff, t_lm_bz ? ".z" : ""); else snprintf(f, sizeof f, "%s/%s", dir, b);
    int fd = open(f, O_RDONLY | O_CLOEXEC); if (fd < 0) return code;
    struct stat st; uint32_t *w = NULL; size_t nw = 0;
    if (fstat(fd, &st) == 0 && st.st_size >= 20 && st.st_size % 4 == 0 && (w = malloc((size_t)st.st_size))) {
        if (read(fd, w, (size_t)st.st_size) != st.st_size || w[0] != 0x07230203) { free(w); w = NULL; } else nw = (size_t)st.st_size / 4; }
    close(fd);
    if (!w) return code;
    static _Atomic int k; if (atomic_fetch_add(&k, 1) < 64) LOG("[vk] DM_VK_MOD_LOAD: %s taken from %s (%zu words for %zu)", b, dir, nw, *n);
    free(code); *n = nw; return w;
}
static int lm_nogmc_known(const char *path, uint32_t miss, int alpha, int tff);   // below (lm_retry)
static lmod *lm_new_x(const char *path, uint32_t miss, int alpha, int tff, uint64_t e5, const lm_bl *bl, const spv_bmap *bm, int *b0) {
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    int was = t_lm_nogmc; if (!was && lm_nogmc_known(path, miss, alpha, tff)) t_lm_nogmc = 1;   // refused with the entry cache at an earlier start (lm_retry)
    t_lm_gmc = 0; t_lm_steps = 0; int nogmc = t_lm_nogmc;
    size_t n = 0; uint32_t *code = lm_code(path, miss, alpha, tff, e5, bl, bm, 1, b0, &n); int gmc = t_lm_gmc, steps = t_lm_steps; t_lm_nogmc = was; if (!code) return NULL;
    if (vk_prewarm_state() == 2 && pw_worker_of(gettid()) < 0) {   // what play still makes: the first 48 said, with what made them a variant
        int k = atomic_fetch_add(&g_lm_play, 1); uint64_t ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0; atomic_fetch_add(&g_lm_play_ns, ns);
        const char *b = strrchr(path, '/');
        if (k < 48) LOG("[vk] module made in play: %s (inputs dropped %#x, alpha %d, form %d, e5 %#llx, bilinear %d, blend rule %d) in %.2f ms (%d so far, %.0f ms)", b ? b + 1 : path, miss, alpha, tff,
                        (unsigned long long)e5, bl ? bl->n : 0, t_lm_bz, ns / 1e6, k + 1, atomic_load(&g_lm_play_ns) / 1e6); }
    lm_dump(path, miss, alpha, tff, code, n);
    code = lm_load(path, miss, alpha, tff, code, &n);
    size_t pl = strlen(path) + 1; lmod *l = calloc(1, sizeof *l + pl); if (!l) { free(code); return NULL; }
    memcpy(l->path, path, pl); l->nw = (uint32_t)n; l->miss = miss; l->alpha = alpha; l->tff = tff; l->e5 = e5; if (bl) l->bl = *bl; l->bm = bm; l->bz = (uint8_t)(t_lm_bz != 0); l->nogmc = (uint8_t)nogmc; l->gmc = (uint8_t)gmc; l->steps = (uint8_t)steps;
    if (g_smid) {
        VkShaderModuleCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n * 4, .pCode = code};
        VkShaderModuleIdentifierEXT id = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT};
        g_smid(g_vk.dev, &ci, &id);
        l->idn = id.identifierSize < sizeof l->id ? id.identifierSize : (uint32_t)sizeof l->id; memcpy(l->id, id.identifier, l->idn);
        if (l->idn) atomic_fetch_add(&g_lm_ids, 1);
    }
    if (!l->idn) { VkShaderModule m = lm_create(code, n, path); if (!m) { free(code); free(l); return NULL; } atomic_store(&l->m, m); }
    free(code); return l;
}
static lmod *lm_new_e(const char *path, uint32_t miss, int alpha, uint64_t e5, const spv_bmap *bm, int *b0) { return lm_new_x(path, miss, alpha, 0, e5, NULL, bm, b0); }
static lmod *lm_new_a(const char *path, uint32_t miss, int alpha, const spv_bmap *bm, int *b0) { return lm_new_e(path, miss, alpha, 0, bm, b0); }
static lmod *lm_new_t(const char *path, const spv_bmap *bm, int *b0) { return lm_new_x(path, 0, 0, 1, 0, NULL, bm, b0); }   // the vertex shader wrapped for the fragment-stage capture
static lmod *lm_new_vsf(const char *path, const spv_bmap *bm, int *b0) { return lm_new_x(path, 0, 0, 2, 0, NULL, bm, b0); }   // the vertex shader made a fragment shader (spv_vsfrag.h)
static lmod *lm_new_nost(const char *path, const spv_bmap *bm, int *b0) { return lm_new_x(path, 0, 0, 3, 0, NULL, bm, b0); }   // the vertex shader without its memory writes (spv_nostore.h)
static lmod *lm_new_tn(const char *path, const spv_bmap *bm, int *b0) { return lm_new_x(path, 0, 0, 4, 0, NULL, bm, b0); }   // the fragment-stage capture's wrapper, without the shader's memory writes
static lmod *lm_new_b(const char *path, uint32_t miss, int alpha, uint32_t set, const uint16_t *b, int nb, const spv_bmap *bm) {   // a fragment shader's samples of bindings b filtered by it (spv_bilin.h)
    lm_bl bl; memset(&bl, 0, sizeof bl); bl.set = set; bl.n = nb < SPV_BILIN_MAX ? nb : SPV_BILIN_MAX; for (int i = 0; i < bl.n; i++) bl.b[i] = b[i];
    return lm_new_x(path, miss, alpha, 0, 0, &bl, bm, NULL); }
// A module whose code exists only in memory (the capture's fragment shader, spv_tffrag.h), made now: no file to make it again from. what names it in logs
static lmod *lm_gen(const uint32_t *code, size_t nw, const char *what) {
    size_t pl = strlen(what) + 1; lmod *l = calloc(1, sizeof *l + pl); if (!l) return NULL;
    memcpy(l->path, what, pl); l->nw = (uint32_t)nw;
    VkShaderModule m = lm_create(code, nw, what); if (!m) { free(l); return NULL; }
    atomic_store(&l->m, m); return l;
}
static lmod *lm_new(const char *path, uint32_t miss, const spv_bmap *bm, int *b0) { return lm_new_a(path, miss, 0, bm, b0); }
// The fragment module m with NVIDIA's blend rule wrapped around it (spv_bzero.h), for a pipeline that blends a colour by its source alpha (gfx_vk_draw.inc pipe_bz):
// made once per module, from the same file through the same rewrites, and kept beside it. NULL: the rule does not apply to the shader (no float vec4 colour at a
// location under 8), which is remembered, and the pipeline takes m as it is
#define LM_BZ_NONE ((lmod *)(uintptr_t)1)
static lmod *lm_bz_twin(lmod *m) {
    lmod *t = atomic_load(&m->bzt); if (t) return t == LM_BZ_NONE ? NULL : t;
    int was = t_lm_bz, wn = t_lm_nogmc; t_lm_bz = 1; t_lm_nogmc = m->nogmc;
    t = lm_new_x(m->path, m->miss, m->alpha, m->tff, m->e5, m->bl.n ? &m->bl : NULL, m->bm, NULL);
    t_lm_bz = was; t_lm_nogmc = wn;
    lmod *none = NULL;
    if (!atomic_compare_exchange_strong(&m->bzt, &none, t ? t : LM_BZ_NONE)) {   // another thread's pipeline made it meanwhile: its twin, ours dropped
        if (t) { VkShaderModule sm = atomic_load(&t->m); if (sm) vkDestroyShaderModule(g_vk.dev, sm, NULL); free(t); }
        return none == LM_BZ_NONE ? NULL : none; }
    static _Atomic int nl; const char *b = strrchr(m->path, '/');
    if (t && atomic_fetch_add(&nl, 1) < 8) LOG("[vk] fragment shader %s: a twin with NVIDIA's blend rule (spv_bzero.h): a colour its source-alpha factor zeroes is 0, NaN too", b ? b + 1 : m->path);
    return t;
}
static VkShaderModule lm_module_make(lmod *l) {   // a module made from l's file again, as it was made: the caller's (VK_NULL_HANDLE: the driver refused it)
    int was = t_lm_nogmc, wbz = t_lm_bz; t_lm_nogmc = l->nogmc; t_lm_bz = l->bz;
    size_t n = 0; uint32_t *code = lm_code(l->path, l->miss, l->alpha, l->tff, l->e5, l->bl.n ? &l->bl : NULL, l->bm, 0, NULL, &n); t_lm_nogmc = was;
    code = lm_load(l->path, l->miss, l->alpha, l->tff, code, &n); t_lm_bz = wbz; if (!code) return VK_NULL_HANDLE;
    VkShaderModule made = lm_create(code, n, l->path); free(code); return made;
}
static VkShaderModule lm_module(lmod *l) {   // the module itself, made now when it was its identifier only; VK_NULL_HANDLE: the driver refused it
    VkShaderModule m = atomic_load(&l->m); if (m) return m;
    VkShaderModule made = lm_module_make(l); if (!made) return VK_NULL_HANDLE;
    VkShaderModule none = VK_NULL_HANDLE;
    if (!atomic_compare_exchange_strong(&l->m, &none, made)) { vkDestroyShaderModule(g_vk.dev, made, NULL); return none; }   // another thread's pipeline made it meanwhile
    return made;
}
static __thread uint64_t t_lm_big, t_lm_mem;   // the largest pipeline object the driver made in this thread's last lm_pipeline, and all it made (the memory report; gfx_vk_pheavy.inc)
static void lm_pstats(VkPipeline p, lmod *const *lms, uint32_t ns) {   // DM_VK_PIPE_STATS: the pipeline's statistics, named by its shaders' files
    if (!g_ps_on) return;
    char w[200]; size_t n = 0; w[0] = 0;
    for (uint32_t i = 0; i < ns && i < 5 && n < sizeof w; i++) { const char *b = strrchr(lms[i]->path, '/'); n += (size_t)snprintf(w + n, sizeof w - n, "%s%s", i ? " + " : "", b ? b + 1 : lms[i]->path); }
    ps_report(p, w, t_lm_mem, t_lm_big);
}
// Compiles in progress, by thread: what a state dump shows (vk_state_dump, lm_live_dump) and what a compile of more than a second logs (not a lean copy's: nothing waits for it). Ocarina of Time on the Odin3 Portal
// stopped presenting after its first long pipeline frames with a cold cache: the queue replay was inside Qualcomm's compiler (libllvm-qgl.so) through two dumps 20 s apart,
// with the GPU idle and every submission done, and nothing said which pipeline it compiled
#define LM_LIVE 16
static struct { _Atomic int tid; uint64_t t0; char names[200]; } g_lm_live[LM_LIVE];
void dm_android_compile_cpus(int begin);   // plat_android.c: every CPU while a compile runs
// One compile of a large pipeline at a time on the threads that build in the background (t_lm_bg: the start-up list's workers, the background builders, a lean copy's
// build): a pipeline whose modules hold DM_VK_HEAVY_MB (default 1) MiB of SPIR-V or more waits while another such compile runs; smaller ones go on beside it, and the
// queue replay's own compiles never wait, so at most two run at once. A driver's compiler takes memory in step with a module's size: Turnip Gen8 V41 (Mesa ir3) on the
// Odin 3 took the 6.3 GB it had free within 3 s building four of Ocarina of Time's model mesh kernels in compute form side by side (2.8 MB of SPIR-V each, 25,000 Function
// variables), and the game ended (std::bad_alloc in the driver, the host's own allocations failing beside it) at every start in Kokiri Forest and Hyrule Field; one at a
// time they built. Taken in lm_live_begin and let go in lm_live_end, around every pipeline made (lm_pipeline, lm_retry, lm_pipeline_lean), one in the driver's cache too
// (held for its load alone); a warm start's list leaves out the seeds the driver's cache holds, and its runs on v891 counted no large one. DM_VK_HEAVY_MB=0: no limit, as before
static __thread int t_lm_bg, t_lm_heavy;   // t_lm_bg: this thread builds in the background; t_lm_heavy: it holds g_lm_heavy_mu for its compile
static pthread_mutex_t g_lm_heavy_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_lm_heavy_n, g_lm_heavy_waited, g_lm_heavy_wait_ns;   // large compiles in the background, how many of them waited for another, and for how long
static size_t lm_heavy_bytes(void) {
    static _Atomic long b = -1; long v = atomic_load(&b);
    if (v < 0) { const char *e = getenv("DM_VK_HEAVY_MB"); v = e && *e ? atol(e) : 1; if (v < 0) v = 0; long none = -1;
                 if (atomic_compare_exchange_strong(&b, &none, v) && e && *e) LOG("[vk] DM_VK_HEAVY_MB=%ld: %s", v, v ? "the size from which background compiles run one at a time" : "background compiles of any size run side by side"); }
    return v ? (size_t)v << 20 : SIZE_MAX;
}
static void lm_heavy_begin(lmod *const *lms, uint32_t ns) {
    t_lm_heavy = 0; if (!t_lm_bg) return;
    size_t w = 0; for (uint32_t k = 0; k < ns; k++) w += lms[k]->nw;
    if (w * 4 < lm_heavy_bytes()) return;
    uint64_t t0 = now_ns(); int busy = pthread_mutex_trylock(&g_lm_heavy_mu) != 0; if (busy) pthread_mutex_lock(&g_lm_heavy_mu);
    t_lm_heavy = 1; uint64_t d = now_ns() - t0; atomic_fetch_add(&g_lm_heavy_n, 1);
    if (busy) { atomic_fetch_add(&g_lm_heavy_waited, 1); atomic_fetch_add(&g_lm_heavy_wait_ns, d);
        static _Atomic int nlog; if (atomic_fetch_add(&nlog, 1) < 8) { const char *b = strrchr(lms[0]->path, '/');
            LOG("[vk] a large pipeline (%.1f MB of SPIR-V, %s) waited %.1f s for another's compile in the background (one at a time from %zu MB, DM_VK_HEAVY_MB; %llu of %llu so far)",
                w * 4 / 1048576.0, b ? b + 1 : lms[0]->path, d / 1e9, lm_heavy_bytes() >> 20, (unsigned long long)atomic_load(&g_lm_heavy_waited), (unsigned long long)atomic_load(&g_lm_heavy_n)); } }
}
static void lm_heavy_end(void) { if (t_lm_heavy) { t_lm_heavy = 0; pthread_mutex_unlock(&g_lm_heavy_mu); } }
static int lm_live_begin(lmod *const *lms, uint32_t ns) {
    lm_heavy_begin(lms, ns);   // first: the wait for another large compile is not this compile's time
    int me = gettid();
    if (!t_pcx) dm_android_compile_cpus(1);   // (a lean copy's build keeps its own CPUs: nothing waits for it, gfx_vk_pcx.inc)
    for (int i = 0; i < LM_LIVE; i++) { int z = 0; if (!atomic_compare_exchange_strong(&g_lm_live[i].tid, &z, -1)) continue;
        size_t n = 0; g_lm_live[i].names[0] = 0; g_lm_live[i].t0 = now_ns();
        for (uint32_t k = 0; k < ns && k < 5 && n < sizeof g_lm_live[i].names; k++) { const char *b = strrchr(lms[k]->path, '/');
            n += (size_t)snprintf(g_lm_live[i].names + n, sizeof g_lm_live[i].names - n, "%s%s", k ? " + " : "", b ? b + 1 : lms[k]->path); }
        atomic_store(&g_lm_live[i].tid, me); return i; }
    return -1;
}
// How long this thread's last compile took (lm_live_end; 0 when no slot was free to time it): a compile of LM_LONG_NS or more asks for the driver's cache file to be written
// soon (pcache_made_n with PC_EVERY), as a task / mesh kernel's does (gfx_vk_meshemu.inc), so a first start stopped by force keeps the minutes it compiled
#define LM_LONG_NS 250000000ull
static __thread uint64_t t_lm_ns;
static void lm_live_end(int i) {
    lm_heavy_end();
    if (!t_pcx) dm_android_compile_cpus(0);
    t_lm_ns = 0; if (i < 0) return;
    uint64_t d = now_ns() - g_lm_live[i].t0; t_lm_ns = d;
    static uint64_t over = 0; if (!over) { const char *e = getenv("DM_VK_COMPILE_LOG_MS"); long ms = e ? atol(e) : 0; over = ms > 0 ? (uint64_t)ms * 1000000ull : 1000000000ull; }   // DM_VK_COMPILE_LOG_MS=<ms>: log compiles over that (1 s otherwise)
    if (d >= over && !t_pcx) LOG("[vk] a pipeline compile took %.3f s on thread %d: %s", d / 1e9, atomic_load(&g_lm_live[i].tid), g_lm_live[i].names);
    atomic_store(&g_lm_live[i].tid, 0);
}
void lm_live_dump(void) {
    uint64_t now = now_ns(); int n = 0;
    for (int i = 0; i < LM_LIVE; i++) { int t = atomic_load(&g_lm_live[i].tid); if (t <= 0) continue; n++;
        fprintf(stderr, "[dm] [vk] compiling for %.1f s on thread %d: %s\n", (now - g_lm_live[i].t0) / 1e9, t, g_lm_live[i].names); }
    if (!n) fprintf(stderr, "[dm] [vk] no pipeline compile in progress\n");
}
// A module made without spv_gmcache (its twin, lm_retry), which an earlier start's pipeline needed: the record (lfail1 kind 'm') names the file and its variant
static void lm_gmc_keys(const char *path, uint32_t miss, int alpha, int tff, char k[3][17], const char *sh[4]) {
    const char *b = strrchr(path, '/'); b = b ? b + 1 : path; const char *d = strchr(b, '.'); size_t sl = d ? (size_t)(d - b) : strlen(b);
    snprintf(k[0], 17, "%.*s", (int)(sl < 16 ? sl : 16), b); snprintf(k[1], 17, "%s", d ? d + 1 : ""); snprintf(k[2], 17, "m%xa%dt%d", miss, alpha, tff);
    sh[0] = k[0]; sh[1] = k[1]; sh[2] = k[2]; sh[3] = NULL;
}
static int lm_nogmc_known(const char *path, uint32_t miss, int alpha, int tff) { char k[3][17]; const char *sh[4]; lm_gmc_keys(path, miss, alpha, tff, k, sh); return lfail_has('m', sh); }
// A pipeline the driver refused (any answer but success) whose modules went through spv_gmcache or spv_gmloop: made again with twins of those modules without either, once. Qualcomm's
// compiler (Adreno 830, 0x80320048) refused Ocarina of Time's foliage mesh kernel 626fbf48041cb82b with VK_ERROR_UNKNOWN after 6.4 s at every start, alone too
// (dm/android/tools/vkc): as translated it compiles in 8.2 s, with spv_gmpage alone or spv_gmcache alone too, and only both together are refused, so the cause is in that
// compiler, out of reach; the entry cache is a speed-up, and a module without it reads the same memory. With spv_gmpage and spv_gmloop it is refused too (10.7 s), so the
// twin leaves out both (gfx_vk_draw.inc spv_fit_gmloop); with all three, as made since 2026-12-04, it compiles (5.1 s). On success the twins are the modules' lite from then on
// (pipelines and identifier lookups take them), and a record (lfail1 kind 'm', this driver and host build) makes later starts make them so at once, so the driver's
// cache answers for them. DM_VK_GMC_RETRY=0 (env.txt): no second try, as before
// The driver cache shard of a pipeline whose stages are lms (gfx_vk_draw.inc pcache_shard): from its first stage's module (the vertex, mesh or compute shader), by the
// module's identifier where the driver gives one (its code's), else by what made the module (its file and variant), so the start-up list and play pick the same shard for
// it at every start of a generation. The first stage alone keeps the pipelines of one vertex shader together: spread by all their stages over four caches, the same
// content took 524 MB against 464 in one, and the game's PSS 100 to 130 MB more (2026-12-10)
static VkPipelineCache pcache_lm(lmod *const *lms, uint32_t ns) {
    uint32_t h = 2166136261u;
#define LM_FNV(p, n) do { const uint8_t *q_ = (const uint8_t *)(p); for (size_t j_ = 0; j_ < (size_t)(n); j_++) { h ^= q_[j_]; h *= 16777619u; } } while (0)
    for (uint32_t i = 0; i < ns && i < 1; i++) {
        const lmod *l = lms[i];
        if (l->idn) LM_FNV(l->id, l->idn);
        else { LM_FNV(l->path, strlen(l->path)); LM_FNV(&l->miss, sizeof l->miss); LM_FNV(&l->alpha, sizeof l->alpha); LM_FNV(&l->tff, sizeof l->tff); LM_FNV(&l->e5, sizeof l->e5);
               uint8_t f[2] = {l->bz, l->nogmc}; LM_FNV(f, 2); }
    }
#undef LM_FNV
    return pcache_shard(h ^ (h >> 16));
}
static int lm_retry_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_GMC_RETRY"); v = !(e && *e == '0'); if (!v) LOG("[vk] DM_VK_GMC_RETRY=0: a pipeline the driver refuses is not made again without the entry cache"); } return v; }
static VkResult lm_retry(VkGraphicsPipelineCreateInfo *gp, VkComputePipelineCreateInfo *cp, VkPipelineShaderStageCreateInfo *st, lmod *const *lms0, lmod *const *lms, uint32_t ns, VkPipeline *out, VkResult pr) {
    if (!lm_retry_on()) return pr;
    lmod *tw[5] = {0}; int any = 0;
    for (uint32_t i = 0; i < ns; i++) if (lms[i]->gmc && !lms[i]->nogmc) {
        int was = t_lm_nogmc, wbz = t_lm_bz; t_lm_nogmc = 1; t_lm_bz = lms[i]->bz;
        tw[i] = lm_new_x(lms[i]->path, lms[i]->miss, lms[i]->alpha, lms[i]->tff, lms[i]->e5, lms[i]->bl.n ? &lms[i]->bl : NULL, lms[i]->bm, NULL);
        t_lm_nogmc = was; t_lm_bz = wbz; any |= tw[i] != NULL; }
    if (!any) return pr;
    lmod *ls[5]; VkResult r = VK_SUCCESS; uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    for (uint32_t i = 0; i < ns; i++) { ls[i] = tw[i] ? tw[i] : lms[i]; st[i].pNext = NULL; if (!(st[i].module = lm_module(ls[i]))) r = VK_ERROR_INITIALIZATION_FAILED; }
    if (r == VK_SUCCESS) { VkPipelineCache pc = pcache_lm(ls, ns); int live = lm_live_begin(ls, ns); r = gp ? vkCreateGraphicsPipelines(g_vk.dev, pc, 1, gp, NULL, out) : vkCreateComputePipelines(g_vk.dev, pc, 1, cp, NULL, out); lm_live_end(live); }
    const char *b = strrchr(lms[0]->path, '/'); b = b ? b + 1 : lms[0]->path;
    static _Atomic int nlog;
    if (r != VK_SUCCESS) {
        *out = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < ns; i++) if (tw[i]) { VkShaderModule m = atomic_load(&tw[i]->m); if (m) vkDestroyShaderModule(g_vk.dev, m, NULL); free(tw[i]); }
        if (atomic_fetch_add(&nlog, 1) < 8) LOG("[RED] [vk] pipeline of %s refused by the driver (VkResult %d), and without the raw memory helpers' entry cache too (VkResult %d)", b, pr, r);
        return pr;
    }
    for (uint32_t i = 0; i < ns; i++) if (tw[i]) {
        lmod *none = NULL;
        if (!atomic_compare_exchange_strong(&lms0[i]->lite, &none, tw[i])) continue;   // another thread's twin got there first (this one stays alive: its module is in the pipeline)
        char k[3][17]; const char *sh[4]; lm_gmc_keys(tw[i]->path, tw[i]->miss, tw[i]->alpha, tw[i]->tff, k, sh); lfail_add('m', sh); }
    if (atomic_fetch_add(&nlog, 1) < 8) LOG("[vk] pipeline of %s refused by the driver (VkResult %d) with the raw memory helpers' entry cache (spv_gmcache): made without it in %.1f s, "
                                          "and so from now on (DM_VK_GMC_RETRY=0: refused)", b, pr, (clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0) / 1e9);
    return VK_SUCCESS;
}
// A graphics (gp) or compute (cp) pipeline whose ns stages st name the modules lms: from the identifiers of those not made yet when the driver's cache has the
// pipeline, else with the modules made now. Called with or without the replay's lock, as pipe_make and cpipe_get are. A module the driver refused with spv_gmcache
// is taken as its twin without it (lm_retry)
static VkResult lm_pipeline_lean(VkGraphicsPipelineCreateInfo *gp, VkComputePipelineCreateInfo *cp, VkPipelineShaderStageCreateInfo *st, lmod *const *lms, uint32_t ns, VkPipeline *out);
static VkResult lm_pipeline(VkGraphicsPipelineCreateInfo *gp, VkComputePipelineCreateInfo *cp, VkPipelineShaderStageCreateInfo *st, lmod *const *lms0, uint32_t ns, VkPipeline *out) {
    if (ns > 5) ns = 5;
    lmod *lms[5]; for (uint32_t i = 0; i < ns; i++) { lmod *t = atomic_load(&lms0[i]->lite); lms[i] = t ? t : lms0[i]; }
    if (t_pcx) return lm_pipeline_lean(gp, cp, st, lms, ns, out);   // into a shard's lean copy (gfx_vk_pcx.inc)
    VkPipelineShaderStageModuleIdentifierCreateInfoEXT sid[5]; int byid = 0;
    for (uint32_t i = 0; i < ns; i++) {
        st[i].module = atomic_load(&lms[i]->m);
        if (!st[i].module) { sid[i] = (VkPipelineShaderStageModuleIdentifierCreateInfoEXT){.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
                                                                                         .identifierSize = lms[i]->idn, .pIdentifier = lms[i]->id};
                             st[i].pNext = &sid[i]; byid = 1; }
    }
    VkPipelineCreateFlags *fl = gp ? &gp->flags : &cp->flags; VkResult pr; VkPipelineCache pc = pcache_lm(lms, ns);
    if (g_ps_on) *fl |= ps_flags();   // DM_VK_PIPE_STATS
    t_mr_pipe = t_mr_pipe_big = 0;   // what the driver makes for it on this thread (the memory report's callback, when asked for)
    if (byid) {
        *fl |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT;
        pr = gp ? vkCreateGraphicsPipelines(g_vk.dev, pc, 1, gp, NULL, out) : vkCreateComputePipelines(g_vk.dev, pc, 1, cp, NULL, out);
        *fl &= ~(VkPipelineCreateFlags)VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT;
        if (pr == VK_SUCCESS) { atomic_fetch_add(&g_lm_hit, 1); t_lm_big = t_mr_pipe_big; t_lm_mem = t_mr_pipe; lm_pstats(*out, lms, ns); return pr; }
        // VK_PIPELINE_COMPILE_REQUIRED, the cache's answer for a pipeline it does not have (any other answer is taken as that too): the modules, then a compile
        atomic_fetch_add(&g_lm_miss, 1); *out = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < ns; i++) if (!st[i].module) { st[i].pNext = NULL; if (!(st[i].module = lm_module(lms[i]))) return VK_ERROR_INITIALIZATION_FAILED; }
    }
    int live = lm_live_begin(lms, ns);
    pr = gp ? vkCreateGraphicsPipelines(g_vk.dev, pc, 1, gp, NULL, out) : vkCreateComputePipelines(g_vk.dev, pc, 1, cp, NULL, out);
    lm_live_end(live);
    if (pr != VK_SUCCESS) { *out = VK_NULL_HANDLE; pr = lm_retry(gp, cp, st, lms0, lms, ns, out, pr); }
    t_lm_big = t_mr_pipe_big; t_lm_mem = t_mr_pipe;
    if (pr == VK_SUCCESS) lm_pstats(*out, lms, ns);
    return pr;
}
// A pipeline into its shard's lean copy (t_pcx, gfx_vk_pcx.inc), let go by the caller: by the identifiers first, so what an earlier start's build put in the copy (its .x
// file) comes back without a compile, else compiled. A module play has not made is made for this compile alone and destroyed after it: kept, as lm_module keeps play's,
// the thousands of a rebuild would hold their code in the driver until the app ends. t_pcx_res: 1 compiled, 2 found in the copy, 3 another shard's (not the copy being
// built: not made)
static __thread int t_pcx_res;
static VkResult lm_pipeline_lean(VkGraphicsPipelineCreateInfo *gp, VkComputePipelineCreateInfo *cp, VkPipelineShaderStageCreateInfo *st, lmod *const *lms, uint32_t ns, VkPipeline *out) {
    VkPipelineCache pc = pcache_lm(lms, ns); t_pcx_res = 0; *out = VK_NULL_HANDLE;
    if (!pc) { t_pcx_res = 3; return VK_SUCCESS; }
    VkPipelineCreateFlags *fl = gp ? &gp->flags : &cp->flags; VkResult pr;
    VkPipelineShaderStageModuleIdentifierCreateInfoEXT sid[5]; int byid = g_smid != NULL;
    for (uint32_t i = 0; i < ns; i++) { st[i].pNext = NULL; st[i].module = atomic_load(&lms[i]->m); if (!st[i].module && !lms[i]->idn) byid = 0; }
    if (byid) {
        for (uint32_t i = 0; i < ns; i++) if (!st[i].module) { sid[i] = (VkPipelineShaderStageModuleIdentifierCreateInfoEXT){.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
                                                                                                                         .identifierSize = lms[i]->idn, .pIdentifier = lms[i]->id}; st[i].pNext = &sid[i]; }
        *fl |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT;
        pr = gp ? vkCreateGraphicsPipelines(g_vk.dev, pc, 1, gp, NULL, out) : vkCreateComputePipelines(g_vk.dev, pc, 1, cp, NULL, out);
        *fl &= ~(VkPipelineCreateFlags)VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT;
        if (pr == VK_SUCCESS) { t_pcx_res = 2; return pr; }
        *out = VK_NULL_HANDLE;
    }
    VkShaderModule tmp[5] = {0};
    for (uint32_t i = 0; i < ns; i++) { st[i].pNext = NULL; st[i].module = atomic_load(&lms[i]->m);
        if (!st[i].module && !(st[i].module = tmp[i] = lm_module_make(lms[i]))) { for (uint32_t j = 0; j < i; j++) if (tmp[j]) vkDestroyShaderModule(g_vk.dev, tmp[j], NULL); return VK_ERROR_INITIALIZATION_FAILED; } }
    int live = lm_live_begin(lms, ns);
    pr = gp ? vkCreateGraphicsPipelines(g_vk.dev, pc, 1, gp, NULL, out) : vkCreateComputePipelines(g_vk.dev, pc, 1, cp, NULL, out);
    lm_live_end(live);
    for (uint32_t i = 0; i < ns; i++) if (tmp[i]) vkDestroyShaderModule(g_vk.dev, tmp[i], NULL);
    if (pr == VK_SUCCESS) t_pcx_res = 1; else *out = VK_NULL_HANDLE;
    return pr;
}
