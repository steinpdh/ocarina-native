// ---------------- A game's upscaler network replaced: bicubic, Snapdragon GSR 1, AMD FSR 1, ScaleForce or bilinear, chosen live (included by gfx_vk.c after gfx_vk_bcdec.inc) ----------------
// Ocarina of Time upscales its 1440x810 scene to 1920x1080 with a neural network in one compute dispatch (agl's NDSR, fa3033d05c0a41d6: HMMA tiles through shared
// memory). It draws the picture right since its input is written (#193) and its warp operations fit 64-lane subgroups (#189), but it is the frame's slowest step: on the
// OnePlus Pad 3's Adreno 830 21 of a frame's 45 ms of GPU work (Kokiri Forest 10.4 fps, 15.8 replaced), on the Galaxy Z Fold 8's Adreno 840 GPU 73 against 41-48 ms (11.0
// fps, 16.0-17.8 replaced). DeathKhan's nx2android fork replaced it on the Odin 3's Adreno 830 (8569eeb); the idea is theirs, written anew here.
// - Which dispatches: in a game that names the switch (DM_VK_UPSCALER or DM_VK_UPSCALER_SQUARE in its android_defaults.txt, the launcher's Upscaler), a compute shader with
//   the network's interface: one combined 2D texture, one 2D storage image it loads and stores (no atomics), one read-only storage buffer, and nothing else. The game picks
//   one of four networks by its dynamic resolution (fa3033d05c0a41d6, 7c511cc23ff85d14, b106afba1a18faa9, d99fbeeb53d38847), all of that interface, as BananaNative matches
//   them (ndsr_iface); so do 49 more of its compute shaders, other networks. So a dispatch is replaced only when its input is E5B9G9R9 (a335c1db6270c355's square-root
//   colour, the networks' input) and its output a larger B10G11R11 image; any other runs as it is (one of the output's own size too, the network for a scene drawn at
//   the output's size: there is nothing to scale). DM_VK_UPSCALER_SQUARE_CS lists keys to replace besides (comma
//   separated). stage_set notes the shader's first texture and first image as it binds them (g_upsq_src, g_upsq_dst), and vk_dispatch records this in place of the
//   network's dispatch, or lets the network run.
// - What (DM_VK_UPSCALER, read at the start; the in-game menu changes it while the game runs: vk_upscaler, front_android.c):
//     game      the network, as the game made it (the default)
//     bicubic   shaders/up_bicubic.comp: Catmull-Rom over the 4x4 texels around each output pixel (DM_VK_UPSCALER_SQUARE=1, the old switch, means this one now)
//     sgsr      shaders/up_sgsr.comp: Qualcomm's Snapdragon Game Super Resolution 1, 12 taps along the edge's direction; DM_VK_UPSCALER_SGSR_SHARP, its edge
//               sharpness (Qualcomm's 2.0)
//     fsr       shaders/up_easu.comp, then up_rcas.comp: AMD's FidelityFX Super Resolution 1, edge-adaptive upsampling and contrast-adaptive sharpening;
//               DM_VK_UPSCALER_FSR_SHARP, RCAS's sharpness in stops (0 the most; 0.25 as BananaNative runs it), below 0 no RCAS
//     scaleforce  shaders/up_scaleforce.comp: ScaleForce (BreadFish64's ScaleFish), one bilinear sample moved off the side of an edge that differs more; no sharpening
//     bilinear  shaders/upscale_square.comp: a bilinear sample (what DM_VK_UPSCALER_SQUARE=1 did before)
//   Each works on the network's input, square-root encoded colour (close to the gamma-2 space the filters are made for), and its last pass squares it into the linear
//   colour the network writes (only an E5B9G9R9 input is that encoding: a B10G11R11 one is linear, as BananaNative found). The result goes to an RGBA16F intermediate of the
//   output's size, which a blit converts into the output (Qualcomm's driver has no storage use of B10G11R11).
// - Anti-aliasing (DM_ANTIALIAS, the launcher's and the in-game menu's, as the Mac build has it): game (the default: the game's own anti-aliasing, which runs before the network)
//   or fxaa ("Original + FXAA": the game's own and shaders/up_fxaa.comp after the upscaler step, whoever drew it, before the game draws its HUD on the picture). After a
//   replacement it is its last pass, on the square-root picture; after the game's network, the network's output is blitted into an intermediate, FXAA reads it through square
//   roots and writes the squares back, and a blit returns it (upsq_post).
// DM_VK_UPSCALER_SQUARE_CS=0 (env.txt): nothing is matched, every network runs as the game made it, and the in-game menu's choice does nothing
static const uint32_t k_upsq_cs[] =
#include "shaders/upscale_square.comp.inc"
;
static const uint32_t k_up_bicubic[] =
#include "shaders/up_bicubic.comp.inc"
;
static const uint32_t k_up_sgsr[] =
#include "shaders/up_sgsr.comp.inc"
;
static const uint32_t k_up_easu[] =
#include "shaders/up_easu.comp.inc"
;
static const uint32_t k_up_rcas[] =
#include "shaders/up_rcas.comp.inc"
;
static const uint32_t k_up_scaleforce[] =
#include "shaders/up_scaleforce.comp.inc"
;
static const uint32_t k_up_fxaa[] =
#include "shaders/up_fxaa.comp.inc"
;
enum { UP_GAME, UP_BICUBIC, UP_SGSR, UP_FSR, UP_SCALEFORCE, UP_BILINEAR, UP_N, UP_RCAS = UP_N, UP_FXAA };   // DM_VK_UPSCALER's values in this order; UP_RCAS: FSR's second pass, UP_FXAA: the anti-aliasing pass (pipelines of their own)
static const char *const k_up_name[UP_N] = {"game", "bicubic", "sgsr", "fsr", "scaleforce", "bilinear"};
static const char *const k_up_what[UP_N] = {"the game's network", "bicubic (Catmull-Rom)", "Snapdragon GSR 1", "AMD FSR 1", "ScaleForce", "a bilinear scale"};
static VkShaderModule g_upsq_m; static VkDescriptorSetLayout g_upsq_dsl; static VkPipelineLayout g_upsq_pl; static VkPipeline g_upsq_p; static VkSampler g_upsq_smp;
typedef struct { VkImage img; VkDeviceMemory mem; VkImageView iv; uint32_t w, h; } up_img;
static up_img g_upsq_tmp, g_up_mid;   // the RGBA16F intermediates, kept while the output's size stays: the passes write them in turn, and the last one written is blitted into the output
static VkPipeline g_up_p[UP_FXAA + 1]; static int g_up_failed[UP_FXAA + 1];   // the upscalers' pipelines, made at first use (UP_BILINEAR's is g_upsq_p)
enum { AA_GAME, AA_FXAA, AA_N };   // DM_ANTIALIAS's values in this order
static const char *const k_aa_name[AA_N] = {"game", "fxaa"};
static _Atomic int g_aa_mode = -1;
static vtex *g_up_post;   // the output of a network dispatch left to the game's shader (the game's upscaler chosen) whose formats upsq_run checked: upsq_post's FXAA after it
static uint64_t g_upsq_n;   // dispatches replaced
static _Atomic int g_up_mode = -1;   // DM_VK_UPSCALER as a UP_* value; -1 before it is read
static _Atomic uint32_t g_up_size[4];   // the last network dispatch's input and output sizes (the in-game menu shows them: vk_upscaler_info)
typedef struct { uint32_t con[16]; uint32_t w, h; float sharp; uint32_t flags; } up_pc;   // shaders/up_common.h's push constants (80 bytes)
static int up_mode(void) {
    int m = atomic_load(&g_up_mode); if (m >= 0) return m;
    const char *e = getenv("DM_VK_UPSCALER"), *q = getenv("DM_VK_UPSCALER_SQUARE"); m = UP_GAME;
    if (e && *e) { int k = -1; for (int i = 0; i < UP_N; i++) if (!strcmp(e, k_up_name[i])) k = i;
        if (k < 0) LOG("[RED] [vk] DM_VK_UPSCALER=%s: not one of game, bicubic, sgsr, fsr, scaleforce, bilinear: the game's network", e); else m = k; }
    else if (q && *q == '1') m = UP_BICUBIC;   // the old switch's stand-in, bicubic since 2026-12-01
    int was = -1; if (atomic_compare_exchange_strong(&g_up_mode, &was, m)) LOG("[vk] upscaler: %s (DM_VK_UPSCALER=%s)", k_up_what[m], k_up_name[m]);
    return atomic_load(&g_up_mode);
}
// The in-game menu's (front_android.c): set (0 to UP_N - 1; -1 only reads) and the choice in effect, applied from the next network dispatch on
int vk_upscaler(int set) {
    int was = up_mode();
    if (set >= 0 && set < UP_N && set != was) { atomic_store(&g_up_mode, set); LOG("[vk] upscaler: %s (was %s; the in-game menu)", k_up_what[set], k_up_what[was]); }
    return up_mode();
}
int dm_gfx_upscaler(const char *name) {   // DM_CTL "upscaler <name>" (hle_hid.c): as the in-game menu's choice, for a scripted run
    for (int i = 0; i < UP_N; i++) if (!strcmp(name, k_up_name[i])) { LOG("DM_CTL: upscaler %s", name); return vk_upscaler(i); }
    LOG("[RED] DM_CTL upscaler %s: not one of game, bicubic, sgsr, fsr, scaleforce, bilinear", name); return -1;
}
static int aa_mode(void) {
    int m = atomic_load(&g_aa_mode); if (m >= 0) return m;
    const char *e = getenv("DM_ANTIALIAS"); m = AA_GAME;
    if (e && *e) { int k = -1; for (int i = 0; i < AA_N; i++) if (!strcmp(e, k_aa_name[i])) k = i;
        if (k < 0) LOG("[RED] [vk] DM_ANTIALIAS=%s: game or fxaa here (no off yet on Android): the game's own", e); else m = k; }
    int was = -1; if (atomic_compare_exchange_strong(&g_aa_mode, &was, m)) LOG("[vk] anti-aliasing: %s (DM_ANTIALIAS=%s)", m == AA_FXAA ? "the game's own and FXAA after the upscaler step, before the HUD" : "the game's own", k_aa_name[m]);
    return atomic_load(&g_aa_mode);
}
int vk_antialias(int set) {   // the in-game menu's: as vk_upscaler, for DM_ANTIALIAS
    int was = aa_mode();
    if (set >= 0 && set < AA_N && set != was) { atomic_store(&g_aa_mode, set); LOG("[vk] anti-aliasing: %s (the in-game menu)", set == AA_FXAA ? "the game's own and FXAA" : "the game's own"); }
    return aa_mode();
}
void vk_upscaler_info(uint32_t v[4]) { for (int i = 0; i < 4; i++) v[i] = atomic_load(&g_up_size[i]); }   // input w, h, output w, h; 0 before the first network dispatch
static float up_envf(const char *k, float d) { const char *e = getenv(k); return e && *e ? (float)atof(e) : d; }
static int upsq_off(void) { const char *b = getenv("DM_VK_UPSCALER_SQUARE_CS"); return b && !strcmp(b, "0"); }
static int upsq_listed(const char *key) {   // whether DM_VK_UPSCALER_SQUARE_CS lists the compute shader key (16 hex digits)
    static char l[1024]; static int init;
    if (!init) { init = 1; const char *e = getenv("DM_VK_UPSCALER_SQUARE_CS"); snprintf(l, sizeof l, "%s", e && strcmp(e, "0") ? e : "");
        if (l[0]) LOG("[vk] upscaler networks replaced by the chosen upscaler (bicubic if it is the game's): %s (DM_VK_UPSCALER_SQUARE_CS)", l); }
    for (const char *p = l; *p; ) { if (!strncmp(p, key, 16) && (p[16] == ',' || !p[16])) return 1; p = strchr(p, ','); if (!p) break; p++; }
    return 0;
}
// 1: a listed key; 2: the network's interface in a game that names the switch (the dispatch still checks its formats and sizes: upsq_run); 0: neither, or switched off
static int upsq_match(const vshader *s) {
    static int on = -1;
    if (on < 0) { on = !upsq_off() && (getenv("DM_VK_UPSCALER") || getenv("DM_VK_UPSCALER_SQUARE"));
        if (upsq_off()) LOG("[vk] DM_VK_UPSCALER_SQUARE_CS=0: a game's upscaler network runs as it is, whatever the upscaler chosen");
        else if (on) up_mode(); }
    if (s->stage != SH_CS || upsq_off()) return 0;
    if (upsq_listed(s->key)) return 1;
    if (!on) return 0;
    return s->nsb == 1 && !(s->sb[0].flags & 1) && s->ntx == 1 && s->tx[0].type == 3 && s->tx[0].array <= 1 && !s->tx[0].separate
        && s->nim == 1 && s->im[0].type == 3 && s->im[0].array <= 1 && s->im[0].flags == 7 ? 2 : 0;   // images' flags 7: loaded and stored, no atomics
}
// ---- The game's own sharpening ----
// agl's NDSR networks end in an unsharp filter over their luma: each output pixel gets strength x (1/2 of itself less 1/8 of each of its four neighbours) on top. The strength is
// one float of the game's push constants (word 28: 2.5 in Ocarina of Time, so 1.25 times a pixel's difference from its neighbours' mean). DM_VK_UPSCALER_GAME_SHARP is the
// share of it kept, 0 (none) to 1 (the default, as the game made it); the launcher's and the in-game menu's Game's sharpening. The network's constants are bound as a copy
// with that float scaled (stage_set, up_sharp_bank), so the network itself, its parts with the middle on the NPU too, runs as it is
static _Atomic int g_up_sharp = -1;   // percent; -1 before it is read
static int up_sharp(void) {
    int v = atomic_load(&g_up_sharp); if (v >= 0) return v;
    float f = up_envf("DM_VK_UPSCALER_GAME_SHARP", 1.0f); v = f >= 0 && f <= 1 ? (int)(f * 100 + 0.5f) : 100;
    if (!(f >= 0 && f <= 1)) LOG("[RED] [vk] DM_VK_UPSCALER_GAME_SHARP=%s: 0 to 1: the game's own", getenv("DM_VK_UPSCALER_GAME_SHARP"));
    int was = -1; atomic_compare_exchange_strong(&g_up_sharp, &was, v); return atomic_load(&g_up_sharp);
}
int vk_sharpness(int set) {   // the in-game menu's: as vk_upscaler, for DM_VK_UPSCALER_GAME_SHARP, in percent
    int was = up_sharp(); if (set >= 0 && set <= 100 && set != was) atomic_store(&g_up_sharp, set);
    return up_sharp();
}
// Where a network's module reads that strength: the byte offset in the push constants (binding b of its set) of the one float it multiplies by both -1/8 and 1/2; 0: none.
// Of Ocarina of Time's 61 NDSR and NDVE compute shaders the 15 last passes of the upscaler have it, at 0x70, and no other
static uint32_t up_sharp_at(const uint32_t *w, size_t n, uint32_t b) {
    if (n < 5 || w[0] != 0x07230203u) return 0;
    uint32_t bound = w[3], at = 0; if (!bound || bound > 1u << 24) return 0;
    enum { CONST = 1, VAR, CHAIN, LOADED }; uint8_t *kind = calloc(bound, 1), *seen = calloc(DMSH_PUSH_SIZE / 4, 1); uint32_t *val = calloc(bound, 4);
    for (size_t i = 5; kind && seen && val && i < n && !at; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *o = w + i; if (!len || i + len > n) break;
        #define ID(k) (o[k] < bound ? o[k] : 0)
        if (op == 43 && len == 4) { kind[ID(2)] = CONST; val[ID(2)] = o[3]; }   // OpConstant, one word
        else if (op == 71 && len == 4 && o[2] == 33 && o[3] == b) kind[ID(1)] = VAR;   // OpDecorate Binding b (decorations come before the constants and the variables)
        else if (op == 65 && len == 7 && kind[ID(3)] == VAR && kind[ID(4)] == CONST && !val[ID(4)] && kind[ID(5)] == CONST && kind[ID(6)] == CONST && val[ID(5)] < DMSH_PUSH_SIZE / 16 && val[ID(6)] < 4) {   // OpAccessChain: member 0, vec4, component
            kind[ID(2)] = CHAIN; val[ID(2)] = 4 * val[ID(5)] + val[ID(6)]; }
        else if (op == 61 && len >= 4 && kind[ID(3)] == CHAIN) { kind[ID(2)] = LOADED; val[ID(2)] = val[ID(3)]; }   // OpLoad
        else if (op == 133 && len == 5) for (int t = 0; t < 2; t++) { uint32_t x = ID(3 + t), y = ID(4 - t);   // OpFMul
            if (kind[x] == LOADED && kind[y] == CONST) { seen[val[x]] |= val[y] == 0xbe000000u ? 1 : val[y] == 0x3f000000u ? 2 : 0; if (seen[val[x]] == 3) at = 4 * val[x]; } }
        #undef ID
        i += len; }
    free(kind); free(seen); free(val);
    return at;
}
static void up_sharp_find(vshader *s) {   // at the shader's making (sh_make): a network this file handles, its module read once more for it
    for (int i = 0; i < s->ncb; i++) if (s->cb[i].slot == DMSH_PUSH_BANK) {
        char p[700]; snprintf(p, sizeof p, "%s/%s.spv", g_spv_dir, s->key); size_t len = 0; char *m = spv_file(p, &len);
        if (m) { s->sharp = up_sharp_at((const uint32_t *)(const void *)m, len / 4, (uint32_t)s->cb[i].binding); free(m); } return; }
}
static const void *up_sharp_bank(const vshader *s, const void *src, uint8_t *bank) {   // the push constants to bind: the game's, or bank with the strength scaled
    int v = up_sharp(); static int said = 100; float f; memcpy(&f, (const uint8_t *)src + s->sharp, 4);
    if (v != said) { said = v; LOG("[vk] the game's sharpening at %d %%: its upscaler network's strength %g, %g of it bound (DM_VK_UPSCALER_GAME_SHARP)", v, f, f * v / 100); }
    if (v == 100) return src;
    memcpy(bank, src, DMSH_PUSH_SIZE); f = f * v / 100; memcpy(bank + s->sharp, &f, 4); return bank;
}
static int upsq_init(void) {   // the bilinear shader, the sampler, the layouts and the bilinear pipeline, once; 0 when they cannot be made (the network then runs)
    static int failed; if (g_upsq_p) return 1; if (failed) return 0;
    VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof k_upsq_cs, .pCode = k_upsq_cs};
    VkSamplerCreateInfo sc = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(up_pc)};   // the upscalers' 80 bytes; the bilinear and movie resamplers read the first 8 (their size)
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    int ok = vkCreateShaderModule(g_vk.dev, &mc, NULL, &g_upsq_m) == VK_SUCCESS && vkCreateSampler(g_vk.dev, &sc, NULL, &g_upsq_smp) == VK_SUCCESS
          && vkCreateDescriptorSetLayout(g_vk.dev, &dl, NULL, &g_upsq_dsl) == VK_SUCCESS;
    pl.pSetLayouts = &g_upsq_dsl;
    ok = ok && vkCreatePipelineLayout(g_vk.dev, &pl, NULL, &g_upsq_pl) == VK_SUCCESS;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g_upsq_pl,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = g_upsq_m, .pName = "main"}};
    ok = ok && vkCreateComputePipelines(g_vk.dev, pcache(), 1, &ci, NULL, &g_upsq_p) == VK_SUCCESS;
    if (!ok) { failed = 1; g_upsq_p = VK_NULL_HANDLE; RED_ONCE(126, "upscaler replacement: its shader, layouts or pipeline could not be made: the network runs"); }
    return ok;
}
static VkPipeline up_pipe(int k) {   // UP_BICUBIC, UP_SGSR, UP_FSR (EASU), UP_SCALEFORCE, UP_RCAS or UP_BILINEAR, made at first use; VK_NULL_HANDLE when it cannot be (the network then runs)
    if (!upsq_init()) return VK_NULL_HANDLE;
    if (k == UP_BILINEAR) return g_upsq_p;
    if (g_up_p[k] || g_up_failed[k]) return g_up_p[k];
    const uint32_t *code = k == UP_BICUBIC ? k_up_bicubic : k == UP_SGSR ? k_up_sgsr : k == UP_FSR ? k_up_easu : k == UP_SCALEFORCE ? k_up_scaleforce : k == UP_RCAS ? k_up_rcas : k_up_fxaa;
    size_t size = k == UP_BICUBIC ? sizeof k_up_bicubic : k == UP_SGSR ? sizeof k_up_sgsr : k == UP_FSR ? sizeof k_up_easu : k == UP_SCALEFORCE ? sizeof k_up_scaleforce : k == UP_RCAS ? sizeof k_up_rcas : sizeof k_up_fxaa;
    VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE; int ok = vkCreateShaderModule(g_vk.dev, &mc, NULL, &m) == VK_SUCCESS;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g_upsq_pl,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}};
    ok = ok && vkCreateComputePipelines(g_vk.dev, pcache(), 1, &ci, NULL, &g_up_p[k]) == VK_SUCCESS;
    if (m) vkDestroyShaderModule(g_vk.dev, m, NULL);
    if (!ok) { g_up_p[k] = VK_NULL_HANDLE; g_up_failed[k] = 1; LOG("[RED] [vk] upscaler %s: its pipeline could not be made: %s", k == UP_RCAS ? "FSR 1's RCAS pass" : k == UP_FXAA ? "FXAA" : k_up_what[k],
                                                                     k == UP_FXAA ? "no FXAA" : "the game's network runs instead"); }
    return g_up_p[k];
}
// An RGBA16F intermediate at the output's size (usage: storage and what reads it next); the one it replaces goes when the current chunk completes
static int up_img_at(up_img *t, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    if (t->img && t->w == w && t->h == h) return 1;
    VkImageCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_STORAGE_BIT | usage,
                            .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView iv = VK_NULL_HANDLE; VkMemoryRequirements mr;
    int ok = vkCreateImage(g_vk.dev, &ic, NULL, &img) == VK_SUCCESS;
    if (ok) { vkGetImageMemoryRequirements(g_vk.dev, img, &mr); uint32_t mt = vkb_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo ma = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt == UINT32_MAX ? vkb_mem_type(mr.memoryTypeBits, 0) : mt};
        ok = vkAllocateMemory(g_vk.dev, &ma, NULL, &mem) == VK_SUCCESS && vkBindImageMemory(g_vk.dev, img, mem, 0) == VK_SUCCESS; }
    VkImageViewCreateInfo vc = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    ok = ok && vkCreateImageView(g_vk.dev, &vc, NULL, &iv) == VK_SUCCESS;
    VkCommandBuffer c = ok ? cb() : VK_NULL_HANDLE;
    if (!c) { if (iv) vkDestroyImageView(g_vk.dev, iv, NULL); if (img) vkDestroyImage(g_vk.dev, img, NULL); if (mem) vkFreeMemory(g_vk.dev, mem, NULL);
        RED_ONCE(127, "upscaler replacement: no %ux%u intermediate: the network runs", w, h); return 0; }
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
    if (t->img) { dead_add(1, (uint64_t)t->iv); dead_add(3, (uint64_t)t->img); dead_add(4, (uint64_t)t->mem); }
    t->img = img; t->mem = mem; t->iv = iv; t->w = w; t->h = h;
    return 1;
}
static VkDescriptorSet upsq_set_to(VkImageView src, VkImageView dst) {   // one of the current chunk's own sets, written now (as bcd_set): src sampled, dst stored
    chunk *c = cur(); if (!c) return VK_NULL_HANDLE;
    if (c->ups_used == c->nups) {
        VkDescriptorSet s = ds_alloc(g_upsq_dsl); if (!s) return VK_NULL_HANDLE;
        if (c->nups == c->cups) { c->cups = c->cups ? 2 * c->cups : 4; c->ups = realloc(c->ups, (size_t)c->cups * sizeof *c->ups); }
        c->ups[c->nups++] = s;
    }
    VkDescriptorSet set = c->ups[c->ups_used++];
    VkDescriptorImageInfo ii[2] = {{g_upsq_smp, src, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, dst, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii[0], NULL, NULL},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[1], NULL, NULL}};
    vkUpdateDescriptorSets(g_vk.dev, 2, w, 0, NULL);
    return set;
}
static int up_pass(VkCommandBuffer c, VkPipeline p, VkImageView src, VkImageView dst, const up_pc *pc) {   // one pass over the output's pixels, after a full barrier
    VkDescriptorSet set = upsq_set_to(src, dst); if (!set) return 0;
    cb_barrier();
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_upsq_pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(c, g_upsq_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *pc, pc);
    vkCmdDispatch(c, (pc->w + 7) / 8, (pc->h + 7) / 8, 1);
    return 1;
}
static uint32_t up_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
// In place of a network's dispatch, with what stage_set noted: 1 when recorded, 0 when it cannot be or the game's network is chosen (the caller dispatches the network)
static int upsq_run(const vshader *sh) {
    vtex *s = g_upsq_src, *d = g_upsq_dst; VkImageView siv = g_upsq_src_iv;
    g_up_post = NULL;   // (set below only for this dispatch, when its network runs)
    if (!s || !d || !siv || s == d || s->conv || d->conv || s->samples > 1 || d->samples > 1 || d->type != VK_IMAGE_TYPE_2D || d->aspect != VK_IMAGE_ASPECT_COLOR_BIT || d->w < s->w || d->h < s->h) return 0;
    if (s->fmt != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 || d->fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32) {   // not the NDSR networks' square-root input
        if (sh->upsq == 1) RED_ONCE(128, "upscaler replacement: input format %d and output format %d are not the pair it decodes (E5B9G9R9 square-root colour in, B10G11R11 out): the network runs", s->fmt, d->fmt);
        return 0; }
    atomic_store(&g_up_size[0], s->w); atomic_store(&g_up_size[1], s->h); atomic_store(&g_up_size[2], d->w); atomic_store(&g_up_size[3], d->h);
    static uint32_t said_sw, said_sh; if (said_sw != s->w || said_sh != s->h) { said_sw = s->w; said_sh = s->h;   // (each new scene size: which network takes it, whatever runs)
        LOG("[vk] upscaler network %s (%s): s%llu %ux%u (vk%d) to s%llu %ux%u (vk%d)", sh->key, sh->upsq == 1 ? "listed" : "by its interface",
            (unsigned long long)s->serial, s->w, s->h, s->fmt, (unsigned long long)d->serial, d->w, d->h, d->fmt); }
    // The scene at the output's own size (Ocarina of Time's 3D resolution at the output's rows, where its 8df148d58b7cbe8e still runs): nothing to scale, so no replacement
    // has a job; the game's network runs whatever is chosen, its sizes are the in-game menu's and FXAA follows it as after any network dispatch (upsq_post)
    if (d->w == s->w && d->h == s->h) { g_up_post = d; return 0; }
    int m = up_mode(); if (m == UP_GAME && sh->upsq == 1) m = UP_BICUBIC;   // a listed key is replaced whatever is chosen
    if (m == UP_GAME) { g_up_post = d; return 0; }   // the network runs (FXAA after it: upsq_post)
    VkFormatProperties ip, op, tp; vkGetPhysicalDeviceFormatProperties(g_vk.pd, s->fmt, &ip); vkGetPhysicalDeviceFormatProperties(g_vk.pd, d->fmt, &op);
    vkGetPhysicalDeviceFormatProperties(g_vk.pd, VK_FORMAT_R16G16B16A16_SFLOAT, &tp);
    if (!(ip.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) || !(op.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || !(d->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
        || (tp.optimalTilingFeatures & (VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
           != (VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        RED_ONCE(129, "upscaler replacement: the GPU cannot filter format %d, blit to format %d or store, sample and blit RGBA16F: the network runs", s->fmt, d->fmt); return 0; }
    float rcas = m == UP_FSR ? up_envf("DM_VK_UPSCALER_FSR_SHARP", 0.25f) : -1;
    VkPipeline p1 = up_pipe(m), p2 = m == UP_FSR && rcas >= 0 ? up_pipe(UP_RCAS) : VK_NULL_HANDLE, pf = aa_mode() == AA_FXAA ? up_pipe(UP_FXAA) : VK_NULL_HANDLE;
    const VkImageUsageFlags use = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!p1 || (m == UP_FSR && rcas >= 0 && !p2) || !up_img_at(&g_upsq_tmp, d->w, d->h, use) || !up_img_at(&g_up_mid, d->w, d->h, use)) return 0;
    VkCommandBuffer c = cb(); if (!c) return 0;
    // The passes in order, each into the other intermediate: the upscaler (FSR: EASU, then RCAS), then FXAA; the last one squares (bilinear's shader squares itself, so FXAA
    // after it reads through square roots)
    VkPipeline pass[3]; up_pc pc[3]; int n = 0;
    memset(pc, 0, sizeof pc);
    pass[n] = p1; pc[n].w = d->w; pc[n].h = d->h;
    if (m == UP_SGSR) pc[n].sharp = up_envf("DM_VK_UPSCALER_SGSR_SHARP", 2.0f);
    if (m == UP_FSR) {   // AMD's FsrEasuCon for the whole image (the input texture's size is the scene's)
        float sx = (float)s->w / d->w, sy = (float)s->h / d->h, rw = 1.0f / s->w, rh = 1.0f / s->h;
        float con[16] = {sx, sy, 0.5f * sx - 0.5f, 0.5f * sy - 0.5f, rw, rh, rw, -rh, -rw, 2 * rh, rw, 2 * rh, 0, 4 * rh, 0, 0};
        for (int i = 0; i < 16; i++) pc[n].con[i] = up_bits(con[i]);
    }
    if (m == UP_BILINEAR) { pc[n].con[0] = d->w; pc[n].con[1] = d->h; }   // (upscale_square.comp reads its size from the first 8 bytes, and squares)
    n++;
    if (p2) { pass[n] = p2; pc[n].w = d->w; pc[n].h = d->h; pc[n].sharp = rcas; n++; }
    if (pf) { pass[n] = pf; pc[n].w = d->w; pc[n].h = d->h; pc[n].flags = m == UP_BILINEAR ? 2 : 0; n++; }
    pc[n - 1].flags |= 1;
    up_img *img[2] = {&g_upsq_tmp, &g_up_mid};
    int ok = 1;
    for (int i = 0; i < n && ok; i++) ok = up_pass(c, pass[i], i ? img[(i - 1) & 1]->iv : siv, img[i & 1]->iv, &pc[i]);
    if (!ok) { bf_reset(); return 0; }   // (a pass may have bound its pipeline: the network's dispatch binds its own again)
    cb_barrier();
    const up_img *last = img[(n - 1) & 1];
    VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)d->w, (int32_t)d->h, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)d->w, (int32_t)d->h, 1}}};
    vkCmdBlitImage(c, last->img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    cb_barrier(); bf_reset();   // the next draw or dispatch binds its own state again (a compute pipeline and push constants through another layout)
    crumb('c', k_up_name[m], pf ? "fxaa" : "", (d->w + 7) / 8, (d->h + 7) / 8);
    static int logged_mode = -1; static uint32_t logged_w;
    if (g_upsq_n++ < 4 || m * 2 + !!pf != logged_mode || s->w != logged_w) {
        logged_mode = m * 2 + !!pf; logged_w = s->w;
        LOG("[vk] upscaler network %s replaced (%s) by %s%s%s: s%llu %ux%u (vk%d) scaled to s%llu %ux%u (vk%d)", sh->key, sh->upsq == 1 ? "listed" : "by its interface", k_up_what[m],
            m == UP_FSR ? (p2 ? " (EASU + RCAS)" : " (EASU alone)") : "", pf ? ", then FXAA" : "", (unsigned long long)s->serial, s->w, s->h, s->fmt, (unsigned long long)d->serial, d->w, d->h, d->fmt); }
    return 1;
}
// After a network dispatch the game's own shader drew (vk_dispatch, the game's upscaler chosen): FXAA on its output with DM_ANTIALIAS=fxaa. The output (B10G11R11, linear colour)
// is blitted into an intermediate, the FXAA pass reads that through square roots and writes the squares into the other, and a blit takes it back into the output
static void upsq_post(const vshader *sh) {
    vtex *d = g_up_post; g_up_post = NULL;
    if (!d || aa_mode() != AA_FXAA) return;
    VkFormatProperties op; vkGetPhysicalDeviceFormatProperties(g_vk.pd, d->fmt, &op);
    VkPipeline pf = up_pipe(UP_FXAA);
    const VkImageUsageFlags use = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!(op.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(op.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || !(d->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        || !(d->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) { RED_ONCE(209, "FXAA after the game's upscaler network: its output (format %d) cannot be blitted here: no FXAA", d->fmt); return; }
    if (!pf || !up_img_at(&g_upsq_tmp, d->w, d->h, use) || !up_img_at(&g_up_mid, d->w, d->h, use)) return;
    VkCommandBuffer c = cb(); if (!c) return;   // (closes the dispatch run with its barrier: cs_chain_close)
    VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)d->w, (int32_t)d->h, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)d->w, (int32_t)d->h, 1}}};
    cb_barrier();
    vkCmdBlitImage(c, d->img, VK_IMAGE_LAYOUT_GENERAL, g_up_mid.img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    up_pc pc = {.w = d->w, .h = d->h, .flags = 3};   // square roots in, squares out
    if (!up_pass(c, pf, g_up_mid.iv, g_upsq_tmp.iv, &pc)) { bf_reset(); return; }
    cb_barrier();
    vkCmdBlitImage(c, g_upsq_tmp.img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    cb_barrier(); bf_reset();
    crumb('c', "fxaa", sh->key, (d->w + 7) / 8, (d->h + 7) / 8);
    static uint32_t said_w; if (said_w != d->w) { said_w = d->w; LOG("[vk] FXAA after the game's upscaler network %s: s%llu %ux%u (vk%d), through square roots", sh->key, (unsigned long long)d->serial, d->w, d->h, d->fmt); }
}

// ---------------- nn::ndve's movie network: its picture through, its correction left out ----------------
// Ocarina of Time's title and opening movies go through nn::ndve (Movie/Ndve/Ndve-Nvn2-vid_seq5.dat): each movie frame is 14 dispatches, the colour conversion 49dff010b9832251
// (the decoded NV12 planes into a 1920x1080 RGBA8 picture), eleven of a U-Net over it, 5a7d69b067a7f011 (the U-Net's last convolution added to the picture, into a 1920x1080
// RGB10A2 image) and the resampler 4f41ccf24f163e0d (that image to 2560x1440 RGBA8, the picture the title draws its menu over). Qualcomm's compiler did not finish the U-Net's
// largest layer (e6be82d835fbe4d3, 2.2 MB of SPIR-V), so every dispatch of the model was left out and the movie behind the title menu stayed black. Now the colour
// conversion runs as the game made it, the U-Net stays left out, and its last convolution and the resampler are replaced by what they do to the picture without the
// network's correction (the residual the U-Net adds): the picture copied into the RGB10A2 image, and that image scaled to the resampler's output by a linear blit. The
// movie shows; what the network adds (its sharpening) is not there yet: the host's own engine of the model, as nvn_ndve.inc runs it on the Mac, is the way to it.
// The two are found by their keys, and their images as stage_set notes a replaced shader's first texture and first image (g_upsq_src, g_upsq_dst): the picture and the
// image for the last convolution, the image and the output for the resampler. DM_VK_NDVE=0 (env.txt): every dispatch of the model left out as before; =1: the game's run
static int ndve_mode(void) { static int m = -2; if (m == -2) { const char *e = getenv("DM_VK_NDVE"); m = e && *e == '0' ? 0 : e && *e == '1' ? 1 : 2; } return m; }   // 2: through
static int ndve_role(const char *key) {   // 3: the last convolution, 4: the resampler, replaced (upsq values of their own); 0: any other shader
    if (ndve_mode() != 2) return 0;
    if (!memcmp(key, "5a7d69b067a7f011", 16)) return 3;
    if (!memcmp(key, "4f41ccf24f163e0d", 16)) return 4;
    return 0;
}
static uint64_t g_ndve_through[2];   // movie frames: pictures copied, pictures resampled
// The resampler into an sRGB output, in one dispatch: shaders/ndve_resample.comp samples the picture bilinearly and stores through the output's UNORM view (storage_view),
// on the upscaler replacement's layout and sampler (upsq_init). It was a blit into a UNORM image of the output's size and a vkCmdCopyImage from it into the output:
// Qualcomm's driver (0x80320048) allocated GPU memory from the kernel inside that copy and freed it at the command pool's reset, a 2560x1440 picture every movie
// frame, and on the Odin 3 the two replay threads spent about 0.6 of a core there (simpleperf: vkCmdCopyImage → kgsl_sharedmem_alloc 24 % of the process's samples,
// vkResetCommandPool → ioctl_kgsl_sharedmem_free 18 %), while the game waited on them: the title held 24-40 fps with 1.5 ms of GPU work a frame
static const uint32_t k_ndve_rs_cs[] =
#include "shaders/ndve_resample.comp.inc"
;
static VkPipeline g_ndve_rs_p;
static int ndve_rs_init(void) {   // the pipeline, once; 0 when it cannot be made (the blit and copy then)
    static int failed; if (g_ndve_rs_p) return 1; if (failed || !upsq_init()) return 0;
    VkShaderModuleCreateInfo mc = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof k_ndve_rs_cs, .pCode = k_ndve_rs_cs};
    VkShaderModule m = VK_NULL_HANDLE; int ok = vkCreateShaderModule(g_vk.dev, &mc, NULL, &m) == VK_SUCCESS;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g_upsq_pl,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}};
    ok = ok && vkCreateComputePipelines(g_vk.dev, pcache(), 1, &ci, NULL, &g_ndve_rs_p) == VK_SUCCESS;
    if (m) vkDestroyShaderModule(g_vk.dev, m, NULL);
    if (!ok) { failed = 1; g_ndve_rs_p = VK_NULL_HANDLE; RED_ONCE(208, "nn::ndve movie network: the resampler's compute form could not be made: a blit and a copy instead"); }
    return ok;
}
static int ndve_rs_compute(vtex *s, vtex *d, VkFormat unorm) {   // 1 when recorded
    // the output, an sRGB target made without storage use, takes it once (vt_storage_up: STORAGE for views in its UNORM twin; the game's own resampler, which this
    // replaces, binds it to an image slot the same way)
    if (!g_upsq_src_iv || !ndve_rs_init() || !vt_storage_up(d)) return 0;
    VkImageView dv = storage_view(d, NULL, VK_IMAGE_VIEW_TYPE_2D, unorm); if (!dv) return 0;
    VkDescriptorSet set = upsq_set_to(g_upsq_src_iv, dv); VkCommandBuffer c = cb(); if (!set || !c) return 0;
    uint32_t pc[2] = {d->w, d->h};
    cb_barrier();
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_ndve_rs_p);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, g_upsq_pl, 0, 1, &set, 0, NULL);
    vkCmdPushConstants(c, g_upsq_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(c, (d->w + 7) / 8, (d->h + 7) / 8, 1);
    cb_barrier(); bf_reset();   // the next draw or dispatch binds its own state again
    crumb('c', "ndve_resample", "", (d->w + 7) / 8, (d->h + 7) / 8);
    (void)s; return 1;
}
static int ndve_run(const vshader *sh) {   // in place of the dispatch: 1 when recorded, 0 when it cannot be (the dispatch is then left out: its pipeline is never made)
    vtex *s = g_upsq_src, *d = g_upsq_dst; int rs = sh->upsq == 4;
    if (!s || !d || s == d || s->conv || d->conv || s->samples > 1 || d->samples > 1 || d->type != VK_IMAGE_TYPE_2D || s->aspect != VK_IMAGE_ASPECT_COLOR_BIT || d->aspect != VK_IMAGE_ASPECT_COLOR_BIT
        || s->w != 1920 || s->h != 1080 || d->w != (rs ? 2560u : 1920u) || d->h != (rs ? 1440u : 1080u)) {
        RED_ONCE(205, "nn::ndve movie network: %s's picture or image is not the model's (%s s%llu %ux%u vk%d, image s%llu %ux%u vk%d): its dispatch is left out", sh->key,
                 s ? "picture" : "no picture", (unsigned long long)(s ? s->serial : 0), s ? s->w : 0, s ? s->h : 0, s ? s->fmt : 0, (unsigned long long)(d ? d->serial : 0), d ? d->w : 0, d ? d->h : 0, d ? d->fmt : 0);
        return 0; }
    VkFormatProperties ip, op; vkGetPhysicalDeviceFormatProperties(g_vk.pd, s->fmt, &ip); vkGetPhysicalDeviceFormatProperties(g_vk.pd, d->fmt, &op);
    // the resampler writes the picture's values as they are through a UNORM view of its sRGB output (the shader stores rint(255 v) / 255), so a blit into that sRGB image,
    // which would encode them, goes into an RGBA8 UNORM image of the output's size instead and is copied across bit for bit (the formats are of one size)
    int srgb = d->fmt == VK_FORMAT_R8G8B8A8_SRGB || d->fmt == VK_FORMAT_B8G8R8A8_SRGB;
    VkFormat bf = srgb ? (d->fmt == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_B8G8R8A8_UNORM) : d->fmt;
    VkFormatProperties bp; vkGetPhysicalDeviceFormatProperties(g_vk.pd, bf, &bp);
    if (!(ip.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || (rs && !(ip.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
        || !((srgb ? bp : op).optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) || !(s->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || !(d->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        RED_ONCE(206, "nn::ndve movie network: the GPU cannot blit format %d into format %d (%s): its dispatch is left out", s->fmt, srgb ? bf : d->fmt, sh->key); return 0; }
    static int rs_cs = -1; if (rs_cs < 0) { const char *e = getenv("DM_VK_NDVE_RS_CS"); rs_cs = !(e && *e == '0'); }   // DM_VK_NDVE_RS_CS=0: the blit and copy, as before
    { const char *f = getenv("DM_VK_NDVE_FLIP"); if (f && *f == '1') rs_cs = 0; }   // the flip test is the blit's
    if (rs && srgb && rs_cs && ndve_rs_compute(s, d, bf)) {
        if (!g_ndve_through[rs]++) LOG("[vk] nn::ndve movie network: %s replaced: s%llu %ux%u (vk%d) scaled into s%llu %ux%u (vk%d) by a compute pass through its UNORM view; the U-Net "
                                       "stays left out, so the movie shows without its correction (gfx_vk_upsq.inc)", sh->key, (unsigned long long)s->serial, s->w, s->h, s->fmt,
                                       (unsigned long long)d->serial, d->w, d->h, d->fmt);
        return 1;
    }
    static struct { VkImage img; VkDeviceMemory mem; uint32_t w, h; VkFormat f; } t;   // the UNORM image an sRGB output's blit goes into, kept while its size and format stay
    if (srgb && (!t.img || t.w != d->w || t.h != d->h || t.f != bf)) {
        VkImageCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = bf, .extent = {d->w, d->h, 1}, .mipLevels = 1, .arrayLayers = 1,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkMemoryRequirements mr;
        int ok = vkCreateImage(g_vk.dev, &ic, NULL, &img) == VK_SUCCESS;
        if (ok) { vkGetImageMemoryRequirements(g_vk.dev, img, &mr); uint32_t mt = vkb_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkMemoryAllocateInfo ma = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt == UINT32_MAX ? vkb_mem_type(mr.memoryTypeBits, 0) : mt};
            ok = vkAllocateMemory(g_vk.dev, &ma, NULL, &mem) == VK_SUCCESS && vkBindImageMemory(g_vk.dev, img, mem, 0) == VK_SUCCESS; }
        VkCommandBuffer c0 = ok ? cb() : VK_NULL_HANDLE;
        if (!c0) { if (img) vkDestroyImage(g_vk.dev, img, NULL); if (mem) vkFreeMemory(g_vk.dev, mem, NULL); RED_ONCE(207, "nn::ndve movie network: no %ux%u image for the resampler's blit: left out", d->w, d->h); return 0; }
        VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vkCmdPipelineBarrier(c0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
        if (t.img) { dead_add(3, (uint64_t)t.img); dead_add(4, (uint64_t)t.mem); }
        t.img = img; t.mem = mem; t.w = d->w; t.h = d->h; t.f = bf;
    }
    VkCommandBuffer c = cb(); if (!c) return 0;
    cb_barrier();
    VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)s->w, (int32_t)s->h, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)d->w, (int32_t)d->h, 1}}};
    { const char *f = getenv("DM_VK_NDVE_FLIP"); if (rs && f && *f == '1') { bl.dstOffsets[0].y = (int32_t)d->h; bl.dstOffsets[1].y = 0; } }   // a test: the resampler's output upside down
    vkCmdBlitImage(c, s->img, VK_IMAGE_LAYOUT_GENERAL, srgb ? t.img : d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, rs ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    if (srgb) { cb_barrier(); VkImageCopy cp = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {d->w, d->h, 1}};
        vkCmdCopyImage(c, t.img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp); }
    cb_barrier(); bf_reset();   // the next draw or dispatch binds its own state again
    crumb('c', rs ? "ndve_resample_blit" : "ndve_picture_copy", "", d->w, d->h);
    if (!g_ndve_through[rs]++) LOG("[vk] nn::ndve movie network: %s replaced: s%llu %ux%u (vk%d) %s s%llu %ux%u (vk%d); the U-Net between them stays left out, so the movie shows "
                                   "without its correction (gfx_vk_upsq.inc)", sh->key, (unsigned long long)s->serial, s->w, s->h, s->fmt, rs ? "scaled into" : "copied into",
                                   (unsigned long long)d->serial, d->w, d->h, d->fmt);
    return 1;
}
