// Gathers made at the centre of the footprint Maxwell picks (gfx_vk_lmod.inc lm_code). A gather's four texels are the bilinear footprint of its position, from
// floor(uv × size - 0.5), and a shader that gathers at a texel's centre, (i + 0.5) / size, asks for the footprint at a boundary: which of the two the hardware
// takes depends on how it rounds the position into its sub-texel grid. Maxwell rounds it to 1/256 of a texel, so a position a rounding error below the centre still
// takes the footprint from the centre's texel on; the Adreno 830 takes the one before it for some columns and not others, as the float product (x + 0.5) × (1 / size)
// falls just below or on the centre. Ocarina of Time's ambient occlusion (agl's compute shader 990c4f533a4ebd0d) gathers its half-size depth that way to make each
// texel's normal from its neighbours, and on the Odin 3 the wrong neighbour in some columns gave vertical bars of occlusion on the walls, which moved with the camera
// (the pattern is the screen's, not the scene's). Every OpImageGather and OpImageDrefGather of a 2D or 2D array image is made at its footprint's centre instead:
// p = uv × size - 0.5 + 1/512, which floors as Maxwell's rounding to 1/256 does, and the gather at (floor(p) + 1) / size, a point inside one footprint on every GPU
// (spv_bilin.h places its gathers so too). Offsets and the other image operands stay as they are. The module in out (cap words): its word count, or 0 when nothing
// was rewritten (no such gather, or a module it doesn't follow); *need, when given, the words it takes; *sites, when given, the gathers rewritten. Self-contained
// (no libc) for dm/tools/tests/test_spv_gather.py.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { SPV_GATHER_SITE_WORDS = 72 };

static int spv_gather_str(const uint32_t *s, uint32_t nw, const char *e) {   // an instruction's literal string equal to e (no libc)
    for (uint32_t k = 0;; k++) { if (k / 4 >= nw) return 0; char c = (char)(s[k / 4] >> (8 * (k % 4))); if (c != e[k]) return 0; if (!c) return 1; }
}
// the type of id: from the instruction that makes it, for those a sampled image comes from (a load, OpSampledImage, a copy, a select, a phi, a function's parameter
// or call); 0 when it is made otherwise
static uint32_t spv_gather_type_of(const uint32_t *w, size_t n, uint32_t id) {
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff; if (!len || i + len > n) return 0;
        if ((op == 61 || op == 86 || op == 83 || op == 169 || op == 245 || op == 55 || op == 57) && len >= 3 && w[i + 2] == id) return w[i + 1];
        i += len; }
    return 0;
}
// the image type of a sampled image's type, when it is a 2D image that is not multisampled (*arr: arrayed); 0 otherwise
static uint32_t spv_gather_image(const uint32_t *w, size_t n, uint32_t sit, uint32_t *arr) {
    uint32_t im = 0; *arr = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff; if (!len || i + len > n) return 0; if (op == 27 && len == 3 && w[i + 1] == sit) im = w[i + 2]; i += len; }   // OpTypeSampledImage
    if (!im) return 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 25 && len >= 9 && w[i + 1] == im) { if (w[i + 3] != 1 || w[i + 6]) return 0; *arr = w[i + 5]; return im; }   // OpTypeImage: Dim 2D, not MS
        i += len; }
    return 0;
}
static size_t spv_gather(const uint32_t *w, size_t n, uint32_t *out, size_t cap, size_t *need, int *sites) {
    if (need) *need = 0;
    if (sites) *sites = 0;
    if (n < 5 || w[0] != 0x07230203) return 0;
    uint32_t bound = w[3], glsl = 0, tf = 0, ti = 0, v2f = 0, v3f = 0, v2i = 0, v3i = 0;
    int hasq = 0; size_t memmodel = 0, firstcap = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff; if (!len || i + len > n) return 0;
        if (op == 17 && len == 2) { if (!firstcap) firstcap = i; if (w[i + 1] == 50) hasq = 1; }   // OpCapability (ImageQuery)
        if (op == 11 && len >= 3 && spv_gather_str(w + i + 2, len - 2, "GLSL.std.450")) glsl = w[i + 1];   // OpExtInstImport
        if (op == 14 && !memmodel) memmodel = i;   // OpMemoryModel
        if (op == 22 && len == 3 && w[i + 2] == 32) tf = w[i + 1];   // OpTypeFloat 32
        if (op == 21 && len == 4 && w[i + 2] == 32 && w[i + 3] == 1 && !ti) ti = w[i + 1];   // OpTypeInt 32 signed
        i += len; }
    if (!tf || !memmodel || !firstcap) return 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 23 && len == 4 && w[i + 2] == tf) { if (w[i + 3] == 2) v2f = w[i + 1]; if (w[i + 3] == 3) v3f = w[i + 1]; }   // OpTypeVector float
        if (op == 23 && len == 4 && ti && w[i + 2] == ti) { if (w[i + 3] == 2) v2i = w[i + 1]; if (w[i + 3] == 3) v3i = w[i + 1]; }   // OpTypeVector int
        i += len; }
    // the gathers of 2D images: counted, and whether an array one needs the 3-component types
    uint32_t nsite = 0, need3 = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if ((op == 96 || op == 97) && len >= 6) { uint32_t arr, st = spv_gather_type_of(w, n, w[i + 3]); if (st && spv_gather_image(w, n, st, &arr)) { nsite++; if (arr) need3 = 1; } }
        i += len; }
    if (!nsite) return 0;
    size_t want = n + 2 + 6 + 4 * 5 + 4 * 3 + 5 * 2 + (size_t)nsite * SPV_GATHER_SITE_WORDS;
    if (need) *need = want;
    if (sites) *sites = (int)nsite;
    if (!out || cap < want) return 0;
    uint32_t nid = bound;
    uint32_t nglsl = glsl ? 0 : nid++; if (!glsl) glsl = nglsl;
    uint32_t nti = ti ? 0 : nid++; if (!ti) ti = nti;
    uint32_t nv2f = v2f ? 0 : nid++; if (!v2f) v2f = nv2f;
    uint32_t nv3f = v3f || !need3 ? 0 : nid++; if (!v3f) v3f = nv3f;
    uint32_t nv2i = v2i ? 0 : nid++; if (!v2i) v2i = nv2i;
    uint32_t nv3i = v3i || !need3 ? 0 : nid++; if (!v3i) v3i = nv3i;
    uint32_t izero = nid++, fone = nid++, fnudge = nid++, one2 = nid++, nudge2 = nid++;
    size_t k = 0; for (; k < 5; k++) out[k] = w[k];
    int types = 0, done = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (i == firstcap && !hasq) { out[k++] = 2u << 16 | 17; out[k++] = 50; }   // OpCapability ImageQuery
        if (i == memmodel && nglsl) {   // OpExtInstImport %glsl "GLSL.std.450"
            static const char nm[16] = "GLSL.std.450"; out[k++] = 6u << 16 | 11; out[k++] = nglsl;
            for (int q = 0; q < 4; q++) out[k++] = (uint32_t)(uint8_t)nm[4 * q] | (uint32_t)(uint8_t)nm[4 * q + 1] << 8 | (uint32_t)(uint8_t)nm[4 * q + 2] << 16 | (uint32_t)(uint8_t)nm[4 * q + 3] << 24; }
        if (op == 54 && !types) {   // before the first OpFunction: the types the module lacks, then the constants
            types = 1;
            if (nti) { out[k++] = 4u << 16 | 21; out[k++] = nti; out[k++] = 32; out[k++] = 1; }
            if (nv2f) { out[k++] = 4u << 16 | 23; out[k++] = nv2f; out[k++] = tf; out[k++] = 2; }
            if (nv3f) { out[k++] = 4u << 16 | 23; out[k++] = nv3f; out[k++] = tf; out[k++] = 3; }
            if (nv2i) { out[k++] = 4u << 16 | 23; out[k++] = nv2i; out[k++] = ti; out[k++] = 2; }
            if (nv3i) { out[k++] = 4u << 16 | 23; out[k++] = nv3i; out[k++] = ti; out[k++] = 3; }
            out[k++] = 4u << 16 | 43; out[k++] = ti; out[k++] = izero; out[k++] = 0;   // OpConstant %int 0: level 0
            out[k++] = 4u << 16 | 43; out[k++] = tf; out[k++] = fone; out[k++] = 0x3f800000u;   // 1.0
            out[k++] = 4u << 16 | 43; out[k++] = tf; out[k++] = fnudge; out[k++] = 0x3eff0000u;   // 0.498046875: the texels' centres, less half a 1/256 step
            out[k++] = 5u << 16 | 44; out[k++] = v2f; out[k++] = one2; out[k++] = fone; out[k++] = fone;   // OpConstantComposite (1, 1)
            out[k++] = 5u << 16 | 44; out[k++] = v2f; out[k++] = nudge2; out[k++] = fnudge; out[k++] = fnudge;
        }
        uint32_t arr = 0, im = 0;
        if ((op == 96 || op == 97) && len >= 6 && types) { uint32_t st = spv_gather_type_of(w, n, w[i + 3]); if (st) im = spv_gather_image(w, n, st, &arr); }
        if (im) {
            uint32_t si = w[i + 3], co = w[i + 4];
            uint32_t img = nid++, sz = nid++, sz2 = arr ? nid++ : sz, szf = nid++, uv = nid++, p = nid++, p2 = nid++, fl = nid++, c1 = nid++, cc = nid++, nc = arr ? nid++ : cc;
            out[k++] = 4u << 16 | 100; out[k++] = im; out[k++] = img; out[k++] = si;   // OpImage %img %si
            out[k++] = 5u << 16 | 103; out[k++] = arr ? v3i : v2i; out[k++] = sz; out[k++] = img; out[k++] = izero;   // OpImageQuerySizeLod: level 0
            if (arr) { out[k++] = 7u << 16 | 79; out[k++] = v2i; out[k++] = sz2; out[k++] = sz; out[k++] = sz; out[k++] = 0; out[k++] = 1; }   // OpVectorShuffle: its width and height
            out[k++] = 4u << 16 | 111; out[k++] = v2f; out[k++] = szf; out[k++] = sz2;   // OpConvertSToF
            out[k++] = 7u << 16 | 79; out[k++] = v2f; out[k++] = uv; out[k++] = co; out[k++] = co; out[k++] = 0; out[k++] = 1;   // the position's u, v
            out[k++] = 5u << 16 | 133; out[k++] = v2f; out[k++] = p; out[k++] = uv; out[k++] = szf;   // OpFMul: in texels
            out[k++] = 5u << 16 | 131; out[k++] = v2f; out[k++] = p2; out[k++] = p; out[k++] = nudge2;   // OpFSub: from the texels' centres, half a 1/256 step on
            out[k++] = 6u << 16 | 12; out[k++] = v2f; out[k++] = fl; out[k++] = glsl; out[k++] = 8; out[k++] = p2;   // Floor: the footprint Maxwell takes
            out[k++] = 5u << 16 | 129; out[k++] = v2f; out[k++] = c1; out[k++] = fl; out[k++] = one2;   // OpFAdd
            out[k++] = 5u << 16 | 136; out[k++] = v2f; out[k++] = cc; out[k++] = c1; out[k++] = szf;   // OpFDiv: the footprint's centre
            if (arr) { out[k++] = 8u << 16 | 79; out[k++] = v3f; out[k++] = nc; out[k++] = cc; out[k++] = co; out[k++] = 0; out[k++] = 1; out[k++] = 4; }   // and the layer
            for (uint32_t q = 0; q < len; q++) out[k + q] = w[i + q];
            out[k + 4] = nc;   // the gather itself, at the centre, its other operands as they were
            k += len; i += len; done++; continue;
        }
        for (uint32_t q = 0; q < len; q++) out[k + q] = w[i + q];
        k += len; i += len; }
    if (!types || !done) return 0;
    out[3] = nid; return k;
}
