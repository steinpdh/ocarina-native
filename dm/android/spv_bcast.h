// Shuffles from a fixed lane of the invocation's own 32-lane warp as two broadcasts, on a GPU whose subgroups have 64 lanes (the Adreno 830's compute shaders).
// After spv_wide, a Maxwell SHFL.IDX with an immediate lane k reads lane (lane & ~31) | k (spv_wide.h). Most warp exchanges of the game's kernels are of that kind:
// Ocarina of Time's task / mesh compute forms 1,344 of their 1,388 shuffles, its other compute modules 9,024 of 24,493. spv_shlds makes each shuffle of a compute
// module an exchange through workgroup memory (a store, barriers and a load). Qualcomm's 512.800.40 gets that exchange wrong in Ocarina of Time's five kernels that
// place each plant's parts (one warp a plant, one lane a node; 510c344f1b4e4e55 and four more): the parts jumped to other places from frame to frame, and as shuffles
// they stood still but wrong, as on 512.800.72 (spv_shlds.h), where the exchange is right. With the lane fixed no exchange is needed: the value is lane k's or lane
// 32 + k's, an OpGroupNonUniformBroadcast of each, and the invocation's warp (lane & ~31 not 0: the second) picks one. No shared memory and no order between lanes.
// A source lane that is inactive gives an undefined value in either form, as on Maxwell. Taken: a scalar shuffle in the Subgroup scope whose index is an OpBitwiseOr
// of an integer constant under 32 and an OpBitwiseAnd of an OpLoad of the BuiltIn SubgroupLocalInvocationId variable and the constant 0xffffffe0, in either order
// (spv_wide's form). Exact on a subgroup of exactly 64 lanes only: the caller applies it there. The idea is Asterwake's (its commit 925483db, for Turnip, where a
// shuffle is a loop of rotates); this is written anew for this host's modules. Self-contained (no libc) for dm/tools/tests/test_spv_bcast.py.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { SPV_BCAST_FORM = 1, SPV_BCAST_NONE = 2 };   // why a module was left: not a module this reads; no shuffle of the form
// The words spv_bcast may add: per shuffle 17 (its 6 become two broadcasts, a compare and a select: 23), a capability (2), a bool type (3), 65 constants (4 each)
#define SPV_BCAST_EXTRA(nsites) (17 * (size_t)(nsites) + 2 + 3 + 65 * 4)
#define SPV_BCAST_SCRATCH(bound) (2 * (size_t)(bound) + 80)   // scratch words spv_bcast needs: bound the module's id bound (word 3)

// The number of shuffles of the form in module w (n words), and *need the words of the module after spv_bcast; 0 when none or not a module this reads
static size_t spv_bcast_count(const uint32_t *w, size_t n, uint32_t *sc, size_t *need);

static uint32_t spv_bcast_op(const uint32_t *w, const uint32_t *def, uint32_t bound, uint32_t id) { return id < bound && def[id] ? w[def[id]] & 0xffff : 0; }
// the lane of the shuffle at word i when it is of the form (above), else ~0u; *hi: the OpBitwiseAnd's result (lane & ~31). lane: the lane variables' flags
static uint32_t spv_bcast_site(const uint32_t *w, const uint32_t *def, const uint8_t *lane, uint32_t bound, size_t i, uint32_t *hi) {
    const uint32_t *x = w + i; if ((x[0] & 0xffff) != 345 || (x[0] >> 16) != 6) return ~0u;
    uint32_t t = x[1], sc = x[3], id = x[5];
    uint32_t top = spv_bcast_op(w, def, bound, t); if (top != 20 && top != 21 && top != 22) return ~0u;   // a scalar: bool, integer or float
    if (spv_bcast_op(w, def, bound, sc) != 43 || w[def[sc]] >> 16 != 4 || w[def[sc] + 3] != 3) return ~0u;   // Subgroup
    if (spv_bcast_op(w, def, bound, id) != 197 || w[def[id]] >> 16 != 5) return ~0u;   // OpBitwiseOr
    const uint32_t *o = w + def[id];
    for (int s = 0; s < 2; s++) {
        uint32_t k = o[3 + s], a = o[4 - s];
        if (spv_bcast_op(w, def, bound, k) != 43 || w[def[k]] >> 16 != 4 || w[def[k] + 3] >= 32) continue;
        if (spv_bcast_op(w, def, bound, a) != 199 || w[def[a]] >> 16 != 5) continue;   // OpBitwiseAnd
        const uint32_t *y = w + def[a];
        for (int u = 0; u < 2; u++) {
            uint32_t m = y[3 + u], l = y[4 - u];
            if (spv_bcast_op(w, def, bound, m) != 43 || w[def[m]] >> 16 != 4 || w[def[m] + 3] != 0xffffffe0u) continue;
            if (spv_bcast_op(w, def, bound, l) != 61 || w[def[l]] >> 16 < 4) continue;
            uint32_t v = w[def[l] + 3]; if (v >= bound || !lane[v]) continue;
            *hi = a; return w[def[k] + 3];
        }
    }
    return ~0u;
}
// def (bound words, word offsets of definitions) and lane (bound bytes after it: the BuiltIn SubgroupLocalInvocationId variables) from w; 0: not a module this reads
static int spv_bcast_scan(const uint32_t *w, size_t n, uint32_t *sc) {
    if (n < 5 || w[0] != 0x07230203) return 0;
    uint32_t bound = w[3]; if (!bound || bound > (1u << 24)) return 0;
    uint32_t *def = sc; uint8_t *lane = (uint8_t *)(def + bound);
    for (uint32_t i = 0; i < bound; i++) def[i] = 0;
    for (uint32_t i = 0; i < bound; i++) lane[i] = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff; if (!len || i + len > n) return 0;
        uint32_t r = 0;
        if (op == 71 && len >= 4 && w[i + 2] == 11 && w[i + 3] == 41 && w[i + 1] < bound) lane[w[i + 1]] = 1;   // OpDecorate BuiltIn SubgroupLocalInvocationId
        else if (op == 59 || op == 43 || op == 61 || op == 197 || op == 199) r = w[i + 2];   // variables, constants and the index's instructions
        else if (op >= 20 && op <= 22) r = w[i + 1];   // the scalar types
        if (r && r < bound && !def[r]) def[r] = (uint32_t)i;
        i += len; }
    return 1;
}
static size_t spv_bcast_count(const uint32_t *w, size_t n, uint32_t *sc, size_t *need) {
    *need = 0; if (!spv_bcast_scan(w, n, sc)) return 0;
    uint32_t bound = w[3]; const uint32_t *def = sc; const uint8_t *lane = (const uint8_t *)(sc + bound); size_t ns = 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) { uint32_t hi; if (spv_bcast_site(w, def, lane, bound, i, &hi) != ~0u) ns++; }
    *need = ns ? n + SPV_BCAST_EXTRA(ns) : 0; return ns;
}
// The module with its fixed-lane shuffles as broadcasts into o (cap words: spv_bcast_count's need), scratch sc of SPV_BCAST_SCRATCH(w[3]) words.
// → its words, *sites the shuffles rewritten; 0 when none (*why SPV_BCAST_NONE), the module is not one this reads or o is too small (SPV_BCAST_FORM)
static size_t spv_bcast(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int *sites, int *why) {
    *sites = 0; *why = SPV_BCAST_FORM;
    size_t need = 0, ns = spv_bcast_count(w, n, sc, &need);
    if (!need) { if (n >= 5 && w[0] == 0x07230203) *why = SPV_BCAST_NONE; return 0; }
    if (cap < need) return 0;
    uint32_t bound = w[3], nb = bound; const uint32_t *def = sc; const uint8_t *lane = (const uint8_t *)(sc + bound);
    uint32_t *cu = sc + bound + (bound + 3) / 4;   // the unsigned constants 0..64 the rewrite uses: existing ids, or new ones (after the lane bytes)
    for (int k = 0; k <= 64; k++) cu[k] = 0;
    uint32_t tu = 0, tb = 0; int cap_b = 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) { uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == 17 && len >= 2 && w[i + 1] == 64) cap_b = 1;   // OpCapability GroupNonUniformBallot
        if (op == 21 && len >= 4 && w[i + 2] == 32 && w[i + 3] == 0 && !tu) tu = w[i + 1];
        if (op == 20 && !tb) tb = w[i + 1];
        if (op == 54) break; }
    if (!tu) return 0;   // (spv_wide's form has one)
    for (size_t i = 5; i < n; i += w[i] >> 16) { uint32_t op = w[i] & 0xffff;
        if (op == 54) break;
        if (op == 43 && (w[i] >> 16) == 4 && w[i + 1] == tu && w[i + 3] <= 64 && !cu[w[i + 3]]) cu[w[i + 3]] = w[i + 2]; }
    // the constants the sites need: k and 32 + k for each lane k, and 0
    uint8_t want[65]; for (int k = 0; k <= 64; k++) want[k] = 0;
    want[0] = 1;
    for (size_t i = 5; i < n; i += w[i] >> 16) { uint32_t hi, k = spv_bcast_site(w, def, lane, bound, i, &hi); if (k != ~0u) { want[k] = want[k + 32] = 1; } }
    uint32_t newc[65]; for (int k = 0; k <= 64; k++) { newc[k] = 0; if (want[k] && !cu[k]) { newc[k] = nb++; cu[k] = newc[k]; } }
    uint32_t ntb = 0; if (!tb) { ntb = nb++; tb = ntb; }
    size_t on = 0; for (int q = 0; q < 5; q++) o[on++] = w[q];
    int capped = cap_b, declared = 0;
    for (size_t i = 5; i < n; ) { uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!capped && op != 17) { o[on++] = (2u << 16) | 17; o[on++] = 64; capped = 1; }   // after the capabilities
        if (!declared && op == 54) {   // before the first function: the bool type and the constants it lacked
            if (ntb) { o[on++] = (2u << 16) | 20; o[on++] = ntb; }
            for (int k = 0; k <= 64; k++) if (newc[k]) { o[on++] = (4u << 16) | 43; o[on++] = tu; o[on++] = newc[k]; o[on++] = (uint32_t)k; }
            declared = 1; }
        uint32_t hi, k = spv_bcast_site(w, def, lane, bound, i, &hi);
        if (k != ~0u) {
            const uint32_t *x = w + i; uint32_t b0 = nb++, b1 = nb++, c = nb++;
            o[on++] = (6u << 16) | 337; o[on++] = x[1]; o[on++] = b0; o[on++] = x[3]; o[on++] = x[4]; o[on++] = cu[k];        // OpGroupNonUniformBroadcast lane k
            o[on++] = (6u << 16) | 337; o[on++] = x[1]; o[on++] = b1; o[on++] = x[3]; o[on++] = x[4]; o[on++] = cu[k + 32];   // lane 32 + k
            o[on++] = (5u << 16) | 171; o[on++] = tb; o[on++] = c; o[on++] = hi; o[on++] = cu[0];                              // OpINotEqual: the second warp
            o[on++] = (6u << 16) | 169; o[on++] = x[1]; o[on++] = x[2]; o[on++] = c; o[on++] = b1; o[on++] = b0;               // OpSelect, the shuffle's result
            (*sites)++;
        } else for (uint32_t q = 0; q < len; q++) o[on++] = w[i + q];
        i += len; }
    if (!declared || on > cap) return 0;
    o[3] = nb; *why = 0; (void)ns; return on;
}
