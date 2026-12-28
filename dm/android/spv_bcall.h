// Calls of the translator's shuffle helper (SHFL.IDX) with a lane and a mask known at the call, as two broadcasts and a select: spv_bcast.h's form for the shuffles that
// sit inside a function. spirv-cross' callers store the value, the lane, the mask and the valid flag into Function variables and pass their pointers; the helper works
// out the lane, compares it with the warp's last one, stores the flag and returns the value shuffled from k | (lane & ~31), the form spv_wide gives it. In the kernels
// that place Ocarina of Time's plants 128 of about 150 such calls name their lane by a constant (a node's ancestor), and a helper called from everywhere can't tell:
// its one shuffle has a lane known only at run time.
// Qualcomm's 512.800.40 (Adreno 830) gets those kernels wrong through workgroup memory (spv_shlds.h: whole plants at another place each frame) whatever orders the
// exchange (control barriers, workgroup scope, volatile or atomic accesses), through ShuffleXor as well, and other lanes' values through the plain shuffles, as every
// 512.800 does. With these calls as broadcasts most of them stand right and none jumps; the kernels that solve the stems also need spv_btree.h. What its compiler does
// wrong is open.
//
// spv_bcall runs the helper's one block with the words known at the call: only a body that returns the first argument's value from a fixed lane of the invocation's own
// warp and stores a constant flag is taken, anything else stays a call. After spv_wide, on 64-lane subgroups alone (spv_bcast.h). Plain C, no Vulkan:
// tests/test_spv_bcall.py runs it on the PC.
#pragma once
#include <stddef.h>
#include <stdint.h>
enum { SPV_BCALL_SITE = 40, SPV_BCALL_EXTRA = 2 + 2 + 65 * 4 };   // words added at most: a call; the capability, bool and the constants 0..64
#define SPV_BCALL_SCRATCH(bound) (6 * (size_t)(bound) + 80)         // words of scratch for a module's id bound
// What is known of an id: nothing; the word v (id: its OpConstant, 0 when worked out); the lane; (lane & ~31) | v; the value argument; the shuffle's result; the bool v
enum { SPV_BC_ANY, SPV_BC_WORD, SPV_BC_LANE, SPV_BC_WARP, SPV_BC_ARG, SPV_BC_SHUF, SPV_BC_BOOL };
typedef struct { uint32_t kind, v, id; } spv_bc_val;
static spv_bc_val spv_bc_get(const uint32_t *w, const uint32_t *def, const uint32_t *kv, uint32_t bound, uint32_t id) {
    spv_bc_val r = {SPV_BC_ANY, 0, 0}; if (id >= bound) return r;
    const uint32_t *k = kv + 3 * (size_t)id; if (k[0]) { r.kind = k[0]; r.v = k[1]; r.id = k[2]; return r; }
    if (def[id] && (w[def[id]] & 0xffff) == 43 && w[def[id]] >> 16 == 4) { r.kind = SPV_BC_WORD; r.v = w[def[id] + 3]; r.id = id; }   // OpConstant, 32-bit
    return r;
}
static void spv_bc_put(uint32_t *kv, uint32_t id, spv_bc_val x) { uint32_t *k = kv + 3 * (size_t)id; k[0] = x.kind; k[1] = x.v; k[2] = x.id; }
typedef struct { uint32_t lane, flag, mask, lanevar, scope; int fa; } spv_bc_hit;   // the lane read, the flag's constant and its argument, the ids of ~31, the lane's built-in and the scope
// The function at word f with what its arguments point at, a[0..na) → 1 when it is a shuffle of the first one's value from a fixed lane of the own warp
static int spv_bc_run(const uint32_t *w, size_t n, const uint32_t *def, const uint8_t *lane, uint32_t *kv, uint32_t bound, size_t f, const spv_bc_val *a, int na, spv_bc_hit *h) {
    uint32_t par[8]; int np = 0, sh = 0, ok = 0; size_t e = f; h->fa = -1; h->mask = h->lanevar = 0;
    for (; e < n && (w[e] & 0xffff) != 56; e += w[e] >> 16) { uint32_t op = w[e] & 0xffff, id = op == 62 || op == 254 || w[e] >> 16 < 3 ? 0 : w[e + 2]; if (id && id < bound) kv[3 * (size_t)id] = SPV_BC_ANY; }
    if (e >= n) return 0;
    for (size_t i = f + (w[f] >> 16); i < e; i += w[i] >> 16) {
        const uint32_t *x = w + i; uint32_t op = x[0] & 0xffff, len = x[0] >> 16; const spv_bc_val none = {SPV_BC_ANY, 0, 0}; spv_bc_val r = none;
        if (op == 55) { if (np >= na || np >= 8) return 0; par[np++] = x[2]; continue; }   // OpFunctionParameter
        if (op == 248 || op == 59) continue;   // its one label, its variables
        if (op == 254) { ok = spv_bc_get(w, def, kv, bound, x[1]).kind == SPV_BC_SHUF; continue; }   // OpReturnValue
        if (op == 62) {   // OpStore: to a variable of its own, or the flag
            int p = -1; for (int q = 0; q < np; q++) if (par[q] == x[1]) p = q;
            spv_bc_val v = spv_bc_get(w, def, kv, bound, x[2]);
            if (p >= 0) { if (h->fa >= 0 || v.kind != SPV_BC_WORD || !v.id) return 0; h->fa = p; h->flag = v.id; }
            else if (x[1] < bound && def[x[1]] > f && def[x[1]] < e) spv_bc_put(kv, x[1], v); else return 0;
            continue;
        }
        if (len < 4 || x[2] >= bound) return 0;
        spv_bc_val p = spv_bc_get(w, def, kv, bound, x[3]), q = len > 4 ? spv_bc_get(w, def, kv, bound, x[4]) : none; int word = p.kind == SPV_BC_WORD && q.kind == SPV_BC_WORD;
        switch (op) {
        case 61: {   // OpLoad
            int g = -1; for (int z = 0; z < np; z++) if (par[z] == x[3]) g = z;
            if (g >= 0 && g == h->fa) return 0;
            if (g == 0) r.kind = SPV_BC_ARG; else if (g > 0) r = a[g];
            else if (x[3] < bound && lane[x[3]]) { r.kind = SPV_BC_LANE; h->lanevar = x[3]; } else if (x[3] < bound && def[x[3]] > f && def[x[3]] < e) r = p;
        } break;
        case 124: r = p; if (r.kind == SPV_BC_WORD) r.id = 0; break;   // OpBitcast
        case 200: if (p.kind == SPV_BC_WORD) { r.kind = SPV_BC_WORD; r.v = ~p.v; } break;   // OpNot
        case 194: if (word && q.v < 32) { r.kind = SPV_BC_WORD; r.v = p.v >> q.v; } break;   // OpShiftRightLogical
        case 199:   // OpBitwiseAnd
            if (word) { r.kind = SPV_BC_WORD; r.v = p.v & q.v; }
            else if ((p.kind == SPV_BC_WORD && !p.v) || (q.kind == SPV_BC_WORD && !q.v)) r.kind = SPV_BC_WORD;
            else if (p.kind == SPV_BC_LANE && q.kind == SPV_BC_WORD && q.v == ~31u) { r.kind = SPV_BC_WARP; h->mask = x[4]; }
            else if (q.kind == SPV_BC_LANE && p.kind == SPV_BC_WORD && p.v == ~31u) { r.kind = SPV_BC_WARP; h->mask = x[3]; }
            break;
        case 197:   // OpBitwiseOr
            if (word) { r.kind = SPV_BC_WORD; r.v = p.v | q.v; }
            else if (p.kind == SPV_BC_WARP && q.kind == SPV_BC_WORD && q.v < 32) { r.kind = SPV_BC_WARP; r.v = p.v | q.v; }
            else if (q.kind == SPV_BC_WARP && p.kind == SPV_BC_WORD && p.v < 32) { r.kind = SPV_BC_WARP; r.v = p.v | q.v; }
            break;
        case 178: if (word) { r.kind = SPV_BC_BOOL; r.v = p.v <= q.v; } break;   // OpULessThanEqual
        case 169: if (len > 5 && p.kind == SPV_BC_BOOL) r = p.v ? q : spv_bc_get(w, def, kv, bound, x[5]); break;   // OpSelect
        case 345: {   // OpGroupNonUniformShuffle
            spv_bc_val z = spv_bc_get(w, def, kv, bound, x[5]); if (sh++ || q.kind != SPV_BC_ARG || z.kind != SPV_BC_WARP) return 0;
            h->lane = z.v; h->scope = x[3]; r.kind = SPV_BC_SHUF; } break;
        default: return 0;
        }
        spv_bc_put(kv, x[2], r);
    }
    return ok && sh == 1 && h->fa > 0 && h->mask && h->lanevar && h->lane < 32;
}
static size_t spv_bcall_count(const uint32_t *w, size_t n) { size_t c = 0; for (size_t i = 5; i < n && w[i] >> 16; i += w[i] >> 16) c += (w[i] & 0xffff) == 57; return c; }   // a module's calls: room for them
// The module with those calls as broadcasts into o (cap >= n + SPV_BCALL_EXTRA + SPV_BCALL_SITE * spv_bcall_count) → its words; 0 when it has none, or it does not fit.
// s: SPV_BCALL_SCRATCH(w[3]) words; *sites: the calls taken, *left: calls of such a helper that stay
static size_t spv_bcall(const uint32_t *w, size_t n, uint32_t *s, uint32_t *o, size_t cap, int *sites, int *left) {
    *sites = *left = 0; if (n < 5 || w[0] != 0x07230203 || w[1] >= 0x00010600) return 0;
    uint32_t bound = w[3], *def = s, *kv = s + bound, *st = s + 4 * (size_t)bound, *cu = s + 6 * (size_t)bound;   // st: the last id stored to each variable in this block; cu: the uint constants 0..64
    uint8_t *lane = (uint8_t *)(s + 5 * (size_t)bound), *hf = lane + bound;                                          // the lane built-in; helpers: one block, one shuffle
    for (size_t i = 0; i < SPV_BCALL_SCRATCH(bound); i++) s[i] = 0;
    uint32_t tu = 0, tb = 0, fn = 0; int ballot = 0, one = 0, nsh = 0;
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i; if (!len || i + len > n) return 0;
        if (op == 17 && x[1] == 64) ballot = 1;   // GroupNonUniformBallot
        if (op == 71 && len >= 4 && x[2] == 11 && x[3] == 41 && x[1] < bound) lane[x[1]] = 1;   // SubgroupLocalInvocationId
        if (op == 21 && x[2] == 32 && x[3] == 0 && !tu) tu = x[1];
        if (op == 20 && !tb) tb = x[1];
        if ((op == 43 || op == 59 || op == 54) && x[2] < bound) def[x[2]] = (uint32_t)i;
        if (op == 43 && len == 4 && tu && x[1] == tu && x[3] <= 64 && !cu[x[3]]) cu[x[3]] = x[2];
        if (op == 54) { fn = x[2]; one = 1; nsh = 0; }
        if (op == 345) nsh++;
        if (op == 57 || (op >= 245 && op <= 252 && op != 248)) one = 0;   // a call, a merge or a branch
        if (op == 56 && one && nsh == 1 && fn < bound) hf[fn] = 1;
        i += len;
    }
    if (!tu) return 0;
    uint32_t nb = bound, newb = 0, newc[65] = {0}; size_t k = 0; uint8_t want[65] = {0}; int any = 0; want[0] = 1;
    if (!tb) tb = newb = nb++;
    for (int pass = 0; pass < 2; pass++) {   // first which calls and constants, then the module
        int declared = 0; size_t blk = 5;
        if (pass) { if (!any) return 0; for (int q = 0; q <= 64; q++) if (want[q] && !cu[q]) cu[q] = newc[q] = nb++; for (int q = 0; q < 5; q++) o[k++] = w[q]; }
        for (uint32_t i = 0; i < bound; i++) st[i] = 0;
        for (size_t i = 5; i < n; ) {
            uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
            if (pass && !ballot && op != 17) { o[k++] = 2u << 16 | 17; o[k++] = 64; ballot = 1; }
            if (pass && !declared && op == 54) {
                if (newb) { o[k++] = 2u << 16 | 20; o[k++] = newb; }
                for (uint32_t q = 0; q <= 64; q++) if (newc[q]) { o[k++] = 4u << 16 | 43; o[k++] = tu; o[k++] = newc[q]; o[k++] = q; }
                declared = 1;
            }
            if (op == 248 || op == 54) { for (size_t q = blk; q < i; q += w[q] >> 16) if ((w[q] & 0xffff) == 62 && w[q + 1] < bound) st[w[q + 1]] = 0; blk = i; }   // a new block: nothing known
            if (op == 62 && x[1] < bound) st[x[1]] = x[2];
            if (op == 57 && x[3] < bound && hf[x[3]] && len >= 6 && len <= 12) {
                spv_bc_val a[8]; int na = (int)len - 4; spv_bc_hit h;
                for (int q = 0; q < na; q++) { uint32_t v = x[4 + q] < bound ? st[x[4 + q]] : 0; a[q] = (spv_bc_val){SPV_BC_ANY, 0, 0};
                    if (v && v < bound && def[v] && (w[def[v]] & 0xffff) == 43 && w[def[v]] >> 16 == 4) a[q] = (spv_bc_val){SPV_BC_WORD, w[def[v] + 3], v}; }
                if (spv_bc_run(w, n, def, lane, kv, bound, def[x[3]], a, na, &h)) {
                    if (!pass) want[h.lane] = want[h.lane + 32] = 1, any = 1;
                    else {
                        if (k + SPV_BCALL_SITE > cap) return 0;
                        uint32_t v = nb++, l = nb++, hi = nb++, b0 = nb++, b1 = nb++, c = nb++;
                        o[k++] = 4u << 16 | 61; o[k++] = x[1]; o[k++] = v; o[k++] = x[4];                                    // the value
                        o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = l; o[k++] = h.lanevar;                                 // the lane
                        o[k++] = 5u << 16 | 199; o[k++] = tu; o[k++] = hi; o[k++] = l; o[k++] = h.mask;                      // its warp's first lane: 0 or 32
                        o[k++] = 6u << 16 | 337; o[k++] = x[1]; o[k++] = b0; o[k++] = h.scope; o[k++] = v; o[k++] = cu[h.lane];        // OpGroupNonUniformBroadcast
                        o[k++] = 6u << 16 | 337; o[k++] = x[1]; o[k++] = b1; o[k++] = h.scope; o[k++] = v; o[k++] = cu[h.lane + 32];
                        o[k++] = 5u << 16 | 171; o[k++] = tb; o[k++] = c; o[k++] = hi; o[k++] = cu[0];                       // OpINotEqual
                        o[k++] = 6u << 16 | 169; o[k++] = x[1]; o[k++] = x[2]; o[k++] = c; o[k++] = b1; o[k++] = b0;         // OpSelect
                        o[k++] = 3u << 16 | 62; o[k++] = x[4 + h.fa]; o[k++] = h.flag;                                       // the valid flag
                        ++*sites;
                    }
                    if (x[4 + h.fa] < bound) st[x[4 + h.fa]] = 0;
                    i += len; continue;
                }
                if (pass) ++*left;
            }
            if (op == 57) for (uint32_t q = 4; q < len; q++) if (x[q] < bound) st[x[q]] = 0;   // a call may write what it is given
            if (pass) { if (k + len > cap) return 0; for (uint32_t q = 0; q < len; q++) o[k++] = x[q]; }
            i += len;
        }
    }
    o[3] = nb; return k;
}
