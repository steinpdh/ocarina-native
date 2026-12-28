// Every 32-bit scalar shuffle of a compute module as a broadcast of each lane and a tree of selects by the bits of the lane it names: no shared memory, no order between
// lanes and no shuffle, at the price of 64 broadcasts and 63 selects a shuffle. For the kernels Qualcomm's 512.800.40 (Adreno 830) still gets wrong once the lanes named
// by a constant are broadcasts (spv_bcast.h, spv_bcall.h): those that solve the stems of Ocarina of Time's plants, which read a lane worked out at run time (a node's
// parent) 62 to 101 times. Through workgroup memory (spv_shlds.h) nodes 2 to 5 of a stem came out on one point. The profile names them (DM_SPV_BTREE in
// android_defaults.txt), as no general rule fits: other kernels with as few or as many such reads are right with the driver's own shuffles, and some of them go wrong
// this way on that driver (plants drawn twice, others missing), though the same modules are right on 512.800.72 in both forms. What that compiler does wrong is open.
//
// All of a large kernel's reads this way cost it 10 to 25 times its time (e855420a39e60874's 62: 23 ms a frame in the Lost Woods), so the profile can say which of them take
// it, by their order, and the others are read bit by bit: a ballot of each of the value's 32 bits, and the lane's own bit out of each mask (32 ballots, no broadcast), about
// as fast as the driver's shuffle. Ballots in every read are wrong there too, for some of them; which ones was found by trying (the profile's comment).
//
// On subgroups of at most 64 lanes. A lane that is inactive gives an undefined value, as in the shuffle (0 by ballots). Plain C, no Vulkan: tests/test_spv_btree.py runs it on the PC.
#pragma once
#include <stddef.h>
#include <stdint.h>
// The words added at most: a shuffle's 64 broadcasts, 6 bit tests (an and, a compare) and 63 selects; the capability, a bool type, the constants 0..63
#define SPV_BTREE_ROOM(nsites) (900 * (size_t)(nsites) + 2 + 2 + 64 * 4)
// and for one by ballots: 32 times a bit test, a ballot, its two words, the lane's word, its bit and its place (51 words); the uvec4 type and the constants 64 to 1 << 31
#define SPV_BTREE_ROOM_MIXED(nsites) (1700 * (size_t)(nsites) + 2 + 2 + 64 * 4 + 4 + 26 * 4)
#define SPV_BTREE_SCRATCH(bound) (2 * (size_t)(bound))
// What module w reads from other lanes: *sites its 32-bit scalar shuffles in the Subgroup scope → the reads made through them, a call of a function that holds one counted
// each time; 0 when it has none or is not a module this reads. sc: SPV_BTREE_SCRATCH(w[3]) words, left with a flag for each 32-bit scalar type
static size_t spv_btree_count(const uint32_t *w, size_t n, uint32_t *sc, size_t *sites) {
    *sites = 0; if (n < 5 || w[0] != 0x07230203) return 0;
    uint32_t bound = w[3], ent = 0, fn = 0, *ty = sc, *has = sc + bound; size_t reads = 0; for (size_t i = 0; i < 2 * (size_t)bound; i++) sc[i] = 0;
    for (int pass = 0; pass < 2; pass++)
        for (size_t i = 5; i < n; i += w[i] >> 16) {
            const uint32_t *x = w + i; uint32_t op = x[0] & 0xffff, len = x[0] >> 16; if (!len || i + len > n) return 0;
            if (op == 15 && len > 2) ent = x[2];
            else if ((op == 21 || op == 22) && len > 2 && x[2] == 32 && x[1] < bound) ty[x[1]] = 1;   // OpTypeInt, OpTypeFloat
            else if (op == 54) fn = x[2];
            else if (op == 345 && len == 6 && x[1] < bound && ty[x[1]] && fn < bound) { if (!pass) { ++*sites; has[fn]++; } else if (fn == ent) reads++; }
            else if (op == 57 && pass && len > 3 && x[3] < bound) reads += has[x[3]];   // OpFunctionCall
        }
    return *sites ? reads : 0;
}
// Module w with each function that holds such a shuffle doubled, and the calls of them whose bit is set in mask (by their order in the module; none past the 64th) sent to
// the double, whose id is w[3] or above, in o (cap: 2 * n words) → its words; 0: left as it is (none, or a function of other instructions than the translator's helper has:
// straight-line integer work on its own variables, whose operands are all ids). sc: as spv_btree_count left it; map: w[3] words
static size_t spv_btree_twins(const uint32_t *w, size_t n, const uint32_t *sc, uint32_t *map, uint32_t *o, size_t cap, uint64_t mask, int *calls) {
    const uint32_t bound = w[3], *has = sc + bound; uint32_t nb = bound, ent = 0, fn = 0; size_t k = 5, fs = 0; int bad = 0, dbl = 0; *calls = 0;
    if (cap < 2 * n) return 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) {   // which ones: their instructions first
        const uint32_t *x = w + i; uint32_t op = x[0] & 0xffff, len = x[0] >> 16;
        if (op == 15) ent = x[2];
        else if (op == 54) fn = x[2];
        if (!fn || fn == ent || fn >= bound || !has[fn]) continue;
        int ok = op == 54 || op == 55 || op == 56 || op == 248 || op == 254 || op == 345 || (op == 59 && len == 4) || (op == 61 && len == 4) || (op == 62 && len == 3) || op == 83 || op == 124
              || op == 128 || op == 130 || op == 169 || (op >= 170 && op <= 179) || (op >= 194 && op <= 200) || (op >= 164 && op <= 168);
        if (!ok) bad = 1; else if (op == 54) dbl++;
    }
    if (bad || !dbl) return 0;
    for (uint32_t i = 0; i < bound; i++) map[i] = 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) if ((w[i] & 0xffff) == 54 && w[i + 2] != ent && w[i + 2] < bound && has[w[i + 2]]) map[w[i + 2]] = nb++;
    for (int i = 0; i < 5; i++) o[i] = w[i];
    for (size_t i = 5; i < n; ) {
        const uint32_t *x = w + i; uint32_t op = x[0] & 0xffff, len = x[0] >> 16; size_t at = k;
        if (op == 54) { fn = x[2]; fs = i; }
        for (uint32_t q = 0; q < len; q++) o[k++] = x[q];
        if (op == 57 && x[3] < bound && has[x[3]] && map[x[3]]) { int c = (*calls)++; if (c < 64 && mask >> c & 1) o[at + 3] = map[x[3]]; }
        if (op == 56 && fn != ent && fn < bound && has[fn]) {   // the double after it, every id it defines a new one (the operands left as literals: a function's control, a variable's storage class)
            for (size_t j = fs; j <= i; j += w[j] >> 16) { uint32_t p = w[j] & 0xffff; if (p == 248) map[w[j + 1]] = nb++; else if (p != 54 && p != 56 && p != 62 && p != 254) map[w[j + 2]] = nb++; }
            for (size_t j = fs; j <= i; j += w[j] >> 16) {
                uint32_t p = w[j] & 0xffff, l = w[j] >> 16; o[k++] = w[j];
                for (uint32_t q = 1; q < l; q++) { uint32_t v = w[j + q]; o[k++] = !(q == 3 && (p == 54 || p == 59)) && v < bound && map[v] ? map[v] : v; }
            }
        }
        i += len;
    }
    o[3] = nb; return k;
}
// Module w with those shuffles as broadcasts and selects in o (cap: n + SPV_BTREE_ROOM(sites) words) → its words; 0: left as it is. sc: as spv_btree_count left it.
// ballots: 0, or the bound the module had before spv_btree_twins: the shuffles of the functions below it, the entry point's own not among them, by ballots instead (cap: n +
// SPV_BTREE_ROOM_MIXED(sites) words)
static size_t spv_btree(const uint32_t *w, size_t n, const uint32_t *sc, uint32_t *o, size_t cap, size_t sites, uint32_t ballots) {
    uint32_t bound = w[3], nb = bound, tu = 0, tb = 0, tv = 0, cu[64], bit[6], hi[32], size = 64, ent = 0, fn = 0; size_t k = 5; int ballot = 0;
    for (size_t i = 5; i < n && (w[i] & 0xffff) != 54; i += w[i] >> 16) {
        const uint32_t *x = w + i; uint32_t op = x[0] & 0xffff;
        if (op == 17 && x[1] == 64) ballot = 1;   // GroupNonUniformBallot
        else if (op == 16 && x[2] == 17 && x[0] >> 16 == 6) size = x[3] * x[4] * x[5];   // LocalSize
        else if (op == 21 && x[2] == 32 && !x[3]) tu = x[1];
        else if (op == 20) tb = x[1];
        else if (op == 23 && x[2] == tu && x[3] == 4) tv = x[1];
        else if (op == 15) ent = x[2];
    }
    if (!tu || !sites || cap < n + (ballots ? SPV_BTREE_ROOM_MIXED(sites) : SPV_BTREE_ROOM(sites))) return 0;
    int lv = size <= 32 ? 5 : 6, lanes = 1 << lv, dec = 0;   // a workgroup of 32 fills no lane above
#define SPV_BT(...) do { const uint32_t v_[] = {__VA_ARGS__}; for (size_t q_ = 0; q_ < sizeof v_ / 4; q_++) o[k++] = v_[q_]; } while (0)
    for (int i = 0; i < 5; i++) o[i] = w[i];
    for (size_t i = 5; i < n; ) {
        const uint32_t *x = w + i; uint32_t op = x[0] & 0xffff, len = x[0] >> 16;
        if (!ballot && op != 17) { ballot = 1; SPV_BT(2u << 16 | 17, 64); }
        if (op == 54 && !dec) {
            dec = 1; if (!tb) { tb = nb++; SPV_BT(2u << 16 | 20, tb); }
            for (uint32_t q = 0; q < 64; q++) { cu[q] = nb++; SPV_BT(4u << 16 | 43, tu, cu[q], q); }
            for (uint32_t b = 0; ballots && b < 32; b++) { if (b < 6) { hi[b] = cu[1u << b]; continue; } hi[b] = nb++; SPV_BT(4u << 16 | 43, tu, hi[b], 1u << b); }
            if (ballots && !tv) { tv = nb++; SPV_BT(4u << 16 | 23, tv, tu, 4); }
        }
        if (op == 54) fn = x[2];
        if (op == 345 && len == 6 && x[1] < bound && sc[x[1]] && fn != ent && fn < ballots) {
            uint32_t v = x[4], sh = nb++, up = 0, a = 0;
            if (x[1] != tu) { v = nb++; SPV_BT(4u << 16 | 124, tu, v, x[4]); }
            SPV_BT(5u << 16 | 199, tu, sh, x[5], cu[31]);   // the lane's bit in its word; up: whether that is the second word
            if (size > 32) { uint32_t t = nb++; up = nb++; SPV_BT(5u << 16 | 199, tu, t, x[5], cu[32]); SPV_BT(5u << 16 | 171, tb, up, t, cu[0]); }
            for (uint32_t b = 0; b < 32; b++) {
                uint32_t t = nb++, c = nb++, m = nb++, word = nb++, s = nb++, e = nb++;
                SPV_BT(5u << 16 | 199, tu, t, v, hi[b]); SPV_BT(5u << 16 | 171, tb, c, t, cu[0]); SPV_BT(5u << 16 | 339, tv, m, x[3], c); SPV_BT(5u << 16 | 81, tu, word, m, 0);   // OpGroupNonUniformBallot
                if (size > 32) { uint32_t w1 = nb++, ws = nb++; SPV_BT(5u << 16 | 81, tu, w1, m, 1); SPV_BT(6u << 16 | 169, tu, ws, up, w1, word); word = ws; }
                SPV_BT(5u << 16 | 194, tu, s, word, sh); SPV_BT(5u << 16 | 199, tu, e, s, cu[1]);
                if (!b) { a = e; continue; }
                uint32_t g = nb++, f = nb++; SPV_BT(5u << 16 | 132, tu, g, e, hi[b]); SPV_BT(5u << 16 | 197, tu, f, a, g); a = f;
            }
            SPV_BT(4u << 16 | (x[1] == tu ? 83 : 124), x[1], x[2], a); i += len; continue;
        }
        if (op == 345 && len == 6 && x[1] < bound && sc[x[1]] && ballots) {
            // beside ballots all broadcasts first, then the selects level by level: on 512.800.40 the order below (depth first) left about 100 of 440 segments of the stems of
            // e855420a39e60874 out of place with the same reads, this one 8 of 384 (512.800.72: about 10 of 380)
            uint32_t a[64];
            for (int q = 0; q < lanes; q++) { a[q] = nb++; SPV_BT(6u << 16 | 337, x[1], a[q], x[3], x[4], cu[q]); }
            for (int b = 0; b < lv; b++) { uint32_t t = nb++; bit[b] = nb++; SPV_BT(5u << 16 | 199, tu, t, x[5], cu[1 << b]); SPV_BT(5u << 16 | 171, tb, bit[b], t, cu[0]); }
            for (int b = 0, m = lanes / 2; b < lv; b++, m >>= 1) for (int q = 0; q < m; q++) { uint32_t s = m == 1 ? x[2] : nb++; SPV_BT(6u << 16 | 169, x[1], s, bit[b], a[2 * q + 1], a[2 * q]); a[q] = s; }
        } else if (op == 345 && len == 6 && x[1] < bound && sc[x[1]]) {
            for (int b = 0; b < lv; b++) { uint32_t t = nb++; bit[b] = nb++; SPV_BT(5u << 16 | 199, tu, t, x[5], cu[1 << b]); SPV_BT(5u << 16 | 171, tb, bit[b], t, cu[0]); }
            // depth first: a broadcast is merged as soon as its pair is there, so at most lv + 1 of the lanes' values are live at a time (level by level all of them are)
            uint32_t st[8]; int sp = 0;
            for (int q = 0; q < lanes; q++) {
                uint32_t a = nb++; SPV_BT(6u << 16 | 337, x[1], a, x[3], x[4], cu[q]);   // OpGroupNonUniformBroadcast
                for (int b = 0; q >> b & 1; b++) { uint32_t r = q == lanes - 1 && b == lv - 1 ? x[2] : nb++; SPV_BT(6u << 16 | 169, x[1], r, bit[b], a, st[--sp]); a = r; }   // OpSelect
                st[sp++] = a;
            }
        } else for (uint32_t q = 0; q < len; q++) o[k++] = x[q];
        i += len;
    }
#undef SPV_BT
    o[3] = nb; return k;
}
