// A task / mesh kernel's raw global memory loads moved down to where their values are needed, so the kernel does not spill (the idea of Asterwake's commit 29d9fa39,
// written anew for this host). The translator writes every value through a function local, and a kernel makes its raw loads far ahead of their use: each is a call of
// a load helper (spv_gmcache.h's form: two address words in, a word out, a 16-byte load's other three words in a private array) with the stores of its address words
// right before it and the copies of its results right after it, a "run". The driver inlines the helpers, and their branches keep its scheduler from moving the loads past
// them, so the values of dozens of loads stay live through the long blocks between and the kernel spills: on the Odin 3 (Adreno 830, Qualcomm's 0.800.72) Ocarina of
// Time's grass kernel 3fa631a86435d3e8 took 48 registers and 272 bytes of scratch an instance, f85bb2e8d78b864c 48 and 268 (vkc -s). spv_sink moves each run, whole, to
// just before the first instruction of its block that reads a local the run writes, writes a local it reads or writes, or reads a helper's private words, and never
// past a barrier, an atomic, a store to anything but a function local, an image write, a call, another run or the block's end. Only the moment a load helper runs
// changes: the helpers read memory and write nothing but their own private words (the entry they found last, which only makes the next lookup faster, and the results
// the run copies out at once), and nothing a run moves past writes the memory they read. The same kernels after it: 45 and 41 registers, no scratch, 17,038 and 19,020
// instructions where 18,280 and 20,214. Instructions are only reordered, none added or removed. Self-contained (no libc) for dm/tools/tests/test_spv_sink.py.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { SPV_SINK_FORM = 1, SPV_SINK_NONE = 2 };   // why a module was left: not a module this can read; no run moved
enum { SPV_SINK_RW = 24 };   // locals a run may read and write (each) at most; a run with more stays where it is
#define SPV_SINK_SCRATCH(bound, n) (4 * (size_t)(bound) + 4 * (size_t)(n) + 16)   // scratch words spv_sink needs: bound the module's id bound (word 3), n its words

// The result id an instruction defines, or 0. Every core opcode without a result is listed (the translator's modules use few of them); a misread one costs nothing but
// a run left in place, as spv_sink counts each operand word as a use unless the instruction is that id's first definer
static uint32_t spv_sink_rid(const uint32_t *x) {
    uint32_t op = x[0] & 0xffff, len = x[0] >> 16;
    switch (op) {
    case 0: case 2: case 3: case 4: case 5: case 6: case 8: case 10: case 14: case 15: case 16: case 17: case 39: case 56: case 62: case 63: case 64: case 71: case 72:
    case 74: case 75: case 99: case 218: case 219: case 220: case 221: case 224: case 225: case 228: case 246: case 247: case 249: case 250: case 251: case 252: case 253:
    case 254: case 255: case 256: case 257: case 317: case 330: case 331: case 332: case 4416: case 4445: case 4446: case 4458: case 4472: case 4473: case 4474: case 4475:
    case 5294: case 5295: case 5299: case 5364: case 5365: case 5380: case 5632: case 5633: return 0;
    case 7: case 11: case 73: case 248: return len >= 2 ? x[1] : 0;
    }
    if (op >= 19 && op <= 38) return len >= 2 ? x[1] : 0;
    return len >= 3 ? x[2] : 0;
}
static int spv_sink_term(uint32_t op) { return op == 246 || op == 247 || (op >= 249 && op <= 255) || op == 4416 || op == 5294; }   // merges and block ends
static int spv_sink_fence(uint32_t op) {   // barriers, atomics, image writes, memory copies, interlocks: a run never moves past one
    return op == 224 || op == 225 || op == 99 || op == 63 || op == 64 || (op >= 227 && op <= 242) || op == 4396 || op == 5250 || op == 6035 || op == 6036 || op == 5364 || op == 5365 || op == 5380;
}

// def: each id's defining instruction (its word offset; 0 none); → the storage class of pointer p's type, or ~0u
static uint32_t spv_sink_sc(const uint32_t *w, const uint32_t *def, uint32_t bound, uint32_t p) {
    if (p >= bound || !def[p]) return ~0u;
    uint32_t t = w[def[p] + 1]; if (t >= bound || !def[t]) return ~0u;
    const uint32_t *y = w + def[t]; return (y[0] & 0xffff) == 32 && (y[0] >> 16) >= 4 ? y[2] : ~0u;
}
static uint32_t spv_sink_base(const uint32_t *w, const uint32_t *def, uint32_t bound, uint32_t p) {   // the variable (or parameter) a pointer is into
    for (int k = 0; k < 16 && p < bound && def[p]; k++) { const uint32_t *y = w + def[p]; uint32_t op = y[0] & 0xffff;
        if ((op == 65 || op == 66 || op == 67 || op == 83) && (y[0] >> 16) >= 4) { p = y[3]; continue; }
        return p; }
    return p;
}
static int spv_sink_has(const uint32_t *s, int n, uint32_t v) { for (int i = 0; i < n; i++) if (s[i] == v) return 1; return 0; }

// The module with its runs moved (spv_sink's rules above) into o (cap words, at least n: the module keeps its size), scratch sc of SPV_SINK_SCRATCH(w[3], n) words.
// weigh: a run moves only when the values it shortens outnumber, by weigh or more, the ones it stretches. Moved down, a run's results (the locals it writes, other than
// the helper's address parameters) live a shorter time, and the inputs it reads last (a local nothing loads after it, an id of its block it uses last) a longer one. A
// one-word load from two address words shortens one and stretches two. Unweighed, over the 55 kernels of a Hyrule Field run it changes, 34 of the large ones (35,000
// instructions) took 1-3 % more instructions, five 564 to 644 bytes of scratch, and 47f9b38490dcf9a2 3 % occupancy where 9 %, while the grass kernels lost their scratch;
// with weigh 1 no kernel needs more registers or reaches a lower occupancy (vkc -s, Odin 3, 2026-12-10). Open: such an address is mostly computed just before the run
// from bases that stay live anyway, so moving that computation with it would stretch nothing (eb021183bf9b0092: 31 registers unweighed, 37 weighed, 38 as translated).
// → n, *moved the runs moved, *kept the runs weighing left; 0 when nothing moved (*why SPV_SINK_NONE) or the module is not one this reads (SPV_SINK_FORM)
static size_t spv_sink(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int weigh, int *moved, int *kept, int *why) {
    *moved = 0; *kept = 0; *why = SPV_SINK_FORM;
    if (n < 5 || w[0] != 0x07230203 || cap < n) return 0;
    uint32_t bound = w[3]; if (!bound || bound > (1u << 24)) return 0;
    uint32_t *def = sc, *umax = def + bound, *fl = umax + bound, *vlast = fl + bound, *ins = vlast + bound, *pos = ins + n, *ord = pos + n;   // ord: 2n (a block's order, then room)
    // umax: each id's last use (instruction number; 0 none). fl bits: 1 a load helper (function id), 2 a private variable a helper writes, 4 an id an OpPhi takes.
    // vlast: each local's last load (instruction number). pos: by instruction, a run's first one marked with 1 + the run's end in its block
    size_t ni = 0;
    for (uint32_t i = 0; i < bound; i++) { def[i] = 0; umax[i] = 0; fl[i] = 0; vlast[i] = 0; }
    for (size_t i = 0; i < n; i++) pos[i] = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16; if (!len || i + len > n) return 0;
        ins[ni++] = (uint32_t)i; uint32_t r = spv_sink_rid(w + i); if (r && r < bound && !def[r]) def[r] = (uint32_t)i; i += len; }
    for (size_t k = 0; k < ni; k++) { const uint32_t *x = w + ins[k]; uint32_t len = x[0] >> 16, op = x[0] & 0xffff;
        if ((op >= 2 && op <= 8) || (op >= 15 && op <= 16) || (op >= 71 && op <= 75) || op == 317 || (op >= 330 && op <= 332) || op == 5632 || op == 5633) continue;   // names, decorations, modes: no order
        // operand words are not decoded: a literal equal to an id counts as a use too, which can only keep a run in place. A use before the definition is an OpPhi's
        // (a loop's back edge) or such a literal: OpPhi operands are marked, so a run that defines one stays, and earlier uses are otherwise not looked at
        for (uint32_t j = 1; j < len; j++) { uint32_t v = x[j]; if (v >= bound || (def[v] == ins[k] && spv_sink_rid(x) == v)) continue;
            if (op == 245) fl[v] |= 4;
            if (k > umax[v]) umax[v] = (uint32_t)k; }
        if (op == 61 && len >= 4) { uint32_t v = spv_sink_base(w, def, bound, x[3]); if (v < bound) vlast[v] = (uint32_t)k; } }
    // the load helpers: a function that converts an address to a physical pointer, calls nothing, and stores only to function locals and private variables (those
    // marked), with no barrier, atomic or image write
    for (size_t k = 0; k < ni; k++) { const uint32_t *x = w + ins[k]; if ((x[0] & 0xffff) != 54 || (x[0] >> 16) < 5) continue;
        uint32_t f = x[2]; int ok = 1, ptr = 0; size_t e = k + 1;
        for (; e < ni && (w[ins[e]] & 0xffff) != 56; e++) { const uint32_t *y = w + ins[e]; uint32_t op = y[0] & 0xffff;
            if (op == 120) ptr = 1;
            else if (op == 57 || spv_sink_fence(op)) ok = 0;
            else if (op == 62) { uint32_t s = spv_sink_sc(w, def, bound, y[1]); if (s != 7 && s != 6) ok = 0; } }
        if (ok && ptr && f < bound) { fl[f] |= 1;
            for (size_t j = k + 1; j < e; j++) { const uint32_t *y = w + ins[j]; if ((y[0] & 0xffff) == 62 && spv_sink_sc(w, def, bound, y[1]) == 6) { uint32_t b = spv_sink_base(w, def, bound, y[1]); if (b < bound) fl[b] |= 2; } } }
        k = e; }
    // each block of each function: find its runs, then move them, the last first, each to its first conflict
    for (size_t i = 0; i < 5; i++) o[i] = w[i];
    size_t on = 5; int any = 0;
    for (size_t k = 0; k < ni; ) {
        const uint32_t *x = w + ins[k]; uint32_t len = x[0] >> 16;
        if ((x[0] & 0xffff) != 248) { for (uint32_t j = 0; j < len; j++) o[on++] = x[j]; k++; continue; }
        size_t b0 = k + 1, e = b0; while (e < ni && !spv_sink_term(w[ins[e]] & 0xffff)) e++;
        while (e < ni && ((w[ins[e]] & 0xffff) == 246 || (w[ins[e]] & 0xffff) == 247)) e++;
        if (e >= ni) return 0;
        size_t bl = e + 1 - b0;   // the block's instructions after its label, its terminator included
        for (size_t j = 0; j < bl; j++) ord[j] = (uint32_t)(b0 + j);
        // runs, found in order: pos[] marks each run's first instruction with 1 + its end (block index), so the moves below can stop at a run and skip over one
        size_t last_end = 0; int nr = 0;
        for (size_t j = 0; j < bl; j++) {
            const uint32_t *y = w + ins[b0 + j];
            if ((y[0] & 0xffff) != 57 || (y[0] >> 16) < 4 || y[3] >= bound || !(fl[y[3]] & 1)) continue;
            uint32_t ylen = y[0] >> 16; size_t a = j;
            while (a > last_end) { const uint32_t *z = w + ins[b0 + a - 1]; uint32_t zo = z[0] & 0xffff, zl = z[0] >> 16; int par = 0;
                if (zo == 62 && zl >= 3) for (uint32_t q = 4; q < ylen; q++) par |= z[1] == y[q];
                if (par) { a--; continue; }
                if (zo == 61 && zl >= 4 && z[2] < bound && spv_sink_sc(w, def, bound, z[3]) == 7 && !(fl[z[2]] & 4) && umax[z[2]] >= b0 + a && umax[z[2]] < b0 + j) { a--; continue; }
                break; }
            size_t c = j + 1;
            if (c < bl) { const uint32_t *z = w + ins[b0 + c]; if ((z[0] & 0xffff) == 62 && (z[0] >> 16) >= 3 && z[2] == y[2] && spv_sink_sc(w, def, bound, z[1]) == 7) c++; }
            for (;;) {   // the copies of a private result array: OpAccessChain into it, OpLoad, an optional OpBitcast, OpStore to a local
                size_t q = c; if (q + 2 >= bl) break;
                const uint32_t *z1 = w + ins[b0 + q], *z2 = w + ins[b0 + q + 1];
                if ((z1[0] & 0xffff) != 65 || (z1[0] >> 16) < 4 || spv_sink_base(w, def, bound, z1[2]) >= bound || !(fl[spv_sink_base(w, def, bound, z1[2])] & 2)) break;
                if ((z2[0] & 0xffff) != 61 || (z2[0] >> 16) < 4 || z2[3] != z1[2]) break;
                uint32_t v = z2[2]; q += 2; const uint32_t *z3 = w + ins[b0 + q];
                if ((z3[0] & 0xffff) == 124 && (z3[0] >> 16) >= 4 && z3[3] == v) { v = z3[2]; q++; if (q >= bl) break; z3 = w + ins[b0 + q]; }
                if ((z3[0] & 0xffff) != 62 || (z3[0] >> 16) < 3 || z3[2] != v || spv_sink_sc(w, def, bound, z3[1]) != 7) break;
                c = q + 1; }
            int inside = 1;   // every id the run defines is used only inside it
            for (size_t q = a; q < c && inside; q++) { uint32_t r = spv_sink_rid(w + ins[b0 + q]); if (r && r < bound && ((fl[r] & 4) || umax[r] >= b0 + c)) inside = 0; }
            if (!inside || c >= bl) continue;
            pos[b0 + a] = (uint32_t)(1 + c); nr++; last_end = c; j = c - 1;
        }
        // the moves, the last run first: run [a, c) of the current order goes down past instructions that do not conflict with it
        for (size_t a = bl; nr && a-- > 0; ) {
            if (!pos[ord[a]]) continue;
            size_t c = pos[ord[a]] - 1;   // its end: the runs after it moved, it and all before it did not
            uint32_t R[SPV_SINK_RW], W[SPV_SINK_RW]; int nR = 0, nW = 0, ok = 1;
            for (size_t q = a; q < c && ok; q++) { const uint32_t *z = w + ins[ord[q]]; uint32_t zo = z[0] & 0xffff;
                // a local read or written through a parameter could be another pointer's too: such a run stays; the function's own variables alias nothing
                if (zo == 61 && spv_sink_sc(w, def, bound, z[3]) == 7) { uint32_t v = spv_sink_base(w, def, bound, z[3]); if (v >= bound || !def[v] || (w[def[v]] & 0xffff) != 59) ok = 0; else if (!spv_sink_has(R, nR, v)) { if (nR == SPV_SINK_RW) ok = 0; else R[nR++] = v; } }
                if (zo == 62 && spv_sink_sc(w, def, bound, z[1]) == 7) { uint32_t v = spv_sink_base(w, def, bound, z[1]); if (v >= bound || !def[v] || (w[def[v]] & 0xffff) != 59) ok = 0; else if (!spv_sink_has(W, nW, v)) { if (nW == SPV_SINK_RW) ok = 0; else W[nW++] = v; } } }
            if (!ok) continue;
            if (weigh) {   // the values it leaves against the ones it ends (above); a value from before its block counts as ended, which can only keep it in place
                const uint32_t *call = NULL; int U = 0, D = 0;
                for (size_t q = a; q < c && !call; q++) if ((w[ins[ord[q]]] & 0xffff) == 57) call = w + ins[ord[q]];
                for (int i = 0; i < nW; i++) { int par = 0; for (uint32_t q = 4; call && q < (call[0] >> 16); q++) par |= call[q] == W[i]; U += !par; }
                for (int i = 0; i < nR; i++) D += vlast[R[i]] < b0 + c;
                uint32_t E[2 * SPV_SINK_RW]; int nE = 0;   // the ids of its block from before it that it uses last
                for (size_t q = a; q < c && D + nE <= nW; q++) { const uint32_t *z = w + ins[ord[q]]; uint32_t zl = z[0] >> 16, r = spv_sink_rid(z);
                    for (uint32_t j = 1; j < zl; j++) { uint32_t v = z[j]; if (v == r || v >= bound || !def[v] || def[v] >= ins[b0 + a] || def[v] < ins[b0] || umax[v] >= b0 + c || (w[def[v]] & 0xffff) == 59) continue;   // (a variable is no value)
                        if (!spv_sink_has(E, nE, v)) { if (nE == 2 * SPV_SINK_RW) { D = nW + 1; break; } E[nE++] = v; } } }
                D += nE;
                if (U < D + weigh) { (*kept)++; continue; }   // (weigh > 1: a wider margin, for measuring)
            }
            size_t q = c;
            for (; q < bl; q++) { uint32_t g = ord[q]; const uint32_t *z = w + ins[g]; uint32_t zo = z[0] & 0xffff, zl = z[0] >> 16;
                if (pos[g] || spv_sink_term(zo) || spv_sink_fence(zo) || zo == 57) break;
                if (zo == 62 && zl >= 3) { uint32_t s = spv_sink_sc(w, def, bound, z[1]), v = spv_sink_base(w, def, bound, z[1]);
                    if (s != 7 || spv_sink_has(R, nR, v) || spv_sink_has(W, nW, v)) break; }
                if (zo == 61 && zl >= 4) { uint32_t s = spv_sink_sc(w, def, bound, z[3]), v = spv_sink_base(w, def, bound, z[3]);
                    if ((s == 7 && spv_sink_has(W, nW, v)) || (s == 6 && v < bound && (fl[v] & 2))) break; }
                if ((zo == 65 || zo == 66 || zo == 67) && zl >= 4 && spv_sink_has(W, nW, spv_sink_base(w, def, bound, z[3]))) break; }
            if (q == c) continue;
            // rotate ord[a, q) so the run [a, c) ends at q
            size_t m = c - a; uint32_t *t = ord + bl;   // room after the block's order: the rest of ord is free
            for (size_t i = 0; i < m; i++) t[i] = ord[a + i];
            for (size_t i = a; i + m < q; i++) ord[i] = ord[i + m];
            for (size_t i = 0; i < m; i++) ord[q - m + i] = t[i];
            (*moved)++; any = 1;
        }
        for (size_t j = 0; j < bl; j++) pos[b0 + j] = 0;
        for (uint32_t j = 0; j < len; j++) o[on++] = x[j];   // the label
        for (size_t j = 0; j < bl; j++) { const uint32_t *z = w + ins[ord[j]]; uint32_t zl = z[0] >> 16; for (uint32_t q = 0; q < zl; q++) o[on++] = z[q]; }
        k = e + 1;
    }
    if (!any) { *why = SPV_SINK_NONE; return 0; }
    *why = 0; return on;
}
