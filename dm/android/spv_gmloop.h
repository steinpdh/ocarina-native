// The translator's raw global memory helpers (GlobalToStorage.TryGenerateRawStorageOp; spv_gmcache.h, spv_gmpage.h) search the pool table, where the address misses their
// cached entry, its chunk's hint and the page map, in 13 steps written out one after another: idx = start(idx + 2^k) <= address ? idx + 2^k : idx for k = 12 .. 0, each
// reading the candidate entry's start (two words) through Function variables of their own. The driver inlines a helper at every call, so those steps were most of a
// module's code: Ocarina of Time's grass kernel (3fa631a86435d3e8, 72 calls) was 37,596 instructions of Qualcomm's, 1,090 of them table reads, where its own work is a few
// thousand. spv_gmloop makes each search one loop of that step (LoopControl DontUnroll), its index and step in two new Function variables: the same entry is chosen,
// by the same reads in the same order (the address read again from the helper's parameters, which it never writes), only the code is one step. A block is rewritten only when it is the search exactly: its first instruction idx 0 + 4096, its
// thirteen selects each taking candidate idx + 2^k when the candidate's start (word 1 high, word 0 low, of entry candidate * 8 in one table) is at or below the
// address (the helper's two parameters, high and low), nothing else in it but loads, stores of its own Function variables, bit casts and that arithmetic, none of its
// variables read past it but the one its result goes to, and the block ending in a store of the last select into that variable and a branch. Anything else is left
// as it is. No re-translation: the rewrite runs when a module is made (gfx_vk_lmod.inc lm_code). Self-contained (no libc) for dm/tools/tests/test_spv_gmloop.py.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { SPV_GMLOOP_STEPS = 13, SPV_GMLOOP_MAX = 32 };   // the search's steps; searches rewritten at most in one module
enum { SPV_GMLOOP_FORM = 1, SPV_GMLOOP_ROOM = 2 };   // why a module was left: no Function pointer to the index type; out too small
#define SPV_GMLOOP_EXTRA(nf) ((size_t)(nf) * 200 + 16)   // words a rewrite adds at most for nf searches (it removes more)

typedef struct { size_t lab, br, fl; uint32_t sel, M, tab, tc0, acty, wty, ity, uty, bty, phi, plo, c0, c1, c8, c4096, vidx, vst; } spv_gmloop_s;   // one search: its block's label and
// branch, its function's first label; the variable its result goes to, the block it branches to; the table, its chain's first index, chain and word types; the index,
// comparison and bool types; the address parameters; the constants 0, 1, 8 and 4096; the loop's two variables

// sc: 5 * bound words of scratch. → the rewritten module's length in o (cap words); 0 when nothing is done (*nl: searches made loops; *why: 0, or why none could be)
static size_t spv_gmloop(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int *nl, int *why) {
    *nl = 0; *why = 0;
    if (n < 5 || w[0] != 0x07230203) return 0;
    uint32_t bound = w[3], *def = sc, *cv = sc + bound, *al = sc + 2 * (size_t)bound, *stb = sc + 3 * (size_t)bound, *blk = sc + 4 * (size_t)bound;   // def: defining
    for (size_t i = 0; i < 5 * (size_t)bound; i++) sc[i] = 0;   // word; cv: constant + 1; al: a value's canonical id in the block; stb: block that stored a variable; blk: block that made a value
    size_t i_fn = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i; if (!len || i + len > n) return 0;
        if (op == 54 && !i_fn) i_fn = i;
        if (op >= 19 && op <= 39 && len >= 2 && x[1] < bound) def[x[1]] = (uint32_t)i;
        else if (len >= 3 && x[2] < bound && (op == 43 || op == 55 || op == 59 || op == 61 || op == 65 || op == 124 || (op >= 126 && op <= 200))) def[x[2]] = (uint32_t)i;
        if (op == 43 && len == 4 && x[2] < bound && x[3] != 0xffffffffu) cv[x[2]] = x[3] + 1;
        i += len; }
    if (!i_fn) return 0;
    #define GL_OP(id) ((id) < bound && def[id] ? w[def[id]] & 0xffff : 0u)
    #define GL_R(id) ((id) < bound && al[id] ? al[id] : (id))
    spv_gmloop_s S[SPV_GMLOOP_MAX]; int ns = 0;
    size_t fn = 0, fl = 0, fe = 0;
    for (size_t i = i_fn; i < n && ns < SPV_GMLOOP_MAX; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff;
        if (op == 54) { fn = i; fl = 0; fe = 0; for (size_t q = i; q < n; q += w[q] >> 16) if ((w[q] & 0xffff) == 56) { fe = q; break; } continue; }
        if (op != 248) continue;
        if (!fl) { fl = i; continue; }   // a function's first block holds its variables: never the search
        size_t j = i + 2; if (j >= n) break;
        const uint32_t *a0 = w + j;
        if ((a0[0] & 0xffff) != 128 || (a0[0] >> 16) != 5 || a0[3] >= bound || a0[4] >= bound || cv[a0[3]] != 1 || cv[a0[4]] != 4097) continue;
        if (w[def[a0[3]] + 1] != a0[1] || w[def[a0[4]] + 1] != a0[1]) continue;   // 0 and 4096 of the index type (the loop's start and test)
        size_t br = 0, st = 0; int ok = 1;
        for (size_t q = j; q < n; q += w[q] >> 16) { uint32_t qo = w[q] & 0xffff;
            if (qo == 249) { br = q; break; }
            if (qo != 61 && qo != 62 && qo != 128 && qo != 132 && qo != 65 && qo != 124 && qo != 176 && qo != 178 && qo != 170 && qo != 167 && qo != 166 && qo != 169) { ok = 0; break; }
            if (qo == 62) st = q; }
        if (!ok || !br || !st || st + 3 != br) continue;
        // the block's values: a load of a variable this block stored is what was stored, a bit cast its operand, every load of a parameter its first
        uint32_t tag = (uint32_t)(i & 0xffffffffu) | 1u;
        uint32_t sels[SPV_GMLOOP_STEPS], nsel = 0, phi = 0, plo = 0, tab = 0, tc0 = 0, acty = 0, wty = 0, bty = 0, uty = 0;
        for (size_t q = j; q < br && ok; q += w[q] >> 16) { const uint32_t *x = w + q; uint32_t qo = x[0] & 0xffff, len = x[0] >> 16;
            if (qo != 62 && len >= 3 && x[2] < bound) blk[x[2]] = tag;
            if (qo == 62) { if (len != 3 || GL_OP(x[1]) != 59 || w[def[x[1]] + 3] != 7) { ok = 0; break; } stb[x[1]] = tag; al[x[1]] = GL_R(x[2]); continue; }   // (al of a variable: its value)
            if (qo == 61 && len >= 4 && x[3] < bound && GL_OP(x[3]) == 55) { if (stb[x[3]] != tag) { stb[x[3]] = tag; al[x[3]] = x[2]; } al[x[2]] = al[x[3]]; continue; }   // a parameter: its first load
            if (qo == 61 && len >= 4 && x[3] < bound && stb[x[3]] == tag) { al[x[2]] = al[x[3]]; continue; }
            if (qo == 124 && len == 4) { al[x[2]] = GL_R(x[3]); continue; }
            if (qo == 169) { if (nsel == SPV_GMLOOP_STEPS) { ok = 0; break; } sels[nsel++] = x[2]; } }
        if (!ok || nsel != SPV_GMLOOP_STEPS || GL_R(w[st + 2]) != sels[nsel - 1]) { for (size_t q = j; q < br; q += w[q] >> 16) if ((w[q] & 0xffff) == 62) stb[w[q + 1]] = 0; continue; }
        // each step: Select(LogicalOr(ULessThan(hi, AH), LogicalAnd(IEqual(hi, AH), ULessThanEqual(lo, AL))), cand, prev), cand = prev + 4096 >> k
        uint32_t prev = 0, c8 = 0, c1 = 0;
        for (uint32_t k = 0; k < SPV_GMLOOP_STEPS && ok; k++) {
            const uint32_t *s = w + def[sels[k]]; uint32_t cand = GL_R(s[4]), f = GL_R(s[5]), c = GL_R(s[3]);
            if (k == 0 ? !(f < bound && cv[f] == 1) : f != prev) { ok = 0; break; }
            if (GL_OP(cand) != 128) { ok = 0; break; }
            const uint32_t *ad = w + def[cand]; uint32_t base = GL_R(ad[3]), stp = GL_R(ad[4]);
            if (ad[1] != w[def[sels[0]] + 1] || s[1] != ad[1]) { ok = 0; break; }   // the step's arithmetic and select: of the index type
            if (stp >= bound || cv[stp] != (4096u >> k) + 1 || (k == 0 ? !(base < bound && cv[base] == 1) : base != prev)) { ok = 0; break; }
            if (GL_OP(c) != 166) { ok = 0; break; }
            const uint32_t *lor = w + def[c]; uint32_t lt = GL_R(lor[3]), an = GL_R(lor[4]);
            if (GL_OP(lt) != 176 || GL_OP(an) != 167) { ok = 0; break; }
            const uint32_t *lan = w + def[an]; uint32_t eq = GL_R(lan[3]), le = GL_R(lan[4]);
            if (GL_OP(eq) != 170 || GL_OP(le) != 178) { ok = 0; break; }
            const uint32_t *xl = w + def[lt], *xe = w + def[eq], *xq = w + def[le];
            uint32_t hi = GL_R(xl[3]), ah = GL_R(xl[4]), lo = GL_R(xq[3]), alo = GL_R(xq[4]);
            uint32_t e1 = GL_R(xe[3]), e2 = GL_R(xe[4]);
            if (!((e1 == hi && e2 == ah) || (e1 == ah && e2 == hi))) { ok = 0; break; }
            // the address: loads of the helper's parameters
            if (GL_OP(ah) != 61 || GL_OP(alo) != 61) { ok = 0; break; }
            uint32_t ph = w[def[ah] + 3], pl = w[def[alo] + 3];
            if (GL_OP(ph) != 55 || GL_OP(pl) != 55 || ph == pl || (k && (ph != phi || pl != plo))) { ok = 0; break; }
            phi = ph; plo = pl;
            // the candidate's start: words 1 (high) and 0 (low) of entry cand * 8, loaded through chains on one table
            uint32_t ld[2] = {hi, lo};
            for (int h = 0; h < 2 && ok; h++) {
                if (GL_OP(ld[h]) != 61) { ok = 0; break; }
                uint32_t p = w[def[ld[h]] + 3]; if (GL_OP(p) != 65 || (w[def[p]] >> 16) != 6) { ok = 0; break; }
                const uint32_t *ac = w + def[p]; uint32_t idx = GL_R(ac[5]);
                if (k == 0 && h == 0) { tab = ac[3]; tc0 = ac[4]; acty = ac[1]; wty = w[def[ld[h]] + 1]; }
                else if (ac[3] != tab || ac[4] != tc0 || ac[1] != acty || w[def[ld[h]] + 1] != wty) { ok = 0; break; }
                if (GL_OP(idx) != 128) { ok = 0; break; }
                const uint32_t *ia = w + def[idx]; uint32_t mul = GL_R(ia[3]), off = GL_R(ia[4]);
                if (ia[1] != ad[1] || w[def[mul] + 1] != ad[1]) { ok = 0; break; }
                if (off >= bound || cv[off] != (h == 0 ? 2u : 1u) || GL_OP(mul) != 132) { ok = 0; break; }
                if (h == 0) c1 = off;
                const uint32_t *im = w + def[mul]; uint32_t mc = GL_R(im[3]), m8 = GL_R(im[4]);
                if (mc != cand || m8 >= bound || cv[m8] != 9) { ok = 0; break; }
                c8 = m8; }
            if (ok && k == 0) bty = xl[1];
            prev = sels[k]; }
        // nothing past the block reads a variable it stored, but the one its result goes to
        uint32_t sel = w[st + 1];
        for (size_t q = fn; q < fe && ok; q += w[q] >> 16) if ((q < j || q > br) && (w[q] & 0xffff) == 61 && (w[q] >> 16) >= 4 && w[q + 3] < bound && stb[w[q + 3]] == tag && w[q + 3] != sel && GL_OP(w[q + 3]) != 55) ok = 0;
        // nor any value the block made (any word of an instruction past it that names one: a literal that happens to equal one only leaves the search as it is)
        for (size_t q = fn; q < fe && ok; q += w[q] >> 16) if (q < j || q > br) for (uint32_t t = 1; t < (w[q] >> 16); t++) if (w[q + t] < bound && blk[w[q + t]] == tag) { ok = 0; break; }
        for (size_t q = j; q < br; q += w[q] >> 16) if ((w[q] & 0xffff) == 62) stb[w[q + 1]] = 0;
        if (!ok) continue;
        // the types: the index's (the select's), the comparisons' bool, the table word's; the parameters' loads give the address words' type
        uint32_t ity = w[def[sels[0]] + 1], pty = w[def[phi] + 1];
        if (GL_OP(pty) != 32 || w[def[pty] + 3] != ity || a0[1] != ity) continue;   // the parameters: pointers to the index's integer type
        uty = wty;   // the comparisons are of the table word's type: the address words are cast to it
        if (!c1 || !c8) continue;
        for (size_t q = fn; q < fe && ok; q += w[q] >> 16) if ((w[q] & 0xffff) == 62 && (w[q + 1] == phi || w[q + 1] == plo)) ok = 0;   // the loop reads the address again
        if (!ok) continue;
        spv_gmloop_s *g = &S[ns++]; g->lab = i; g->br = br; g->fl = fl; g->sel = sel; g->M = w[br + 1]; g->tab = tab; g->tc0 = tc0; g->acty = acty; g->wty = wty;
        g->ity = ity; g->uty = uty; g->bty = bty; g->phi = phi; g->plo = plo; g->c0 = a0[3]; g->c1 = c1; g->c8 = c8; g->c4096 = a0[4];
    }
    if (!ns) return 0;
    // a Function pointer to the index type, for the loop's two variables: the module's own
    uint32_t pfi = 0;
    for (size_t i = 5; i < i_fn; i += w[i] >> 16) { const uint32_t *x = w + i; uint32_t op = x[0] & 0xffff;
        if (op == 32 && (x[0] >> 16) == 4 && x[2] == 7 && x[3] == S[0].ity && !pfi) pfi = x[1]; }
    for (int q = 1; q < ns; q++) if (S[q].ity != S[0].ity) { ns = q; break; }
    if (!pfi) { *why = SPV_GMLOOP_FORM; return 0; }
    if (cap < n + SPV_GMLOOP_EXTRA(ns)) { *why = SPV_GMLOOP_ROOM; return 0; }
    uint32_t nb = bound;
    for (int q = 0; q < ns; q++) { S[q].vidx = nb++; S[q].vst = nb++; }
    size_t k = 0;
    for (int q = 0; q < 5; q++) o[k++] = w[q];
    int qi = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16; const uint32_t *x = w + i;
        for (uint32_t q = 0; q < len; q++) o[k + q] = x[q];
        k += len;
        for (int q = 0; q < ns; q++) if (S[q].fl == i) { o[k++] = 4u << 16 | 59; o[k++] = pfi; o[k++] = S[q].vidx; o[k++] = 7; o[k++] = 4u << 16 | 59; o[k++] = pfi; o[k++] = S[q].vst; o[k++] = 7; }
        if (qi < ns && i == S[qi].lab) {
            const spv_gmloop_s *g = &S[qi]; uint32_t I = g->ity, U = g->uty, B = g->bty;
            uint32_t H = nb++, Bd = nb++, Ct = nb++, Mg = nb++, ah = nb++, al_ = nb++, ahu = nb++, alu = nb++, idx = nb++, st = nb++, cand = nb++, wd = nb++, w1 = nb++,
                     p1 = nb++, hi = nb++, p0 = nb++, lo = nb++, a = nb++, b = nb++, c = nb++, ab = nb++, cc = nb++, ni = nb++, st2 = nb++, more = nb++, fin = nb++;
            o[k++] = 4u << 16 | 61; o[k++] = I; o[k++] = ah; o[k++] = g->phi;
            o[k++] = 4u << 16 | 61; o[k++] = I; o[k++] = al_; o[k++] = g->plo;
            if (U != I) { o[k++] = 4u << 16 | 124; o[k++] = U; o[k++] = ahu; o[k++] = ah; o[k++] = 4u << 16 | 124; o[k++] = U; o[k++] = alu; o[k++] = al_; } else { ahu = ah; alu = al_; }
            o[k++] = 3u << 16 | 62; o[k++] = g->vidx; o[k++] = g->c0;
            o[k++] = 3u << 16 | 62; o[k++] = g->vst; o[k++] = g->c4096;
            o[k++] = 2u << 16 | 249; o[k++] = H;
            o[k++] = 2u << 16 | 248; o[k++] = H;
            o[k++] = 4u << 16 | 246; o[k++] = Mg; o[k++] = Ct; o[k++] = 2;   // OpLoopMerge, DontUnroll
            o[k++] = 2u << 16 | 249; o[k++] = Bd;
            o[k++] = 2u << 16 | 248; o[k++] = Bd;
            o[k++] = 4u << 16 | 61; o[k++] = I; o[k++] = idx; o[k++] = g->vidx;
            o[k++] = 4u << 16 | 61; o[k++] = I; o[k++] = st; o[k++] = g->vst;
            o[k++] = 5u << 16 | 128; o[k++] = I; o[k++] = cand; o[k++] = idx; o[k++] = st;
            o[k++] = 5u << 16 | 132; o[k++] = I; o[k++] = wd; o[k++] = cand; o[k++] = g->c8;
            o[k++] = 5u << 16 | 128; o[k++] = I; o[k++] = w1; o[k++] = wd; o[k++] = g->c1;
            o[k++] = 6u << 16 | 65; o[k++] = g->acty; o[k++] = p1; o[k++] = g->tab; o[k++] = g->tc0; o[k++] = w1;
            o[k++] = 4u << 16 | 61; o[k++] = g->wty; o[k++] = hi; o[k++] = p1;
            o[k++] = 6u << 16 | 65; o[k++] = g->acty; o[k++] = p0; o[k++] = g->tab; o[k++] = g->tc0; o[k++] = wd;
            o[k++] = 4u << 16 | 61; o[k++] = g->wty; o[k++] = lo; o[k++] = p0;
            o[k++] = 5u << 16 | 176; o[k++] = B; o[k++] = a; o[k++] = hi; o[k++] = ahu;
            o[k++] = 5u << 16 | 170; o[k++] = B; o[k++] = b; o[k++] = hi; o[k++] = ahu;
            o[k++] = 5u << 16 | 178; o[k++] = B; o[k++] = c; o[k++] = lo; o[k++] = alu;
            o[k++] = 5u << 16 | 167; o[k++] = B; o[k++] = ab; o[k++] = b; o[k++] = c;
            o[k++] = 5u << 16 | 166; o[k++] = B; o[k++] = cc; o[k++] = a; o[k++] = ab;
            o[k++] = 6u << 16 | 169; o[k++] = I; o[k++] = ni; o[k++] = cc; o[k++] = cand; o[k++] = idx;
            o[k++] = 3u << 16 | 62; o[k++] = g->vidx; o[k++] = ni;
            o[k++] = 2u << 16 | 249; o[k++] = Ct;
            o[k++] = 2u << 16 | 248; o[k++] = Ct;
            o[k++] = 5u << 16 | 194; o[k++] = I; o[k++] = st2; o[k++] = st; o[k++] = g->c1;
            o[k++] = 3u << 16 | 62; o[k++] = g->vst; o[k++] = st2;
            o[k++] = 5u << 16 | 171; o[k++] = B; o[k++] = more; o[k++] = st2; o[k++] = g->c0;
            o[k++] = 4u << 16 | 250; o[k++] = more; o[k++] = H; o[k++] = Mg;
            o[k++] = 2u << 16 | 248; o[k++] = Mg;
            o[k++] = 4u << 16 | 61; o[k++] = I; o[k++] = fin; o[k++] = g->vidx;
            o[k++] = 3u << 16 | 62; o[k++] = g->sel; o[k++] = fin;
            o[k++] = 2u << 16 | 249; o[k++] = g->M;
            i = g->br + (w[g->br] >> 16); qi++; continue;   // the block's own code, through its branch, left out
        }
        i += len;
    }
    #undef GL_OP
    #undef GL_R
    o[3] = nb; *nl = ns;
    return k;
}
