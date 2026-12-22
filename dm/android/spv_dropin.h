// A fragment shader's inputs that no earlier stage of its pipeline writes read as the hardware gives them: (0,0,0,1). Maxwell's attributes are untyped 32-bit
// slots, and a location the stage before does not write holds that default; Ryujinx stores it (as floats) when it links stages, and the Mac's vertex shaders get
// such an output from dmsh_build.py vs_pad. Vulkan has no default: an input nothing writes is undefined. spv_drop_inputs makes each Input variable at the
// locations in miss a Private one with an initializer: a vector of 32-bit floats takes 0, 0, 0 and 1 as far as it is wide, a vector of 32-bit integers the
// same bits (1.0f in the fourth), an array of such vectors that in every element, and anything else zeros (a scalar is its location's first component).
// The initializer was zeros for every type until 2026-12-21. Ocarina of Time's cut plants: the leaf pieces' depth pass (vertex shader 02c1c3cde920812b,
// fragment shader 00bb92fbb2b7b666) multiplies its mask's alpha with w of location 16, which that vertex shader does not write, and discards below one half.
// Read as 0, every fragment was discarded, the pass wrote no depth, and the colour pass, which tests depth for equality with it, drew nothing: a cut plant
// vanished with no leaves flying (ocarina-native#9). dm/tools/tests/test_spv_dropin.py.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SPV_DROPIN_MAX 32   // variables made Private at most (a location each), and elements of an array among them

// the Private pointer type to pointee t: an existing one, else a new id (listed in np to be declared)
static uint32_t priv_ptr(uint32_t t, uint32_t bound, const uint32_t *pst, const uint32_t *ppt, uint32_t *privp, uint32_t *nb, uint32_t np[][2], int *nnp) {
    if (t >= bound) return 0;
    if (privp[t]) return privp[t];
    for (uint32_t q = 0; q < bound; q++) if (pst[q] == 6 && ppt[q] == t) return privp[t] = q;
    if (*nnp >= SPV_DROPIN_MAX) return 0;
    privp[t] = (*nb)++; np[*nnp][0] = t; np[(*nnp)++][1] = privp[t];
    return privp[t];
}
// A type's shape for its initializer. kind: 1 a 32-bit float, 2 a 32-bit integer, 3 a vector (el: its component type, n: components), 4 an array (el: its element
// type, n: the id of its length)
typedef struct { uint32_t el, n; uint8_t kind; } dropin_ty;
// whether t is a vector of 32-bit floats or integers: the default applies to it
static int dropin_vec(const dropin_ty *ty, uint32_t bound, uint32_t t) { return t < bound && ty[t].kind == 3 && ty[t].el < bound && (ty[ty[t].el].kind == 1 || ty[ty[t].el].kind == 2) && ty[t].n >= 2 && ty[t].n <= 4; }
// The id of type t's initializer, a new one listed in ic (in the order they are declared: an array's element before the array); 0: no room
static uint32_t dropin_init(uint32_t t, const dropin_ty *ty, const uint32_t *cv, uint32_t bound, uint32_t *initc, uint32_t *nb, uint32_t *ic, int *nic) {
    if (t >= bound) return 0;
    if (initc[t]) return initc[t];
    if (ty[t].kind == 4 && dropin_vec(ty, bound, ty[t].el) && ty[t].n < bound && cv[ty[t].n] >= 1 && cv[ty[t].n] <= SPV_DROPIN_MAX
        && !dropin_init(ty[t].el, ty, cv, bound, initc, nb, ic, nic)) return 0;
    if (*nic >= 2 * SPV_DROPIN_MAX) return 0;
    ic[(*nic)++] = t;
    return initc[t] = (*nb)++;
}
// w with its Input variables at the locations in miss made Private, initialized as above; NULL if it cannot be done (*on: the new module's words)
static uint32_t *spv_drop_inputs(const uint32_t *w, size_t n, uint32_t miss, size_t *on) {
    if (n < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3]; size_t cap = n + 4096; uint32_t *o = malloc(cap * 4);   // what is inserted is under 2048 words: 32 pointer types (4 words), 32 arrays' initializers (up to 35), the vectors' with their constants (15), 32 variables (5)
    int32_t *loc = malloc((size_t)bound * 4); uint32_t *pst = calloc(bound, 4), *ppt = calloc(bound, 4), *privp = calloc(bound, 4), *initc = calloc(bound, 4), *cv = calloc(bound, 4);
    uint8_t *der = calloc(bound, 1); dropin_ty *ty = calloc(bound, sizeof *ty);
    uint32_t *res = NULL, nb = bound; size_t k = 0;
    uint32_t np[SPV_DROPIN_MAX][2]; int nnp = 0, nvar = 0, nic = 0; uint32_t vars[SPV_DROPIN_MAX][2], ic[2 * SPV_DROPIN_MAX];   // new Private pointer types {pointee, id}; the variables {id, pointee}; the types whose initializers are declared, in order
    if (!o || !loc || !pst || !ppt || !privp || !initc || !cv || !der || !ty) goto done;
    for (uint32_t i = 0; i < bound; i++) loc[i] = -1;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff; if (!len || i + len > n) goto done;
        if (op == 71 && len >= 4 && w[i + 2] == 30 && w[i + 1] < bound) loc[w[i + 1]] = (int32_t)w[i + 3];
        if (op == 32 && len == 4 && w[i + 1] < bound) { pst[w[i + 1]] = w[i + 2]; ppt[w[i + 1]] = w[i + 3]; }   // OpTypePointer id storage pointee
        if (op == 22 && len == 3 && w[i + 1] < bound && w[i + 2] == 32) ty[w[i + 1]].kind = 1;   // OpTypeFloat 32
        if (op == 21 && len == 4 && w[i + 1] < bound && w[i + 2] == 32) ty[w[i + 1]].kind = 2;   // OpTypeInt 32
        if ((op == 23 || op == 28) && len == 4 && w[i + 1] < bound) ty[w[i + 1]] = (dropin_ty){w[i + 2], w[i + 3], op == 23 ? 3 : 4};   // OpTypeVector id component count; OpTypeArray id element length
        if (op == 43 && len == 4 && w[i + 2] < bound) cv[w[i + 2]] = w[i + 3];   // OpConstant type id value (one word): an array's length
        i += len; }
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (op == 59 && len >= 4 && w[i + 3] == 1 && w[i + 2] < bound && w[i + 1] < bound && loc[w[i + 2]] >= 0 && loc[w[i + 2]] < 32 && (miss >> loc[w[i + 2]] & 1) && nvar < SPV_DROPIN_MAX) {
            uint32_t t = ppt[w[i + 1]]; if (!priv_ptr(t, bound, pst, ppt, privp, &nb, np, &nnp)) goto done;
            if (!dropin_init(t, ty, cv, bound, initc, &nb, ic, &nic)) goto done;
            der[w[i + 2]] = 1; vars[nvar][0] = w[i + 2]; vars[nvar++][1] = t; }
        if ((op == 65 || op == 66) && len >= 4 && w[i + 3] < bound && der[w[i + 3]] && w[i + 2] < bound && w[i + 1] < bound) {   // access chains into them
            der[w[i + 2]] = 1; if (!priv_ptr(ppt[w[i + 1]], bound, pst, ppt, privp, &nb, np, &nnp)) goto done; }
        i += len; }
    if (!nvar) goto done;
    memcpy(o, w, 20); k = 5; int glob = 0;
    for (size_t i = 5; i < n; ) { uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (k + len + 2048 > cap) goto done;
        if (op == 15) {   // OpEntryPoint model id "name" interface...: the variables leave the interface
            size_t s = i + 3; while (s < i + len) { uint32_t x = w[s++]; if (!(x & 0xff) || !(x & 0xff00) || !(x & 0xff0000) || !(x & 0xff000000)) break; }
            size_t at = k; memcpy(o + k, w + i, (s - i) * 4); k += s - i;
            for (size_t q = s; q < i + len; q++) if (!(w[q] < bound && der[w[q]])) o[k++] = w[q];
            o[at] = (uint32_t)((k - at) << 16) | op; i += len; continue; }
        if ((op == 71 || op == 72) && w[i + 1] < bound && der[w[i + 1]]) { i += len; continue; }   // their decorations
        if (op == 59 && w[i + 2] < bound && der[w[i + 2]]) { i += len; continue; }   // declared again below
        if (op == 54 && !glob) {   // before the first function: the pointer types, the initializers and the variables
            glob = 1;
            for (int q = 0; q < nnp; q++) { o[k++] = 4u << 16 | 32; o[k++] = np[q][1]; o[k++] = 6; o[k++] = np[q][0]; }
            for (int q = 0; q < nic; q++) { uint32_t t = ic[q];
                if (dropin_vec(ty, bound, t)) {   // 0, 0, 0 and 1.0f's bits, in the vector's own component type; constants of their own (a constant may be declared twice)
                    uint32_t e = ty[t].el, zero = nb++, one = ty[t].n == 4 ? nb++ : 0;
                    o[k++] = 4u << 16 | 43; o[k++] = e; o[k++] = zero; o[k++] = 0;
                    if (one) { o[k++] = 4u << 16 | 43; o[k++] = e; o[k++] = one; o[k++] = 0x3f800000u; }
                    o[k++] = (3 + ty[t].n) << 16 | 44; o[k++] = t; o[k++] = initc[t];
                    for (uint32_t c = 0; c < ty[t].n; c++) o[k++] = c == 3 ? one : zero;
                } else if (ty[t].kind == 4 && dropin_vec(ty, bound, ty[t].el) && initc[ty[t].el] && ty[t].n < bound && cv[ty[t].n] >= 1 && cv[ty[t].n] <= SPV_DROPIN_MAX) {   // every element its vector's
                    uint32_t l = cv[ty[t].n];
                    o[k++] = (3 + l) << 16 | 44; o[k++] = t; o[k++] = initc[t];
                    for (uint32_t c = 0; c < l; c++) o[k++] = initc[ty[t].el];
                } else { o[k++] = 3u << 16 | 46; o[k++] = t; o[k++] = initc[t]; }   // OpConstantNull
            }
            for (int q = 0; q < nvar; q++) { o[k++] = 5u << 16 | 59; o[k++] = privp[vars[q][1]]; o[k++] = vars[q][0]; o[k++] = 6; o[k++] = initc[vars[q][1]]; }
        }
        memcpy(o + k, w + i, len * 4);
        if ((op == 65 || op == 66) && w[i + 3] < bound && der[w[i + 3]] && w[i + 1] < bound) o[k + 1] = privp[ppt[w[i + 1]]];
        k += len; i += len;
    }
    o[3] = nb; res = o; o = NULL; *on = k;
done:
    free(o); free(loc); free(pst); free(ppt); free(privp); free(initc); free(cv); free(der); free(ty);
    return res;
}
