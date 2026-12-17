// NVIDIA's blender for the Vulkan replay: a source colour multiplied by a blend factor of zero is zero, also where the colour is NaN or
// infinite (Direct3D's rule, which the Switch's blenders keep), while Vulkan leaves NaN * 0 to the GPU and Qualcomm's Adreno blends it to NaN.
// A shader that writes NaN where its own alpha says "nothing here" (source alpha 0 under SRC_ALPHA / ONE_MINUS_SRC_ALPHA) leaves the target
// as it was on the Switch, and NaN on the phone, which a blur or a bloom then spreads: Ocarina of Time's mist past the Kokiri exit, a march
// whose weights sum to 0 where the density is 0 (0 / 0), turned a third of Hyrule Field white (gfx_vk_draw.inc pipe_bz).
//   The rewrite adds a new entry point ("main") whose body calls the shader's original entry point as a function and then, for each float
// vec4 output at location L < 8, sets its colour (not its alpha) to 0 where the source factor its pipeline blends it by is 0, as spv_alpha.h
// wraps a shader for the alpha test (its own OpReturn instructions are never touched). Which factor is a specialization constant per
// location, SpecId SPV_BZ_SPEC + L, that the pipeline creation sets: 0 none (the default: the output as it is), 1 SRC_ALPHA (0 where alpha
// is 0), 2 ONE_MINUS_SRC_ALPHA (0 where alpha is 1). Only a NaN or an infinite colour can change: a finite one times 0 is 0 either way.
//   Self-contained (no libc), as spv_alpha.h, so dm/tools/tests can build it alone and run it over a game's shaders on the PC.
//   → the new module's word count (0: not a fragment shader, no float vec4 output at a location under 8, or a SpecId of ours taken), with
//     *locs the locations it covers (bit L). The input is left untouched.
#include <stdint.h>
#include <stddef.h>

#define SPV_BZ_SPEC 0x4200u   // SpecId of location 0's factor; location L's is SPV_BZ_SPEC + L
#define SPV_BZ_MAX 8          // colour targets
#define SPV_BZ_EXTRA (128 + 96 * SPV_BZ_MAX)   // words the output may need beyond the input's

static size_t spv_bzero(const uint32_t *w, size_t n, uint32_t *o, size_t cap, uint32_t *locs) {
    enum { MAGIC = 0x07230203u, ENTRY = 15, EXECMODE = 16, EXECMODEID = 331, DECORATE = 71, TVOID = 19, TBOOL = 20, TINT = 21, TFLOAT = 22, TVECTOR = 23,
           TPOINTER = 32, CONSTANT = 43, SPECCONSTANT = 50, FUNCTION = 54, FUNCTIONEND = 56, FUNCTIONCALL = 57, VARIABLE = 59, LOAD = 61, STORE = 62,
           CONSTRUCT = 80, EXTRACT = 81, IEQUAL = 170, FORDEQUAL = 180, LOGICALOR = 166, LOGICALAND = 167, SELECT = 169, LABEL = 248, RETURN = 253,
           FRAGMENT = 4, OUTPUT = 3, D_SPECID = 1, D_BUILTIN = 11, D_LOCATION = 30, D_INDEX = 32, D_COMPONENT = 31 };
    if (!w || n < 5 || w[0] != MAGIC || !locs) return 0;
    *locs = 0;
    uint32_t entry = 0, btype = 0, itype = 0, ftype = 0, v4 = 0, vt = 0, fn_type = 0;
    // pass 1: the entry point, the float, bool and int types, and the vec4 of float
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (!len || i + len > n) return 0;
        const uint32_t *a = w + i + 1;
        if (op == ENTRY && len >= 3 && a[0] == FRAGMENT && !entry) entry = a[1];
        else if (op == DECORATE && len >= 4 && a[1] == D_SPECID && a[2] >= SPV_BZ_SPEC && a[2] < SPV_BZ_SPEC + SPV_BZ_MAX) return 0;   // ours would collide
        else if (op == TBOOL && len >= 2 && !btype) btype = a[0];
        else if (op == TINT && len >= 4 && a[1] == 32 && a[2] == 1 && !itype) itype = a[0];
        else if (op == TFLOAT && len >= 3 && a[1] == 32 && !ftype) ftype = a[0];
        i += len;
    }
    if (!entry || !ftype) return 0;
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (op == TVECTOR && len >= 4 && w[i + 2] == ftype && w[i + 3] == 4 && !v4) v4 = w[i + 1];
        if (op == FUNCTION && len >= 5 && w[i + 2] == entry) { vt = w[i + 1]; fn_type = w[i + 4]; }   // OpFunction: result type, result id, control, type
        i += len;
    }
    if (!v4 || !vt || !fn_type) return 0;
    // the float vec4 Output variables at a location under 8: no built-in, no second blend source (Index), not a component of a location
    uint32_t var[SPV_BZ_MAX] = {0}, nvar = 0;
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (op == VARIABLE && len >= 4 && w[i + 3] == OUTPUT) {
            uint32_t id = w[i + 2], ptr = w[i + 1], pointee = 0; int loc = -1, other = 0;
            for (size_t j = 5; j < n; ) {
                uint32_t l2 = w[j] >> 16, o2 = w[j] & 0xffff;
                if (o2 == TPOINTER && l2 >= 4 && w[j + 1] == ptr) pointee = w[j + 3];
                if (o2 == DECORATE && l2 >= 3 && w[j + 1] == id) {
                    if (w[j + 2] == D_LOCATION && l2 >= 4) loc = (int)w[j + 3];
                    else if (w[j + 2] == D_BUILTIN || w[j + 2] == D_INDEX || w[j + 2] == D_COMPONENT) other = 1;
                }
                if (o2 == FUNCTION) break;
                j += l2;
            }
            if (pointee == v4 && !other && loc >= 0 && loc < SPV_BZ_MAX && !var[loc]) { var[loc] = id; nvar++; }
        }
        if (op == FUNCTION) break;
        i += len;
    }
    if (!nvar) return 0;
    uint32_t id = w[3];
    uint32_t wrapper = id++, lbl = id++, call_res = id++, f0 = id++, f1 = id++, c1 = id++, c2 = id++;
    int new_btype = !btype, new_itype = !itype;
    if (!btype) btype = id++;
    if (!itype) itype = id++;
    uint32_t spec[SPV_BZ_MAX] = {0};
    for (int L = 0; L < SPV_BZ_MAX; L++) if (var[L]) spec[L] = id++;
    if (cap < n + SPV_BZ_EXTRA) return 0;
    for (size_t i = 0; i < cap; i++) o[i] = 0;
    size_t on = 5;
    #define SPV_BZ_INS(...) do { const uint32_t _x[] = {__VA_ARGS__}; uint32_t _n = (uint32_t)(sizeof _x / sizeof _x[0]); \
        if (on + _n > cap) return 0; o[on++] = (_n << 16) | _x[0]; for (uint32_t _i = 1; _i < _n; _i++) o[on++] = _x[_i]; } while (0)
    int ann_done = 0, decl_done = 0;
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (!ann_done && op >= TVOID && op <= 39) {   // the annotations end where the types begin: the SpecId decorations go there
            ann_done = 1;
            for (int L = 0; L < SPV_BZ_MAX; L++) if (spec[L]) SPV_BZ_INS(DECORATE, spec[L], D_SPECID, SPV_BZ_SPEC + (uint32_t)L);
        }
        if (op == FUNCTION && !decl_done) {   // after every global declaration, before the first function
            decl_done = 1;
            if (new_btype) SPV_BZ_INS(TBOOL, btype);
            if (new_itype) SPV_BZ_INS(TINT, itype, 32, 1);
            SPV_BZ_INS(CONSTANT, ftype, f0, 0u); SPV_BZ_INS(CONSTANT, ftype, f1, 0x3f800000u);
            SPV_BZ_INS(CONSTANT, itype, c1, 1u); SPV_BZ_INS(CONSTANT, itype, c2, 2u);
            for (int L = 0; L < SPV_BZ_MAX; L++) if (spec[L]) SPV_BZ_INS(SPECCONSTANT, itype, spec[L], 0u);   // 0: no factor, the output as it is
        }
        if (op == ENTRY && len >= 3 && w[i + 2] == entry) {   // the wrapper becomes the entry point (its interface: the shader's, which lists the outputs)
            if (on + len > cap) return 0;
            o[on++] = w[i]; o[on++] = w[i + 1]; o[on++] = wrapper;
            for (uint32_t k = 3; k < len; k++) o[on++] = w[i + k];
            i += len; continue;
        }
        if ((op == EXECMODE || op == EXECMODEID) && len >= 2 && w[i + 1] == entry) {   // its execution modes move with it
            if (on + len > cap) return 0;
            o[on++] = w[i]; o[on++] = wrapper;
            for (uint32_t k = 2; k < len; k++) o[on++] = w[i + k];
            i += len; continue;
        }
        if (on + len > cap) return 0;
        for (uint32_t k = 0; k < len; k++) o[on++] = w[i + k];
        i += len;
    }
    if (!decl_done) return 0;
    SPV_BZ_INS(FUNCTION, vt, wrapper, 0, fn_type);
    SPV_BZ_INS(LABEL, lbl);
    SPV_BZ_INS(FUNCTIONCALL, vt, call_res, entry);
    for (int L = 0; L < SPV_BZ_MAX; L++) {
        if (!var[L]) continue;
        uint32_t v = id++, a = id++, e0 = id++, e1 = id++, s1 = id++, s2 = id++, z1 = id++, z2 = id++, z = id++, nv = id++, c[3], s[3];
        for (int k = 0; k < 3; k++) { c[k] = id++; s[k] = id++; }
        SPV_BZ_INS(LOAD, v4, v, var[L]);
        SPV_BZ_INS(EXTRACT, ftype, a, v, 3);
        SPV_BZ_INS(FORDEQUAL, btype, e0, a, f0);
        SPV_BZ_INS(FORDEQUAL, btype, e1, a, f1);
        SPV_BZ_INS(IEQUAL, btype, s1, spec[L], c1);
        SPV_BZ_INS(IEQUAL, btype, s2, spec[L], c2);
        SPV_BZ_INS(LOGICALAND, btype, z1, s1, e0);
        SPV_BZ_INS(LOGICALAND, btype, z2, s2, e1);
        SPV_BZ_INS(LOGICALOR, btype, z, z1, z2);
        for (int k = 0; k < 3; k++) { SPV_BZ_INS(EXTRACT, ftype, c[k], v, (uint32_t)k); SPV_BZ_INS(SELECT, ftype, s[k], z, f0, c[k]); }
        SPV_BZ_INS(CONSTRUCT, v4, nv, s[0], s[1], s[2], a);
        SPV_BZ_INS(STORE, var[L], nv);
        *locs |= 1u << L;
    }
    SPV_BZ_INS(RETURN);
    SPV_BZ_INS(FUNCTIONEND);
    #undef SPV_BZ_INS
    o[0] = w[0]; o[1] = w[1]; o[2] = w[2]; o[3] = id; o[4] = w[4];
    return on;
}
