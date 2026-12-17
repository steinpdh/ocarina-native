// A compute module's subgroup shuffles through workgroup memory, for a driver with no shuffle instruction that reads an arbitrary lane. The translator (Ryujinx's,
// in dmsh_xlate) writes each of Maxwell's SHFL forms (IDX, UP, DOWN, BFLY) as OpGroupNonUniformShuffle to a lane it computes, and spv_wide keeps that form (the
// index | the lane's warp base). Mesa's Turnip has no such instruction on the Adreno 830: ir3 makes each shuffle a loop of rotates, one pass for each distinct
// (index - lane) in the subgroup, so a warp-wide broadcast (SHFL.IDX to one lane) takes up to 64 passes. Ocarina of Time's scene compute shaders call the IDX
// helper 185 times a dispatch (e855420a39e60874): 190-290 loops in ir3's statistics, 4 waves a core at 48 registers, and the game's compute dispatches 53 ms a
// frame on Turnip Gen8 V39 against 15 ms on Qualcomm's driver (e855420a39e60874 13.1 ms against 0.4). BananaNative found and fixed the same in its Vulkan library
// build (dm/gfx/tools/vk_android_spv.py shuffle_lds, GPL; there 58f47abfa0a84773 12.3 -> 0.62 ms and f8965bffbdf51d78 4.0 -> 0.23 ms on Turnip v32, Adreno 840).
// The rewrite, the simple form of theirs: each 32-bit scalar shuffle of Subgroup scope becomes
//   row = SubgroupId * SubgroupSize;  shared[row + SubgroupLocalInvocationId] = value;  subgroup barrier;  result = shared[row + index];  subgroup barrier
// in one added Workgroup array of 32-bit words, a slot for every invocation of the workgroup (its size rounded up to 128, the widest subgroup); the trailing
// barrier keeps the next exchange's stores after this one's reads. The barriers are OpControlBarrier Subgroup / Subgroup / AcquireRelease | WorkgroupMemory. A lane
// the shuffle may not read (an inactive one) gives what its slot held last, where the shuffle's value was undefined. Exact on any subgroup size the module runs at.
// Only GLCompute modules with one entry point, a LocalSize execution mode, and room under the device's shared memory for the array; the built-ins it needs that the
// module lacks are added (to the entry point's interface; so is the array from SPIR-V 1.4). Other shuffles (vectors, other widths, other scopes) stay as they are.
// Self-contained (no libc) for dm/tools/tests/test_spv_shlds.py.
// Qualcomm's own driver shuffles natively, but its compiler (Adreno 830, driver 0.800.72) returns other lanes' values from the shuffles of large kernels: Ocarina of
// Time's nettle stalks are built by five compute kernels (510c344f1b4e4e55 and four more, one warp a plant, one lane a node) that sum each node's ancestors' vectors
// through SHFL.IDX by constant lanes, and there lane 1 read a rotated lane 0 and the lanes from 2 read lane 1's z for x, y and z, so the stalks were drawn from wrong
// points (620 of 3,886 segments started at their parent's end; 2,234 of 2,249 through workgroup memory). The same exchange in small kernels is right, so which
// form the compiler gets wrong is open. For it the exchange takes another form (SPV_SHLDS_MEMORY):
// - its slots by LocalInvocationIndex, the row's base that less SubgroupLocalInvocationId (a subgroup is consecutive invocations): rows of SubgroupId * SubgroupSize
//   read other lanes' slots in large kernels there. The game's f8965bffbdf51d78 (192 invocations, 34 shuffles) then summed garbage into the group count of the next
//   indirect dispatch (d17eefaff4f0bc23: 44,696,846 groups), its GPU submissions took 490 ms, the GPU was lost and the game killed; by the index it is right. In a
//   small kernel the built-ins give index = SubgroupId * 64 + lane for 64 to 1,024 invocations, so how the large kernels' differ is open;
// - memory barriers alone (OpMemoryBarrier Subgroup, AcquireRelease | WorkgroupMemory), which order each invocation's store, load and next store and rely on a
//   subgroup running its instructions together, as the warp-synchronous Maxwell code already does.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum {
    SPV_SHLDS_SITE = 60,    // the most words one shuffle becomes: three built-in loads, IMul, two IAdds, two access chains, two bitcasts, store, load, two barriers
    SPV_SHLDS_EXTRA = 80,   // the most words the declarations add: a capability, three decorations, types, three constants, four variables, four interface ids
    SPV_SHLDS_IDS = 10,     // the most ids one shuffle takes
    SPV_SHLDS_SCRATCH = 3,  // spv_shlds' scratch: this many words for each id of the module's bound
};
enum { SPV_SHLDS_CONTROL = 0, SPV_SHLDS_MEMORY = 1 };   // spv_shlds' forms: subgroup rows and control barriers (Turnip), or index rows and memory barriers (Qualcomm's)
enum {   // why spv_shlds left a module with shuffles as it is
    SPV_SHLDS_NOT_CS = 1, SPV_SHLDS_NO_SIZE = 2, SPV_SHLDS_BUILTIN = 3, SPV_SHLDS_SHARED = 4, SPV_SHLDS_ROOM = 5, SPV_SHLDS_WGTYPE = 6,
};

// The shuffles spv_shlds would rewrite: 32-bit scalar results (int or float), Subgroup scope (a constant 3). 0: none, or words that are no module. Two passes over
// the heads; the module's ids up to its bound in s are not needed here
// A module dm/android/tools/spv_hmma.py lowered the HMMA helper of carries OpSourceExtension "dm_hmma_lds": its shuffles stay as they are, as BananaNative measured agl's
// upscaler networks faster so on Turnip (their 16 shuffles sit in one long block of tensor work, whose shared loads ir3 hoists and spills: Ocarina of Time's fa3033d05c0a41d6
// 23.1 ms a dispatch through workgroup memory against 11.2 as they are, on the Odin 3)
static int spv_shlds_marked(const uint32_t *w, size_t n) {
    static const uint32_t m[3] = {0x685f6d64u, 0x5f616d6du, 0x0073646cu};   // "dm_hmma_lds\0"
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (!len || i + len > n) return 0;
        if (op == 4 && len == 4 && w[i + 1] == m[0] && w[i + 2] == m[1] && w[i + 3] == m[2]) return 1;
        if (op == 54) return 0;   // the functions: past the debug section
        i += len;
    }
    return 0;
}
static int spv_shlds_count(const uint32_t *w, size_t n) {
    if (n < 5 || w[0] != 0x07230203 || spv_shlds_marked(w, n)) return 0;
    int k = 0;
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16;
        if (!len || i + len > n) return 0;
        if ((w[i] & 0xffff) == 345 && len == 6) k++;
        i += len;
    }
    return k;
}

// The byte size of a Workgroup variable's type (s: each id's defining instruction offset, 0 for none), or 0xffffffff for a type it doesn't size
static uint32_t spv_shlds_size(const uint32_t *w, const uint32_t *s, uint32_t bound, uint32_t t, int depth) {
    if (t >= bound || !s[t] || depth > 8) return 0xffffffffu;
    const uint32_t *x = w + s[t]; uint32_t op = x[0] & 0xffff, len = x[0] >> 16;
    if (op == 20) return 4;   // OpTypeBool
    if (op == 21 || op == 22) return x[2] / 8;   // OpTypeInt / OpTypeFloat
    if (op == 23 || op == 24) {   // OpTypeVector / OpTypeMatrix
        uint32_t e = spv_shlds_size(w, s, bound, x[2], depth + 1); return e == 0xffffffffu ? e : e * x[3];
    }
    if (op == 28) {   // OpTypeArray %elem %length (an OpConstant)
        uint32_t e = spv_shlds_size(w, s, bound, x[2], depth + 1);
        if (e == 0xffffffffu || x[3] >= bound || !s[x[3]] || (w[s[x[3]]] & 0xffff) != 43) return 0xffffffffu;
        uint64_t b = (uint64_t)e * w[s[x[3]] + 3]; return b > 0x7fffffffu ? 0xffffffffu : (uint32_t)b;
    }
    if (op == 30) {   // OpTypeStruct: the members' sizes, each rounded up to 4 bytes
        uint64_t b = 0;
        for (uint32_t m = 2; m < len; m++) { uint32_t e = spv_shlds_size(w, s, bound, x[m], depth + 1); if (e == 0xffffffffu) return e; b += (e + 3u) & ~3u; }
        return b > 0x7fffffffu ? 0xffffffffu : (uint32_t)b;
    }
    return 0xffffffffu;
}

// The bytes of Workgroup memory the module declares, any type spv_shlds_size sizes (scalars, vectors, matrices, arrays, structs), or 0xffffffff when one is not sized.
// s: scratch of bound words. For spv_tgspill's check (gfx_vk_draw.inc tgs_bytes), which moves only arrays of one 32-bit type: a module it can't move that fits anyway
static uint32_t spv_wg_bytes(const uint32_t *w, size_t n, uint32_t *s) {
    if (n < 5 || w[0] != 0x07230203) return 0xffffffffu;
    uint32_t bound = w[3]; uint64_t total = 0;
    for (uint32_t i = 0; i < bound; i++) s[i] = 0;
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (!len || i + len > n) return 0xffffffffu;
        if (op == 54) break;   // OpFunction: the declarations are done
        if (len >= 3 && op >= 19 && op <= 39 && x[1] < bound) s[x[1]] = (uint32_t)i;
        else if (len >= 3 && ((op >= 41 && op <= 52) || op == 59) && x[2] < bound) s[x[2]] = (uint32_t)i;
        if (op == 59 && len >= 4 && x[3] == 4) {   // OpVariable Workgroup
            const uint32_t *p = x[1] < bound && s[x[1]] ? w + s[x[1]] : 0;
            uint32_t b = p && (p[0] & 0xffff) == 32 ? spv_shlds_size(w, s, bound, p[3], 0) : 0xffffffffu;
            if (b == 0xffffffffu) return b;
            total += b;
        }
        i += len;
    }
    return total > 0xfffffffeu ? 0xffffffffu : (uint32_t)total;
}

// The module with its shuffles through workgroup memory in o (cap words): its word count, or 0 when nothing was rewritten (*why says why for a module with
// shuffles). s: scratch of SPV_SHLDS_SCRATCH * bound (w[3]) words. shared_max: the device's maxComputeSharedMemorySize. bar: the form, SPV_SHLDS_CONTROL or SPV_SHLDS_MEMORY. *nsites, when given:
// the shuffles rewritten. Needs cap >= n + SPV_SHLDS_EXTRA + SPV_SHLDS_SITE * spv_shlds_count(w, n)
static size_t spv_shlds(const uint32_t *w, size_t n, uint32_t shared_max, int bar, uint32_t *s, uint32_t *o, size_t cap, int *nsites, int *why) {
    if (nsites) *nsites = 0;
    if (why) *why = 0;
    int sh = spv_shlds_count(w, n);
    if (!sh) return 0;
    uint32_t bound = w[3];
    for (size_t i = 0; i < (size_t)SPV_SHLDS_SCRATCH * bound; i++) s[i] = 0;
    uint32_t wgs = 0, ep = 0, nep = 0, cs = 0, lx = 0, ly = 0, lz = 0, tu = 0, wgsize = 0, last_cap = 0, last_ann = 0, first_fn = 0, has_gnu = 0, wgbad = 0;
    // SubgroupId (40), SubgroupSize (36), SubgroupLocalInvocationId (41), LocalInvocationIndex (29): the decorated ids, then the usable variables. The control form
    // addresses its rows by the first two, the memory form by the last (want: the ones the form loads)
    uint32_t bi[4] = {0, 0, 0, 0}, biv[4] = {0, 0, 0, 0};
    static const uint32_t BI[4] = {40, 36, 41, 29};
    const int want[4] = {bar != SPV_SHLDS_MEMORY, bar != SPV_SHLDS_MEMORY, 1, bar == SPV_SHLDS_MEMORY};
    int sized = 0;
    for (size_t i = 5; i < n; ) {   // the ids' definitions, the entry point, the sections' places
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (op == 17) { last_cap = (uint32_t)(i + len); if (x[1] == 61) has_gnu = 1; }   // OpCapability (GroupNonUniform)
        else if (op == 15) { nep++; ep = (uint32_t)i; cs = x[1] == 5; }   // OpEntryPoint GLCompute
        else if (op == 16 && len == 6 && x[2] == 17) { lx = x[3]; ly = x[4]; lz = x[5]; sized = 1; }   // OpExecutionMode LocalSize
        else if (op == 16 && x[2] == 38) sized = -1;   // LocalSizeId: not taken
        else if (op == 71 || op == 72 || op == 73 || op == 74 || op == 75 || op == 332 || op == 5632 || op == 5633) {
            last_ann = (uint32_t)(i + len);
            if (op == 71 && len >= 4 && x[2] == 11) {
                if (x[3] == 25) wgs = x[1];   // a WorkgroupSize built-in overrides LocalSize
                for (int b = 0; b < 4; b++) if (x[3] == BI[b]) bi[b] = x[1];
            }
        } else if (op == 54) { if (!first_fn) first_fn = (uint32_t)i; }   // OpFunction
        if (len >= 3 && !first_fn && ((op >= 19 && op <= 39) && x[1] < bound)) s[x[1]] = (uint32_t)i;   // a type's id is operand 1
        else if (len >= 3 && !first_fn && ((op >= 41 && op <= 52) || op == 59) && x[2] < bound) s[x[2]] = (uint32_t)i;   // a constant's or variable's: operand 2
        if (op == 21 && len == 4 && x[2] == 32 && x[3] == 0 && !tu) tu = x[1];
        i += len;
    }
    if (nep != 1 || !cs || !first_fn) { if (why) *why = SPV_SHLDS_NOT_CS; return 0; }
    if (wgs) {   // the size from the built-in's constant (glslc writes one beside LocalSize); a specialization constant is not taken
        const uint32_t *c = wgs < bound && s[wgs] ? w + s[wgs] : 0; uint32_t v[3] = {0, 0, 0};
        if (!c || (c[0] & 0xffff) != 44 || c[0] >> 16 != 6) { if (why) *why = SPV_SHLDS_NO_SIZE; return 0; }   // OpConstantComposite of three
        for (int q = 0; q < 3; q++) { const uint32_t *e = c[3 + q] < bound && s[c[3 + q]] ? w + s[c[3 + q]] : 0; if (!e || (e[0] & 0xffff) != 43) { if (why) *why = SPV_SHLDS_NO_SIZE; return 0; } v[q] = e[3]; }
        lx = v[0]; ly = v[1]; lz = v[2]; sized = 1;
    }
    if (sized != 1 || !lx || !ly || !lz) { if (why) *why = SPV_SHLDS_NO_SIZE; return 0; }
    for (size_t i = 5; i < first_fn; ) {   // the Workgroup memory the module declares, and the built-ins' variables
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (op == 59 && len >= 4 && x[1] < bound && s[x[1]] && (w[s[x[1]]] & 0xffff) == 32) {   // OpVariable of an OpTypePointer
            const uint32_t *p = w + s[x[1]];
            if (x[3] == 4) { uint32_t b = spv_shlds_size(w, s, bound, p[3], 0); if (b == 0xffffffffu) wgbad = 1; else wgsize += b; }   // Workgroup
            for (int b = 0; b < 4; b++) if (x[2] == bi[b] && want[b]) {
                const uint32_t *t = p[3] < bound && s[p[3]] ? w + s[p[3]] : 0;
                if (x[3] != 1 || !t || (t[0] & 0xffff) != 21 || t[2] != 32) { if (why) *why = SPV_SHLDS_BUILTIN; return 0; }   // Input, a 32-bit int
                if (t[3] != 0) { if (why) *why = SPV_SHLDS_BUILTIN; return 0; }   // a signed one: not taken
                biv[b] = x[2];
            }
        }
        i += len;
    }
    if (wgbad) { if (why) *why = SPV_SHLDS_WGTYPE; return 0; }
    uint64_t inv = (uint64_t)lx * ly * lz, words = (inv + 127u) / 128u * 128u;
    if (words > 0x10000u || wgsize + 4u * words > shared_max) { if (why) *why = SPV_SHLDS_SHARED; return 0; }
    for (int b = 0; b < 4; b++) if (want[b] && bi[b] && !biv[b]) { if (why) *why = SPV_SHLDS_BUILTIN; return 0; }   // decorated but not an Input variable
    if (!last_ann || !last_cap) { if (why) *why = SPV_SHLDS_NOT_CS; return 0; }   // no annotation section for the built-ins' decorations (every translated module has one)
    if (cap < n + SPV_SHLDS_EXTRA + (size_t)SPV_SHLDS_SITE * (size_t)sh || (uint64_t)bound + 16u + (uint64_t)SPV_SHLDS_IDS * (uint64_t)sh > 0x3fffffu) {
        if (why) *why = SPV_SHLDS_ROOM; return 0;
    }
    // The new ids
    uint32_t nb = bound;
    uint32_t new_tu = tu ? 0 : nb++; if (!tu) tu = new_tu;
    uint32_t p_in = nb++, p_wu = nb++, p_wa = nb++, arr = nb++, c_scope = nb++, c_sem = nb++, c_len = nb++, xs = nb++;
    uint32_t nv[4] = {0, 0, 0, 0};
    for (int b = 0; b < 4; b++) if (want[b] && !biv[b]) { nv[b] = nb++; biv[b] = nv[b]; }
    int spv14 = w[1] >= 0x10400;
    size_t k = 0; int done = 0;
    // A run: shuffles of one value in one block with no call between them (Ocarina of Time's match of a warp's lanes by address, 32 shuffles of one value from
    // lanes 0 to 31, eight times in d5d7cbfd0add31f6). Only these exchanges touch the array, so the run's first store is still in every slot at the next shuffle of
    // the value: that one only loads, from the base the first computed, and the trailing barrier before it (no store follows it) is taken out. The same bits.
    // One value: the same id, or (as the translator writes it, a load and a bitcast before each shuffle) loads of one 32-bit scalar Function variable in this
    // block with no store to it since. Only a variable that nothing but OpLoad and OpStore / OpCopyMemory names is followed (no access chain, copy or call can
    // write it unseen): s marks it (FN_VAR) and a value loaded from it (FN_VAL | the variable, through bitcasts and copies), s2 the block of that load, s3 the
    // variable's stores so far and the value's variable's stores at its load
    enum { FN_VAR = 0x40000000u, FN_VAL = 0x80000000u };
    uint32_t *s2 = s + bound, *s3 = s + 2 * (size_t)bound, epoch = 1, run_v = 0, run_var = 0, run_base = 0, run_nb = 0; size_t run_bar = 0; int in_fn = 0;
    for (size_t i = first_fn; i < n; ) {   // the 32-bit scalar Function variables
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (!len) break;
        if (op == 59 && len >= 4 && x[3] == 7 && x[2] < bound && x[1] < bound && s[x[1]] && (w[s[x[1]]] & 0xffff) == 32) {
            const uint32_t *p = w + s[x[1]], *t = p[3] < bound && s[p[3]] ? w + s[p[3]] : 0;
            if (t && ((t[0] & 0xffff) == 21 || (t[0] & 0xffff) == 22) && t[2] == 32) s[x[2]] = FN_VAR;   // OpTypeInt / OpTypeFloat 32
        }
        i += len;
    }
    for (size_t i = first_fn; i < n; ) {   // ... that nothing else names: any other use of one (a literal of the same value too) leaves it out
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (!len) break;
        if (op != 59) for (uint32_t q = 1; q < len; q++) {
            if ((op == 61 && q == 3) || ((op == 62 || op == 63) && q == 1) || (op == 63 && q == 2)) continue;   // OpLoad's pointer, OpStore's and OpCopyMemory's
            if (x[q] < bound && s[x[q]] == FN_VAR) s[x[q]] = 0;
        }
        i += len;
    }
    for (size_t q = 0; q < 5; q++) o[k++] = w[q];
    for (size_t i = 5; i < n; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffff; const uint32_t *x = w + i;
        if (op == 54) in_fn = 1; else if (op == 56) in_fn = 0;   // OpFunction, OpFunctionEnd
        if (op == 248 || op == 57 || op == 54 || op == 56) { run_v = run_var = 0; epoch++; }   // OpLabel, OpFunctionCall, OpFunction, OpFunctionEnd: a run ends
        if (in_fn) {
            if ((op == 62 || op == 63) && len >= 3 && x[1] < bound && s[x[1]] == FN_VAR) { s3[x[1]]++; if (x[1] == run_var) run_v = run_var = 0; }   // OpStore, OpCopyMemory into it
            else if (op == 61 && len >= 4 && x[2] < bound && x[3] < bound && s[x[3]] == FN_VAR) { s[x[2]] = FN_VAL | x[3]; s2[x[2]] = epoch; s3[x[2]] = s3[x[3]]; }   // OpLoad
            else if ((op == 124 || op == 83) && len == 4 && x[2] < bound && x[3] < bound && (s[x[3]] & FN_VAL)) { s[x[2]] = s[x[3]]; s2[x[2]] = s2[x[3]]; s3[x[2]] = s3[x[3]]; }   // OpBitcast, OpCopyObject
        }
        if (i == first_fn) {   // the declarations, before the first function: every type they use is declared above or here
            if (new_tu) { o[k++] = 4u << 16 | 21; o[k++] = new_tu; o[k++] = 32; o[k++] = 0; }   // OpTypeInt 32 0
            o[k++] = 4u << 16 | 43; o[k++] = tu; o[k++] = c_scope; o[k++] = 3;   // OpConstant %uint 3 (Subgroup)
            o[k++] = 4u << 16 | 43; o[k++] = tu; o[k++] = c_sem; o[k++] = 0x108;   // AcquireRelease | WorkgroupMemory
            o[k++] = 4u << 16 | 43; o[k++] = tu; o[k++] = c_len; o[k++] = (uint32_t)words;
            o[k++] = 4u << 16 | 28; o[k++] = arr; o[k++] = tu; o[k++] = c_len;   // OpTypeArray %uint %len
            o[k++] = 4u << 16 | 32; o[k++] = p_wa; o[k++] = 4; o[k++] = arr;   // OpTypePointer Workgroup %arr
            o[k++] = 4u << 16 | 32; o[k++] = p_wu; o[k++] = 4; o[k++] = tu;   // OpTypePointer Workgroup %uint
            o[k++] = 4u << 16 | 32; o[k++] = p_in; o[k++] = 1; o[k++] = tu;   // OpTypePointer Input %uint
            o[k++] = 4u << 16 | 59; o[k++] = p_wa; o[k++] = xs; o[k++] = 4;   // OpVariable %p_wa Workgroup
            for (int b = 0; b < 4; b++) if (nv[b]) { o[k++] = 4u << 16 | 59; o[k++] = p_in; o[k++] = nv[b]; o[k++] = 1; }   // OpVariable %p_in Input
        }
        if (i == ep) {   // the entry point with the added variables in its interface
            uint32_t add = (uint32_t)(nv[0] != 0) + (nv[1] != 0) + (nv[2] != 0) + (nv[3] != 0) + (uint32_t)spv14;
            o[k++] = (len + add) << 16 | 15;
            for (uint32_t q = 1; q < len; q++) o[k++] = x[q];
            for (int b = 0; b < 4; b++) if (nv[b]) o[k++] = nv[b];
            if (spv14) o[k++] = xs;
            i += len; continue;
        }
        if (op == 345 && len == 6) {   // OpGroupNonUniformShuffle %type %r %scope %value %index
            const uint32_t *t = x[1] < bound && s[x[1]] ? w + s[x[1]] : 0, *sc = x[3] < bound && s[x[3]] ? w + s[x[3]] : 0;
            int ok = t && ((t[0] & 0xffff) == 21 || (t[0] & 0xffff) == 22) && t[2] == 32 && sc && (sc[0] & 0xffff) == 43 && sc[3] == 3;
            uint32_t var = x[4] < bound && (s[x[4]] & FN_VAL) && s2[x[4]] == epoch && s3[x[4]] == s3[s[x[4]] & 0x3fffffu] ? s[x[4]] & 0x3fffffu : 0;   // its variable's value now
            if (ok && run_v && (run_v == x[4] || (var && var == run_var))) {   // the run's next shuffle: its load alone, from the slot the run's first store filled
                uint32_t src = nb++, qq = nb++, r = nb++;
                for (size_t q = run_bar; q + run_nb < k; q++) o[q] = o[q + run_nb];   // the trailing barrier before taken out (what came after it moves back)
                k -= run_nb;
                o[k++] = 5u << 16 | 128; o[k++] = tu; o[k++] = src; o[k++] = run_base; o[k++] = x[5];   // OpIAdd the index
                o[k++] = 5u << 16 | 65; o[k++] = p_wu; o[k++] = qq; o[k++] = xs; o[k++] = src;
                o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = r; o[k++] = qq;   // OpLoad
                o[k++] = 4u << 16 | (x[1] == tu ? 83u : 124u); o[k++] = x[1]; o[k++] = x[2]; o[k++] = r;
                run_bar = k; run_nb = bar == SPV_SHLDS_MEMORY ? 3 : 4;
                if (bar == SPV_SHLDS_MEMORY) { o[k++] = 3u << 16 | 225; o[k++] = c_scope; o[k++] = c_sem; }   // the run's trailing barrier, for now
                else { o[k++] = 4u << 16 | 224; o[k++] = c_scope; o[k++] = c_scope; o[k++] = c_sem; }
                done++;
                i += len; continue;
            }
            if (ok) {
                uint32_t g = nb++, z = nb++, base = nb++, l = nb++, slot = nb++, p = nb++, v = x[1] == tu ? x[4] : nb++, src = nb++, qq = nb++, r = nb++;
                run_v = x[4]; run_var = var; run_base = base;
                if (bar == SPV_SHLDS_MEMORY) {   // slot = LocalInvocationIndex, the row's base = it - the lane
                    o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = slot; o[k++] = biv[3];   // OpLoad LocalInvocationIndex
                    o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = l; o[k++] = biv[2];   // OpLoad SubgroupLocalInvocationId
                    o[k++] = 5u << 16 | 130; o[k++] = tu; o[k++] = base; o[k++] = slot; o[k++] = l;   // OpISub
                } else {   // row = SubgroupId * SubgroupSize, slot = row + the lane
                    o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = g; o[k++] = biv[0];   // OpLoad SubgroupId
                    o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = z; o[k++] = biv[1];   // OpLoad SubgroupSize
                    o[k++] = 5u << 16 | 132; o[k++] = tu; o[k++] = base; o[k++] = g; o[k++] = z;   // OpIMul
                    o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = l; o[k++] = biv[2];   // OpLoad SubgroupLocalInvocationId
                    o[k++] = 5u << 16 | 128; o[k++] = tu; o[k++] = slot; o[k++] = base; o[k++] = l;   // OpIAdd
                }
                o[k++] = 5u << 16 | 65; o[k++] = p_wu; o[k++] = p; o[k++] = xs; o[k++] = slot;   // OpAccessChain
                if (x[1] != tu) { o[k++] = 4u << 16 | 124; o[k++] = tu; o[k++] = v; o[k++] = x[4]; }   // OpBitcast %uint
                o[k++] = 3u << 16 | 62; o[k++] = p; o[k++] = v;   // OpStore
                if (bar == SPV_SHLDS_MEMORY) { o[k++] = 3u << 16 | 225; o[k++] = c_scope; o[k++] = c_sem; }   // OpMemoryBarrier
                else { o[k++] = 4u << 16 | 224; o[k++] = c_scope; o[k++] = c_scope; o[k++] = c_sem; }   // OpControlBarrier
                o[k++] = 5u << 16 | 128; o[k++] = tu; o[k++] = src; o[k++] = base; o[k++] = x[5];   // OpIAdd the index
                o[k++] = 5u << 16 | 65; o[k++] = p_wu; o[k++] = qq; o[k++] = xs; o[k++] = src;
                o[k++] = 4u << 16 | 61; o[k++] = tu; o[k++] = r; o[k++] = qq;   // OpLoad
                o[k++] = 4u << 16 | (x[1] == tu ? 83u : 124u); o[k++] = x[1]; o[k++] = x[2]; o[k++] = r;   // OpCopyObject / OpBitcast into the shuffle's result
                run_bar = k; run_nb = bar == SPV_SHLDS_MEMORY ? 3 : 4;
                if (bar == SPV_SHLDS_MEMORY) { o[k++] = 3u << 16 | 225; o[k++] = c_scope; o[k++] = c_sem; }   // the trailing barrier
                else { o[k++] = 4u << 16 | 224; o[k++] = c_scope; o[k++] = c_scope; o[k++] = c_sem; }
                done++;
                i += len; continue;
            }
        }
        for (uint32_t q = 0; q < len; q++) o[k++] = x[q];
        i += len;
        if (i == last_cap && !has_gnu) { o[k++] = 2u << 16 | 17; o[k++] = 61; }   // OpCapability GroupNonUniform (SubgroupId and SubgroupSize need it)
        if (i == last_ann) for (int b = 0; b < 4; b++) if (nv[b]) { o[k++] = 4u << 16 | 71; o[k++] = nv[b]; o[k++] = 11; o[k++] = BI[b]; }   // OpDecorate BuiltIn
    }
    if (!done) return 0;
    o[3] = nb;
    if (nsites) *nsites = done;
    return k;
}
