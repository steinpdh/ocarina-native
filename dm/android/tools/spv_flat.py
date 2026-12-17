# Predicated moves made branchless: an `if (p) { x = y; }` whose arm is one block of variable loads, variable stores and arithmetic becomes the same instructions run
# unconditionally, each store keeping the variable's old value when p is false (OpSelect). The translator writes each predicated Maxwell instruction (@P0 MOV R1, R2) so,
# as an OpSelectionMerge with an arm of its own, and keeps every register in a Function variable: Ocarina of Time's model mesh shaders (Model.Nin_Ounce_NVN2.bfsha)
# are 9,641 such selections and 19,401 blocks around 430 multiplies, 3.4 MB of SPIR-V in compute form, and Qualcomm's compiler (Adreno 830, driver 0.800.72) refused
# 976d6a27ba1e8925 and e9db800a4acc9aec after 25 s (VK_ERROR_UNKNOWN) and took 3 to 10 s for the others of the pack. spirv-opt's way there (--ssa-rewrite, --if-conversion)
# turns the variables into SSA values with phis, and that form was refused within 2 s, the pack's kernels that compile as made too; this keeps the variables.
# An arm qualifies when it is the only block of its side (it branches straight to the merge, which has no OpPhi and no other predecessor) and holds only:
#   loads and stores of Function / Private variables, or of their elements by constant indices (no trap, no other invocation sees them), of a scalar or vector type;
#   arithmetic, comparisons, logic, conversions, bit operations, composites (PURE: none of them traps or has a side effect)
# An if with two such arms takes both: the true arm's stores keep the old values when p is false, so the false arm reads what it would have read, and its own stores keep
# the true arm's when p is true. Applied to the compute forms of task and mesh shaders (spv_android.post_one), which spirv-opt leaves as they are (OPT_STAGES), where it
# takes out at least FLAT_MIN selections
import collections
import struct

OP_TYPEBOOL, OP_TYPEINT, OP_TYPEFLOAT, OP_TYPEVECTOR, OP_TYPEPOINTER = 20, 21, 22, 23, 32
OP_FUNCTION, OP_FUNCTIONEND, OP_VARIABLE, OP_LOAD, OP_STORE, OP_ACCESSCHAIN, OP_INBOUNDSACCESSCHAIN = 54, 56, 59, 61, 62, 65, 66
OP_PHI, OP_SELECTIONMERGE, OP_LABEL, OP_BRANCH, OP_BRANCHCONDITIONAL, OP_SWITCH, OP_SELECT = 245, 247, 248, 249, 250, 251, 169
SC_PRIVATE, SC_FUNCTION = 6, 7
MA_VOLATILE = 1
# A kernel made of predicated moves is flattened, not every kernel: on the Odin 3 (vkc, the modules as the host makes them) the six of Ocarina of Time's 520 kernels it
# takes 3,906 to 8,790 selections out of went from refused (976d6a27ba1e8925, e9db800a4acc9aec) or 10 s (1a0ac6f99265b586 and three more) to 2.7-3.2 s alone, while of the others (at most
# 708 taken out, most under 100) two foliage kernels that compiled as made in 8 s were refused flattened (626fbf48041cb82b with 26 taken out, 7eef23eeb0784836 with 68)
FLAT_MIN = 1000
CONSTANT_OPS = range(41, 47)   # OpConstantTrue .. OpConstantNull (the specialization constants are not constant indices here)
PURE = {77, 79, 80, 81, 82, 83,   # VectorExtractDynamic, VectorShuffle, CompositeConstruct, CompositeExtract, CompositeInsert, CopyObject
        109, 110, 111, 112, 113, 114, 115, 116, 124,   # conversions, Bitcast
        126, 127, 128, 129, 130, 131, 132, 133, 142, 143, 148, 149, 150, 151, 152,   # SNegate, FNegate, IAdd .. FMul, VectorTimesScalar, MatrixTimes*, Dot
        156, 157, 164, 165, 166, 167, 168, 169,   # IsNan, IsInf, LogicalEqual .. LogicalNot, Select
        *range(170, 192),   # IEqual .. FUnordGreaterThanEqual
        194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205}   # shifts, bitwise, BitFieldInsert / Extract, BitReverse, BitCount


def flatten(data):
    """A module's bytes → (its bytes with the qualifying predicated moves branchless, the selections taken out)"""
    w = list(struct.unpack('<%dI' % (len(data) // 4), data))
    hdr, ins, i = w[:5], [], 5
    while i < len(w):
        n = w[i] >> 16; ins.append([w[i] & 0xffff] + w[i + 1:i + n]); i += n
    scalar = {x[1] for x in ins if x[0] in (OP_TYPEBOOL, OP_TYPEINT, OP_TYPEFLOAT)}
    value_t = scalar | {x[1] for x in ins if x[0] == OP_TYPEVECTOR and x[2] in scalar}
    pointee = {x[1]: x[3] for x in ins if x[0] == OP_TYPEPOINTER}
    consts = {x[2] for x in ins if x[0] in CONSTANT_OPS}
    var_t = {x[2]: x[1] for x in ins if x[0] == OP_VARIABLE and x[3] in (SC_PRIVATE, SC_FUNCTION)}   # a variable → its pointer type
    ptr_t = dict(var_t)
    for x in ins:   # elements by constant indices
        if x[0] in (OP_ACCESSCHAIN, OP_INBOUNDSACCESSCHAIN) and x[3] in var_t and all(q in consts for q in x[4:]): ptr_t[x[2]] = x[1]
    ok_ptr = {p for p, t in ptr_t.items() if pointee.get(t) in value_t}
    bound = hdr[3]; out = []; flat = 0; i = 0
    while i < len(ins):
        if ins[i][0] != OP_FUNCTION: out.append(ins[i]); i += 1; continue
        j = i
        while ins[j][0] != OP_FUNCTIONEND: j += 1
        fn = ins[i:j + 1]; i = j + 1
        k = next(n for n, x in enumerate(fn) if x[0] == OP_LABEL)
        blocks = []
        for x in fn[k:-1]:
            if x[0] == OP_LABEL: blocks.append([x])
            else: blocks[-1].append(x)
        by = {b[0][1]: b for b in blocks}
        preds = collections.Counter()
        for b in blocks:
            t = b[-1]
            if t[0] == OP_BRANCH: preds[t[1]] += 1
            elif t[0] == OP_BRANCHCONDITIONAL: preds[t[2]] += 1; preds[t[3]] += 1
            elif t[0] == OP_SWITCH: preds.update([t[2]] + t[4::2])

        def simple(lab, merge):
            b = by.get(lab)
            if b is None or preds[lab] != 1 or b[-1][0] != OP_BRANCH or b[-1][1] != merge: return False
            for x in b[1:-1]:
                if x[0] == OP_LOAD: good = x[3] in ok_ptr and not (len(x) > 4 and x[4] & MA_VOLATILE)
                elif x[0] == OP_STORE: good = x[1] in ok_ptr and not (len(x) > 3 and x[3] & MA_VOLATILE)
                elif x[0] in (OP_ACCESSCHAIN, OP_INBOUNDSACCESSCHAIN): good = x[2] in ok_ptr
                else: good = x[0] in PURE
                if not good: return False
            return True

        def arm(lab, cond, taken):
            nonlocal bound
            res = []
            for x in by[lab][1:-1]:
                if x[0] != OP_STORE: res.append(x); continue
                t = pointee[ptr_t[x[1]]]; old, sel = bound, bound + 1; bound += 2
                res += [[OP_LOAD, t, old, x[1]], [OP_SELECT, t, sel, cond, x[2], old] if taken else [OP_SELECT, t, sel, cond, old, x[2]], [OP_STORE, x[1], sel] + x[3:]]
            return res

        gone = set(); kept = []
        for b in blocks:
            if b[0][1] in gone: continue
            cur = list(b)
            while len(cur) >= 3 and cur[-2][0] == OP_SELECTIONMERGE and cur[-1][0] == OP_BRANCHCONDITIONAL:
                m, c, t, f = cur[-2][1], cur[-1][1], cur[-1][2], cur[-1][3]
                if m not in by or preds[m] != 2 or any(x[0] == OP_PHI for x in by[m]): break
                if f == m and t != m and simple(t, m): arms = [(t, True)]
                elif t == m and f != m and simple(f, m): arms = [(f, False)]
                elif m not in (t, f) and t != f and simple(t, m) and simple(f, m): arms = [(t, True), (f, False)]   # (preds[m] 2: the arms are its only predecessors)
                else: break
                cur = cur[:-2] + [x for a, tk in arms for x in arm(a, c, tk)] + by[m][1:]
                gone.update(a for a, _ in arms); gone.add(m); flat += 1
            kept.append(cur)
        out += fn[:k] + [x for b in kept for x in b] + [fn[-1]]
    if not flat: return data, 0
    hdr = list(hdr); hdr[3] = bound
    o = list(hdr)
    for x in out: o.append((len(x) << 16) | x[0]); o.extend(x[1:])
    return struct.pack('<%dI' % len(o), *o), flat
