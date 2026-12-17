"""dm/android/tools/spv_flat.py (predicated moves made branchless) on a module shaped as the translator writes them: registers in Function variables, each predicated
move an OpSelectionMerge with an arm of its own. The result must pass spirv-val, take out only the selections whose arms qualify, and compute what the module did: both
are run by a small interpreter for every predicate pair. Skipped without spirv-as / spirv-val."""
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spv_mesh import SPV_AS, SPV_VAL, sa   # noqa: E402  # pyright: ignore[reportMissingImports]
import spv_flat   # noqa: E402  # pyright: ignore[reportMissingImports]

# buf[0], buf[1]: the predicates p, q; buf[2..4]: a, b, c; out: buf[8..11] = a, b, c, l[1]
#   if (p) { a = b; l[1] = l[1] + 7; }            one arm, an element by a constant index: branchless
#   if (q) { c = b = a + 1; } else { c = b; a = c * 3; }   two arms, the false one reading what the true one writes: branchless
#   if (p) { c = buf[5]; }                        a buffer load: stays
#   if (p) { l[a & 3] = c; }                      an element by a dynamic index: stays
MOD = '''OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %rt ArrayStride 4
OpMemberDecorate %sb 0 Offset 0
OpDecorate %sb BufferBlock
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u = OpTypeInt 32 0
%rt = OpTypeRuntimeArray %u
%sb = OpTypeStruct %rt
%psb = OpTypePointer Uniform %sb
%pu = OpTypePointer Uniform %u
%buf = OpVariable %psb Uniform
%fu = OpTypePointer Function %u
%fb = OpTypePointer Function %bool
%c0 = OpConstant %u 0
%c1 = OpConstant %u 1
%c2 = OpConstant %u 2
%c3 = OpConstant %u 3
%c4 = OpConstant %u 4
%c5 = OpConstant %u 5
%c7 = OpConstant %u 7
%c8 = OpConstant %u 8
%c9 = OpConstant %u 9
%c10 = OpConstant %u 10
%c11 = OpConstant %u 11
%arr = OpTypeArray %u %c4
%farr = OpTypePointer Function %arr
%main = OpFunction %void None %fn
%e = OpLabel
%a = OpVariable %fu Function
%b = OpVariable %fu Function
%c = OpVariable %fu Function
%l = OpVariable %farr Function
%pv = OpVariable %fb Function
%qv = OpVariable %fb Function
%i0 = OpAccessChain %pu %buf %c0 %c0
%v0 = OpLoad %u %i0
%p0 = OpINotEqual %bool %v0 %c0
OpStore %pv %p0
%i1 = OpAccessChain %pu %buf %c0 %c1
%v1 = OpLoad %u %i1
%q0 = OpINotEqual %bool %v1 %c0
OpStore %qv %q0
%i2 = OpAccessChain %pu %buf %c0 %c2
%v2 = OpLoad %u %i2
OpStore %a %v2
%i3 = OpAccessChain %pu %buf %c0 %c3
%v3 = OpLoad %u %i3
OpStore %b %v3
%i4 = OpAccessChain %pu %buf %c0 %c4
%v4 = OpLoad %u %i4
OpStore %c %v4
%l0 = OpAccessChain %fu %l %c0
OpStore %l0 %v2
%l1 = OpAccessChain %fu %l %c1
OpStore %l1 %v3
%p = OpLoad %bool %pv
OpSelectionMerge %m1 None
OpBranchConditional %p %t1 %m1
%t1 = OpLabel
%x = OpLoad %u %b
OpStore %a %x
%e1 = OpAccessChain %fu %l %c1
%y = OpLoad %u %e1
%z = OpIAdd %u %y %c7
OpStore %e1 %z
OpBranch %m1
%m1 = OpLabel
%q = OpLoad %bool %qv
OpSelectionMerge %m2 None
OpBranchConditional %q %t2 %f2
%t2 = OpLabel
%a1 = OpLoad %u %a
%s = OpIAdd %u %a1 %c1
OpStore %c %s
OpStore %b %s
OpBranch %m2
%f2 = OpLabel
%b1 = OpLoad %u %b
OpStore %c %b1
%cc = OpLoad %u %c
%d = OpIMul %u %cc %c3
OpStore %a %d
OpBranch %m2
%m2 = OpLabel
%p2 = OpLoad %bool %pv
OpSelectionMerge %m3 None
OpBranchConditional %p2 %t3 %m3
%t3 = OpLabel
%g = OpAccessChain %pu %buf %c0 %c5
%h = OpLoad %u %g
OpStore %c %h
OpBranch %m3
%m3 = OpLabel
OpSelectionMerge %m4 None
OpBranchConditional %p2 %t4 %m4
%t4 = OpLabel
%ai = OpLoad %u %a
%ix = OpBitwiseAnd %u %ai %c3
%e2 = OpAccessChain %fu %l %ix
%cv = OpLoad %u %c
OpStore %e2 %cv
OpBranch %m4
%m4 = OpLabel
%o8 = OpAccessChain %pu %buf %c0 %c8
%ra = OpLoad %u %a
OpStore %o8 %ra
%o9 = OpAccessChain %pu %buf %c0 %c9
%rb = OpLoad %u %b
OpStore %o9 %rb
%o10 = OpAccessChain %pu %buf %c0 %c10
%rc = OpLoad %u %c
OpStore %o10 %rc
%o11 = OpAccessChain %pu %buf %c0 %c11
%rl = OpLoad %u %l1
OpStore %o11 %rl
OpReturn
OpFunctionEnd
'''

OP_CONSTANT, OP_VARIABLE, OP_LOAD, OP_STORE, OP_ACCESSCHAIN, OP_IADD, OP_IMUL, OP_SELECT, OP_INOTEQUAL, OP_BITWISEAND = 43, 59, 61, 62, 65, 128, 132, 169, 171, 199
OP_FUNCTION, OP_LABEL, OP_BRANCH, OP_BRANCHCONDITIONAL, OP_RETURN, OP_SELECTIONMERGE = 54, 248, 249, 250, 253, 247


def run(data, buf):
    """The module's one function interpreted over buf (the storage buffer, a list of uints): the instructions MOD uses"""
    ins = sa.parse(data)[1]
    val = {x[2]: x[3] for x in ins if x[0] == OP_CONSTANT}
    bufvar = next(x[2] for x in ins if x[0] == OP_VARIABLE and x[3] == 2)
    f = next(i for i, x in enumerate(ins) if x[0] == OP_FUNCTION)
    labels = {x[1]: i for i, x in enumerate(ins) if x[0] == OP_LABEL}
    mem = {}; i = f + 2; steps = 0
    while True:
        x = ins[i]; op = x[0]; i += 1; steps += 1
        assert steps < 10000
        if op == OP_VARIABLE: val[x[2]] = ('var', x[2], None)
        elif op == OP_ACCESSCHAIN:
            val[x[2]] = ('buf', val[x[5]]) if x[3] == bufvar else ('var', val[x[3]][1], val[x[4]])
        elif op == OP_LOAD:
            ptr = val[x[3]]; val[x[2]] = buf[ptr[1]] if ptr[0] == 'buf' else mem.get(ptr[1:], 0)
        elif op == OP_STORE:
            ptr = val[x[1]]
            if ptr[0] == 'buf': buf[ptr[1]] = val[x[2]]
            else: mem[ptr[1:]] = val[x[2]]
        elif op == OP_IADD: val[x[2]] = (val[x[3]] + val[x[4]]) & 0xffffffff
        elif op == OP_IMUL: val[x[2]] = (val[x[3]] * val[x[4]]) & 0xffffffff
        elif op == OP_BITWISEAND: val[x[2]] = val[x[3]] & val[x[4]]
        elif op == OP_INOTEQUAL: val[x[2]] = val[x[3]] != val[x[4]]
        elif op == OP_SELECT: val[x[2]] = val[x[4]] if val[x[3]] else val[x[5]]
        elif op == OP_SELECTIONMERGE or op == OP_LABEL: pass
        elif op == OP_BRANCH: i = labels[x[1]] + 1
        elif op == OP_BRANCHCONDITIONAL: i = labels[x[2] if val[x[1]] else x[3]] + 1
        elif op == OP_RETURN: return buf
        else: raise AssertionError(f'opcode {op} not interpreted')


@unittest.skipUnless(SPV_AS and SPV_VAL, 'spirv-as / spirv-val not found (the NDK shader-tools or PATH)')
class SpvFlat(unittest.TestCase):
    def test_the_qualifying_arms_become_selects_and_compute_the_same(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'm.spvasm').write_text(MOD)
            subprocess.run([SPV_AS, '--target-env', 'vulkan1.1', str(Path(d, 'm.spvasm')), '-o', str(Path(d, 'm.spv'))], check=True)
            data = Path(d, 'm.spv').read_bytes()
            out, n = spv_flat.flatten(data)
            Path(d, 'o.spv').write_bytes(out)
            r = subprocess.run([SPV_VAL, '--target-env', 'vulkan1.1', str(Path(d, 'o.spv'))], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(n, 2, 'the one-armed and the two-armed moves; the buffer load and the dynamic index stay')
        ins = sa.parse(out)[1]
        self.assertEqual(sum(x[0] == OP_SELECTIONMERGE for x in ins), 2)
        self.assertEqual(sum(x[0] == OP_SELECT for x in ins), 2 + 4, 'a select a store: a, l[1]; c, b; c, a')
        for p, q in itertools.product((0, 1), repeat=2):
            for a, b, c in ((5, 9, 13), (0, 0xffffffff, 2)):
                buf = [p, q, a, b, c, 77, 0, 0, 0, 0, 0, 0]
                self.assertEqual(run(out, list(buf)), run(data, list(buf)), f'p={p} q={q} a={a} b={b} c={c}')

    def test_a_module_with_nothing_to_flatten_is_returned_as_it_is(self):
        src = MOD.replace('OpStore %a %x\n', 'OpStore %a %x\n%gg = OpAccessChain %pu %buf %c0 %c5\nOpStore %gg %x\n').replace(
            '%cc = OpLoad %u %c\n', '%gq = OpAccessChain %pu %buf %c0 %c5\n%cc = OpLoad %u %gq\n')   # both ifs touch the buffer now
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'm.spvasm').write_text(src)
            subprocess.run([SPV_AS, '--target-env', 'vulkan1.1', str(Path(d, 'm.spvasm')), '-o', str(Path(d, 'm.spv'))], check=True)
            data = Path(d, 'm.spv').read_bytes()
        out, n = spv_flat.flatten(data)
        self.assertEqual(n, 0); self.assertIs(out, data)


if __name__ == '__main__':
    unittest.main()
