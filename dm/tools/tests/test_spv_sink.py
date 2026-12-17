"""dm/android/spv_sink.h (a task / mesh kernel's raw global memory loads moved down to where their values are needed, so the kernel does not spill), built for the PC
and run on a module assembled with the NDK's spirv-as; spirv-val checks each result. Skipped without the NDK.
With DM_SPV_DIR=<a game's packed spv folder>, also run over every task / mesh compute form there (<key>.cs.spv): each result must pass spirv-val and hold the same
instructions."""
import ctypes
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spv_readonly import NDK, HOST, EXE, REPO   # noqa: E402

FORM, NONE = 1, 2   # spv_sink.h's reasons

# A compute shader in the translator's form: every value through a local; a load helper (two address words in, a word out, its loaded word also in a private array);
# main's first block holds six runs (the stores of a helper's address words, the call, the copies of its results), each followed by unrelated work and then the
# instruction that stops it. Their names say where each must end: run1 before its first use, run2 before a barrier, run3 before a store to the output buffer, run4
# before a store to a local it reads, run6 nowhere (its call's result is used directly afterwards), run5 at the block's end (its result is read in the next block)
HEAD = '''OpCapability Shader
OpCapability Int64
OpCapability PhysicalStorageBufferAddresses
OpExtension "SPV_KHR_physical_storage_buffer"
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main "main" %gid %tab %out %ret %last
OpExecutionMode %main LocalSize 64 1 1
OpName %main "main"
OpName %la "la"
OpName %o1 "o1"
OpName %call1 "call1"
OpName %call2 "call2"
OpName %call3 "call3"
OpName %call4 "call4"
OpName %call5 "call5"
OpName %call6 "call6"
OpName %use1 "use1"
OpName %use6 "use6"
OpName %fill1 "fill1"
OpName %fill2 "fill2"
OpName %fill3 "fill3"
OpName %fill4 "fill4"
OpName %fill5 "fill5"
OpName %fill6 "fill6"
OpName %use5 "use5"
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %rta ArrayStride 4
OpMemberDecorate %Tab 0 Offset 0
OpDecorate %Tab Block
OpDecorate %tab DescriptorSet 0
OpDecorate %tab Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%fnv = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%ulong = OpTypeInt 64 0
%v2uint = OpTypeVector %uint 2
%v3uint = OpTypeVector %uint 3
%i0 = OpConstant %int 0
%i1 = OpConstant %int 1
%i5 = OpConstant %int 5
%u0 = OpConstant %uint 0
%u2 = OpConstant %uint 2
%u3 = OpConstant %uint 3
%u4 = OpConstant %uint 4
%u264 = OpConstant %uint 264
%pfi = OpTypePointer Function %int
%hfn = OpTypeFunction %int %pfi %pfi
%ppsb = OpTypePointer PhysicalStorageBuffer %uint
%arr3 = OpTypeArray %uint %u3
%pparr = OpTypePointer Private %arr3
%ppu = OpTypePointer Private %uint
%ret = OpVariable %pparr Private
%last = OpVariable %ppu Private
%rta = OpTypeRuntimeArray %uint
%Tab = OpTypeStruct %rta
%ptab = OpTypePointer StorageBuffer %Tab
%psu = OpTypePointer StorageBuffer %uint
%tab = OpVariable %ptab StorageBuffer
%out = OpVariable %ptab StorageBuffer
%pin = OpTypePointer Input %v3uint
%gid = OpVariable %pin Input
%h = OpFunction %int None %hfn
%p0 = OpFunctionParameter %pfi
%p1 = OpFunctionParameter %pfi
%hl = OpLabel
%a0 = OpLoad %int %p0
%a1 = OpLoad %int %p1
%tp = OpAccessChain %psu %tab %i0 %u4
%d = OpLoad %uint %tp
OpStore %last %d
%lo = OpBitcast %uint %a0
%lo2 = OpIAdd %uint %lo %d
%hi = OpBitcast %uint %a1
%v2 = OpCompositeConstruct %v2uint %lo2 %hi
%u64 = OpBitcast %ulong %v2
%ptr = OpConvertUToPtr %ppsb %u64
%x = OpLoad %uint %ptr Aligned 4
%r0 = OpAccessChain %ppu %ret %i0
OpStore %r0 %x
%rv = OpBitcast %int %x
OpReturnValue %rv
OpFunctionEnd
'''


def run(k):   # run k: the loads and stores of its address words, the call, the store of its result, the copy of its private word
    return f'''%q{k} = OpLoad %int %la
OpStore %pa{k} %q{k}
OpStore %pb{k} %i0
%call{k} = OpFunctionCall %int %h %pa{k} %pb{k}
OpStore %res{k} %call{k}
%e{k} = OpAccessChain %ppu %ret %i0
%f{k} = OpLoad %uint %e{k}
OpStore %cp{k} %f{k}
'''


def fill(k):   # work that touches none of run k's locals
    return f'''%fill{k} = OpIAdd %int %gi %i5
OpStore %other{k} %fill{k}
%g{k} = OpLoad %int %other{k}
%gg{k} = OpIMul %int %g{k} %g{k}
OpStore %other{k} %gg{k}
'''


def main_fn():
    vars_ = ''.join(f'%{n}{k} = OpVariable %pfi Function\n' for k in range(1, 7) for n in ('pa', 'pb', 'res', 'other')) + \
            ''.join(f'%cp{k} = OpVariable %pfu Function\n' for k in range(1, 7)) + '%la = OpVariable %pfi Function\n'
    b = '%main = OpFunction %void None %fnv\n%ml = OpLabel\n' + vars_
    b += '%g = OpLoad %v3uint %gid\n%gx = OpCompositeExtract %uint %g 0\n%gi = OpBitcast %int %gx\nOpStore %la %gi\n'
    b += run(1) + fill(1) + '%use1 = OpLoad %int %res1\n%o1 = OpAccessChain %psu %out %i0 %u0\n%w1 = OpBitcast %uint %use1\n'
    b += run(2) + fill(2) + 'OpControlBarrier %u2 %u2 %u264\n%use2 = OpLoad %int %res2\n'
    b += run(3) + fill(3) + 'OpStore %o1 %w1\n%use3 = OpLoad %int %res3\n'
    b += run(4) + fill(4) + 'OpStore %la %use3\n%use4 = OpLoad %int %res4\n'
    b += run(6).replace('OpStore %res6 %call6\n', '') + fill(6) + '%use6 = OpIAdd %int %call6 %i1\nOpStore %res6 %use6\n'
    b += run(5) + fill(5)
    b += 'OpBranch %next\n%next = OpLabel\n%use5 = OpLoad %int %res5\n%o5 = OpAccessChain %psu %out %i0 %u4\n%w5 = OpBitcast %uint %use5\nOpStore %o5 %w5\nOpReturn\nOpFunctionEnd\n'
    return b


def module():
    return HEAD.replace('%pfi = OpTypePointer Function %int\n', '%pfi = OpTypePointer Function %int\n%pfu = OpTypePointer Function %uint\n') + main_fn()


def ops(data):   # [(opcode, words)] of a module
    w = struct.unpack(f'<{len(data) // 4}I', data); i, out = 5, []
    while i < len(w): n = w[i] >> 16; out.append((w[i] & 0xffff, w[i:i + n])); i += n
    return out


@unittest.skipIf(NDK is None, 'no Android NDK')
class SpvSink(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST; cls.spv_as, cls.spv_val, cls.spv_dis = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}', tools / f'spirv-dis{EXE}'
        cls.bin = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        src = cls.tmp / 't.c'
        export = '__declspec(dllexport)' if os.name == 'nt' else '__attribute__((visibility("default")))'
        src.write_text(f'#include "spv_sink.h"\n'
                       f'{export} size_t sink(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int weigh, int *moved, int *kept, int *why) {{ return spv_sink(w, n, sc, o, cap, weigh, moved, kept, why); }}\n'
                       f'{export} size_t scratch(uint32_t bound, size_t n) {{ return SPV_SINK_SCRATCH(bound, n); }}\n')
        env = dict(os.environ, MSYS_NO_PATHCONV='1')
        if os.name == 'nt':   # no C library: a DLL linked by lld alone
            subprocess.run([cls.bin / 'clang.exe', '--target=x86_64-pc-windows-msvc', '-ffreestanding', '-nostdlib', '-O1', '-Wall', '-Werror', '-I', REPO / 'dm/android', '-c', src,
                            '-o', cls.tmp / 't.obj'], check=True)
            subprocess.run([cls.bin / 'ld.lld.exe', '-flavor', 'link', '-dll', '-noentry', f'-out:{cls.tmp / "t.dll"}', str(cls.tmp / 't.obj')], check=True, env=env)
            cls.lib = ctypes.CDLL(str(cls.tmp / 't.dll'))
        else:   # the system's clang, as test_spv_limits.py explains
            cc = ['xcrun', 'clang'] if sys.platform == 'darwin' else [shutil.which('clang') or cls.bin / 'clang']
            subprocess.run([*cc, '-shared', '-fPIC', '-O1', '-Wall', '-Wextra', '-Werror', '-I', REPO / 'dm/android', src, '-o', cls.tmp / 't.so'], check=True)
            cls.lib = ctypes.CDLL(str(cls.tmp / 't.so'))
        cls.lib.sink.restype = ctypes.c_size_t
        cls.lib.sink.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cls.lib.scratch.restype = ctypes.c_size_t; cls.lib.scratch.argtypes = [ctypes.c_uint32, ctypes.c_size_t]

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def asm(self, text, name):
        (self.tmp / f'{name}.spvasm').write_text(text)
        subprocess.run([self.spv_as, '--target-env', 'vulkan1.3', self.tmp / f'{name}.spvasm', '-o', self.tmp / f'{name}.spv'], check=True)
        return (self.tmp / f'{name}.spv').read_bytes()

    def valid(self, data, name):
        (self.tmp / f'{name}.out.spv').write_bytes(data)
        r = subprocess.run([self.spv_val, '--target-env', 'vulkan1.3', self.tmp / f'{name}.out.spv'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def dis(self, data, name):   # main's instructions as spirv-dis writes them, one a line
        (self.tmp / f'{name}.d.spv').write_bytes(data)
        t = subprocess.run([self.spv_dis, '--no-header', self.tmp / f'{name}.d.spv'], capture_output=True, text=True, check=True).stdout
        lines = [l.strip() for l in t.splitlines()]
        return lines[next(i for i, l in enumerate(lines) if l.startswith('%main = OpFunction')):]

    def run_on(self, data, weigh=1):   # → (the rewritten module or None, runs moved, why); self.kept: the runs the weighing left
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); o = (ctypes.c_uint32 * n)()
        bound = struct.unpack_from('<I', data, 12)[0]; sc = (ctypes.c_uint32 * self.lib.scratch(bound, n))()
        moved, kept, why = ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_int(-1)
        k = self.lib.sink(w, n, sc, o, n, weigh, ctypes.byref(moved), ctypes.byref(kept), ctypes.byref(why))
        self.kept = kept.value
        return (bytes(o)[:4 * k] if k else None), moved.value, why.value

    def test_runs_stop_where_they_must(self):
        data = self.asm(module(), 'cs'); self.valid(data, 'in')
        out, moved, why = self.run_on(data)
        self.assertIsNotNone(out, why); assert out is not None
        self.assertEqual((moved, self.kept), (5, 0))   # run6's call result is used outside the run: it stays
        self.valid(out, 'cs')
        self.assertEqual(sorted(map(tuple, (x for _, x in ops(out)))), sorted(map(tuple, (x for _, x in ops(data)))))   # the same instructions, only reordered
        d = self.dis(out, 'cs'); at = lambda s: next(i for i, l in enumerate(d) if l.startswith(s))
        # each moved run sits right after the work it passed, and its copies right after its call
        self.assertLess(at('%fill1 = '), at('%call1 = ')); self.assertEqual(at('%use1 = '), at('%call1 = ') + 5)
        self.assertLess(at('%fill2 = '), at('%call2 = ')); self.assertEqual(at('OpControlBarrier'), at('%call2 = ') + 5)
        self.assertLess(at('%fill3 = '), at('%call3 = ')); self.assertTrue(d[at('%call3 = ') + 5].startswith('OpStore %o1'))
        self.assertLess(at('%fill4 = '), at('%call4 = ')); self.assertTrue(d[at('%call4 = ') + 5].startswith('OpStore %la'))
        self.assertLess(at('%fill5 = '), at('%call5 = ')); self.assertTrue(d[at('%call5 = ') + 5].startswith('OpBranch '))
        self.assertLess(at('%call6 = '), at('%fill6 = '))   # left in place
        # the loads and stores of a run's address words came with it
        for k in range(1, 6): self.assertTrue(d[at(f'%call{k} = ') - 3].endswith('OpLoad %int %la'), d[at(f'%call{k} = ') - 3])
        again, moved2, why2 = self.run_on(out)
        self.assertIsNone(again); self.assertEqual((moved2, why2), (0, NONE))   # a second pass finds nothing to move

    def test_weighing(self):   # run1 as a one-word load from two words worked out just before it and used only by it: moved, it would end two values and leave one
        text = module().replace('%q1 = OpLoad %int %la\nOpStore %pa1 %q1\nOpStore %pb1 %i0\n', '%a1x = OpIAdd %int %gi %i1\n%b1x = OpIAdd %int %gi %i5\nOpStore %pa1 %a1x\nOpStore %pb1 %b1x\n')
        text = text.replace('OpStore %res1 %call1\n%e1 = OpAccessChain %ppu %ret %i0\n%f1 = OpLoad %uint %e1\nOpStore %cp1 %f1\n', 'OpStore %res1 %call1\n')
        data = self.asm(text, 'weigh'); self.valid(data, 'weigh_in')
        out, moved, why = self.run_on(data)
        self.assertIsNotNone(out, why); assert out is not None
        self.assertEqual((moved, self.kept), (4, 1)); self.valid(out, 'weigh')
        d = self.dis(out, 'weigh'); at = lambda s: next(i for i, l in enumerate(d) if l.startswith(s))
        self.assertLess(at('%call1 = '), at('%fill1 = '))   # left in place
        self.assertLess(at('%fill2 = '), at('%call2 = '))
        out0, moved0, _ = self.run_on(data, weigh=0)   # unweighed, it moves too
        self.assertEqual((moved0, self.kept), (5, 0)); assert out0 is not None
        d0 = self.dis(out0, 'weigh0'); self.assertLess(next(i for i, l in enumerate(d0) if l.startswith('%fill1 = ')), next(i for i, l in enumerate(d0) if l.startswith('%call1 = ')))

    def test_no_helper_no_change(self):   # a module without a load helper of this form: nothing moves
        text = module().replace('%ptr = OpConvertUToPtr %ppsb %u64\n%x = OpLoad %uint %ptr Aligned 4\n', '%x = OpLoad %uint %tp\n')
        data = self.asm(text, 'nohelper')
        out, moved, why = self.run_on(data)
        self.assertIsNone(out); self.assertEqual((moved, why), (0, NONE))

    def test_helper_that_stores_to_memory(self):   # a helper that writes the output buffer is no load helper: its calls stay
        text = module().replace('OpStore %r0 %x\n', 'OpStore %r0 %x\n%ob = OpAccessChain %psu %out %i0 %u2\nOpStore %ob %x\n')
        out, moved, why = self.run_on(self.asm(text, 'storing'))
        self.assertIsNone(out); self.assertEqual((moved, why), (0, NONE))

    def test_not_a_module(self):
        out, moved, why = self.run_on(b'\x00' * 40)
        self.assertIsNone(out); self.assertEqual(why, FORM)

    @unittest.skipUnless(os.environ.get('DM_SPV_DIR'), 'DM_SPV_DIR not set')
    def test_game_modules(self):   # every task / mesh compute form of a packed spv folder
        files = sorted(Path(os.environ['DM_SPV_DIR']).glob('*.cs.spv')); self.assertTrue(files)
        changed = moved_all = 0
        for i, f in enumerate(files):
            data = f.read_bytes(); out, moved, why = self.run_on(data)
            if out is None: self.assertIn(why, (NONE,), f.name); continue
            changed += 1; moved_all += moved
            self.assertEqual(sorted(map(tuple, (x for _, x in ops(out)))), sorted(map(tuple, (x for _, x in ops(data)))), f.name)
            self.valid(out, f'g{i}')
        print(f'{len(files)} task / mesh compute forms, {changed} changed, {moved_all} runs moved')


if __name__ == '__main__':
    unittest.main()
