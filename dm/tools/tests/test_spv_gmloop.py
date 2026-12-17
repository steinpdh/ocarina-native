"""dm/android/spv_gmloop.h (the translator's raw global memory helpers search the pool table in 13 steps written out one after another; the rewrite makes each search one loop
of that step), built for the PC and run on modules assembled with the NDK's spirv-as (test_spv_gmcache's helper), after spv_gmpage.h and spv_gmcache.h as the host runs them
(gfx_vk_lmod.inc lm_code); spirv-val checks each result. The loop must choose the entry the steps chose: a small interpreter runs both forms' search on a table. Skipped
without the NDK. With DM_SPV_DIR=<a folder of modules as the host makes them (DM_VK_MOD_DUMP)>, also run over every module there: each rewritten one must pass spirv-val."""
import ctypes
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_spv_readonly import NDK, HOST, EXE, REPO   # noqa: E402
from test_spv_gmcache import helper, words, ops, ENV   # noqa: E402

FORM, ROOM = 1, 2   # spv_gmloop.h's reasons
STEPS = 13


def search(entries, hi, lo, step0=4096):   # the search: the last entry whose start is at or below the address (entries: [(start hi, start lo)], index 0 the table's floor)
    idx, st = 0, step0
    while st:
        c = idx + st
        if c < len(entries):
            sh, sl = entries[c]
            if sh < hi or (sh == hi and sl <= lo): idx = c
        st >>= 1
    return idx


@unittest.skipIf(NDK is None, 'no Android NDK')
class SpvGmLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp())
        tools = NDK / 'shader-tools' / HOST; cls.spv_as, cls.spv_val = tools / f'spirv-as{EXE}', tools / f'spirv-val{EXE}'
        cls.spv_dis = tools / f'spirv-dis{EXE}'
        cls.bin = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        src = cls.tmp / 't.c'
        export = '__declspec(dllexport)' if os.name == 'nt' else '__attribute__((visibility("default")))'
        src.write_text(f'#include "spv_gmcache.h"\n#include "spv_gmpage.h"\n#include "spv_gmloop.h"\n'
                       f'{export} size_t page(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int *why) {{ return spv_gmpage(w, n, sc, o, cap, why); }}\n'
                       f'{export} size_t cache(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int *why) {{ return spv_gmcache(w, n, sc, o, cap, why); }}\n'
                       f'{export} int wanted(const uint32_t *w, size_t n) {{ return spv_gmcache_wanted(w, n); }}\n'
                       f'{export} size_t loop(const uint32_t *w, size_t n, uint32_t *sc, uint32_t *o, size_t cap, int *nl, int *why) {{ return spv_gmloop(w, n, sc, o, cap, nl, why); }}\n')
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
        for f in (cls.lib.page, cls.lib.cache):
            f.restype = ctypes.c_size_t; f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        cls.lib.loop.restype = ctypes.c_size_t
        cls.lib.loop.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def asm(self, text, name, env='vulkan1.1'):
        (self.tmp / f'{name}.spvasm').write_text(text)
        subprocess.run([self.spv_as, '--target-env', env, self.tmp / f'{name}.spvasm', '-o', self.tmp / f'{name}.spv'], check=True)
        return (self.tmp / f'{name}.spv').read_bytes()

    def valid(self, data, name, env='vulkan1.1'):
        (self.tmp / f'{name}.out.spv').write_bytes(data)
        r = subprocess.run([self.spv_val, '--target-env', env, self.tmp / f'{name}.out.spv'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def step(self, fn, data):   # spv_gmpage.h / spv_gmcache.h → the module (as it was when they leave it)
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); cap = 2 * n + 4096; o = (ctypes.c_uint32 * cap)()
        sc = (ctypes.c_uint32 * (4 * words(data)[3]))(); why = ctypes.c_int(-1)
        k = fn(w, n, sc, o, cap, ctypes.byref(why))
        return bytes(o)[:4 * k] if k else data

    def run_on(self, data, cap=None):   # → (the rewritten module or None, searches made loops, why)
        n = len(data) // 4; w = (ctypes.c_uint32 * n).from_buffer_copy(data); cap = cap or 2 * n + 4096; o = (ctypes.c_uint32 * cap)()
        sc = (ctypes.c_uint32 * (5 * words(data)[3]))(); nl, why = ctypes.c_int(-1), ctypes.c_int(-1)
        k = self.lib.loop(w, n, sc, o, cap, ctypes.byref(nl), ctypes.byref(why))
        return (bytes(o)[:4 * k] if k else None), nl.value, why.value

    def host(self, data):   # as lm_code: the page map, the cached entry, then the loop
        return self.step(self.lib.cache, self.step(self.lib.page, data))

    def check(self, data, name, env='vulkan1.1'):
        made = self.host(data); self.assertNotEqual(made, data)
        out, nl, why = self.run_on(made); self.assertIsNotNone(out, why); assert out is not None
        self.assertEqual(nl, 1)
        self.valid(out, name, env)
        o, oi = ops(out), ops(made)
        tab = next(x[0] for op, x in oi if op == 71 and x[1] == 33 and x[2] == 4)   # the variable at binding 4
        chains = lambda m: {x[1] for op, x in m if op == 65 and x[2] == tab}
        loads = lambda m: len([x for op, x in m if op == 61 and x[2] in chains(m)])
        self.assertEqual(loads(o), loads(oi) - 2 * STEPS + 2)   # the steps' 26 table reads: two, in the loop
        merges = [x for op, x in o if op == 246]; self.assertEqual(len(merges), 1); self.assertEqual(merges[0][2], 2)   # one loop, DontUnroll
        self.assertEqual(len([1 for op, x in o if op == 169]), len([1 for op, x in oi if op == 169]) - STEPS + 1)
        self.assertLess(len(out), len(made))
        self.assertEqual(self.run_on(out)[0], None)   # a second pass finds nothing
        return out

    def test_translator_form(self):
        self.check(self.asm(helper(), 'cs'), 'cs')

    def test_ssa_form_too(self):   # the values not through locals
        self.check(self.asm(helper(debug=False), 'ssa'), 'ssa')

    def test_spirv_14(self):
        self.check(self.asm(helper().replace('"main" %lid', '"main" %lid %o %tab %lastw'), 'cs14', 'vulkan1.1spv1.4'), 'cs14', 'vulkan1.1spv1.4')

    def test_alone_too(self):   # without the page map and the cached entry before it
        data = self.asm(helper(), 'alone'); out, nl, why = self.run_on(data); self.assertIsNotNone(out, why); assert out is not None
        self.assertEqual(nl, 1); self.valid(out, 'alone')

    def test_other_steps_left(self):   # a search of 12 steps (from 2048) is not the translator's: left as it is
        out, nl, why = self.run_on(self.host(self.asm(helper(search_steps=12), 'other'))); self.assertIsNone(out); self.assertEqual((nl, why), (0, 0))

    def test_other_word_left(self):   # a step that reads word 2 for the start's high word: left
        text = helper(); line = next(t for t in text.splitlines() if t.startswith('%sh5i = OpIAdd'))
        text = text.replace(line, line[:-len(' %u1')] + ' %u2')
        out, nl, why = self.run_on(self.host(self.asm(text, 'word'))); self.assertIsNone(out)

    def test_local_read_past_left(self):   # a step's local read after the search: the block cannot go
        text = helper(); line = next(t for t in text.splitlines() if t.startswith('OpStore %l') and t.endswith(' %ce0'))
        text = text.replace('OpStore %lastw %selv', f'%peek = OpLoad %uint {line.split()[1]}\nOpStore %lastw %peek', 1)
        out, nl, why = self.run_on(self.host(self.asm(text, 'past'))); self.assertIsNone(out)

    def test_parameter_written_left(self):   # the helper writes its address: reading it again would not be the steps' address
        text = helper().replace('%found = OpLabel\n', '%found = OpLabel\nOpStore %hp0 %u0\n', 1)
        out, nl, why = self.run_on(self.host(self.asm(text, 'pw'))); self.assertIsNone(out)

    def test_room(self):
        data = self.host(self.asm(helper(), 'room')); out, nl, why = self.run_on(data, cap=len(data) // 4 + 8); self.assertIsNone(out); self.assertEqual(why, ROOM)

    def test_same_entry(self):   # the loop's order of steps and reads is the steps': the same entry for any table and address
        rnd = random.Random(7)
        for _ in range(300):
            n = rnd.choice([1, 2, 3, 17, 300, 4097, 8191, 8192])
            starts = sorted({(rnd.randrange(4), rnd.randrange(1 << 32)) for _ in range(n)})
            entries = [(0, 0)] + starts
            hi, lo = rnd.randrange(5), rnd.randrange(1 << 32)
            unrolled = 0
            for k in range(STEPS):
                c = unrolled + (4096 >> k)
                if c < len(entries) and (entries[c][0] < hi or (entries[c][0] == hi and entries[c][1] <= lo)): unrolled = c
            self.assertEqual(search(entries, hi, lo), unrolled)

    @unittest.skipUnless(os.environ.get('DM_SPV_DIR'), 'DM_SPV_DIR (a folder of modules as the host makes them) not set')
    def test_game_modules(self):   # every module of the folder: rewritten (or left), valid
        d = Path(os.environ['DM_SPV_DIR']); n = done = loops = 0; left = {}; bad = []; before = after = 0
        for p in sorted(d.glob('*.spv')):
            data = p.read_bytes()
            if len(data) < 20: continue
            n += 1; out, nl, why = self.run_on(data)
            if out is None: left[why] = left.get(why, 0) + 1; continue
            done += 1; loops += nl; before += len(data); after += len(out); env = ENV.get(words(data)[1], 'vulkan1.1')
            (self.tmp / 'g.spv').write_bytes(out)
            r = subprocess.run([self.spv_val, '--target-env', env, self.tmp / 'g.spv'], capture_output=True, text=True)
            if r.returncode: bad.append(f'{p.name}: {(r.stdout + r.stderr).strip()[:300]}')
        print(f'\n{n} modules in {d}: {done} rewritten ({loops} searches, {before // 4} words → {after // 4}), left {left}, invalid {len(bad)}')
        self.assertFalse(bad, '\n'.join(bad[:10]))


if __name__ == '__main__':
    unittest.main()
