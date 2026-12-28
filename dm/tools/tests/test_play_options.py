"""The in-game menu's and the launcher's later choices, driven on the PC: the game's own sharpening (dm/android/gfx_vk_upsq.inc up_sharp_at: where an upscaler network's module
reads its strength, on modules made here), the controller's face buttons (front_android.c DM_PAD_ABXY: by position, by label, a map of its own; GameMenu.java's side of it),
and the upscalers' lists, which four files keep in one order. The C parts are cut out of their files and built with the system's compiler; skipped without one."""
import ctypes
import itertools
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from test_android_cli import JDK

REPO = Path(__file__).resolve().parents[3]
AND = REPO / 'dm/android'
JAVA = AND / 'java/org/nxnative/android'
CC = ['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else [shutil.which('clang') or shutil.which('cc') or '']
read = lambda p: p.read_text(encoding='utf-8')


def cut(text, a, b):   # from the line a starts to before b
    i = text.index(a); return text[i:text.index(b, i)]


def build(cls, src):
    tmp = Path(tempfile.mkdtemp()); cls.addClassCleanup(shutil.rmtree, tmp); (tmp / 't.c').write_text(src)
    r = subprocess.run([*CC, '-O1', '-Wall', '-Wno-unused-function', '-Wno-parentheses', '-Wno-misleading-indentation', '-shared', '-fPIC', str(tmp / 't.c'), '-o', str(tmp / 't.so')], capture_output=True, text=True)
    if r.returncode: raise AssertionError(r.stderr)
    return ctypes.CDLL(str(tmp / 't.so'))


F = lambda x: struct.unpack('<I', struct.pack('<f', x))[0]


def module(binding=5, member=0, row=7, comp=0, factors=(-0.125, 0.5), swap=False, load=True):
    """A SPIR-V module (as far as up_sharp_at reads one) that multiplies component comp of row `row` of a constant buffer by each factor."""
    op = lambda code, *a: [(len(a) + 1) << 16 | code, *a]
    var, u, f = 1, {}, {}; w = op(71, var, 33, binding); n = 10
    for v in sorted({member, row, comp}): u[v] = n; w += op(43, 2, n, v); n += 1
    for v in factors: f[v] = n; w += op(43, 3, n, F(v)); n += 1
    w += op(59, 4, var, 2)
    for v in factors:
        w += op(65, 5, n, var, u[member], u[row], u[comp])
        if load: w += op(61, 3, n + 1, n)
        a, b = (f[v], n + 1) if swap else (n + 1, f[v]); w += op(133, 3, n + 2, a, b); n += 3
    return [0x07230203, 0x10300, 0, n, 0, *w]


@unittest.skipIf(os.name == 'nt' or not CC[-1], 'a C compiler needed')
class Sharpening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        push = re.search(r'#define DMSH_PUSH_SIZE\s+(\w+)', read(REPO / 'dm/gfx/nvn/dmsh_abi.h'))[1]
        cls.push = int(push, 0)
        cls.c = build(cls, '#include <stdint.h>\n#include <stdlib.h>\n#define DMSH_PUSH_SIZE %s\n%s\nuint32_t t(const uint32_t *w, long n, uint32_t b) { return up_sharp_at(w, (size_t)n, b); }\n'
                      % (push, cut(read(AND / 'gfx_vk_upsq.inc'), 'static uint32_t up_sharp_at(', 'static void up_sharp_find(')))
        cls.c.t.restype = ctypes.c_uint32

    def at(self, w, b=5, n=None): return self.c.t((ctypes.c_uint32 * len(w))(*w), ctypes.c_long(len(w) if n is None else n), b)

    def test_found(self):
        self.assertEqual(self.at(module()), 0x70)
        self.assertEqual(self.at(module(swap=True)), 0x70)   # the factor first
        self.assertEqual(self.at(module(factors=(0.5, -0.125))), 0x70)
        self.assertEqual(self.at(module(row=3, comp=2)), 0x38)

    def test_left_alone(self):
        self.assertEqual(self.at(module(), b=4), 0)   # another buffer's binding
        for f in ((-0.125,), (0.5,), (-0.25, 0.5), (-0.125, 1.0)): self.assertEqual(self.at(module(factors=f)), 0, f)
        self.assertEqual(self.at(module(member=1)), 0)
        self.assertEqual(self.at(module(load=False)), 0)
        self.assertEqual(self.at(module(row=self.push // 16)), 0)   # past the push constants

    def test_broken_modules(self):
        w = module(); self.assertEqual(self.at([0] + w[1:]), 0); self.assertEqual(self.at(w, n=4), 0)
        for n in range(5, len(w)): self.assertIn(self.at(w, n=n), (0, 0x70))
        self.assertEqual(self.at(w[:5] + [0] + w[5:]), 0)   # an instruction of no length
        self.assertEqual(self.at(w[:3] + [2] + w[4:]), 0)   # ids past the bound


@unittest.skipIf(os.name == 'nt' or not CC[-1], 'a C compiler needed')
class FaceButtons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = read(AND / 'front_android.c')
        cls.c = build(cls, '''#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static int g_red; static void say(const char *f, ...) { g_red += !strncmp(f, "[RED]", 5); }
#define LOG(...) say(__VA_ARGS__)
enum { AKEYCODE_BUTTON_A = 96, AKEYCODE_BUTTON_B, AKEYCODE_BUTTON_C, AKEYCODE_BUTTON_X, AKEYCODE_BUTTON_Y }; enum { DM_BTN_A = 1, DM_BTN_B = 2, DM_BTN_X = 4, DM_BTN_Y = 8 };
%s
int t_parse(const char *e) { return abxy_parse(e); }
const char *t_name(int v) { static char o[5]; return abxy_name(v, o); }
int t_live(int v) { return abxy_live(v); }
void t_env(const char *e) { if (e) setenv("DM_PAD_ABXY", e, 1); else unsetenv("DM_PAD_ABXY"); atomic_store(&g_abxy, -1); g_red = 0; }
int t_red(void) { return g_red; }
int t_key(int k) { return (int)face_button(k); }
''' % cut(t, 'enum { ABXY_POSITION', 'static uint64_t key_button(int32_t code) {\n'))
        cls.c.t_name.restype = ctypes.c_char_p

    def keys(self): return ''.join({1: 'A', 2: 'B', 4: 'X', 8: 'Y'}[self.c.t_key(k)] for k in (96, 97, 99, 100))

    def test_presets(self):
        for e, k in ((None, 'BAYX'), (b'', 'BAYX'), (b'position', 'BAYX'), (b'label', 'ABXY'), (b'BAXY', 'BAXY'), (b'ABYX', 'ABYX')):
            self.c.t_env(e); self.assertEqual(self.keys(), k, e); self.assertEqual(self.c.t_red(), 0)
        self.assertEqual(self.c.t_key(98), 0)

    def test_every_map(self):   # as written, read, set live and written again
        for p in itertools.permutations('ABXY'):
            m = ''.join(p); v = self.c.t_parse(m.encode()); self.assertGreaterEqual(v, 256)
            self.assertEqual(self.c.t_name(v).decode(), m); self.c.t_env(None); self.assertEqual(self.c.t_live(v), v); self.assertEqual(self.keys(), m)

    def test_refused(self):
        for e in (b'AAXY', b'ABX', b'ABXYA', b'abxy', b'ABXZ', b'custom'):
            self.assertEqual(self.c.t_parse(e), -1, e); self.c.t_env(e); self.assertEqual(self.keys(), 'BAYX'); self.assertEqual(self.c.t_red(), 1)
        self.c.t_env(b'label')
        for v in (2, 255, 256, 256 + 0xff, 512 + 0xe4, 1 << 20): self.assertEqual(self.c.t_live(v), 1, v)   # not a mapping: what was stays


class Lists(unittest.TestCase):
    def test_upscalers(self):   # the host's numbers are the menu's places
        names = lambda text, at: re.findall(r'"([^"]*)"', re.search(at + r'\s*=\s*(?:new String\[\] )?\{([^}]*)\}', text)[1])
        ups = names(read(AND / 'gfx_vk_upsq.inc'), r'k_up_name\[UP_N\]')
        self.assertEqual(ups, ['game', 'bicubic', 'sgsr', 'fsr', 'scaleforce', 'bilinear'])
        self.assertEqual(names(read(AND / 'front_android.c'), r'k_upscalers\[\]'), ups)
        self.assertEqual(names(read(JAVA / 'LiveSettings.java'), r'\bUPS'), ups)
        menu = read(JAVA / 'GameMenu.java'); shown = names(menu, r'\bUPS_NAME')
        self.assertEqual(len(shown), len(ups) - 1); self.assertEqual(len(names(menu, r'\bUPS_NOTE')), len(shown))   # bilinear is a check's alone
        row = re.search(r'"DM_VK_UPSCALER", .*?s\.values = new String\[\] \{([^}]*)\}; s\.labels = new String\[\] \{([^}]*)\}', read(JAVA / 'Launcher.java'), re.S)
        self.assertEqual(re.findall(r'"([^"]*)"', row[1]), ups[:-1]); self.assertEqual(re.findall(r'"([^"]*)"', row[2]), shown)
        self.assertIn('up_scaleforce.comp', read(AND / 'CMakeLists.txt'))

    def test_live_keys(self):   # what the menu writes (panel.txt) is a setting of the launcher's, and a setting the game takes as it runs is one the menu writes
        t = read(AND / 'front_android.c'); wrote = set(re.findall(r'(DM_\w+)=', cut(t, 'static void panel_write(', '\n}\n')))
        live = set(re.findall(r'"(DM_\w+)"', re.search(r'LIVE\s*=\s*\{(.*?)\}', read(JAVA / 'LiveSettings.java'), re.S)[1])); take = set(re.findall(r'case "(DM_\w+)"', read(JAVA / 'LiveSettings.java')))
        for k in ('DM_VK_UPSCALER_GAME_SHARP', 'DM_PAD_ABXY', 'DM_VK_UPSCALER'):
            self.assertIn(k, wrote); self.assertIn(k, live); self.assertIn(k, take); self.assertIn('"%s"' % k, read(JAVA / 'Launcher.java'))

    def test_menu_choices_taken(self):   # the launcher under a closed game takes the menu's choices as it comes back, and before a skipped launcher starts the game
        t = read(JAVA / 'Launcher.java'); body = lambda f: t[t.index(f):].split('\n', 1)[0]
        self.assertIn('menuChoices();', body('protected void onResume()'))
        n = body('protected void onNewIntent('); self.assertLess(n.index('menuChoices();'), n.index('skip(i);'))
        self.assertIn('mergePanel(game); choices(); fill();', body('void menuChoices()'))


@unittest.skipUnless(JDK, 'needs a JDK (JAVA_HOME, or javac on PATH)')
class MenuMap(unittest.TestCase):
    def test_java_side(self):   # GameMenu's numbers and swaps are the host's
        t = read(JAVA / 'GameMenu.java'); i = t.index('    static final String FACES'); part = t[i:t.index('\n    }\n', t.index('static String abxySwap(')) + 7]
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'T.java').write_text('public class T {\n' + part + '''
    public static void main(String[] a) {
        String s = ""; for (String v : new String[] {null, "position", "label", "BAXY", "nonsense", "AAXY"}) s += abxy(v) + ":" + abxyMap(abxy(v)) + " ";
        System.out.println(s + abxySwap("ABXY", 2, 'Y') + " " + abxySwap("BAYX", 2, 'X') + " " + abxySwap("ABXY", 0, 'A'));
    }
}''')
            subprocess.run([JDK[0], '-d', d, str(Path(d, 'T.java'))], check=True, capture_output=True, timeout=120)
            out = subprocess.run([JDK[1], '-cp', d, 'T'], check=True, capture_output=True, text=True, timeout=60).stdout.split()
        n = 256 | sum('ABXY'.index(c) << 2 * i for i, c in enumerate('BAXY'))
        self.assertEqual(out, ['0:BAYX', '0:BAYX', '1:ABXY', '%d:BAXY' % n, '0:BAYX', '0:BAYX', 'ABYX', 'BAXY', 'ABXY'])


if __name__ == '__main__':
    unittest.main()
