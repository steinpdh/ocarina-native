"""The Snapdragon 8 Gen 2's own host (dm/android/gen2/host.patch) and what keeps it apart from the other phones': the patch applies to this checkout and leaves the frame
pacing as it is; nothing of it is in the checkout's own host; the loader, the launcher and the activity ask for the chip before anything of it; the APK holds both hosts, each
with its own profile. The patched tree's own tests run in the patched copy (dm/android/gen2/README.md)."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_android_cli import ba   # noqa: E402

JAVA = REPO / 'dm/android/java/org/nxnative/android'
PATCH = REPO / 'dm/android/gen2/host.patch'
PACING = ['ul_tick', 'fstep_tick', 'ul_clock_scale']


def body(src, name):   # the C function name, from its definition's line to the closing brace in the first column
    m = re.search(rf'^static [^;\n]*\b{name}\([^;\n]*\) \{{', src, re.M); assert m, name
    return src[m.start():src.index('\n}', m.start())] if '\n' in src[m.start():] else src[m.start():]


@unittest.skipUnless(shutil.which('git'), 'needs git')
class Patch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp()); cls.addClassCleanup(shutil.rmtree, cls.tmp); cls.tree = ba.gen2_tree(cls.tmp / 'gen2_src', cls.tmp / 'logs', dict(os.environ))
        cls.files = re.findall(r'^diff --git a/(\S+) b/', PATCH.read_text(encoding='utf-8'), re.M)

    def test_it_applies_and_changes_what_it_names(self):
        self.assertGreater(len(self.files), 20)
        for f in self.files: self.assertNotEqual((self.tree / f).read_bytes(), (REPO / f).read_bytes() if (REPO / f).is_file() else b'', f)

    def test_the_frame_pacing_is_the_checkouts(self):
        a, b = ((r / 'dm/gfx/nvn/hle_nvn.c').read_text(encoding='utf-8') for r in (REPO, self.tree))
        for f in PACING: self.assertEqual(body(a, f), body(b, f), f)
        changed = [ln for ln in PATCH.read_text(encoding='utf-8').split('diff --git a/dm/gfx/nvn/hle_nvn.c')[1].split('diff --git')[0].splitlines() if re.match(r'[-+](?![-+])', ln)]
        self.assertEqual([ln for ln in changed if ln[1:].strip() and not ln[1:].lstrip().startswith('//')],
                         [ln for ln in changed if 'mtl_prog_prefetch(o);' in ln])   # one call's condition, nothing else

    def test_it_leaves_the_shared_parts_alone(self):   # the launcher, the loader and the packing tools are every phone's: their 8 Gen 2 parts ask for the chip instead
        for f in self.files:
            self.assertFalse(f.startswith(('dm/android/java', 'dm/android/loader.c', 'dm/android/ondevice', 'dm/android/npu/', 'scripts/')) or f.endswith('phone_pack.py'), f)

    def test_the_checkout_has_none_of_it(self):
        self.assertNotIn('kalama', (REPO / 'dm/games/0400486024DEC000/android_defaults.txt').read_text(encoding='utf-8'))
        self.assertIn('DM_SUPPORT@ayn.kalama=experimental', (self.tree / 'dm/games/0400486024DEC000/android_defaults.txt').read_text(encoding='utf-8'))
        for f in ('spv_gmbase.h', 'spv_taboff.h', 'spv_bcptr.h', 'gm_merge_rule.h'): self.assertFalse((REPO / 'dm/android' / f).exists(), f)


class Gates(unittest.TestCase):
    def test_the_loader_asks_first(self):
        s = (REPO / 'dm/android/loader.c').read_text(encoding='utf-8')
        self.assertLess(s.index('if (gen2())'), s.index('"libdmhost8g2_%s.so"')); self.assertIn('!strcmp(p, "kalama")', s)

    def test_the_activity_and_the_launcher_ask_first(self):
        g = (JAVA / 'GameActivity.java').read_text(encoding='utf-8')
        self.assertIn('static final boolean GEN2 = LauncherNpu.kalama();', g)
        for ln in g.splitlines():
            if ('RamOnline.' in ln or 'KeepTop.' in ln) and not ln.lstrip().startswith('//'): self.assertIn('if (GEN2)', ln)
        ln, = [x for x in (JAVA / 'Launcher.java').read_text(encoding='utf-8').splitlines() if 'installBuiltIn()' in x]
        self.assertIn('if (LauncherNpu.kalama())', ln)
        for f in JAVA.glob('*.java'):   # nobody else calls them
            if f.name not in ('GameActivity.java', 'RamOnline.java', 'KeepTop.java'): self.assertNotRegex(f.read_text(encoding='utf-8'), r'(RamOnline|KeepTop)\.\w+\(', f.name)

    def test_each_host_is_packed_with_its_own_profile(self):
        b = (REPO / 'dm/android/tools/build_apk.py').read_text(encoding='utf-8')
        self.assertIn("f'assets/profile{kind}/{gid.upper()}.txt'", b)
        self.assertEqual('libdmhost8g2_0400486024DEC000.so'[len('libdmhost'):-3].split('_', 1), ['8g2', '0400486024DEC000'])
        self.assertIn('"profile8g2/"', (JAVA / 'Launcher.java').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
