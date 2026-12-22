"""The Mac pack (scripts/build_android_from_nsp.py): nx_extract built once, the SDK and adb found, the host library and the APK made from it, adb's errors and a phone
lost on the way, and the game copied to files/games/<title ID>/ with its folders opened to the app (Android 15 kept it out of adb's drwxrws--- folders). And the launcher's
settings (Launcher.java on a JVM) and the host's settings files (front_android.c env_file). No phone, SDK or game files needed (adb is a recording stand-in)."""
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / 'scripts/build_android_from_nsp.py'
spec = importlib.util.spec_from_file_location('build_android_from_nsp', SCRIPT)
assert spec and spec.loader
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
GID = '0400486024DEC000'   # Ocarina of Time, the app's game


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp)
        self.said = []
        for cm in (mock.patch.object(ba.bi, 'PROG', mock.Mock()), mock.patch.object(ba, 'say', self.said.append), mock.patch.object(ba, 'data_dir', lambda: self.tmp / 'data'),
                   mock.patch.dict(ba._keys, clear=True)):
            cm.__enter__(); self.addCleanup(cm.__exit__, None, None, None)


class NxExtract(unittest.TestCase):
    def test_packages_are_read_with_this_scripts_nx_extract(self):   # build_ipa_from_nsp.py's package_reader builds its own: this script's builder takes its place
        with mock.patch.object(ba, 'build_nx_extract', return_value='nx') as built:
            self.assertEqual(ba.bi.build_nx_extract(REPO, Path('work'), Path('logs'), {}), 'nx')
        built.assert_called_once_with(Path('work'), Path('logs'), {})

    def test_nx_extract_is_built_once_and_reused(self):   # a dotnet build per run otherwise, several at once writing the project's obj/
        tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, tmp); builds = []
        name = 'nx_extract'
        def dotnet(cmd, log, env=None, **k):
            builds.append(cmd); out = Path(cmd[cmd.index('-o') + 1]); out.mkdir(parents=True, exist_ok=True); (out / name).write_bytes(b'nx')
        with mock.patch.object(ba, 'data_dir', lambda: tmp / 'data'), mock.patch.object(ba.bi, 'run', dotnet):
            first = ba.build_nx_extract(tmp / 'a', tmp / 'logs', {}); again = ba.bi.build_nx_extract(REPO, tmp / 'b', tmp / 'logs', {})
        self.assertEqual(len(builds), 1); self.assertEqual(first, again); self.assertTrue(first.is_file())
        self.assertTrue(first.parent.name.startswith('nx_extract-') and first.parent.parent == tmp / 'data' / 'tools')
        self.assertEqual(sorted(p.name for p in first.parent.iterdir()), [name])   # the build's output alone, not its obj/
        # obj/ outside the project: a tree it can't write stopped the restore with "Permission denied"
        obj = next(str(c).split('=', 1)[1] for c in builds[0] if str(c).startswith('-p:BaseIntermediateOutputPath='))
        self.assertFalse(Path(obj).resolve().is_relative_to(REPO)); self.assertTrue(obj.endswith(os.sep))


def jdk() -> 'tuple[str, str] | None':   # (javac, java) of JAVA_HOME, else of PATH, when javac runs (a Mac's /usr/bin/javac is there with no JDK behind it); else None
    home = os.environ.get('JAVA_HOME')
    javac, java = (str(Path(home, 'bin', 'javac')), str(Path(home, 'bin', 'java'))) if home else (shutil.which('javac'), shutil.which('java'))
    if not javac or not java: return None
    try: return (javac, java) if subprocess.run([javac, '-version'], capture_output=True, timeout=60).returncode == 0 else None
    except (OSError, subprocess.SubprocessError): return None


JDK = jdk()
ANDROID_JAR = next(iter(sorted(Path(os.environ.get('ANDROID_HOME') or Path.home() / 'Library/Android/sdk').glob('platforms/android-*/android.jar'), reverse=True)), None)


class Launcher(Base):   # the launcher's settings, and the host's settings files they are written to
    def jvm(self, cls, code, *args):   # a class of the app's package compiled with the app's Java and run on a JVM over the SDK's android.jar stubs → its output
        assert JDK is not None and ANDROID_JAR is not None   # (the callers' skip)
        javac, java = JDK; jar = ANDROID_JAR
        src = self.tmp / f'jsrc_{cls}'; out = self.tmp / f'jout_{cls}'; src.mkdir(); out.mkdir()
        (src / f'{cls}.java').write_text('package org.nxnative.android;   // Launcher\'s helpers are package-private\n' + code)
        javas = [str(p) for p in (REPO / 'dm/android/java').rglob('*.java')] + [str(src / f'{cls}.java')]
        subprocess.run([javac, '-source', '8', '-target', '8', '-Xlint:none', '-nowarn', '-bootclasspath', str(jar), '-cp', str(jar), '-d', str(out), *javas], check=True, capture_output=True)
        return subprocess.run([java, '-cp', f'{jar}{os.pathsep}{out}', f'org.nxnative.android.{cls}', *map(str, args)], check=True, capture_output=True, text=True).stdout

    @unittest.skipUnless(JDK and ANDROID_JAR, 'needs a JDK (JAVA_HOME, or javac on PATH) and the Android SDK (ANDROID_HOME, or the Mac\'s default)')
    def test_launcher_lists_3d_sizes_by_what_the_rewrite_takes(self):
        # The launcher's 3D resolution (Launcher.renderScaleMax, renderSizes, rowsOfScale), run on a JVM over Ocarina of Time's android_defaults.txt: every size for a rewrite
        # whose stubs raise the size (RENDER_SCALE 2), only those up to the game's own for one that lowers it (1), the game's own marked Original and the default, each
        # choice its rows, and a choice kept as a scale moved to the same size
        sizes = next(ln.split('=', 1)[1] for ln in (REPO / 'dm/games/0400486024DEC000/android_defaults.txt').read_text(encoding='utf-8').splitlines() if ln.startswith('DM_RENDER_SIZES='))
        out = self.jvm('SizesCheck', r"""public class SizesCheck { public static void main(String[] a) {
    for (String fx : new String[] {"# FPS_STATE_OFF\t0x4ea4000\n# RENDER_SCALE\t2\n# TARGET\tandroid\n", "# RENDER_SCALE\t1\n", "# TARGET\tandroid\n", "# RENDER_SCALE\tx\n"}) {
        int max = Launcher.renderScaleMax(fx.getBytes()); System.out.println("max " + max);
        String[][] s = max >= 1 ? Launcher.renderSizes(a[0], 1080, max) : null; if (s == null) continue;
        for (int i = 0; i < s[0].length; i++) System.out.println(s[0][i] + "|" + s[1][i].replace('×', 'x') + "|" + s[2][i]);
        System.out.println("default " + s[3][0] + ", kept 0.88889: " + Launcher.rowsOfScale(s, "0.88889") + ", 0.75: " + Launcher.rowsOfScale(s, "0.75") + ", 1.0: " + Launcher.rowsOfScale(s, "1.0") + ", x: " + Launcher.rowsOfScale(s, "x"));
    }
    System.out.println(Launcher.renderScaleMax(null) + " " + (Launcher.renderSizes("1440x810", 1080, 2) == null) + " " + (Launcher.renderSizes("1920x1080:1.33333", 1080, 1) == null) + " " + Launcher.renderSizes("1280x720:0.9,960x540:0.6", 720, 1)[3][0]);
} }
""", sizes)
        own = ['810|1440 x 810 (75 %, Original)|1.0', '720|1280 x 720 (67 %)|0.88889', '540|960 x 540 (50 %)|0.66667']   # four sizes since 2026-12-14
        kept = 'default 810, kept 0.88889: 720, 0.75: 540, 1.0: 810, x: 810'
        self.assertEqual(out.split('\n'), ['max 2', '960|1707 x 960 (89 %)|1.18519', *own, kept,
                                           'max 1', *own, kept, 'max 0', 'max 0',
                                           '0 true true 720', ''])   # no fixups table; an entry without its scale; nothing left for a build that only lowers; no game's own marked: the first

    @unittest.skipUnless(JDK and ANDROID_JAR, 'needs a JDK (JAVA_HOME, or javac on PATH) and the Android SDK (ANDROID_HOME, or the Mac\'s default)')
    def test_launcher_lists_dynamic_after_the_sizes(self):
        # The 3D resolution's Dynamic (Launcher.withDynamic over the profile's DM_RENDER_LEVELS): the last choice, value "dynamic", labelled with the levels' range; the sizes
        # before it unchanged; a kept scale never moved to it (rowsOfScale, nearest pass over it); none without two levels or with a level that is not a number
        prof = (REPO / 'dm/games/0400486024DEC000/android_defaults.txt').read_text(encoding='utf-8').splitlines()
        sizes, levels = (next(ln.split('=', 1)[1] for ln in prof if ln.startswith(k + '=')) for k in ('DM_RENDER_SIZES', 'DM_RENDER_LEVELS'))
        out = self.jvm('DynCheck', r"""public class DynCheck { public static void main(String[] a) {
    String[][] s = Launcher.withDynamic(Launcher.renderSizes(a[0], 1080, 2), a[1]);
    for (int i = 0; i < s[0].length; i++) System.out.println(s[0][i] + "|" + s[1][i].replace('×', 'x'));
    System.out.println("default " + s[3][0] + ", range " + s[4][0] + "-" + s[4][1] + ", kept 0.5: " + Launcher.rowsOfScale(s, "0.5") + ", dynamic: " + Launcher.rowsOfScale(s, "dynamic"));
    System.out.println(Launcher.withDynamic(Launcher.renderSizes(a[0], 1080, 2), "810").length + " " + Launcher.withDynamic(Launcher.renderSizes(a[0], 1080, 2), "810,x").length + " " + (Launcher.withDynamic(null, a[1]) == null));
} }
""", sizes, levels)
        self.assertEqual(out.split('\n'), ['960|1707 x 960 (89 %)', '810|1440 x 810 (75 %, Original)', '720|1280 x 720 (67 %)', '540|960 x 540 (50 %)',
                                           'dynamic|Dynamic (480 to 810 rows)', 'default 810, range 810-480, kept 0.5: 540, dynamic: 810', '4 4 true', ''])

    @unittest.skipUnless(JDK and ANDROID_JAR, 'needs a JDK (JAVA_HOME, or javac on PATH) and the Android SDK (ANDROID_HOME, or the Mac\'s default)')
    def test_launcher_lists_the_profiles_languages_without_control_data(self):
        # The Game language row (Launcher.languages): Ocarina of Time's .nup carries no control data, so its profile's DM_LANGUAGES lists them, every code one the
        # launcher knows (none dropped); control data's flags win over the list; neither: no languages, no row
        prof = dict(ln.split('=', 1) for ln in (REPO / 'dm/games/0400486024DEC000/android_defaults.txt').read_text(encoding='utf-8').splitlines()
                    if ln and not ln.startswith('#') and '=' in ln)
        out = self.jvm('LangCheck', r"""public class LangCheck { public static void main(String[] a) {
    StringBuilder b = new StringBuilder(); for (String[] l : Launcher.languages(null, a[0])) b.append(l[0]).append(',');
    byte[] nacp = new byte[0x3030]; nacp[0x302C] = 0x05;   // American English and Japanese
    StringBuilder c = new StringBuilder(); for (String[] l : Launcher.languages(nacp, a[0])) c.append(l[0]).append(',');
    System.out.println(b + " " + c + " " + Launcher.languages(null, null).size() + " " + Launcher.languages(new byte[0x3030], null).size());
} }
""", prof['DM_LANGUAGES'])
        listed = prof['DM_LANGUAGES'].split(',')
        self.assertEqual(len(listed), 15)
        self.assertEqual(out.split('\n'), [f"{','.join(listed)}, en-US,ja, 0 0", ''])

    @unittest.skipUnless(JDK and ANDROID_JAR, 'needs a JDK (JAVA_HOME, or javac on PATH) and the Android SDK (ANDROID_HOME, or the Mac\'s default)')
    def test_launcher_frame_rate_starts_at_the_profiles_rate(self):
        # The Frame rate's default (Launcher.fpsChoices, nearest) from Ocarina of Time's android_defaults.txt DM_FPS_CAP, 30 since 2026-12-16: kept
        # where the screen's refresh lists it; on a 144 Hz screen, which shows 30 unevenly, the nearest rate it lists (24), never Unlocked; every rate where the refresh is
        # not known. The profile also starts Keep the GPU clock up off and Fast CPU cores on (the toggles' values)
        prof = dict(ln.split('=', 1) for ln in (REPO / 'dm/games/0400486024DEC000/android_defaults.txt').read_text(encoding='utf-8').splitlines()
                    if ln and not ln.startswith('#') and '=' in ln)
        self.assertEqual((prof['DM_FPS_CAP'], prof['DM_VK_GPU_FLOOR'], prof['DM_FAST_CORES']), ('30', '0', '1'))
        out = self.jvm('FpsCheck', r"""public class FpsCheck { public static void main(String[] a) {
    for (float hz : new float[] {120, 90, 60, 144, 0}) {
        String[][] fc = Launcher.fpsChoices(hz);
        Launcher.Setting s = new Launcher.Setting("DM_FPS_CAP", "choice", "Game", "Frame rate", null); s.values = fc[0]; s.labels = fc[1];
        System.out.println((int) hz + " " + String.join(",", fc[0]) + " -> " + Launcher.nearest(s, a[0]));
    }
} }
""", prof['DM_FPS_CAP'])
        self.assertEqual(out.split('\n'), ['120 0,60,40,30,24,20 -> 30', '90 0,30 -> 30', '60 0,60,30,20 -> 30', '144 0,24 -> 24', '0 0,60,40,30,24,20 -> 30', ''])

    @unittest.skipUnless(shutil.which('cc'), 'needs a C compiler')
    def test_the_3d_size_is_one_setting_across_the_settings_files(self):
        # front_android.c env_file, compiled from its source and run over the files in the host's order (env.txt overriding, then panel.txt, launcher.txt, the profile's
        # switches as the host was built (env_profile), defaults.txt, each without overriding): DM_RENDER_ROWS and DM_RENDER_SCALE are one setting, so a file read earlier
        # that names either keeps a later file's other out. The loader takes the rows first, and a test run's env.txt DM_RENDER_SCALE would otherwise lose to the
        # launcher.txt of the player's last Play. The build's profile switch wins over defaults.txt's copy from when the game's files were pushed, not over the settings
        src = (REPO / 'dm/android/front_android.c').read_text(encoding='utf-8')
        body = src[src.index('static const char *env_twin('):src.index('static int copy_assets(')]
        self.assertEqual(re.findall(r'^static [^\n(]*?(\w+)\(', body, re.M), ['env_twin', 'env_line', 'env_file', 'env_profile'])
        c = self.tmp / 'envfile.c'; exe = self.tmp / 'envfile'
        c.write_text('#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#define LOG(...) ((void)0)\n#define DM_GAME_ANDROID_DEFAULTS "DM_TEST_SWITCH=new\\nDM_RENDER_SIZES=1440x810:1.0\\n"\n' + body + r"""
int main(int argc, char **argv) {
    (void)argc; env_file(argv[1], "env.txt", 1); env_file(argv[1], "panel.txt", 0); env_file(argv[1], "launcher.txt", 0); env_profile(); env_file(argv[1], "defaults.txt", 0);
    const char *r = getenv("DM_RENDER_ROWS"), *s = getenv("DM_RENDER_SCALE"), *o = getenv("DM_LANG"), *t = getenv("DM_TEST_SWITCH");
    printf("%s %s %s %s", r ? r : "-", s ? s : "-", o ? o : "-", t ? t : "-"); return 0; }
""", encoding='utf-8')
        subprocess.run(['cc', '-Wall', '-Werror', '-o', str(exe), str(c)], check=True, capture_output=True)
        # build_apk.py finds the profile's switches in the compiled host by their marker line, for the launcher's assets/profile/<title ID>.txt (Launcher.profileKeys)
        spec = importlib.util.spec_from_file_location('build_apk', REPO / 'dm/android/tools/build_apk.py'); assert spec and spec.loader
        bapk = importlib.util.module_from_spec(spec); spec.loader.exec_module(bapk)
        self.assertEqual(bapk.profile_text(exe.read_bytes()), '#nxnative android profile\nDM_TEST_SWITCH=new\nDM_RENDER_SIZES=1440x810:1.0\n')
        self.assertIsNone(bapk.profile_text(b'\x7fELF no marker\0'))
        env = {k: v for k, v in os.environ.items() if k not in ('DM_RENDER_ROWS', 'DM_RENDER_SCALE', 'DM_LANG', 'DM_TEST_SWITCH', 'DM_RENDER_SIZES')}
        def merged(n, **files):
            d = self.tmp / f'env{n}'; d.mkdir()
            for name, text in files.items(): (d / f'{name}.txt').write_text(text, encoding='utf-8')
            return subprocess.run([str(exe), str(d)], check=True, capture_output=True, text=True, env=env).stdout
        self.assertEqual(merged(1, launcher='# the settings screen\nDM_RENDER_ROWS=1080\nDM_LANG=de\n', defaults='DM_LANG=en-US\n'), '1080 - de new')
        self.assertEqual(merged(2, env='DM_RENDER_SCALE=0.8\n', launcher='DM_RENDER_ROWS=1080\n', defaults='DM_LANG=en-US\n'), '- 0.8 en-US new')   # a test run's factor holds
        self.assertEqual(merged(3, env='DM_RENDER_ROWS=900\n', launcher='DM_RENDER_SCALE=0.88889\n'), '900 - - new')   # (a launcher.txt from before the rows)
        self.assertEqual(merged(4, launcher='DM_RENDER_SCALE=0.88889\n', defaults='DM_RENDER_ROWS=810\n'), '- 0.88889 - new')
        self.assertEqual(merged(5, env='DM_RENDER_ROWS=900\nDM_RENDER_SCALE=0.8\n', launcher='DM_RENDER_ROWS=1080\n'), '900 0.8 - new')   # both in env.txt: both set, the loader takes the rows
        self.assertEqual(merged(6, defaults='DM_LANG=en-US\nDM_TEST_SWITCH=old\n'), '- - en-US new')   # the phone's copy of the profile, older than the host: the build's wins
        self.assertEqual(merged(7, launcher='DM_TEST_SWITCH=mine\n', defaults='DM_TEST_SWITCH=old\n'), '- - - mine')   # the settings screen's choice over both


class Cartridges(unittest.TestCase):   # a folder or cartridge with several games: --title-id / TITLE_ID names the one to pack
    def test_title_id_is_parsed(self):
        self.assertIsNone(ba.title_id(''))
        self.assertEqual(ba.title_id(' 0100E870163CA000 '), 0x0100E870163CA000)
        for bad in ('Asylum', '0100E870163CA00', '1100E870163CA000'):
            with self.assertRaises(ba.BuildError): ba.title_id(bad)

    def test_scan_passes_the_choice_to_the_folder_scan(self):
        seen = []
        class Reader:
            contents = None
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def check_keys(self, fam): pass
        def scan_nsps(folder, contents_of, want=None): seen.append(want); return want, {'base': None, 'updates': [], 'dlc': []}
        with mock.patch.object(ba.bi, 'nup_file', return_value=None), mock.patch.object(ba.bi, 'dump_folder', return_value=False), \
             mock.patch.object(ba.bi, 'package_reader', lambda *a, **k: Reader()), mock.patch.object(ba.bi, 'scan_nsps', scan_nsps):
            _, app, _, kind = ba.scan(Path(tempfile.gettempdir()), Path('prod.keys'), {}, nsz=False, want=0x0100E870163CA000)
            ba.scan(Path(tempfile.gettempdir()), Path('prod.keys'), {}, nsz=False)
        self.assertEqual((app, kind), (0x0100E870163CA000, None))
        self.assertEqual(seen, [0x0100E870163CA000, None])


class Sdk(unittest.TestCase):   # the Android SDK and its adb, found where the Mac keeps them
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp); self.sdk = self.tmp / 'sdk'

    def test_platform_tools_already_on_path_keep_their_place(self):   # ANDROID_HOME's first, ahead of any other adb: that order stays
        (self.sdk / 'platform-tools').mkdir(parents=True)
        with mock.patch.dict(os.environ, {'PATH': os.pathsep.join([str(self.sdk / 'platform-tools'), '/opt/homebrew/bin', '/usr/bin'])}):
            ba.tool_paths(str(self.sdk))
            self.assertEqual(os.environ['PATH'].split(os.pathsep), [str(self.sdk / 'platform-tools'), '/opt/homebrew/bin', '/usr/bin'])

    def test_the_macs_default_sdk_is_found(self):   # Android Studio's folder on a Mac, where no ANDROID_HOME is set
        (self.tmp / 'Library/Android/sdk/platform-tools').mkdir(parents=True)
        with mock.patch.dict(os.environ, {'HOME': str(self.tmp)}):
            for k in ('ANDROID_HOME', 'ANDROID_SDK_ROOT'): os.environ.pop(k, None)
            self.assertEqual(ba.sdk_dir(None), self.tmp / 'Library/Android/sdk')

    def test_the_sdk_option_puts_its_adb_on_path(self):   # adb is run by name: --sdk's platform-tools, which the import-time lookup did not know
        (self.sdk / 'platform-tools').mkdir(parents=True)
        with mock.patch.dict(os.environ, {'PATH': '/usr/bin'}):
            ba.tool_paths(str(self.sdk))
            self.assertEqual(os.environ['PATH'].split(os.pathsep), ['/usr/bin', str(self.sdk / 'platform-tools')])


class Library(Base):
    def test_hosts_kept_per_game_and_all_in_the_apk(self):
        for gid in (GID, '0100A6301214E000'):
            so = self.tmp / f'libdmhost_{gid}.so'; so.write_bytes(b'host'); loader = self.tmp / 'libnxloader.so'; loader.write_bytes(b'loader')
            st = self.tmp / 'st'; st.mkdir(exist_ok=True); (st / 'main.patched.bin').write_bytes(b'x')
            ba.library_add(gid, so, loader, st, {'name': gid})
        self.assertEqual(sorted(ba.library()), sorted([GID, '0100A6301214E000']))
        ran = []
        with mock.patch.object(ba.bi, 'run', lambda cmd, log, env=None: ran.append([str(c) for c in cmd])), mock.patch.object(ba, 'turnip_driver', lambda logs, env: None):
            apk = ba.make_apk(Path('sdk'), self.tmp, {})
        self.assertEqual(apk, self.tmp / 'data' / f'nxnative.{os.getpid()}.apk')   # this run's own copy: another build packing at the same time can't swap it under the install
        cmd = ran[0]
        self.assertEqual(cmd[cmd.index('-o') + 1], str(apk))
        self.assertEqual([cmd[i + 1] for i, c in enumerate(cmd) if c == '--so'], [str(self.tmp / 'data/hosts' / g / f'libdmhost_{g}.so') for g in sorted([GID, '0100A6301214E000'])])
        self.assertIn('--loader', cmd)

    def test_vk_driver_libs_in_the_app(self):   # DM_VK_DRIVER's libadrenotools and hooks, built beside the loader, go into the app
        b = self.tmp / 'build'; b.mkdir()
        so = b / f'libdmhost_{GID}.so'; so.write_bytes(b'host'); loader = b / 'libnxloader.so'; loader.write_bytes(b'loader')
        for n in ba.VK_DRIVER_LIBS: (b / n).write_bytes(n.encode())
        st = self.tmp / 'st'; st.mkdir(); (st / 'main.patched.bin').write_bytes(b'x')
        ba.library_add(GID, so, loader, st, {'name': GID})
        ran = []
        with mock.patch.object(ba.bi, 'run', lambda cmd, log, env=None: ran.append([str(c) for c in cmd])), mock.patch.object(ba, 'turnip_driver', lambda logs, env: None):
            ba.make_apk(Path('sdk'), self.tmp, {})
        libs = lambda cmd: [Path(cmd[i + 1]).name for i, c in enumerate(cmd) if c == '--lib']
        self.assertEqual(libs(ran[0]), list(ba.VK_DRIVER_LIBS))
        self.assertTrue(all((self.tmp / 'data/loader' / n).is_file() for n in ba.VK_DRIVER_LIBS))
        self.assertEqual(ba.driver_libs(b), [b / n for n in ba.VK_DRIVER_LIBS])
        (self.tmp / 'data/loader/libhook_impl.so').unlink()   # a library from before: its APK goes without the missing one
        ran.clear()
        with mock.patch.object(ba.bi, 'run', lambda cmd, log, env=None: ran.append([str(c) for c in cmd])), mock.patch.object(ba, 'turnip_driver', lambda logs, env: None):
            ba.make_apk(Path('sdk'), self.tmp, {})
        self.assertEqual(libs(ran[0]), [n for n in ba.VK_DRIVER_LIBS if n != 'libhook_impl.so'])

    def test_built_in_driver(self):   # the Turnip driver (dm/third_party/turnip/build.sh): built into the library once, packed with --driver; a failed build packs none
        so = self.tmp / f'libdmhost_{GID}.so'; so.write_bytes(b'host'); loader = self.tmp / 'libnxloader.so'; loader.write_bytes(b'loader')
        st = self.tmp / 'st'; st.mkdir(); (st / 'main.patched.bin').write_bytes(b'x'); ba.library_add(GID, so, loader, st, {'name': GID})
        ran, code = [], [0]
        def run(cmd, log, env=None, fatal=True):
            cmd = [str(c) for c in cmd]; ran.append(cmd)
            if cmd[1].endswith('build.sh') and not code[0]:
                for f in ba.build_apk.DRIVER_FILES: (Path(cmd[3]) / f).parent.mkdir(parents=True, exist_ok=True); (Path(cmd[3]) / f).write_bytes(b'x')
            return code[0] if cmd[1].endswith('build.sh') else 0
        drv = lambda cmd: cmd[cmd.index('--driver') + 1] if '--driver' in cmd else None
        with mock.patch.object(ba.bi, 'run', run):
            ba.make_apk(Path('sdk'), self.tmp, {})
            self.assertTrue(ran[0][1].endswith('dm/third_party/turnip/build.sh')); self.assertEqual(drv(ran[1]), str(self.tmp / 'data/driver'))
            ran.clear(); ba.make_apk(Path('sdk'), self.tmp, {})   # built already: packed as it is
            self.assertEqual(len(ran), 1); self.assertEqual(drv(ran[0]), str(self.tmp / 'data/driver'))
            (self.tmp / 'data/driver/build.stamp').write_text('other\n'); code[0] = 1; ran.clear()   # the scripts changed and the build fails: the app goes without
            ba.make_apk(Path('sdk'), self.tmp, {})
            self.assertEqual(len(ran), 2); self.assertIsNone(drv(ran[1])); self.assertFalse((self.tmp / 'data/driver/build.stamp').exists())

    def test_no_host_no_apk(self):
        with self.assertRaises(ba.BuildError): ba.make_apk(Path('sdk'), self.tmp, {})

    def test_app_version_from_the_checkout(self):   # the launcher app's versionName: git describe, else the manifest's
        with mock.patch.object(ba, 'REPO', self.tmp / 'not a checkout'): self.assertIsNone(ba.core_version())
        so = self.tmp / f'libdmhost_{GID}.so'; so.write_bytes(b'host'); loader = self.tmp / 'libnxloader.so'; loader.write_bytes(b'loader')
        st = self.tmp / 'st'; st.mkdir(); (st / 'main.patched.bin').write_bytes(b'x'); ba.library_add(GID, so, loader, st, {'name': GID})
        ran = []
        with mock.patch.object(ba.bi, 'run', lambda cmd, log, env=None: ran.append([str(c) for c in cmd])), mock.patch.object(ba, 'core_version', lambda: '0.3.1'), \
             mock.patch.object(ba, 'turnip_driver', lambda logs, env: None):
            ba.make_apk(Path('sdk'), self.tmp, {})
        self.assertEqual(ran[0][ran[0].index('--version-name') + 1], '0.3.1')


def popen(rc=0, out='', err='', hang=False):   # subprocess.Popen as run_adb uses it: one answer, or none until killed (hang)
    class P:
        cmds: list = []
        def __init__(self, cmd, **k): P.cmds.append(cmd); self.returncode = None; self.killed = False
        def communicate(self, timeout=None):
            if hang and not self.killed: raise subprocess.TimeoutExpired('adb', timeout or 0)
            self.returncode = -9 if self.killed else rc; return out, err
        def kill(self): self.killed = True
        def poll(self): return self.returncode
    return P


class AdbErrors(unittest.TestCase):
    def adb(self, P, *a, **k):
        with mock.patch.object(ba.subprocess, 'Popen', P): return ba.adb('S', *a, **k)

    def test_a_failure_names_its_exit_status_even_with_no_output(self):
        with self.assertRaisesRegex(ba.BuildError, r'adb -s S shell true failed \(exit status 1\): no output') as e: self.adb(popen(1), 'shell', 'true')
        self.assertNotIsInstance(e.exception, ba.PhoneLost)
        self.assertEqual(self.adb(popen(1, 'x\n'), 'shell', 'false', check=False), 'x\n')   # a command that failed, with check=False: its output

    def test_adb_losing_the_phone_is_told_apart_whatever_check(self):   # a phone that dropped off Wi-Fi, or a cable pulled: survives_drops waits for it
        for rc, err in ((1, "adb: device 'S' not found\n"), (1, 'error: device offline\n'), (1, 'error: closed\n'), (255, ''), (1, 'adb: error: failed to read copy response: EOF\n'),
                        (1, 'adb: error: failed to read copy response\n'), (1, 'protocol fault (couldn\'t read status): Connection reset by peer\n')):
            with self.subTest(err=err), self.assertRaises(ba.PhoneLost) as e: self.adb(popen(rc, '', err), 'shell', 'stat x', check=False)
            self.assertTrue(e.exception.why); self.assertNotIn('lost the phone', e.exception.why)   # what adb said, or the exit status: not the same words twice

    def test_a_phone_that_stops_answering_is_lost_after_its_wait(self):   # a Wi-Fi phone gone silent held the build at one percentage until TCP gave up
        P = popen(hang=True)
        with self.assertRaisesRegex(ba.PhoneLost, r'no answer from the phone in 5 s'): self.adb(P, 'shell', 'true', timeout=5)

    def test_waits_follow_the_step(self):
        f = Path(tempfile.mkdtemp()) / 'piece'; f.write_bytes(b'x' * (5 << 20)); self.addCleanup(shutil.rmtree, f.parent)
        self.assertEqual(ba.adb_timeout(('push', str(f), '/sdcard/x')), 60 + 5 * 2)   # 5 MiB at 0.5 MiB/s
        self.assertEqual(ba.adb_timeout(('push', '--sync', str(f.parent), '/sdcard/x/')), 70)
        self.assertEqual(ba.adb_timeout(('shell', 'stat x')), ba.SHELL_SECS)

    def test_calls_go_to_the_serial_the_phone_came_back_as(self):
        P = popen(0, 'ok\n')
        with mock.patch.dict(ba._now, {'S': '192.168.1.20:41011'}): self.adb(P, 'shell', 'true')
        self.assertEqual(P.cmds[-1][:3], ['adb', '-s', '192.168.1.20:41011'])


class Reconnect(Base):   # a phone adb lost on the way: waited for by its ID, connected to again where it can be, and the step taken again
    S25 = 'R5CY51ZLGKH\n9774d56d682e549c\n'
    MDNS = 'List of discovered mdns services\nadb-R5CY51ZLGKH-AbCdEf\t_adb-tls-connect._tcp\t192.168.1.20:41011\n'

    def setUp(self):
        super().setUp()
        self.devices: dict[str, str] = {}; self.props: dict[str, str] = {}; self.mdns = ''; self.on_connect: dict[str, dict] = {}; self.stale: set[str] = set()
        self.calls: list[list[str]] = []; self.ticks: list = []
        def run_adb(args, log=None, check=True, timeout=None):
            a = [str(x) for x in args]; self.calls.append(a)
            if a == ['devices']: return 'List of devices attached\n' + ''.join(f'{s}\t{st}\n' for s, st in self.devices.items())
            if a == ['mdns', 'services']: return self.mdns
            if a[0] == 'connect': self.devices.update(self.on_connect.get(a[1], {})); self.stale.discard(a[1]); return ''
            if a[0] == 'disconnect': self.devices.pop(a[1], None); return ''
            if a[0] == '-s' and self.devices.get(a[1]) == 'device':
                if a[2:] == ['shell', ba.phone_id.ID_CMD]: return self.props.get(a[1], '')
                if a[2:] == ['shell', 'echo ok']: return '' if a[1] in self.stale else 'ok\n'
                return 'done\n'
            raise ba.PhoneLost(f"adb: device '{a[1]}' not found", 'not found')
        def sleep(_):   # each wait between looks: what happens meanwhile, in turn
            if self.ticks: self.ticks.pop(0)()
        for cm in (mock.patch.object(ba, 'run_adb', run_adb), mock.patch.object(ba.time, 'sleep', sleep), mock.patch.dict(ba._now, clear=True),
                   mock.patch.object(ba, '_drops', 0), mock.patch.object(ba, '_streak', 0), mock.patch.object(ba, '_progress', 0), mock.patch.object(ba, '_streak_at', -1),
                   mock.patch.object(ba, 'RECONNECT_WAIT', 30.0)):
            cm.__enter__(); self.addCleanup(cm.__exit__, None, None, None)

    def took(self, serial):   # the run took the phone on serial: its ID read then, as phone() does
        self.devices[serial] = 'device'; self.props.setdefault(serial, self.S25); ba.phone_key(serial)

    def test_a_new_port_is_found_by_the_phones_mdns_name(self):   # wireless debugging restarted: same phone, another port
        self.took('192.168.1.20:37123'); del self.devices['192.168.1.20:37123']
        self.mdns = self.MDNS; self.on_connect['192.168.1.20:41011'] = {'192.168.1.20:41011': 'device'}; self.props['192.168.1.20:41011'] = self.S25
        self.assertEqual(ba.reacquire('192.168.1.20:37123', 'error: closed'), '192.168.1.20:41011')
        self.assertEqual(ba.adb('192.168.1.20:37123', 'shell', 'true'), 'done\n')
        self.assertEqual(self.calls[-1][:2], ['-s', '192.168.1.20:41011'])   # every later call goes there
        self.assertTrue(any('back as 192.168.1.20:41011' in m for m in self.said), self.said)

    def test_a_cable_plugged_back_in(self):
        self.took('R5CY51ZLGKH'); del self.devices['R5CY51ZLGKH']
        self.ticks = [lambda: None, lambda: self.devices.update(R5CY51ZLGKH='device')]
        self.assertEqual(ba.reacquire('R5CY51ZLGKH', 'device offline'), 'R5CY51ZLGKH')
        self.assertFalse(any(c[0] in ('connect', 'disconnect', 'mdns') for c in self.calls), self.calls)   # nothing of Wi-Fi's for a cable
        self.assertTrue(any('plug it back in' in m for m in self.said), self.said)

    def test_a_phone_unplugged_and_found_over_wifi(self):   # a USB phone's ID is its serial: it is still known by it on Wi-Fi
        self.took('R5CY51ZLGKH'); del self.devices['R5CY51ZLGKH']
        self.ticks = [lambda: self.devices.update({'adb-R5CY51ZLGKH-AbCdEf._adb-tls-connect._tcp': 'device'})]
        self.props['adb-R5CY51ZLGKH-AbCdEf._adb-tls-connect._tcp'] = self.S25
        self.assertEqual(ba.reacquire('R5CY51ZLGKH', 'device offline'), 'adb-R5CY51ZLGKH-AbCdEf._adb-tls-connect._tcp')


    def test_a_connection_that_answers_nothing_is_made_again(self):   # adb still lists a Wi-Fi phone whose connection died silently
        self.took('192.168.1.20:37123'); self.stale.add('192.168.1.20:37123')
        self.on_connect['192.168.1.20:37123'] = {'192.168.1.20:37123': 'device'}
        self.assertEqual(ba.reacquire('192.168.1.20:37123', 'the copy made no progress in 90 s'), '192.168.1.20:37123')
        self.assertLess(self.calls.index(['disconnect', '192.168.1.20:37123']), self.calls.index(['connect', '192.168.1.20:37123']))

    def test_another_phone_is_not_taken_and_the_wait_ends(self):
        self.took('192.168.1.20:37123'); del self.devices['192.168.1.20:37123']
        self.devices['10.0.0.7:5555'] = 'device'; self.props['10.0.0.7:5555'] = 'e7879cce\nf00dfeed12345678\n'
        with mock.patch.object(ba, 'RECONNECT_WAIT', 0.0):
            with self.assertRaisesRegex(ba.BuildError, r'did not come back within 0 s .*same network as this computer.*Wireless debugging.*goes on from what the phone holds'):
                ba.reacquire('192.168.1.20:37123', 'error: closed')
        self.assertEqual(ba._now, {})

    def test_a_step_runs_again_once_the_phone_is_back(self):
        runs = []
        @ba.survives_drops
        def step(serial):
            runs.append(ba._now.get(serial, serial))
            if len(runs) == 1: raise ba.PhoneLost('adb -s 192.168.1.20:37123 push x: adb lost the phone: error: closed', 'error: closed')
            return 'copied'
        self.took('192.168.1.20:37123'); del self.devices['192.168.1.20:37123']
        self.mdns = self.MDNS; self.on_connect['192.168.1.20:41011'] = {'192.168.1.20:41011': 'device'}; self.props['192.168.1.20:41011'] = self.S25
        self.assertEqual(step('192.168.1.20:37123'), 'copied')
        self.assertEqual(runs, ['192.168.1.20:37123', '192.168.1.20:41011'])

    def test_a_phone_lost_again_and_again_stops_the_install(self):
        @ba.survives_drops
        def step(serial): raise ba.PhoneLost('adb -s 192.168.1.20:37123 push x: adb lost the phone: error: closed', 'error: closed')
        with mock.patch.object(ba, 'reacquire', lambda serial, why: serial):
            with self.assertRaisesRegex(ba.BuildError, r'lost the phone 6 times in a row with nothing copied in between.*closer to the router'): step('192.168.1.20:37123')

    def test_drops_with_copying_between_them_never_stop_the_install(self):   # the Pad 3's run: a drop after every few pieces, each time a little further
        n = []
        @ba.survives_drops
        def step(serial):
            n.append(1); ba.moved()   # a piece reached the phone
            if len(n) < 20: raise ba.PhoneLost('adb -s 192.168.1.20:37123 push x: adb lost the phone: failed to read copy response: EOF', 'failed to read copy response: EOF')
            return 'copied'
        with mock.patch.object(ba, 'reacquire', lambda serial, why: serial): self.assertEqual(step('192.168.1.20:37123'), 'copied')
        self.assertEqual(ba._drops, 19)

    def test_a_copy_that_stops_moving_is_stopped(self):   # STALL_SECS without a byte more: the running adb is stopped and its call raises PhoneLost
        clock = [1000.0]; stopped = []
        with mock.patch.object(ba.time, 'monotonic', lambda: clock[0]), mock.patch.object(ba, 'stop_stalled', stopped.append):
            with ba.counting('sending', 100, 'B', lambda: 40):
                poll = ba.bi.PROG.watch.call_args.args[0]
                poll(); clock[0] += ba.STALL_SECS - 1; poll(); self.assertEqual(stopped, [])
                clock[0] += 2; poll(); self.assertEqual(len(stopped), 1)
            with ba.counting('unpacking', 100, 'files', lambda: 40):   # a count of files: one large file can take minutes
                poll = ba.bi.PROG.watch.call_args.args[0]; poll(); clock[0] += 10 * ba.STALL_SECS; poll()
        self.assertEqual(len(stopped), 1)
        P = popen(hang=True)
        p = P(['adb']); ba._running.add(p); self.addCleanup(ba._running.discard, p)
        ba.stop_stalled('the copy made no progress in 90 s')
        self.assertTrue(p.killed); self.assertEqual(getattr(p, 'stalled', ''), 'the copy made no progress in 90 s')


class PickDevice(Base):   # the console's default phone: the only one ready, a phone on a cable and on Wi-Fi at once counting once
    def pick(self, listed, props):
        out = 'List of devices attached\n' + ''.join(f'{s}\t{st}\n' for s, st in listed)
        with mock.patch.object(ba.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=out, stderr='')), \
                mock.patch.object(ba, 'adb', lambda serial, *a, **k: props.get(serial, '')):
            return ba.pick_device()

    def test_one_phone_on_usb_and_wifi_is_used_over_the_cable(self):
        props = dict.fromkeys(('192.168.1.20:37123', 'R5CY51ZLGKH', 'adb-R5CY51ZLGKH-AbCdEf._adb-tls-connect._tcp'), 'R5CY51ZLGKH\n9774d56d682e549c\n')
        self.assertEqual(self.pick([(s, 'device') for s in props], props), 'R5CY51ZLGKH')
        self.assertEqual(self.pick([('192.168.1.20:37123', 'device'), ('adb-R5CY51ZLGKH-AbCdEf._adb-tls-connect._tcp', 'device')], props),
                         'adb-R5CY51ZLGKH-AbCdEf._adb-tls-connect._tcp')   # an mDNS name outlives the port

    def test_two_phones_still_ask_which(self):
        props = {'R5CY51ZLGKH': 'R5CY51ZLGKH\n9774d56d682e549c\n', '192.168.1.30:5555': 'e7879cce\nf00dfeed12345678\n'}
        with self.assertRaisesRegex(ba.BuildError, r'2 adb devices ready'): self.pick([(s, 'device') for s in props], props)
        self.assertEqual(self.pick([('R5CY51ZLGKH', 'device'), ('192.168.1.30:5555', 'offline')], props), 'R5CY51ZLGKH')

    def test_a_phone_adb_cant_open_is_named_with_why(self):   # adb's "no permissions (...); see [...]": it was listed as "(no)"
        state = 'no permissions (user andrew is not in the plugdev group); see [http://developer.android.com/tools/device.html]'
        with self.assertRaisesRegex(ba.BuildError, r'0 adb devices ready \(R5CY51ZLGKH \(no permissions: user andrew is not in the plugdev group\)\)'):
            self.pick([('R5CY51ZLGKH', state)], {})


class PhoneSetup(Base):   # adb as a recording stand-in, and a game to copy
    def setUp(self):
        super().setUp()
        self.cmds = []; self.remote: dict[str, Any] = {}   # remote path → exists ('free': the phone's free KiB for df, 'mkdirs': what the folder script prints)
        def adb(serial, *a, log=None, check=True, timeout=None):
            c = [str(x) for x in a]; self.cmds.append(c)
            if c == ['shell', ba.phone_id.ID_CMD]: return self.remote.get('props', {}).get(serial, '')   # the phone's ID (phone_key): '' gives none
            if c[:2] == ['shell', 'sh'] and c[2].endswith('nxnative_mkdirs.sh'):
                out = self.remote.get('mkdirs', ba.MKDIRS_DONE + '\n')
                if isinstance(out, Exception): raise out
                return out
            if c[:1] == ['shell'] and len(c) == 2 and c[1].startswith('df -k '):
                return f"/dev/fuse 233000000 120000000 {self.remote['free']} 51% /storage/emulated\n" if 'free' in self.remote else ''
            if c[:1] == ['shell'] and len(c) == 2 and c[1].startswith('[ -e '):
                path = c[1].split("'")[1]; return 'yes\n' if self.remote.get(path) else ''
            if c[:1] == ['shell'] and len(c) == 2 and c[1].startswith('sha256sum '): return self.remote.get('sha', '') + '  x\n'
            if c[:1] == ['shell'] and len(c) == 2 and c[1].startswith('cat ') and ba.MANIFEST in c[1]: return self.remote.get('manifest', '')
            return ''
        cm = mock.patch.object(ba, 'adb', adb); cm.__enter__(); self.addCleanup(cm.__exit__, None, None, None)
        self.game = self.tmp / 'v1'; (self.game / 'RomFS').mkdir(parents=True); (self.game / 'RomFS/a.bin').write_bytes(b'a')
        (self.game / 'control.nacp').write_bytes(b'nacp'); (self.game / 'icon.jpg').write_bytes(b'jpg')
        self.patched = self.tmp / 'patched_android_v1'; self.patched.mkdir(); (self.patched / 'main.fixups.tsv').write_text('x')
        self.font = self.tmp / 'font'; self.font.mkdir(); (self.font / 'f.ttf').write_bytes(b'f')
        (self.tmp / 'logs').mkdir()

    def push(self, serial='S'):
        ba.push_game(serial, GID, self.game, self.patched, None, self.font, self.tmp / 'aoc', 'en-US', self.tmp, self.tmp / 'logs', {'title_id': GID})
        return [' '.join(c) for c in self.cmds]

    def test_a_wifi_serial_makes_plain_folder_names(self):   # after adb connect, a phone's serial is ip:port; after adb's own pairing, its mDNS name
        for serial in ('192.168.1.20:37123', 'adb-R5CY51ZLGKH-AbCdEf._adb-tls-connect._tcp', '[fe80::1%wlan0]:5555'):
            self.cmds.clear(); self.push(serial)
            made = [p.relative_to(self.tmp / 'logs') for p in (self.tmp / 'logs').rglob('*')]
            self.assertTrue(made)
            for p in made:
                for part in p.parts: self.assertFalse(set(part) & set('<>:"/\\|?*') or part.endswith(('.', ' ')), (serial, p))
            self.assertTrue(any(c[0] == 'push' for c in self.cmds), serial)


class Phone(PhoneSetup):
    def test_copies_to_games_folder_and_opens_it(self):
        flat = self.push(); dst = f'{ba.REMOTE}/games/{GID}'
        self.assertTrue(any(c.startswith('push') and c.endswith(f'{dst}/') for c in flat))
        self.assertTrue(any(c.startswith('push') and c.endswith(f'{dst}/game.json') for c in flat))
        self.assertTrue(any(f"chmod -R a+rwX '{dst}' 2>&1; chmod a+rwx '{ba.REMOTE}/games' 2>&1" in c for c in flat), flat)
        self.assertFalse(any(f'{ba.REMOTE}/game/' in c or c.endswith(f'{ba.REMOTE}/game') for c in flat), flat)   # never the one-game app's folder

    def test_a_phones_logs_folder_keeps_its_name_over_wifi(self):   # named after the phone's ID: its serial over Wi-Fi changes with each new port
        self.remote['props'] = {s: 'R5CY51ZLGKH\n9774d56d682e549c\n' for s in ('R5CY51ZLGKH', '192.168.1.20:37123', '192.168.1.20:41011')}
        for serial in self.remote['props']: self.push(serial)
        self.assertEqual([p.name for p in (self.tmp / 'logs').iterdir()], ['push_R5CY51ZLGKH'])

    def test_launcher_files_end_lines_with_newline_alone(self):   # the launcher reads them by lines
        ba.push_game('S', GID, self.game, self.patched, None, self.font, self.tmp / 'aoc', 'DM_LANG=en-US\n', self.tmp, self.tmp / 'logs', {'title_id': GID, 'name': 'x'})
        for f in ('android_game.json', 'android_defaults.txt'): self.assertNotIn(b'\r', (self.tmp / f).read_bytes(), f)

    def test_the_romfs_image_goes_to_the_game(self):   # the extraction's RomFS.img, copied whole once and only again when it changed (push_image)
        sent = []
        shutil.rmtree(self.game / 'RomFS'); (self.game / 'RomFS.img').write_bytes(b'DMROMFS1' + bytes(64))
        with mock.patch.object(ba, 'push_resumable', lambda serial, local, remote, log: sent.append(remote)): self.push()
        self.assertEqual(sent, [f'{ba.REMOTE}/games/{GID}/RomFS.img'])

    def test_defaults_start_with_the_language(self):   # defaults.txt: the language, then the profile's android_defaults.txt (dm/android/tools/phone_pack.py defaults_text)
        sys.path.insert(0, str(REPO / 'dm/games')); import game
        text = ba.pp.defaults_text(game.load(GID), 'de')
        self.assertTrue(text.startswith('DM_LANG=de\n')); self.assertIn('DM_FPS_CAP=', text)

    def test_many_files_go_as_one_archive_and_only_changed_ones_again(self):
        big = self.tmp / 'spv'; big.mkdir()
        for i in range(ba.TAR_FILES + 5): (big / f'{i:04}.spv').write_bytes(b'x' * (i % 7 + 1))
        ba.push_dir('S', big, f'{ba.REMOTE}/games/{GID}', 'spv', self.tmp / 'logs' / 'p.log', sync=True)
        flat = [' '.join(c) for c in self.cmds]
        self.assertEqual(sum(c.startswith('push ') and c.endswith('/.spv.tar') for c in flat), 1, flat)
        self.assertTrue(any(f"tar -xf '{ba.REMOTE}/games/{GID}/.spv.tar' -C '{ba.REMOTE}/games/{GID}/spv'" in c for c in flat), flat)
        self.assertFalse(any(c.startswith('push ') and c.endswith('/spv') or c.endswith(f'{GID}/') for c in flat if 'manifest' not in c and '.tar' not in c), flat)
        man = (self.tmp / 'logs' / 'p.manifest').read_text(encoding='utf-8')
        self.assertEqual(len(man.splitlines()), ba.TAR_FILES + 5)
        self.cmds.clear(); self.remote['manifest'] = man   # the phone has them: nothing is sent again
        ba.push_dir('S', big, f'{ba.REMOTE}/games/{GID}', 'spv', self.tmp / 'logs' / 'p.log', sync=True)
        self.assertFalse(any(' '.join(c).endswith('.tar') for c in self.cmds if c[0] == 'push'), self.cmds)
        self.assertTrue(any('0 of' in s for s in self.said), self.said)

    def test_large_file_goes_on_from_what_the_phone_holds(self):
        import re
        files = {}; sent = []
        def q(s): return s.strip().strip("'")
        def adb(serial, *a, log=None, check=True, timeout=None):
            c = [str(x) for x in a]
            if c[0] == 'push':
                if len(sent) == 1 and not getattr(adb, 'cut', False): adb.cut = True; raise ba.BuildError('no response: Broken pipe')
                sent.append(c[2]); files[c[2]] = Path(c[1]).read_bytes(); return ''
            cmd = c[1]
            if m := re.fullmatch(r"stat -c %s (.+) 2>/dev/null", cmd): p = q(m[1]); return f'{len(files[p])}\n' if p in files else ''
            if m := re.fullmatch(r": > (.+)", cmd): files[q(m[1])] = b''; return ''
            if m := re.fullmatch(r"dd if=(.+) bs=4096 skip=(\d+) count=(\d+) 2>/dev/null \| head -c (\d+) \| sha256sum", cmd):
                b = files[q(m[1])][int(m[2]) * 4096:][:int(m[3]) * 4096][:int(m[4])]; return hashlib.sha256(b).hexdigest() + '  -\n'
            if m := re.fullmatch(r"cat (.+) >> (.+) && rm (.+)", cmd): files[q(m[2])] += files.pop(q(m[1])); return ''
            if m := re.fullmatch(r"mv -f (.+) (.+)", cmd): files[q(m[2])] = files.pop(q(m[1])); return ''
            if cmd.startswith('df -k '): return ''   # free space not known: no check
            raise AssertionError(c)
        big = self.tmp / 'RomFS.img'; big.write_bytes(bytes(range(256)) * 9000)   # 2.2 MB, in 1 MB pieces
        with mock.patch.object(ba, 'adb', adb), mock.patch.object(ba, 'CHUNK', 1 << 20):
            with self.assertRaises(ba.BuildError): ba.push_resumable('S', big, '/r/RomFS.img', self.tmp / 'logs' / 'p.log')   # cut after the first piece
            self.assertEqual(len(files['/r/RomFS.img.partial']), 1 << 20)
            ba.push_resumable('S', big, '/r/RomFS.img', self.tmp / 'logs' / 'p.log')
        self.assertEqual(files['/r/RomFS.img'], big.read_bytes())
        self.assertEqual(len(sent), 3)   # the first piece once, then the two left
        self.assertTrue(any('going on from there' in s for s in self.said), self.said)

    def test_a_large_copy_goes_on_in_the_same_install_after_a_drop(self):   # the phone lost after the first piece: the copy waits, then sends only what is left
        files: dict[str, bytes] = {}; sent: list[str] = []
        def q(s): return s.strip().strip("'")
        def adb(serial, *a, log=None, check=True, timeout=None):
            c = [str(x) for x in a]
            if c[0] == 'push':
                if len(sent) == 1 and not getattr(adb, 'cut', False): adb.cut = True; raise ba.PhoneLost('adb push: adb lost the phone: error: closed', 'error: closed')
                sent.append(c[2]); files[c[2]] = Path(c[1]).read_bytes(); return ''
            cmd = c[1]
            if m := re.fullmatch(r"stat -c %s (.+) 2>/dev/null", cmd): p = q(m[1]); return f'{len(files[p])}\n' if p in files else ''
            if m := re.fullmatch(r": > (.+)", cmd): files[q(m[1])] = b''; return ''
            if m := re.fullmatch(r"dd if=(.+) bs=4096 skip=(\d+) count=(\d+) 2>/dev/null \| head -c (\d+) \| sha256sum", cmd):
                b = files[q(m[1])][int(m[2]) * 4096:][:int(m[3]) * 4096][:int(m[4])]; return hashlib.sha256(b).hexdigest() + '  -\n'
            if m := re.fullmatch(r"cat (.+) >> (.+) && rm (.+)", cmd): files[q(m[2])] += files.pop(q(m[1])); return ''
            if m := re.fullmatch(r"mv -f (.+) (.+)", cmd): files[q(m[2])] = files.pop(q(m[1])); return ''
            if cmd.startswith('df -k '): return ''
            raise AssertionError(c)
        big = self.tmp / 'RomFS.img'; big.write_bytes(bytes(range(256)) * 9000)
        back = []
        with mock.patch.object(ba, 'adb', adb), mock.patch.object(ba, 'CHUNK', 1 << 20), mock.patch.object(ba, '_drops', 0), mock.patch.object(ba, '_streak', 0), \
                mock.patch.object(ba, 'reacquire', lambda serial, why: back.append(why) or serial):
            ba.push_resumable('S', big, '/r/RomFS.img', self.tmp / 'logs' / 'p.log')
        self.assertEqual(files['/r/RomFS.img'], big.read_bytes()); self.assertEqual(back, ['error: closed'])
        self.assertEqual(len(sent), 3)   # the first piece once, then the two left

    def phone_fs(self, files, pushed, cut=lambda c: False):   # a stand-in adb over the phone's files (path → bytes); cut(command) True: adb loses the phone there
        import tarfile
        def q(s): return s.strip().strip("'")
        def adb(serial, *a, log=None, check=True, timeout=None):
            c = [str(x) for x in a]
            if cut(c): raise ba.PhoneLost(f'adb {" ".join(c)}: adb lost the phone: error: closed', 'error: closed')
            if c[0] == 'push':
                src, dst = Path(c[-2]), c[-1]; pushed.append((dst, src.read_bytes())); files[dst] = src.read_bytes(); return ''
            cmd = ' '.join(c[1:])
            if m := re.fullmatch(r"stat -c %s (.+) 2>/dev/null", cmd): p = q(m[1]); return f'{len(files[p])}\n' if p in files else ''
            if m := re.fullmatch(r": > (.+)", cmd): files[q(m[1])] = b''; return ''
            if m := re.fullmatch(r"dd if=(.+) bs=4096 skip=(\d+) count=(\d+) 2>/dev/null \| head -c (\d+) \| sha256sum", cmd):
                b = files[q(m[1])][int(m[2]) * 4096:][:int(m[3]) * 4096][:int(m[4])]; return hashlib.sha256(b).hexdigest() + '  -\n'
            if m := re.fullmatch(r"cat (.+) >> (.+) && rm (.+)", cmd): files[q(m[2])] += files.pop(q(m[1])); return ''
            if m := re.fullmatch(r"mv -f (.+) (.+)", cmd): files[q(m[2])] = files.pop(q(m[1])); return ''
            if m := re.fullmatch(r"cat (.+) 2>/dev/null", cmd): return files.get(q(m[1]), b'').decode()
            if m := re.fullmatch(r"tar -xf (.+) -C (.+)", cmd):
                with tarfile.open(fileobj=__import__('io').BytesIO(files[q(m[1])])) as t:
                    for ti in t.getmembers(): files[f'{q(m[2])}/{ti.name}'] = t.extractfile(ti).read()   # pyright: ignore[reportOptionalMemberAccess]
                return ''
            if c[1:3] == ['rm', '-f']: files.pop(c[3], None); return ''
            if c[1] == 'sh' and c[2].endswith('nxnative_mkdirs.sh'): return ba.MKDIRS_DONE + '\n'
            if c[1:3] == ['mkdir', '-p'] or cmd.startswith(('df -k ', 'find ')): return ''
            raise AssertionError(c)
        return adb

    def test_shaders_go_in_pieces_and_a_drop_costs_one(self):   # Final Fantasy Resonance's 8.4 GB archive started again from nothing after a drop over Wi-Fi
        import tarfile, io
        spv = self.tmp / 'spv'; spv.mkdir()
        for i in range(ba.TAR_FILES + 10): (spv / f'{i:04}.spv').write_bytes(bytes([i % 256]) * 100)
        files: dict[str, bytes] = {}; pushed: list = []; tars = [0]
        def cut(c):   # the third archive's push: adb loses the phone
            if c[0] == 'push' and c[-1].endswith('.tar'):
                tars[0] += 1; return tars[0] == 3
            return False
        dst = f'{ba.REMOTE}/games/{GID}/spv'
        with mock.patch.object(ba, 'adb', self.phone_fs(files, pushed, cut)), mock.patch.object(ba, 'CHUNK', 5000), mock.patch.object(ba, '_drops', 0), \
                mock.patch.object(ba, 'reacquire', lambda serial, why: serial):
            ba.push_dir('S', spv, f'{ba.REMOTE}/games/{GID}', 'spv', self.tmp / 'logs' / 'p.log', sync=True)
        sent = [n for d, b in pushed if d.endswith('.tar') for n in tarfile.open(fileobj=io.BytesIO(b)).getnames()]
        self.assertEqual(sorted(sent), sorted(f.name for f in spv.iterdir()))   # each file once: the two archives the phone had unpacked were not sent again
        self.assertGreater(len([d for d, _ in pushed if d.endswith('.tar')]), 3)
        for f in spv.iterdir(): self.assertEqual(files[f'{dst}/{f.name}'], f.read_bytes())
        self.assertEqual(len(files[f'{dst}/{ba.MANIFEST}'].decode().splitlines()), ba.TAR_FILES + 10)
        self.assertFalse(any(k.endswith('.tar') for k in files))   # no archive left on the phone
        self.assertTrue(any('archives' in m for m in self.said), self.said)

    def test_a_large_copys_piece_goes_whatever_stops_it(self):   # droidplay-core#307: Pokopia's full disk stopped the copy at piece.write_bytes, and the piece was left
        big = self.tmp / 'RomFS.img'; big.write_bytes(bytes(range(256)) * 9000); piece = self.tmp / 'logs' / 'p.piece'
        files: dict[str, bytes] = {}; pushed: list = []
        real = Path.write_bytes
        def full(p, data):   # the second piece finds the disk full partway through its write
            if p == piece and pushed: real(p, data[:1000]); raise OSError(28, 'No space left on device')
            return real(p, data)
        with mock.patch.object(ba, 'adb', self.phone_fs(files, pushed)), mock.patch.object(ba, 'CHUNK', 1 << 20), mock.patch.object(Path, 'write_bytes', full):
            with self.assertRaises(OSError): ba.push_resumable('S', big, '/r/RomFS.img', self.tmp / 'logs' / 'p.log')
        self.assertFalse(piece.exists())
        self.assertEqual(len(files['/r/RomFS.img.partial']), 1 << 20)   # the next install goes on from the piece the phone has
        def lost(c):   # an adb error that isn't a drop: the copy stops there
            if c[0] == 'push': raise ba.BuildError('adb push failed (exit status 1): no output')
            return False
        with mock.patch.object(ba, 'adb', self.phone_fs(files, pushed, lost)), mock.patch.object(ba, 'CHUNK', 1 << 20):
            with self.assertRaises(ba.BuildError): ba.push_resumable('S', big, '/r/RomFS.img', self.tmp / 'logs' / 'p.log')
        self.assertFalse(piece.exists())

    def test_a_copy_without_room_for_its_piece_on_this_computer_stops_first(self):
        big = self.tmp / 'RomFS.img'; big.write_bytes(bytes(range(256)) * 9000)
        files: dict[str, bytes] = {}; pushed: list = []
        usage = SimpleNamespace(total=1 << 40, used=1 << 40, free=(1 << 20) + ba.LOCAL_SPARE - 1)   # a byte short of a 1 MiB piece and the spare
        with mock.patch.object(ba, 'adb', self.phone_fs(files, pushed)), mock.patch.object(ba, 'CHUNK', 1 << 20), mock.patch.object(ba.shutil, 'disk_usage', return_value=usage):
            with self.assertRaisesRegex(ba.BuildError, r"this computer has 68 MB free on .+: RomFS\.img's piece needs 1 MB there for the copy to the phone \(.+p\.piece\), plus 67 MB "
                                        r'left free\. Free up 0 MB on that drive, then install again'):
                ba.push_resumable('S', big, '/r/RomFS.img', self.tmp / 'logs' / 'p.log')
        self.assertEqual(pushed, []); self.assertFalse((self.tmp / 'logs' / 'p.piece').exists())

    def test_a_folders_archive_goes_whatever_stops_its_packing(self):   # the archive cut short by a full disk while it was packed, then no room for the next
        spv = self.tmp / 'spv'; spv.mkdir()
        for i in range(ba.TAR_FILES + 1): (spv / f'{i:04}.spv').write_bytes(b'x' * 100)
        tar = self.tmp / 'logs' / 'p.tar'
        def full(self, tarinfo, fileobj=None): raise OSError(28, 'No space left on device')
        with mock.patch.object(ba.tarfile.TarFile, 'addfile', full), self.assertRaises(OSError):
            ba.push_dir('S', spv, f'{ba.REMOTE}/games/{GID}', 'spv', self.tmp / 'logs' / 'p.log', sync=True)
        self.assertFalse(tar.exists())
        usage = SimpleNamespace(total=1 << 40, used=1 << 40, free=ba.LOCAL_SPARE)
        with mock.patch.object(ba.shutil, 'disk_usage', return_value=usage), self.assertRaisesRegex(ba.BuildError, r"spv's archive needs 0 MB there for the copy to the phone"):
            ba.push_dir('S', spv, f'{ba.REMOTE}/games/{GID}', 'spv', self.tmp / 'logs' / 'p.log', sync=True)
        self.assertFalse(tar.exists()); self.assertFalse(any(c[0] == 'push' and c[-1].endswith('.tar') for c in self.cmds), self.cmds)

    def test_a_large_dlc_image_goes_on_from_what_the_phone_holds(self):   # issue #169's Booster Course Pass is gigabytes
        aoc = self.tmp / 'aoc'; aoc.mkdir(); (aoc / '1.img').write_bytes(bytes(range(256)) * 9000); (aoc / '2.img').write_bytes(b'small')
        files: dict[str, bytes] = {}; pushed: list = []; n = [0]
        def cut(c):   # the second piece of the large image: adb loses the phone
            if c[0] == 'push' and c[-1].endswith('1.img.piece'):
                n[0] += 1; return n[0] == 2
            return False
        dst = f'{ba.REMOTE}/games/{GID}/aoc'
        with mock.patch.object(ba, 'adb', self.phone_fs(files, pushed, cut)), mock.patch.object(ba, 'CHUNK', 1 << 20), mock.patch.object(ba, '_drops', 0), \
                mock.patch.object(ba, 'reacquire', lambda serial, why: serial):
            ba.push_dir('S', aoc, f'{ba.REMOTE}/games/{GID}', 'aoc', self.tmp / 'logs' / 'aoc.log', sync=True)
            self.assertEqual(files[f'{dst}/1.img'], (aoc / '1.img').read_bytes()); self.assertEqual(files[f'{dst}/2.img'], b'small')
            self.assertEqual(len([d for d, _ in pushed if d.endswith('1.img.piece')]), 3)   # three 1 MiB pieces, the cut one sent again only
            pushed.clear(); ba.push_dir('S', aoc, f'{ba.REMOTE}/games/{GID}', 'aoc', self.tmp / 'logs' / 'aoc.log', sync=True)
        self.assertEqual([d for d, _ in pushed if '1.img' in d], [])   # on the phone already: not sent again
        self.assertTrue(any('1.img: on the phone already' in m for m in self.said), self.said)

    def test_folder_script_stops_at_the_first_failure_and_must_finish(self):   # droidplay-core issue #37: "nxnative_mkdirs.sh failed:" and nothing after it
        self.push()
        script = (self.tmp / 'logs' / 'push_S/adb_push_font.mkdirs.sh').read_text(encoding='utf-8').splitlines()
        self.assertEqual(script[0], 'set -e'); self.assertEqual(script[-1], f'echo {ba.MKDIRS_DONE}')
        self.cmds.clear(); self.remote['mkdirs'] = ''   # the script printed nothing and adb reported success
        with self.assertRaisesRegex(ba.BuildError, 'folders for font were not made on the phone.*printing nothing'): self.push()
        self.assertFalse(any(c[0] == 'push' and c[-1].endswith(f'{GID}/') for c in self.cmds), self.cmds)   # the folder is not sent into nothing

    def test_a_failed_step_on_a_full_phone_says_so(self):
        self.remote = {'mkdirs': ba.BuildError('adb -s S shell sh /data/local/tmp/nxnative_mkdirs.sh failed (exit status 1): no output'), 'free': 100 * 1024}
        with mock.patch.object(ba, 'ROOM_SPARE', 0):   # the font fits: the step after it fails
            with self.assertRaisesRegex(ba.BuildError, r'(?s)exit status 1.*only 105 MB free.*RomFS\.img\.partial'): self.push()
            self.remote['free'] = 20 << 20   # 20 GB free: the error stays as it was
            with self.assertRaises(ba.BuildError) as e: self.push()
        self.assertNotIn('free', str(e.exception))
        self.remote['free'] = 100 * 1024   # with the usual spare, 105 MB stops the install before anything is copied
        with self.assertRaisesRegex(ba.BuildError, r'the phone has 105 MB free: font needs 0 MB, plus 268 MB left free for Android and the app\. Free up 164 MB'): self.push()

    def test_a_copy_that_does_not_fit_stops_before_it_starts(self):
        big = self.tmp / 'RomFS.img'; big.write_bytes(b'r' * 3_000_000)
        self.remote = {'free': 1}
        with mock.patch.object(ba, 'ROOM_SPARE', 1 << 20):
            with self.assertRaisesRegex(ba.BuildError, r'the phone has 0 MB free: RomFS\.img \(3 MB left to send\) needs 6 MB, plus 1 MB left free for Android and the app\. Free up 7 MB'):
                ba.push_resumable('S', big, f'{ba.REMOTE}/games/{GID}/RomFS.img', self.tmp / 'logs' / 'p.log')
        self.assertFalse(any(c[0] == 'push' for c in self.cmds), self.cmds)
        spv = self.tmp / 'spv'; spv.mkdir()
        for i in range(ba.TAR_FILES + 1): (spv / f'{i:04}.spv').write_bytes(b'x' * 100)
        with self.assertRaisesRegex(ba.BuildError, r'spv \(201 files, sent in archives of up to 268 MB\) needs'):
            ba.push_dir('S', spv, f'{ba.REMOTE}/games/{GID}', 'spv', self.tmp / 'logs' / 'p.log', sync=True)
        self.assertFalse(any(c[0] == 'push' for c in self.cmds), self.cmds)
        self.assertFalse((self.tmp / 'logs' / 'p.tar').exists())   # the archive made on this computer is removed too

    def test_leftovers_of_a_copy_cut_short_are_removed(self):
        flat = self.push(); dst = f'{ba.REMOTE}/games/{GID}'
        self.assertIn(f"shell rm -f '{dst}'/.*.tar '{dst}/RomFS.img.piece' '{dst}/aoc'/*.piece", flat)
        self.assertFalse(any('rm' in c and 'RomFS.img.partial' in c for c in flat), flat)   # the next copy goes on from it

    def test_install_is_an_update(self):
        apk = self.tmp / 'a.apk'; apk.write_bytes(b'apk')
        with mock.patch.object(ba, 'KEYSTORE', self.tmp / 'k.jks'):
            (self.tmp / 'k.jks').write_bytes(b'k'); ba.install('S', apk, self.tmp / 'logs')
        self.assertEqual(self.cmds[-1][:2], ['install', '-r'])
        self.assertFalse(any('uninstall' in ' '.join(c) for c in self.cmds))


if __name__ == '__main__':
    unittest.main()
