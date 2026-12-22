# Packs the Android app (no Gradle): the manifest linked by aapt2, lib/arm64-v8a/ (the loader libnxloader.so and a host per game, libdmhost_<title ID>.so), classes.dex
# from dm/android/java (javac, then d8), the self test in assets/selftest (the synthetic module of dm/android/tests/selftest_nso.py, rewritten with DM_TARGET=android),
# page-aligned by zipalign, signed by apksigner.
# Usage: build_apk.py --sdk <Android SDK> --loader <libnxloader.so> --so <libdmhost_<id>.so> [--so ...] --selftest <folder of main.patched.bin, main.fixups.tsv, ...>
#   [--so-gen2 <libdmhost8g2_<id>.so> ...] [--lib <lib*.so> ...] [--npu-module <ocn_cdsp_on*.ko> ...] [--pack <folder>] [--driver <folder>] --keystore <.jks> -o <out.apk> [--label <app name>] [--icon <icon.jpg or .png>]
#   [--build-tools 36.0.0] [--platform android-35] [--version-name <version>]
# --so-gen2: a game's host for the Snapdragon 8 Gen 2 (dm/android/gen2), which the loader starts on that chip alone; its profile goes to assets/profile8g2/, which the
#   launcher reads there. --so's host and assets/profile/ are every other phone's
# --lib: another library for lib/arm64-v8a/: libadrenotools.so and its hooks libhook_impl.so and libmain_hook.so, which DM_VK_DRIVER opens a Vulkan driver of the
#   player's through (dm/android/vk_driver.c)
# --npu-module: the NPU switch's kernel module (ocn_cdsp_on.ko for the Odin 3, ocn_cdsp_on_kalama.ko for the Odin 2 Portal, built by dm/android/CMakeLists.txt)
#   into assets/npu under its name, with its root script (dm/android/npu/npu_on.sh, npu_on_kalama.sh): the launcher loads its phone's, as root through AYN's root helper, on the
#   player's word (NpuSwitch.java)
# --driver: the Turnip driver this app carries (dm/third_party/turnip/build.sh's out folder: libvulkan_freedreno.so, meta.json, NOTICE.txt) into assets/driver/,
#   which the launcher installs on a Snapdragon 8 Gen 2 as the GPU driver section's built-in package (LauncherDriver.java), that chip's default (its profile)
# --pack: the packing app's parts, staged by dm/android/ondevice/stage_pack.py: its lib/ into lib/arm64-v8a/ (embedded Python, Capstone, the decoders, SPIRV-Tools, the
#   translator) and its assets/ into assets/pack/ (Python's library, the tools, the fonts), with which the launcher prepares a game from the player's .nup
#   (LauncherPrepare.java, PackService.java)
# The app is "Ocarina Native" (package dev.ocarinanative, its classes org.nxnative.android's) with the adaptive icon in apk/res: its launcher shows the game's own
# icon and name. NXNATIVE_ANDROID_PACKAGE gives a test build a package of its own, dev.ocarinanative.<what>, named "Ocarina Native <what>" under its icon and over
# its game list, so no two apps on a phone share a name (DroidPlay's, which this app grew from, was on several before 2026-12-15). --label and --icon name it otherwise.
# The keystore is made on first use (keytool, a debug key: alias nxnative, password "android"); keep it outside the repository.
import argparse, glob, os, re, shutil, subprocess, sys, tempfile, zipfile
from xml.sax.saxutils import quoteattr

HERE = os.path.dirname(os.path.abspath(__file__))


APP_PACKAGE, APP_NAME = 'dev.ocarinanative', 'Ocarina Native'
DRIVER_FILES = ('libvulkan_freedreno.so', 'meta.json', 'NOTICE.txt')   # --driver's folder, as assets/driver/ (LauncherDriver.BUILTIN_FILES)

def package():   # the launcher app's package: Ocarina Native's, or a test build's own (NXNATIVE_ANDROID_PACKAGE, dev.ocarinanative.debug and the like)
    return os.environ.get('NXNATIVE_ANDROID_PACKAGE') or APP_PACKAGE

def app_label(pkg):   # its name under the icon: a test build's says which ("Ocarina Native debug"), so two apps on one phone never share a name
    return APP_NAME + (' ' + pkg[len(APP_PACKAGE) + 1:] if pkg.startswith(APP_PACKAGE + '.') else '' if pkg == APP_PACKAGE else f' ({pkg})')

# The profile's Android switches a host was built with (game.py DM_GAME_ANDROID_DEFAULTS), read out of the host library itself: front_android.c g_android_profile puts
# them after a marker line, up to the string's end. The launcher reads them as assets/profile/<title ID>.txt over the game folder's defaults.txt, which the packing
# script wrote when the game's files were pushed (Launcher.profileKeys), so its choices and their defaults are this host's. None: a host from before the marker
PROFILE_MARK = b'#nxnative android profile\n'
def profile_text(lib):
    at = lib.find(PROFILE_MARK)
    if at < 0: return None
    if lib.find(PROFILE_MARK, at + 1) >= 0: sys.exit('[RED] the host library holds the Android profile marker twice')
    end = lib.find(b'\0', at)
    return lib[at:end if end >= 0 else len(lib)].decode('utf-8')

def stripper(sdk):   # the newest NDK's llvm-strip
    found = sorted(glob.glob(os.path.join(sdk, 'ndk', '*', 'toolchains', 'llvm', 'prebuilt', '*', 'bin', 'llvm-strip')),
                   key=lambda p: [int(x) if x.isdigit() else 0 for x in p.split(os.sep)[-7].split('.')])
    if not found: sys.exit(f'no llvm-strip in an NDK under {sdk}/ndk (an APK that is not debuggable carries its libraries without debug info)')
    return found[-1]


def run(*a):
    r = subprocess.run(a, capture_output=True, text=True, errors='replace')
    if r.returncode: sys.exit(f'{a[0]} failed ({r.returncode}):\n{r.stdout}{r.stderr}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sdk', required=True); ap.add_argument('--selftest', required=True, help='the self test module')
    ap.add_argument('--so', action='append', required=True, help='a game host, libdmhost_<title ID>.so (once per game)'); ap.add_argument('--loader', required=True, help='libnxloader.so')
    ap.add_argument('--so-gen2', action='append', default=[], help="a game's Snapdragon 8 Gen 2 host, libdmhost8g2_<title ID>.so (dm/android/gen2)")
    ap.add_argument('--lib', action='append', default=[], help='another native library for lib/arm64-v8a/ (libadrenotools.so and its hooks)')
    ap.add_argument('--npu-module', action='append', default=[], help='an NPU switch\'s kernel module, ocn_cdsp_on*.ko (dm/android/CMakeLists.txt), for assets/npu with its dm/android/npu/npu_on*.sh')
    ap.add_argument('--pack', help="the packing app's parts (dm/android/ondevice/stage_pack.py's out dir): lib/ and assets/")
    ap.add_argument('--driver', help="the built-in Turnip driver (dm/third_party/turnip/build.sh's out dir): libvulkan_freedreno.so, meta.json, NOTICE.txt")
    ap.add_argument('--keystore', required=True); ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--label', help="the app's name in the launcher (default: Ocarina Native, app_label)"); ap.add_argument('--icon', help="the app's launcher icon: a JPEG or PNG (the game's icon.jpg)")
    ap.add_argument('--build-tools', default='36.0.0'); ap.add_argument('--platform', default='android-35')
    ap.add_argument('--version-name', help="the app's version, as Android's settings show it (the manifest's 0.1 otherwise)")
    a = ap.parse_args()
    for so in a.so:
        n = os.path.basename(so)
        if not (n.startswith('libdmhost_') and n.endswith('.so')): sys.exit(f'--so must be a game host named libdmhost_<title ID>.so: {so}')
    for so in a.so_gen2:
        n = os.path.basename(so)
        if not (n.startswith('libdmhost8g2_') and n.endswith('.so')): sys.exit(f'--so-gen2 must be a host named libdmhost8g2_<title ID>.so: {so}')
        if n.replace('8g2_', '_', 1) not in {os.path.basename(x) for x in a.so}: sys.exit(f'--so-gen2 needs its game\'s --so too (the other phones\' host): {so}')
    for lib in a.lib:
        n = os.path.basename(lib)
        if not (n.startswith('lib') and n.endswith('.so')) or n.startswith('libdmhost') or n == 'libnxloader.so': sys.exit(f'--lib takes another lib<name>.so than a host or the loader: {lib}')
    if a.driver:
        for f in DRIVER_FILES:
            if not os.path.isfile(os.path.join(a.driver, f)): sys.exit(f'--driver: no {f} in {a.driver} (dm/third_party/turnip/build.sh)')
        with open(os.path.join(a.driver, DRIVER_FILES[0]), 'rb') as f: h = f.read(20)
        if not (h[:4] == b'\x7fELF' and h[4] == 2 and h[5] == 1 and h[18] == 183 and h[19] == 0): sys.exit(f'--driver: {DRIVER_FILES[0]} is not a 64-bit ARM library')
    bt = os.path.join(a.sdk, 'build-tools', a.build_tools)
    jar = os.path.join(a.sdk, 'platforms', a.platform, 'android.jar')
    if not os.path.exists(a.keystore):
        run('keytool', '-genkeypair', '-keystore', a.keystore, '-storepass', 'android', '-keypass', 'android', '-alias', 'nxnative',
            '-keyalg', 'RSA', '-keysize', '2048', '-validity', '10000', '-dname', 'CN=nxnative debug')
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, 'base.apk'); aapt2 = os.path.join(bt, 'aapt2')
        # the manifest with the app's label and icon: the application element's label replaced, an icon attribute added beside it (a drawable compiled by aapt2)
        with open(os.path.join(HERE, '..', 'apk', 'AndroidManifest.xml'), encoding='utf-8') as f: manifest = f.read()
        pkg = package()   # the app's package (a test build's own: NXNATIVE_ANDROID_PACKAGE); its classes keep their names
        manifest = manifest.replace('package="org.nxnative.android"', f'package="{pkg}"').replace('android:taskAffinity="org.nxnative.android.game"', f'android:taskAffinity="{pkg}.game"')
        # the label always: the application element's is replaced whole, and an app with none shows its package name
        attrs, res = f' android:label={quoteattr(a.label or app_label(pkg))}', []
        if a.icon:
            ext = os.path.splitext(a.icon)[1].lower()
            if ext not in ('.jpg', '.jpeg', '.png'): sys.exit(f'--icon must be a JPEG or PNG: {a.icon}')
            rd = os.path.join(d, 'res', 'drawable'); os.makedirs(rd); shutil.copyfile(a.icon, os.path.join(rd, 'icon' + ('.jpg' if ext == '.jpeg' else ext)))
            run(aapt2, 'compile', '--dir', os.path.join(d, 'res'), '-o', os.path.join(d, 'res.zip')); res = ['-R', os.path.join(d, 'res.zip'), '--auto-add-overlay']
            attrs += ' android:icon="@drawable/icon" android:roundIcon="@drawable/icon"'
        else:   # the app's own adaptive icon (apk/res: the ocarina on cream, with a one-colour layer for themed icons)
            run(aapt2, 'compile', '--dir', os.path.join(HERE, '..', 'apk', 'res'), '-o', os.path.join(d, 'res.zip')); res = ['-R', os.path.join(d, 'res.zip'), '--auto-add-overlay']
            attrs += ' android:icon="@mipmap/ic_launcher" android:roundIcon="@mipmap/ic_launcher"'
        if os.environ.get('NXNATIVE_ANDROID_DEBUGGABLE') == '1':   # for system traces with the app's Vulkan data (Android Performance Analyzer, Perfetto) and run-as; not for play
            attrs += ' android:debuggable="true"'
        if attrs:
            if '<application android:label="Ocarina Native"' not in manifest: sys.exit('AndroidManifest.xml: no <application android:label="Ocarina Native"> to name the app in')
            manifest = manifest.replace('<application android:label="Ocarina Native"', '<application' + attrs, 1)
        mf = os.path.join(d, 'AndroidManifest.xml')
        with open(mf, 'w', encoding='utf-8') as f: f.write(manifest)
        # the version name only: the version code stays 1, as a lower code than the installed app's would make adb refuse the update
        ver = ['--version-name', a.version_name, '--replace-version'] if a.version_name else []
        run(aapt2, 'link', '-o', base, '--manifest', mf, '-I', jar, *res, '--min-sdk-version', '29', '--target-sdk-version', '34', *ver)
        # the Java side (the touch controls, the text box): javac for Java 8 against the platform's android.jar, then d8 to classes.dex
        src = os.path.join(HERE, '..', 'java'); cls = os.path.join(d, 'classes'); os.makedirs(cls)
        javas = [os.path.join(r, f) for r, _, fs in os.walk(src) for f in fs if f.endswith('.java')]
        run('javac', '-source', '8', '-target', '8', '-Xlint:-options', '-encoding', 'UTF-8', '-bootclasspath', jar, '-d', cls, *javas)
        # d8 gets the classes as one jar: one argument, however many classes there are
        cjar = os.path.join(d, 'classes.jar')
        with zipfile.ZipFile(cjar, 'w') as z:
            for r, _, fs in os.walk(cls):
                for f in sorted(fs):
                    if f.endswith('.class'): z.write(os.path.join(r, f), os.path.relpath(os.path.join(r, f), cls).replace(os.sep, '/'))
        run(os.path.join(bt, 'd8'), '--lib', jar, '--min-api', '29', '--output', d, cjar)
        # A build that is not debuggable carries its native libraries without their debug info (llvm-strip --strip-debug): it held the paths of the
        # build (the builder's home, work and SDK folders) and two thirds of the host's size. A debuggable build keeps it for lldb and simpleperf
        strip = None if os.environ.get('NXNATIVE_ANDROID_DEBUGGABLE') == '1' else stripper(a.sdk)
        def native(z, path, name):
            if strip:
                out = os.path.join(d, 'stripped', name); os.makedirs(os.path.dirname(out), exist_ok=True)
                run(strip, '--strip-debug', '-o', out, path); path = out
            z.write(path, f'lib/arm64-v8a/{name}')
        with zipfile.ZipFile(base, 'a', zipfile.ZIP_DEFLATED) as z:
            z.write(os.path.join(d, 'classes.dex'), 'classes.dex')
            native(z, a.loader, 'libnxloader.so')
            for so in sorted(set(a.so)) + sorted(set(a.so_gen2)):
                native(z, so, os.path.basename(so))
                with open(so, 'rb') as f: prof = profile_text(f.read())
                kind, gid = os.path.basename(so)[len('libdmhost'):-len('.so')].split('_', 1)   # '' or '8g2'
                if prof is not None: z.writestr(f'assets/profile{kind}/{gid.upper()}.txt', prof)
            for lib in sorted(set(a.lib), key=os.path.basename): native(z, lib, os.path.basename(lib))
            if a.npu_module:   # the launcher loads it as root on the player's word (NpuSwitch.java): assets, not lib/ (it is no library the app maps)
                for m in sorted(set(a.npu_module), key=os.path.basename):
                    if not re.fullmatch(r'ocn_cdsp_on(_[a-z0-9]+)?\.ko', os.path.basename(m)): sys.exit(f'--npu-module takes ocn_cdsp_on*.ko: {m}')
                    z.write(m, 'assets/npu/' + os.path.basename(m))
                    sh = 'npu_on' + os.path.basename(m)[len('ocn_cdsp_on'):-len('.ko')] + '.sh'   # npu_on.sh, npu_on_kalama.sh
                    z.write(os.path.join(HERE, '..', 'npu', sh), 'assets/npu/' + sh)
            if a.driver:   # installed by the launcher into the drivers folder (LauncherDriver.java): assets, not lib/ (the host opens it through libadrenotools)
                for f in DRIVER_FILES: z.write(os.path.join(a.driver, f), 'assets/driver/' + f)
            n = 0
            for f in sorted(os.listdir(a.selftest)):
                if f.startswith('main.'): z.write(os.path.join(a.selftest, f), f'assets/selftest/{f}'); n += 1
            if not n: sys.exit(f'no self test module (main.*) in {a.selftest}')
            if a.pack:
                for f in sorted(os.listdir(os.path.join(a.pack, 'lib'))): native(z, os.path.join(a.pack, 'lib', f), f)
                for root, _, fs in sorted(os.walk(os.path.join(a.pack, 'assets'))):
                    for f in sorted(fs):   # the archives stored as they are: compressed already
                        path = os.path.join(root, f); rel = os.path.relpath(path, os.path.join(a.pack, 'assets')).replace(os.sep, '/')
                        z.write(path, f'assets/pack/{rel}', compress_type=zipfile.ZIP_STORED if f.endswith('.zip') else zipfile.ZIP_DEFLATED)
        aligned = os.path.join(d, 'aligned.apk')
        run(os.path.join(bt, 'zipalign'), '-f', '-P', '16', '4', base, aligned)   # stored entries (the pack's archives) on 4 bytes, the libraries on 16 KiB pages
        run(os.path.join(bt, 'apksigner'), 'sign', '--ks', a.keystore, '--ks-pass', 'pass:android', '--key-pass', 'pass:android', '--out', a.out, aligned)
    print(f'{a.out}: {os.path.getsize(a.out):,} bytes')

if __name__ == '__main__':
    main()
