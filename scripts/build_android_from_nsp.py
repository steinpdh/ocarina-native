# Pack Ocarina Native's game on the Mac, the developer's way to what the phone's Prepare makes (dm/android/tools/phone_pack.py): the player's NUP (or NSP / XCI files
# and prod.keys, or a dump folder) in, the app and the game's files on the phone out.
#   python scripts/build_android_from_nsp.py <NSP folder | .nup> [-k <prod.keys>] [-p <version>] [-l <language>] [--serial <adb device>] [--no-push]
#   The folder may hold the game as one NUP container (a .nup file: base game, updates and DLC), or as a dump folder (scripts/pack_dump.py), or the .nup file may
#   be given in its place: neither needs prod.keys (build_ipa_from_nsp.py reads them)
#   python scripts/build_android_from_nsp.py <NSP folder> --push-only [--keep-hosts] [--serial ...]   install the app and copy a game built before, without building it
#   python scripts/build_android_from_nsp.py --apk-only [--keep-hosts] [--serial ...]                  the app with the game's host built again from this checkout (no
#                                                                                                       game files needed), installed
#   python scripts/build_android_from_nsp.py --import-save <folder | archive> --title <title ID> [--serial ...]   a save for that game, swapped in by the app after it asks
#   python scripts/build_android_from_nsp.py --restore-backup <backup folder> [--title <title ID>] [--serial ...]   a game's save from Back up saves' copy
# The app: its launcher (dm/android/java Launcher.java) shows the game on the phone, Android/data/<PKG>/files/games/<title ID>/, and the app holds its host,
# lib/arm64-v8a/libdmhost_<title ID>.so, started by its loader (dm/android/loader.c). The host built on this computer is kept in a library (<data>/hosts/<title ID>/:
# NXNATIVE_ANDROID_DATA, else ~/.local/share/nxnative/android), which every APK is packed from (make_apk).
# --push-only and --apk-only build the host again from this checkout first (rebuild_host), so the app runs this checkout's runtime; --keep-hosts packs it as it is.
# Steps (the extraction and the rewrite are build_ipa_from_nsp.py's own, reused):
#   1. find the game profile from the title ID (dm/games/<id>): only a version and build it registers is packed, as on the phone
#   2. extract the version to pack (the newest in the folder, or -p): a NUP's or a dump's directly, NSPs with nx_extract (built with dotnet)
#   3. rewrite the code modules for Android (dm/tools/patch_nso.py with DM_TARGET=android) into <id>_build/patched_android_<version>/
#   (the shaders: split from the files the profile's shader map names, checked against its tables, translated to SPIR-V for the Vulkan replay by
#   dm/android/tools/spv_build.py)
#   4. build the game's host (dm/android, CMake + the NDK), the loader and the self test into the library, and pack the APK (dm/android/tools/build_apk.py) into <data>,
#      signed with ~/.android/ocarinanative-debug.jks (made on first use; every later build must use it to update the app); the button-icon font (make_ext_font.py)
#   5. unless --no-push: install the APK with adb (an update: the app's data, saves included, stay) and copy the rewritten modules, the RomFS (the extraction's
#      RomFS.img), any DLC and the translated shaders (one file, spv.pack) to files/games/<title ID>/, with its icon, control data, default game language
#      (defaults.txt) and game.json
# The picture comes from the Vulkan replay of NVN (dm/android/gfx_vk.c).
# Needs macOS, and: Python 3.14 with lz4, capstone, fonttools and zbic, the .NET SDK 10, the Android SDK with an NDK, CMake 3.22 and build-tools (ANDROID_HOME or
# --sdk), adb, keytool (a JDK).
import argparse, atexit, contextlib, datetime, errno, functools, hashlib, json, os, re, shutil, struct, subprocess, sys, tarfile, tempfile, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import build_ipa_from_nsp as bi   # noqa: E402
from build_ipa_from_nsp import BuildError, say   # noqa: E402

sys.path.append(str(REPO / 'dm/android/tools')); import build_apk, data_home, phone_id   # noqa: E401, E402  # pyright: ignore[reportMissingImports]  (dm/android/tools, put on the path here)
import phone_pack as pp   # noqa: E402  # pyright: ignore[reportMissingImports]  (the phone's Prepare: the shaders' pack, defaults.txt and the game language are its, made the same here)
PKG = build_apk.package()   # the launcher app's package: Ocarina Native's (dev.ocarinanative), or a test build's own (NXNATIVE_ANDROID_PACKAGE)
APP = build_apk.app_label(PKG)   # its name under its icon and over its game list ("Ocarina Native debug" for dev.ocarinanative.debug)
# One signing key for every build on this computer: an update must be signed like the installed app, and uninstalling it would delete the saves and the game files on the phone
KEYSTORE = Path(os.environ['NXNATIVE_ANDROID_KEYSTORE']) if os.environ.get('NXNATIVE_ANDROID_KEYSTORE') else Path.home() / '.android' / 'ocarinanative-debug.jks'   # Ocarina Native's own key (DroidPlay's is nxnative-debug.jks)
# The letters of the button-icon font (make_ext_font.py): macOS's Arial Rounded Bold. The phone's Prepare takes the fonts the APK carries instead (dm/android/ondevice/make_fonts.sh)
LETTER_FONTS = ['/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf']
# The standard shared font (hle_sdk16.c: every font type but the Nintendo extension), copied into <id>_build/font/standard.ttf: STD_FONT names one, else the first of these.
# It must be a hinted TrueType font. Android's own Roboto has no TrueType hinting, and Super Smash Bros. Ultimate crashed at boot on it (main+0x7caa0); Roboto with empty
# cvt / fpgm / prep tables crashed too, while Arial stripped of everything but its hinting booted
STANDARD_FONTS = ['/System/Library/Fonts/Supplemental/Arial Unicode.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf']
REMOTE = f'/sdcard/Android/data/{PKG}/files'
# libadrenotools and its hooks (dm/android/CMakeLists.txt), in every APK: DM_VK_DRIVER opens a Vulkan driver of the player's through them (dm/android/vk_driver.c), so trying
# one needs no other build. Built beside the loader, and kept with it in the library
VK_DRIVER_LIBS = ('libadrenotools.so', 'libhook_impl.so', 'libmain_hook.so', 'libfile_redirect_hook.so', 'libbinder36_hook.so')
NPU_MODULES = ('ocn_cdsp_on.ko', 'ocn_cdsp_on_kalama.ko')   # the NPU switch's kernel module (dm/android/npu) for the Odin 3 and for the Odin 2 Portal, in every APK's assets: the launcher loads its phone's on the player's word


def data_dir(): return data_home.data_dir()   # the library of game hosts, the loader, the self test and the APK (dm/android/tools)


def sdk_dir(arg):   # --sdk, the environment, then where Android Studio puts it
    for c in (arg, os.environ.get('ANDROID_HOME'), os.environ.get('ANDROID_SDK_ROOT'), os.path.expanduser('~/Library/Android/sdk')):
        if c and (Path(c) / 'platform-tools').is_dir(): return Path(c)
    raise BuildError('Android SDK not found: give --sdk or set ANDROID_HOME')


def tool_paths(sdk_arg=None):   # the SDK's platform-tools on PATH for adb, last and only when PATH has no such entry yet (a computer's own adb and its server stay)
    try: tools = sdk_dir(sdk_arg) / 'platform-tools'
    except BuildError: return
    path = [p for p in os.environ.get('PATH', '').split(os.pathsep) if p]
    if str(tools) not in path: os.environ['PATH'] = os.pathsep.join(path + [str(tools)])


tool_paths()


def newest(d, what):
    vs = sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: [int(x) if x.isdigit() else 0 for x in p.name.split('.')]) if d.is_dir() else []
    if not vs: raise BuildError(f'no {what} in {d}')
    return vs[-1]


def build_nx_extract(work, logs, env):
    """build_ipa_from_nsp.py's, built once per version of its source into <data>/tools/nx_extract-<digest>, which every run then takes (a dotnet build per folder,
    several at once writing the project's obj/, otherwise). work is unused (that script's builder put it there)"""
    src = REPO / 'dm/tools/nx_extract'; name = 'nx_extract'
    h = hashlib.sha256()
    for p in sorted(src.rglob('*')):
        rel = p.relative_to(src)
        if p.is_file() and not {'bin', 'obj'} & set(rel.parts): h.update(rel.as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    out = data_dir() / 'tools' / f'nx_extract-{h.hexdigest()[:16]}'
    if (out / name).is_file(): return out / name
    with tempfile.TemporaryDirectory(prefix='nx_extract_') as tmp:   # built outside and copied in, as that script does: MSBuild breaks on an apostrophe in the path
        # obj/ (the restore's and the compiler's files) goes there too, not into the project (a tree it can't write stopped the restore with "Permission denied").
        # The trailing separator is MSBuild's rule for this property
        t, obj = Path(tmp) / 'out', Path(tmp) / 'obj'
        bi.run(['dotnet', 'build', src, '-c', 'Release', '-o', t, f'-p:BaseIntermediateOutputPath={obj}{os.sep}', '-v', 'quiet', '-nologo'],
               logs / 'nx_extract_build.log', env=env)
        if not (t / name).exists(): raise BuildError(f'nx_extract built without an executable (see {logs / "nx_extract_build.log"})')
        part = out.with_name(f'{out.name}.{os.getpid()}'); bi.rmtree(part); shutil.copytree(t, part)
        try: os.replace(part, out)
        except OSError: bi.rmtree(part)   # another run put the same build there meanwhile
    return out / name


# build_ipa_from_nsp.py builds nx_extract itself wherever it reads packages (package_reader, which scan() uses): this script's builder takes its place for the whole run
bi.build_nx_extract = lambda repo, work, logs, env: build_nx_extract(work, logs, env)


def build_host(sdk, game_id, work, logs, env):   # → (the game's host, the loader, the NDK); VK_DRIVER_LIBS beside them
    ndk = newest(sdk / 'ndk', 'NDK'); cm = newest(sdk / 'cmake', 'CMake') / 'bin'
    bdir = work / 'android_host'
    # a build folder set up from another checkout (a worktree, a clone that moved): cmake refuses a cache made for another source folder, so that one starts afresh
    cache = bdir / 'CMakeCache.txt'
    if cache.is_file():
        m = re.search(r'^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$', cache.read_text(encoding='utf-8', errors='replace'), re.M)
        if m and Path(m.group(1).strip()).resolve() != (REPO / 'dm/android').resolve(): shutil.rmtree(bdir)
    bi.run([cm / 'cmake', '-G', 'Ninja', '-S', REPO / 'dm/android', '-B', bdir, f'-DCMAKE_MAKE_PROGRAM={cm / "ninja"}',
            f'-DCMAKE_TOOLCHAIN_FILE={ndk / "build/cmake/android.toolchain.cmake"}', '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-29',
            f'-DGAME={game_id}', f'-DPython3_EXECUTABLE={sys.executable}'], logs / 'android_cmake.log', env=env)
    bi.run([cm / 'ninja', '-C', bdir, 'dmhost_app', 'nxloader', *[n[3:-3] for n in VK_DRIVER_LIBS], *[m[:-3] for m in NPU_MODULES]], logs / 'android_host.log', env=env)
    build_host_gen2(ndk, cm, game_id, work, logs, env, bdir)
    return bdir / f'libdmhost_{game_id}.so', bdir / 'libnxloader.so', ndk


# The Snapdragon 8 Gen 2's own host (dm/android/gen2): this checkout's dm/ copied to <work>/gen2_src with host.patch over it, built in <work>/android_host_gen2 and put
# beside the other phones' host as libdmhost8g2_<title ID>.so. The checkout itself is not touched, so the host every other phone runs is built from it as if there were no patch
GEN2_PATCH = REPO / 'dm/android/gen2/host.patch'
def gen2_name(so): return so.with_name(so.name.replace('libdmhost_', 'libdmhost8g2_', 1))

def gen2_tree(src, logs, env):   # → src, made anew: the unpatched files keep their times, so a build after this one compiles only the patched ones again
    shutil.rmtree(src, ignore_errors=True); src.mkdir(parents=True)
    shutil.copytree(REPO / 'dm', src / 'dm', symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '.DS_Store', 'host.patch'))
    git = lambda *a: subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True).stdout.strip()
    if (REPO / 'VERSION').is_file(): shutil.copyfile(REPO / 'VERSION', src / 'VERSION')
    elif (v := git('describe', '--tags')): (src / 'VERSION').write_text(v + '\n')
    if re.fullmatch(r'[0-9a-f]{40}', h := git('rev-parse', 'HEAD')): (src / 'dm/android/tools/build_commit').write_text(h + '\n')   # build_stamp.py: the copy is no checkout
    # git apply looks for a checkout around it and then passes over files outside it: none is to be found from here
    bi.run(['git', 'apply', '--whitespace=nowarn', GEN2_PATCH], logs / 'android_gen2_patch.log', env=dict(env, GIT_CEILING_DIRECTORIES=str(src.resolve().parent)), cwd=src)
    return src


def build_host_gen2(ndk, cm, game_id, work, logs, env, out):
    bdir, st = work / 'android_host_gen2', work / 'android_host_gen2/patch.sha256'
    h = hashlib.sha256(GEN2_PATCH.read_bytes()).hexdigest()
    if not st.is_file() or st.read_text().strip() != h: shutil.rmtree(bdir, ignore_errors=True)   # a file the patch no longer changes is older than its object
    src = gen2_tree(work / 'gen2_src', logs, env)
    bi.run([cm / 'cmake', '-G', 'Ninja', '-S', src / 'dm/android', '-B', bdir, f'-DCMAKE_MAKE_PROGRAM={cm / "ninja"}',
            f'-DCMAKE_TOOLCHAIN_FILE={ndk / "build/cmake/android.toolchain.cmake"}', '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-29',
            f'-DGAME={game_id}', f'-DPython3_EXECUTABLE={sys.executable}'], logs / 'android_gen2_cmake.log', env=env)
    st.write_text(h + '\n')
    bi.run([cm / 'ninja', '-C', bdir, 'dmhost_app'], logs / 'android_gen2_host.log', env=env)
    so = gen2_name(out / f'libdmhost_{game_id}.so'); shutil.copyfile(bdir / so.name, so); return so


def build_selftest(ndk, work, logs, env):
    bin_ = next((ndk / 'toolchains/llvm/prebuilt').iterdir()) / 'bin'
    d = work / 'android_selftest'; d.mkdir(parents=True, exist_ok=True)
    bi.run([sys.executable, REPO / 'dm/android/tests/selftest_nso.py', bin_ / 'clang', bin_ / 'llvm-objcopy', d / 'main.nso'], logs / 'android_selftest.log', env=env)
    bi.run([sys.executable, REPO / 'dm/tools/patch_nso.py', d / 'main.nso', d / 'patched', 'main'], logs / 'android_selftest_rewrite.log', env=env)
    return d / 'patched'


def button_font(work, logs, env):   # the Nintendo extension shared font's stand-in (hle_sdk16.c: button icons at their private-use code points), into <id>_build/font
    font = work / 'font'; ttf = font / 'nintendo_ext.ttf'
    letters = next((f for f in LETTER_FONTS if Path(f).is_file()), None)
    if not letters: raise BuildError('no letter font for the button icons: ' + ', '.join(LETTER_FONTS))
    if not bi._importable('fontTools'): raise BuildError(f'the current Python ({sys.executable}) is missing fontTools (pip install fonttools)')
    font.mkdir(parents=True, exist_ok=True)
    bi.run([sys.executable, REPO / 'dm/tools/make_ext_font.py', ttf, letters], logs / 'make_ext_font.log', env=env)
    standard_font(font)
    return font


def hinted(path):   # a TrueType font with hinting programs (STANDARD_FONTS)
    try:
        from fontTools.ttLib import TTFont
        f = TTFont(path, lazy=True); return 'glyf' in f and 'fpgm' in f and 'prep' in f
    except Exception: return False


def standard_font(font):   # <font>/standard.ttf: a hinted TrueType font; without one the device falls back to its own Roboto, on which some games crash
    dst = font / 'standard.ttf'
    named = os.environ.get('STD_FONT')
    cands = [named] if named else [f for f in STANDARD_FONTS if Path(f).is_file()]
    src = next((f for f in cands if hinted(f)), None)
    if not src:
        dst.unlink(missing_ok=True)
        say(f'[RED] no hinted TrueType font for the standard shared font ({"STD_FONT=" + named + " is not one" if named else "none of " + ", ".join(STANDARD_FONTS)}): '
            "the game uses the device's Roboto, on which Super Smash Bros. Ultimate crashes at boot. Set STD_FONT to a hinted .ttf")
        return
    if not dst.is_file() or dst.stat().st_size != Path(src).stat().st_size: shutil.copyfile(src, dst)


# A full disk as a tool's log shows it: the system's strerror, as Python and .NET (the translator) print it, or spv_build.py's own line ("the disk is full")
DISK_FULL = re.compile(r'No space left on device|The disk is full|\[Errno 28\]|ENOSPC', re.I)
LOW_DISK = 1 << 30   # a step that failed with less than this free on its drive is taken for one that ran out of space
_work = None   # the game's <id>_build once main knows it: the folder a full disk's message names when the error names no file (a write to an open file names none)


def drive_of(p):   # the drive a path is on: the volume's mount point
    p = Path(os.path.abspath(p))
    while not os.path.ismount(p) and p != p.parent: p = p.parent
    return str(p)


def free_on(p):   # bytes free on the drive of path p (its nearest existing folder), or None
    p = Path(os.path.abspath(p))
    while not p.exists() and p != p.parent: p = p.parent
    try: return shutil.disk_usage(p).free
    except OSError: return None


def disk_full(path):
    """What to say when this computer ran out of space writing under path (a file or folder; None: unknown): the drive, what it has free, what to free. A build
    ended in a traceback, OSError: [Errno 28] (droidplay-core#307), which named neither the drive nor what had filled it"""
    where = f'{drive_of(path)} ' if path else ''
    free = free_on(path) if path else None
    text = (f'This computer ran out of disk space: the drive {where}' + (f'has {size_text(free)} free' if free is not None else 'is full') +
            (f' (writing {path})' if path else '') + '. Free some space on it, or move the game\'s folder to a drive with more room, then build again: the steps already '
            'done are kept. A game\'s <title ID>_build folder beside its files holds its extracted files and translated shaders, so deleting the folder of a game you no '
            'longer build frees that much.')
    try: old = [d for d in Path(tempfile.gettempdir()).glob('spv_*') if d.is_dir()]
    except OSError: old = []
    if old:   # before spv_build.py kept them under WORK, every failed translation left one in the system's temp folder, tens of GB for a big game
        text += f' {len(old)} spv_… folder{"s" if len(old) > 1 else ""} in {tempfile.gettempdir()} {"were" if len(old) > 1 else "was"} left by failed shader translations of earlier versions: nothing uses them, so delete them.'
    return text


def filled(text):
    """The path a full disk's lines in a log name, or None: the folder spv_build.py's own line says it couldn't write, else the file of the last error that names one
    (Python's OSError and .NET's IOException end in : '<path>'). spv_build.py's temporary folder can be on another drive than <id>_build: a small drive mounted at
    <id>_build/tmp filled, and the message named <id>_build's drive, with its 755 GB free"""
    m = re.search(r'^\[RED\] spv_build: the disk is full: .* The drive with (.+?) has (?:[\d.]+ GB free|no free space it could read)', text, re.M)
    if m: return m.group(1)
    for ln in reversed(text.splitlines()):
        if DISK_FULL.search(ln) and (q := re.search(r": '([^']+)'\s*$", ln)): return q.group(1)
    return None


def translation_stopped(work, log):   # what build_shaders adds when spv_build.py stopped: its own reason (a [RED] spv_build: line), and a full disk's message when the disk filled
    try: text = log.read_text(errors='replace')
    except OSError: text = ''
    own = [l[6:] for l in text.splitlines() if l.startswith('[RED] spv_build: ')]
    where = filled(text) or work
    free = free_on(where)
    full = DISK_FULL.search(text) or (free is not None and free < LOW_DISK)
    return ''.join(f'{l}\n' for l in own[-1:]) + (f'{disk_full(where)}\n' if full else '')


def build_shaders(sv, dirs, work, logs, env, g, dlc_roms=()):
    """The game's NVN shaders for the Vulkan replay: the split (build_ipa_from_nsp.py split_shaders, of only the files the profile's shader map names, as on the phone,
    checked against the profile's tables), then dm/android/tools/spv_build.py (the in-repository translator, dmsh_xlate_bin's dll run by dotnet) into <work>/spv →
    that folder (None when there are none). A split that fails stops the build: packed without shaders, AI: The Somnium Files played its sound over a black screen
    (droidplay-core#218). A translation that stops (spv_build.py's exit code) stops it too: the shaders done by then are an arbitrary part of the game's, and packed
    with them the game would draw some scenes and play others' sound over a black screen, as #218's did; a build went on to the install after its translation
    stopped on a full disk (droidplay-core#307). A shader the translator can't handle is a [RED] line in the log, not a stop"""
    if not sv: return None
    sh = work / 'shader'
    try: bi.split_shaders(sys.executable, REPO, [bi.rfs.source(dirs[v]) for v in sv], [dirs[v] / 'ExeFS/main' for v in sv], sh / 'pkg', env, logs, g,   # its own stage (a DLC's shaders too)
                          dlc_roms=dlc_roms)   # first only the files the shader map names
    except BuildError as e:
        raise BuildError(f'{e}\nThe game is not packed: without its shaders it would play its sound over a black screen. Check that the folder holds the versions game profile '
                         f'{g.id} registers (its game.tsv); if it does, report this build with {logs / "shader_split.log"}') from e
    bi.PROG.stage('shaders for Vulkan', step='translating')
    out = work / 'spv'
    def counted(ln):   # spv_build.py's 'progress: <done>/<total>': the shaders left to translate in this run (droidplay-core#307, a translation of hours showed no count)
        if m := re.fullmatch(r'progress: (\d+)/(\d+)', ln): bi.PROG.set(done=int(m[1]), total=int(m[2]), unit='shaders')
        elif ln.startswith('step: '): bi.PROG.set(step=ln[6:].strip())   # the steps after the first pass, each counted again (droidplay-core#437: 100 % for an hour)
    try: bi.run([sys.executable, REPO / 'dm/android/tools/spv_build.py', sh / 'pkg', out, '--xlate', REPO / 'dm/gfx/tools/dmsh_xlate_bin/dmsh_xlate.dll',
                 '--facts', g.table('shader_facts.tsv')], logs / 'spv_build.log', env=env, on_line=counted)
    except BuildError as e:
        why = translation_stopped(work, logs / 'spv_build.log')
        if why.startswith('spv_build: not enough free space'): raise BuildError(f'{e}\n{why}The game is not packed: its shaders were not translated.') from e   # spv_build.py's check, before it started
        raise BuildError(f'{e}\n{why}Shader translation failed, so the game is not packed: with only the shaders translated so far, some of its scenes would draw nothing. '
                         f'The shaders that were translated are kept for the next build. Report this build with {logs / "spv_build.log"}') from e
    last = [l for l in (logs / 'spv_build.log').read_text(errors='replace').splitlines() if l.startswith('spv_build:')]
    bi.PROG.end(last[-1][11:] if last else str(out))
    return out


# ---------------- The library: the game's host, and the loader, VK_DRIVER_LIBS and the self test the APK is packed with ----------------
# <data>/hosts/<title ID>/: the game's host, libdmhost_<title ID>.so, the Snapdragon 8 Gen 2's, libdmhost8g2_<title ID>.so, and meta.json (its name, version, display version, NSP folder and when it was built), whose name
# make_apk says. <data>/loader and <data>/selftest: those of the latest build, which do not depend on the game
def library_add(gid, so, loader, selftest, meta):
    d = data_dir() / 'hosts' / gid; d.mkdir(parents=True, exist_ok=True)
    for s in (so, gen2_name(so)):   # (the 8 Gen 2's host with it)
        if s.is_file(): tmp = d / f'.{s.name}.{os.getpid()}'; shutil.copyfile(s, tmp); os.replace(tmp, d / s.name)
        else: (d / s.name).unlink(missing_ok=True)
    tmp = d / f'meta.{os.getpid()}.json'; tmp.write_text(json.dumps(dict(meta, built=datetime.datetime.now().isoformat(timespec='seconds')), indent=1), encoding='utf-8')
    os.replace(tmp, d / 'meta.json')
    library_loader(loader, selftest)


def library_loader(loader, selftest):   # the loader, VK_DRIVER_LIBS and the self test of the latest build: they do not depend on the game
    lib = data_dir()
    (lib / 'loader').mkdir(exist_ok=True); shutil.copyfile(loader, lib / 'loader' / loader.name)
    for f in driver_libs(loader.parent) + npu_module(loader.parent)[1::2]: shutil.copyfile(f, lib / 'loader' / f.name)
    st = lib / 'selftest'; shutil.rmtree(st, ignore_errors=True); shutil.copytree(selftest, st)


def rebuild_host(sdk, gid, logs, env):
    """The library's host of game gid built again from this checkout with its profile (dm/games/<gid>), with no game files, in <data>/host_build (not the game's
    <id>_build, which may be on a drive that is unplugged), and the loader and the self test with it: --push-only and --apk-only pack this checkout's runtime, as a
    build does. A host is built with its profile compiled in (dm/android/CMakeLists.txt GAME, game.py header), so a runtime fix reaches the phone only through it"""
    meta = library().get(gid, (None, {}))[1]
    bi.PROG.stage('game host', step=f'{meta.get("name") or gid}: built again from this checkout (no game files needed)')
    work, logs = data_dir() / 'host_build', logs / 'hosts' / gid; logs.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in env.items() if k not in ('DM_GAMES_DIR', 'DM_GAMES_FIRST')}   # the repository's profile, whatever the console set
    with folder_lock(work, lambda: say('waiting for another build of the game host on this computer to finish')):
        so, loader, ndk = build_host(sdk, gid, work, logs, env)
        # the self test's module rewritten for Android, as a build's is (its x18 thread slots: nso_asm.py), whatever environment --apk-only started in
        library_add(gid, so, loader, build_selftest(ndk, work, logs, dict(env, DM_TARGET='android', PYTHONUTF8='1')), meta)
    bi.PROG.end(str(so))


@contextlib.contextmanager
def folder_lock(d, say_wait):   # one host build at a time in <data>/host_build: two (two phones, two sessions) would build in one CMake folder at once
    sys.path.insert(0, str(REPO / 'dm/android/tools')); import device_lock   # pyright: ignore[reportMissingImports]
    d.mkdir(parents=True, exist_ok=True); f = open(d / '.lock', 'a+', encoding='utf-8'); told = False
    try:
        while not device_lock._try_lock(f):
            if not told: say_wait(); told = True
            time.sleep(2)
        yield
    finally: f.close()


def built_before(game, patched, font):   # what --push-only takes from an earlier build and is missing: the extraction (its ExeFS; a Switch 2
    # .nup's has no control.nacp, which this asked for, so a NUP game could never be installed apart from its build), the rewritten code, the font
    return [p for p in (game / 'ExeFS', patched / 'main.fixups.tsv', font) if not p.exists()]


def driver_libs(d):   # VK_DRIVER_LIBS in a folder: a library made before they were built has none, and its APK goes without (DM_VK_DRIVER then logs that they are missing)
    return [d / n for n in VK_DRIVER_LIBS if (d / n).is_file()]


def npu_module(d):   # --npu-module for build_apk.py for each of NPU_MODULES the folder has (a library made before one was built has none: its APK goes without that switch)
    return [x for m in NPU_MODULES if (d / m).is_file() for x in ('--npu-module', d / m)]


def library():   # {title ID: (host, meta)} of the hosts built on this computer
    out = {}
    for d in sorted((data_dir() / 'hosts').glob('*')):
        so = d / f'libdmhost_{d.name}.so'
        if so.is_file():
            try: meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
            except (OSError, ValueError): meta = {}
            out[d.name] = (so, meta)
    return out


def core_version():   # the app's version: git describe of this checkout
    try: r = subprocess.run(['git', '-C', str(REPO), 'describe', '--tags', '--always'], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired): return None
    return (r.stdout.strip().removeprefix('v') or None) if r.returncode == 0 else None


# The Turnip driver the APK carries (dm/third_party/turnip/build.sh: Mesa's release, built for Android's KGSL): built into the library once, and again when the build
# script, its notice or its patches change (their hash in build.stamp). The launcher installs it on a Snapdragon 8 Gen 2 alone, whose profile makes it the default there
# (DM_VK_DRIVER@ayn.kalama: Qualcomm's driver runs out of memory at Hyrule Field). A build that fails (no network for Mesa's release or Mako, no bison 3)
# packs the APK without it, said in red: those phones then start on their own driver
TURNIP = REPO / 'dm/third_party/turnip'
def turnip_driver(logs, env):   # → the folder for build_apk.py --driver, or None
    out = data_dir() / 'driver'; st = out / 'build.stamp'
    stamp = hashlib.sha256(b''.join(p.read_bytes() for p in [TURNIP / 'build.sh', TURNIP / 'notice.py', *sorted(TURNIP.glob('patches/*.patch'))])).hexdigest()[:16]
    if st.is_file() and st.read_text().strip() == stamp and all((out / f).is_file() for f in build_apk.DRIVER_FILES): return out
    st.unlink(missing_ok=True)
    if bi.run(['zsh', TURNIP / 'build.sh', data_dir() / 'turnip', out], logs / 'android_turnip.log', env=env, fatal=False):
        say(f'[RED] the built-in Turnip driver was not built (its log: {logs / "android_turnip.log"}): the app goes without it, and the Snapdragon 8 Gen 2 handhelds start on their own driver')
        return None
    st.write_text(stamp + '\n'); return out


def make_apk(sdk, logs, env):   # the app with the library's host → this run's own copy, which it installs; the library's nxnative.apk becomes the same app
    lib = data_dir(); hosts = library()
    loader, st = lib / 'loader' / 'libnxloader.so', lib / 'selftest'
    if not hosts or not loader.is_file() or not st.is_dir(): raise BuildError(f'no game host built on this computer yet ({lib}): build a game first')
    KEYSTORE.parent.mkdir(parents=True, exist_ok=True)
    # Packed under a name of this process's own: two builds in parallel (other sessions, other phones) packed and installed the one nxnative.apk, so a build's install
    # could get the other's half-written file (apksigner failed with "offset (16777216) > source size (0)")
    apk, own = lib / 'nxnative.apk', lib / f'nxnative.{os.getpid()}.apk'
    atexit.register(own.unlink, missing_ok=True)
    drv = turnip_driver(logs, env)   # the built-in Turnip driver (LauncherDriver.BUILTIN), or None
    bi.run([sys.executable, REPO / 'dm/android/tools/build_apk.py', '--sdk', sdk, '--loader', loader, *[x for so, _ in hosts.values() for x in ('--so', so)],
            *[x for so, _ in hosts.values() if gen2_name(so).is_file() for x in ('--so-gen2', gen2_name(so))],
            *[x for f in driver_libs(loader.parent) for x in ('--lib', f)], *npu_module(loader.parent), '--selftest', st, '--keystore', KEYSTORE, '-o', own,
            *(['--pack', lib / 'pack'] if (lib / 'pack/assets/version.txt').is_file() else []),   # the packing app's parts, when staged there (dm/android/ondevice/stage_pack.py)
            *(['--driver', drv] if drv else []),
            *(['--version-name', v] if (v := core_version()) else [])], logs / 'android_apk.log', env=env)
    if own.is_file(): tmp = lib / f'.nxnative.{os.getpid()}.apk'; shutil.copyfile(own, tmp); os.replace(tmp, apk)   # whole or not at all, for anyone who takes it from there
    names = [m.get('name') or gid for gid, (_, m) in hosts.items()]
    say(f'app: {", ".join(names)} ({apk})')
    return own


# ---------------- The phone ----------------
WAIT_DEVICE = 0.0   # --wait-device


_keys = {}   # serial → the phone's ID, or None when it gave none: asked once a run


def phone_key(serial):   # the phone's stable ID (dm/android/tools/phone_id.py), or its serial when it gives none: what its lock and its logs folder are named after,
    # so a phone on a cable and on Wi-Fi at once is one device with one lock, and a Wi-Fi phone keeps its folder when its port changes
    if serial not in _keys:
        try: _keys[serial] = phone_id.from_props(adb(serial, 'shell', phone_id.ID_CMD, check=False, timeout=15))
        except (OSError, BuildError): _keys[serial] = None   # no adb at all, or no phone: the step that needs it says so
    return _keys[serial] or serial


@contextlib.contextmanager
def phone(serial, what):   # the device to this build while it installs or runs something there (dm/android/tools/device_lock.py): a bench's runs on it, or another build's
    # install, would be force-stopped by this one, and this one's by them. Not held while it builds on the computer
    sys.path.insert(0, str(REPO / 'dm/android/tools')); import device_lock   # pyright: ignore[reportMissingImports]
    try: lock = device_lock.held(phone_key(serial), what, WAIT_DEVICE, say); lock.__enter__()
    except device_lock.DeviceBusy as e: raise BuildError(str(e)) from None
    try: yield
    finally: lock.__exit__(None, None, None)


def pick_device():
    """The one device adb lists as ready ('device'): an offline Wi-Fi entry left from an earlier connection does not count, and a phone on a cable and on Wi-Fi
    at once is one device, used over the cable"""
    rows = phone_id.devices(subprocess.run(['adb', 'devices'], capture_output=True, text=True, errors='replace').stdout)
    ready = [d['serial'] for d in rows if d['state'] == 'device']
    if len(ready) > 1: ready = [d['serial'] for d in phone_id.one_per_phone([{'serial': r, 'id': phone_key(r)} for r in ready])]
    if len(ready) == 1: return ready[0]
    listed = ', '.join(f'{d["serial"]} ({d["state"]}{": " + d["why"] if d["why"] else ""})' for d in rows) or 'none'
    raise BuildError(f'{len(ready)} adb devices ready ({listed}): connect one, or pick it with --serial')


class PhoneLost(BuildError):   # adb lost the phone, or the phone stopped answering, as opposed to a command that failed: survives_drops waits for it and goes on
    def __init__(self, msg, why):
        super().__init__(msg); self.why = why


# adb's own words when it has lost the phone, not the command's: a Wi-Fi phone that slept, roamed or restarted wireless debugging, or a cable that came out
LOST = re.compile(r"device '[^']*' not found|device offline|device still (connecting|authorizing)|no devices/emulators found|error: closed|connection reset|"
                  r"broken pipe|protocol fault|failed to (read|write|get feature set)|unexpected eof|connect failed", re.I)
SHELL_SECS = 120        # a shell step's longest wait: ours take seconds, and a phone gone silent over Wi-Fi held the build at one percentage until TCP gave up (minutes)
COPY_RATE = 512 << 10   # bytes a second: a copy slower than this (a tenth of a poor Wi-Fi link) counts as lost, so its wait is 60 s plus its bytes at this rate
STALL_SECS = 90         # a copy whose byte count stops growing for this long is stopped and counted as lost (counting), well before its own wait runs out
_now = {}               # the serial a run took the phone on → the one it answers on since it came back (reacquire): every later call goes there
_running, _running_lock = set(), threading.Lock()   # the adb processes running now, for the stall watchdog to stop


def adb_timeout(a):   # a call's longest wait, in seconds
    if a[:1] in (('push',), ('install',)):   # its local files' bytes at COPY_RATE (a push's last argument is the phone's path)
        n = sum(sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) if p.is_dir() else p.stat().st_size if p.is_file() else 0
                for p in (Path(str(x)) for x in (a[1:-1] if a[0] == 'push' else a[1:])))
        return 60 + n / COPY_RATE
    return SHELL_SECS


def run_adb(args, log=None, check=True, timeout=None):   # adb with these arguments (-s <serial> among them, as given) → its output
    cmd = ['adb'] + [str(x) for x in args]
    a = tuple(cmd[3:] if cmd[1:2] == ['-s'] else cmd[1:])
    t = adb_timeout(a) if timeout is None else timeout
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace')
    with _running_lock: _running.add(p)
    try: out, err = p.communicate(timeout=t)
    except subprocess.TimeoutExpired:
        p.kill(); out, err = p.communicate(); p.stalled = f'no answer from the phone in {t:.0f} s'   # pyright: ignore[reportAttributeAccessIssue]
    finally:
        with _running_lock: _running.discard(p)
    if log: log.write_text(out + err)
    text, stalled = (out + err).strip(), getattr(p, 'stalled', '')
    if stalled or (p.returncode and (LOST.search(text) or (p.returncode == 255 and not text))):
        why = stalled or (text.splitlines()[-1][:200] if text else f'exit status {p.returncode} with no output')
        raise PhoneLost(f'{" ".join(cmd)}: adb lost the phone: {why}', why)
    # the exit status too: a step that printed nothing left only "failed:" (droidplay-core issue #37), with no way to tell a missing program (127), adb losing the phone (255)
    # and a command that failed (1)
    if p.returncode and check: raise BuildError(f'{" ".join(cmd)} failed (exit status {p.returncode}): {text[-400:] if text else "no output"}')
    return out


def adb(serial, *a, log=None, check=True, timeout=None):   # timeout: the longest wait in seconds (default adb_timeout); PhoneLost when adb loses the phone, whatever check
    serial = _now.get(serial, serial)
    return run_adb((['-s', serial] if serial else []) + list(a), log=log, check=check, timeout=timeout)


def stop_stalled(why):   # the stall watchdog's (counting): every adb process running now is stopped, and its call raises PhoneLost
    with _running_lock: ps = list(_running)
    for p in ps:
        if p.poll() is None: p.stalled = why; p.kill()


# ---------------- A phone lost on the way ----------------
# Over Wi-Fi a phone drops off when it sleeps, roams to another access point or restarts wireless debugging (a new port), and comes back as the same serial, as
# another address, or by its mDNS name. An install waits for it by its ID (phone_key), connects to it again where it can, and takes the step it was on again
RECONNECT_WAIT = 180.0   # --reconnect-wait: how long a lost phone is waited for before the install stops
MAX_DROPS = 5            # more losses than this in a row with nothing copied between them stop the run: the link is too poor to finish over. A count per run
# stopped a real one: Link's Awakening over a Wi-Fi link that dropped after every few 256 MiB pieces, 5.9 of its 6.2 GB on the phone and still moving
_drops, _streak, _progress, _streak_at = 0, 0, 0, -1   # losses this run; losses in a row; pieces copied so far (moved); _progress at the last loss


def moved():   # a piece of a large copy reached the phone: the next loss starts a new run of them
    global _progress; _progress += 1


def ask_id(serial):   # a serial adb lists now → the phone's ID, or None; kept only when it answered
    if _keys.get(serial): return _keys[serial]
    try: pid = phone_id.from_props(run_adb(['-s', serial, 'shell', phone_id.ID_CMD], check=False, timeout=10))
    except BuildError: return None
    if pid: _keys[serial] = pid
    return pid


def answers(serial):
    try: return run_adb(['-s', serial, 'shell', 'echo ok'], check=False, timeout=10).strip() == 'ok'
    except BuildError: return False


def reacquire(serial, why):   # → the serial the phone answers on once it is back (every later call goes there); BuildError after RECONNECT_WAIT
    phone_key(serial); want, cur = _keys.get(serial), _now.get(serial, serial)   # want: the ID read when the run took the phone (a USB phone's is its serial)
    usb = not phone_id.wifi(cur)
    how = 'plug it back in' if usb else 'wake it, and keep it on the same network as this computer with Wireless debugging on'
    say(f'[RED] adb lost the phone ({why}): waiting up to {RECONNECT_WAIT:.0f} s for it to come back ({how}); the copy goes on from there')
    end = time.monotonic() + RECONNECT_WAIT
    while True:
        bi.PROG.set(note=f'waiting for the phone to come back: {how}')
        try: listed = {r[0]: r[1] for r in (ln.split() for ln in run_adb(['devices'], check=False, timeout=15).splitlines()[1:]) if len(r) > 1}
        except BuildError: listed = {}
        for s, st in listed.items():   # its own serial again (a cable plugged back in, a connection that came back), or another one with its ID (a new port, its mDNS name)
            if st == 'device' and (s == cur or (want and ask_id(s) == want)) and answers(s):
                _now[serial] = s; say('the phone is back' + ('' if s == cur else f' as {s}') + ': going on'); return s
        if not usb:   # a connection adb still lists that answers nothing is dropped and made again; the phone's address on the network, by its serial number, too
            with contextlib.suppress(BuildError):
                if cur in listed: run_adb(['disconnect', cur], check=False, timeout=10)
                if phone_id.transport(cur) == 'tcp': run_adb(['connect', cur], check=False, timeout=10)
                for sn, addr in phone_id.mdns_services(run_adb(['mdns', 'services'], check=False, timeout=10)):
                    if sn == want: run_adb(['connect', addr], check=False, timeout=10)
        if time.monotonic() >= end:
            raise BuildError(f'the phone did not come back within {RECONNECT_WAIT:.0f} s after adb lost it ({why}). ' + ('Plug it back in' if usb else
                             'Wake it, check that it is on the same network as this computer and that Wireless debugging is still on') +
                             ', then install again: the copy goes on from what the phone holds')
        time.sleep(3)


def survives_drops(f):   # f taken again once the phone is back, when adb lost it on the way: each of these steps can run again, and the large copies go on from what
    # the phone holds (push_resumable's part, push_tar's manifest)
    @functools.wraps(f)
    def run(serial, *a, **k):
        global _drops, _streak, _streak_at
        while True:
            try: return f(serial, *a, **k)
            except PhoneLost as e:
                _drops += 1; _streak = _streak + 1 if _progress == _streak_at else 1; _streak_at = _progress
                if _streak > MAX_DROPS:
                    raise BuildError(f'{e}\nadb lost the phone {_streak} times in a row with nothing copied in between, so the connection is too poor to finish over: ' +
                                     ('move the phone closer to the router (5 GHz), or use a USB cable' if phone_id.wifi(_now.get(serial, serial)) else 'try another cable or USB port') +
                                     ', then install again') from e
                reacquire(serial, e.why)
    return run


def sh_quote(s): return "'" + s.replace("'", "'\\''") + "'"


# adb push prints no progress when its output is not a terminal: a copy's count is read from the phone while it runs (the files under the destination folder, or the
# size of the file being written), so its stage's count moves
def remote_files(serial, d):
    n = adb(serial, 'shell', f'find {sh_quote(d)} -type f 2>/dev/null | wc -l', check=False, timeout=30).strip()
    return int(n) if n.isdigit() else None


def remote_size(serial, f):
    n = adb(serial, 'shell', f'stat -c %s {sh_quote(f)} 2>/dev/null', check=False, timeout=15).strip()
    return int(n) if n.isdigit() else None


# A phone that fills up in the middle of an install fails at whatever step comes next, often with nothing printed (droidplay-core issue #37: the folder script, after an install
# that ran out of room). The large copies check the room first, and a failed install on a nearly full phone says how full it is
ROOM_SPARE = 256 << 20   # left free besides a copy's own bytes: Android, the app's saves and its log need room too
LOW_ROOM = 1 << 30       # a failed install on a phone with less than this free names the free space as the likely cause


def size_text(n): return f'{n / 1e9:.1f} GB' if n >= 1e9 else f'{max(n, 0) / 1e6:.0f} MB'


def remote_free(serial, d):   # bytes free on the phone's storage where folder d is, or None
    row = adb(serial, 'shell', f'df -k {sh_quote(d)} 2>/dev/null | tail -n 1', check=False).split()
    return int(row[3]) * 1024 if len(row) >= 4 and row[3].isdigit() else None


def need_room(serial, d, need, what):
    free = remote_free(serial, d)
    if free is None or free >= need + ROOM_SPARE: return
    raise BuildError(f'the phone has {size_text(free)} free: {what} needs {size_text(need)}, plus {size_text(ROOM_SPARE)} left free for Android and the app. '
                     f'Free up {size_text(need + ROOM_SPARE - free)} on the phone, then install again')


def says_when_phone_full(f):   # a failed step's error, plus the phone's free space when that is low (a full phone fails steps that print nothing)
    @functools.wraps(f)
    def run(serial, *a, **k):
        try: return f(serial, *a, **k)
        except PhoneLost: raise   # no phone to ask
        except BuildError as e:
            try: free = remote_free(serial, REMOTE)
            except BuildError: free = None   # the phone gone (reacquire gave up): the error as it is
            if free is None or free >= LOW_ROOM or 'free up' in str(e).lower(): raise
            raise BuildError(f'{e}\nThe phone has only {size_text(free)} free, which is likely why: free up space on the phone '
                             f'(a game\'s RomFS.img.partial is a copy cut short, kept so the next install goes on from it), then install again') from e
    return run


@contextlib.contextmanager
def counting(note, total, unit, read):   # while the block runs: done = read() (None: not known yet) of total, in unit ('B': bytes)
    # A byte count that stops growing for STALL_SECS stops the copy, which then counts as lost (a phone gone silent over Wi-Fi). Not a count of files: one large
    # file can take minutes on its own
    bi.PROG.set(done=0, total=total, unit=unit, note=note)
    seen = {'done': -1, 'at': time.monotonic()}
    def poll():
        try: v = read()
        except BuildError: v = None   # the phone not answering: no count, and the clock runs on
        now = time.monotonic()
        if v is not None and v > seen['done']: seen.update(done=v, at=now)
        elif unit == 'B' and now - seen['at'] > STALL_SECS: stop_stalled(f'the copy made no progress in {STALL_SECS} s'); seen['at'] = now
        return None if v is None else {'done': min(v, total)}
    bi.PROG.watch(poll)
    try: yield
    finally: bi.PROG.watch(None)


TAR_FILES = 200   # a folder with more files than this goes over as one tar archive (push_tar)
MANIFEST = '.nxnative_manifest'   # in a folder copied as a tar: each file's size and modification time, for the next copy to send only what changed


def local_room(f, need, what):   # room on this computer for a file of need bytes the copy writes at f (what it holds now counts, as it is overwritten), or a plain stop
    free = free_on(f.parent)
    if free is None: return
    have = f.stat().st_size if f.is_file() else 0
    if free + have >= need + LOCAL_SPARE: return
    raise BuildError(f'this computer has {size_text(free)} free on {drive_of(f)}: {what} needs {size_text(need)} there for the copy to the phone ({f}), plus '
                     f'{size_text(LOCAL_SPARE)} left free. Free up {size_text(need + LOCAL_SPARE - free - have)} on that drive, then install again')


LOCAL_SPARE = 64 << 20   # left free on this computer besides a copy's piece


def tar_pieces(local, rels, most):   # rels (sorted) → lists of them of about most bytes each, in order; a larger file alone
    out, cur, n = [], [], 0
    for r in rels:
        size = (local / r).stat().st_size
        if cur and n + size > most: out.append(cur); cur, n = [], 0
        cur.append(r); n += size
    return out + [cur] if cur else out


def push_tar(serial, local, parent, name, files, log, sync):
    # adb push sends a folder file by file: Super Mario Bros. Wonder's 37,393 shader files took over 20 minutes to a phone that had none (about 30 files a second).
    # Tar archives, unpacked by the phone's tar, take a minute or two. With sync, the manifest a copy left in the folder keeps it incremental, as push --sync was.
    # The files go in archives of about CHUNK bytes, each named in the manifest once the phone has unpacked it: one archive of every file (8.4 GB for Final Fantasy
    # Resonance) started again from nothing after a drop over Wi-Fi, needed twice its size free on the phone and as much again on this computer
    dst = f'{parent}/{name}'
    rows = {f.relative_to(local).as_posix(): f'{f.stat().st_size} {f.stat().st_mtime_ns}' for f in files}
    old = {}
    if sync:
        for line in adb(serial, 'shell', f'cat {sh_quote(dst + "/" + MANIFEST)} 2>/dev/null', check=False).splitlines():
            meta, _, rel = line.rstrip('\r').partition('\t')
            if rel: old[rel] = meta
    send = sorted(r for r in rows if old.get(r) != rows[r])   # sorted: the same pieces on every try, so a piece the phone has is not sent again
    kept = {r: m for r, m in rows.items() if old.get(r) == m}   # on the phone already, as its manifest says
    adb(serial, 'shell', 'mkdir', '-p', dst)
    pieces, total = tar_pieces(local, send, CHUNK), sum((local / r).stat().st_size for r in send)
    if send: need_room(serial, dst, total + min(CHUNK, total) + (1 << 20) * len(pieces), f'{name} ({len(send):,} files, sent in archives of up to {size_text(CHUNK)})')
    man, remote, tar, done = log.with_suffix('.manifest'), f'{parent}/.{name}.tar', log.with_suffix('.tar'), 0
    def manifest():   # what the phone holds now, for the next copy to send only the rest
        man.write_text(''.join(f'{v}\t{k}\n' for k, v in sorted(kept.items())), encoding='utf-8', newline='\n')
        adb(serial, 'push', man, f'{dst}/{MANIFEST}')
    for i, piece in enumerate(pieces, 1):
        bi.PROG.set(done=done, total=total, unit='B', note='packing' + (f' archive {i} of {len(pieces)}' if len(pieces) > 1 else ''))
        size = sum(-(-(local / r).stat().st_size // 512) * 512 + 512 for r in piece) + 1024   # the archive: each file in 512-byte blocks after its header, then two closing
        local_room(tar, -(-size // 10240) * 10240, f'{name}\'s archive')                      # blocks, in tarfile's 10 KiB records
        try:   # packing in it: an archive cut short by a full disk is removed too
            with tarfile.open(tar, 'w', format=tarfile.USTAR_FORMAT) as t:
                for r in piece:
                    ti = t.gettarinfo(local / r, arcname=r); ti.mode = 0o666; ti.uid = ti.gid = 0; ti.uname = ti.gname = ''
                    with open(local / r, 'rb') as fh: t.addfile(ti, fh)
            with counting('sending' + (f' archive {i} of {len(pieces)}' if len(pieces) > 1 else ''), total, 'B',
                          lambda base=done: (lambda n: None if n is None else base + n)(remote_size(serial, remote))):
                adb(serial, 'push', tar, remote, log=log)
            bi.PROG.set(note='unpacking on the phone')
            adb(serial, 'shell', f'tar -xf {sh_quote(remote)} -C {sh_quote(dst)}', timeout=SHELL_SECS + tar.stat().st_size / (10 << 20))
        finally:
            with contextlib.suppress(BuildError): adb(serial, 'shell', 'rm', '-f', remote, check=False, timeout=15)   # a lost phone's: the next install removes it
            tar.unlink(missing_ok=True)
        done += sum((local / r).stat().st_size for r in piece); kept.update((r, rows[r]) for r in piece); moved()
        if i < len(pieces): manifest()
    manifest()   # the last one too when nothing was sent: files gone from this computer leave it
    say(f'{name}: {len(send):,} of {len(rows):,} files sent' + (f' in {len(pieces)} archives' if len(pieces) > 1 else ' in one archive' if pieces else '') +
        ('' if len(send) == len(rows) else ' (the others were on the phone already)'))


CHUNK = 256 << 20   # push_resumable's piece


def remote_hash(serial, remote, a, n):   # SHA-256 of n bytes at offset a (a multiple of 4 KiB) of a file on the phone, or None
    out = adb(serial, 'shell', f'dd if={sh_quote(remote)} bs=4096 skip={a // 4096} count={(n + 4095) // 4096} 2>/dev/null | head -c {n} | sha256sum', check=False).split()[:1]
    return out[0] if out else None


def same_ends(serial, local, remote):   # the first and last MiB of a local file and of the same-size file on the phone hash the same
    size = local.stat().st_size
    with open(local, 'rb') as f:
        for a in sorted({0, max(0, size - (1 << 20)) // 4096 * 4096}):
            f.seek(a); n = min(1 << 20, size - a)
            if remote_hash(serial, remote, a, n) != hashlib.sha256(f.read(n)).hexdigest(): return False
    return True


@survives_drops
def push_resumable(serial, local, remote, log):
    # A large file (a game's RomFS.img, gigabytes) in pieces appended to <remote>.partial, renamed when whole: adb push cannot resume a file, and wireless adb dropped
    # twice in the middle of Bowser's Fury's 2.8 GB image, each time from zero. A copy cut short goes on from what the phone holds, once the last MiB of it matches
    size, part = local.stat().st_size, remote + '.partial'
    have = remote_size(serial, part) or 0
    if have > size: have = 0
    if have:
        a = max(0, have - (1 << 20)) // 4096 * 4096   # the phone's last MiB (from a 4 KiB boundary), hashed on both sides
        theirs = adb(serial, 'shell', f'dd if={sh_quote(part)} bs=4096 skip={a // 4096} count={(have - a + 4095) // 4096} 2>/dev/null | head -c {have - a} | sha256sum', check=False).split()[:1]
        with open(local, 'rb') as f: f.seek(a); ours = hashlib.sha256(f.read(have - a)).hexdigest()
        if theirs != [ours]: say(f'{remote}: the part on the phone ({have:,} bytes) differs from this file: sent again from the start'); have = 0
        else: say(f'{remote}: {have:,} of {size:,} bytes on the phone already: going on from there')
    if not have: adb(serial, 'shell', f': > {sh_quote(part)}')
    if have < size:   # the part grows to the whole file, and each piece is on the phone twice for a moment (as itself, then appended)
        folder, file = remote.rsplit('/', 1)
        need_room(serial, folder, size - have + min(CHUNK, size - have), f'{file} ({size_text(size - have)} left to send)')
    piece, tmp = log.with_suffix('.piece'), remote + '.piece'
    if have < size: local_room(piece, min(CHUNK, size - have), f'{remote.rsplit("/", 1)[1]}\'s piece')   # Pokopia's full disk was found only at piece.write_bytes (#307)
    try:   # the piece goes whatever stops the copy: a full disk, a lost phone (survives_drops takes it again), an adb error
        with counting('sending', size, 'B', lambda: (lambda a, b: None if a is None else a + (b or 0))(remote_size(serial, part), remote_size(serial, tmp))):
            with open(local, 'rb') as f:
                f.seek(have)
                while have < size:
                    data = f.read(min(CHUNK, size - have)); piece.write_bytes(data)
                    adb(serial, 'push', piece, tmp, log=log)
                    adb(serial, 'shell', f'cat {sh_quote(tmp)} >> {sh_quote(part)} && rm {sh_quote(tmp)}')
                    have += len(data); moved()
    finally: piece.unlink(missing_ok=True)
    if remote_size(serial, part) != size: raise BuildError(f'{part} is not {size:,} bytes after the copy: run the install again')
    adb(serial, 'shell', f'mv -f {sh_quote(part)} {sh_quote(remote)}')


MKDIRS_DONE = 'nxnative_mkdirs_done'   # the last line push_dir's folder script prints


@survives_drops
def push_dir(serial, local, parent, name, log, sync=False):
    files = [f for f in local.rglob('*') if f.is_file()]
    if len(files) > TAR_FILES: return push_tar(serial, local, parent, name, files, log, sync)
    # <local folder> → <parent>/<name>: adb push copies a folder by its own name into the remote parent; a folder named otherwise is pushed under its own name and
    # renamed. adbd may not create folders under Android/data (its FUSE
    # mount refuses them: "secure_mkdirs() failed"), while the shell may: the whole tree is made first by a mkdir script run in the shell
    need_room(serial, parent, sum(f.stat().st_size for f in files), name)
    dirs = [f'{parent}/{local.name}'] + [f'{parent}/{local.name}/{d.relative_to(local).as_posix()}' for d in sorted(local.rglob('*')) if d.is_dir()]
    # set -e: the script's status was its last mkdir's, so one that failed in the middle went unnoticed until adb push stopped on the missing folder. The closing
    # line is checked too: an adb without the shell protocol reports 0 whatever the command did, and an empty script succeeds
    script = log.with_suffix('.mkdirs.sh')
    script.write_text('set -e\n' + ''.join(f'mkdir -p {sh_quote(d)}\n' for d in dirs) + f'echo {MKDIRS_DONE}\n', newline='\n')
    adb(serial, 'push', script, '/data/local/tmp/nxnative_mkdirs.sh')
    out = adb(serial, 'shell', 'sh', '/data/local/tmp/nxnative_mkdirs.sh')
    if MKDIRS_DONE not in out:
        raise BuildError(f'the folders for {name} were not made on the phone: the folder script stopped early, ' + (f'printing {out.strip()[-300:]}' if out.strip() else 'printing nothing'))
    if any(f.stat().st_size > CHUNK for f in files): push_files(serial, local, dirs[0], files, log, sync)   # DLC images (gigabytes): adb push started a file cut short
        # again from zero, so those go through the RomFS image's resumable copy
    else:
        with counting('sending', len(files), 'files', lambda: remote_files(serial, dirs[0])):
            adb(serial, 'push', *(['--sync'] if sync else []), local, f'{parent}/', log=log)
    if local.name != name:
        adb(serial, 'shell', 'rm', '-rf', f'{parent}/{name}'); adb(serial, 'shell', 'mv', f'{parent}/{local.name}', f'{parent}/{name}')


def push_files(serial, local, dst, files, log, sync):   # a folder's files one by one into dst (made already): those over CHUNK through push_resumable, kept when the
    # phone has the same (size, first and last MiB), the others by adb push (--sync with sync)
    for f in sorted(files):
        remote = f'{dst}/{f.relative_to(local).as_posix()}'
        if f.stat().st_size <= CHUNK: adb(serial, 'push', *(['--sync'] if sync else []), f, remote, log=log); continue
        if sync and remote_size(serial, remote) == f.stat().st_size and same_ends(serial, f, remote): say(f'{f.name}: on the phone already (same size, first and last MiB)'); continue
        push_resumable(serial, f, remote, log.with_name(f'{log.stem}.{f.name}.log'))


def open_tree(serial, d):
    # adb makes the folders as the shell user, drwxrws--- (group ext_data_rw): on Android 15 (a Galaxy S21 Ultra) the app could not enter them, found no game and ran its self test.
    # Opened to everyone; Android/data/<package> is reachable only by the app and the shell, so this gives no other app access
    # One chmod -R (rw for files, rwx for folders: X): find -exec chmod {} + overflowed the argument list on 37,000 shader files. The games folder too, which adb made the same way
    # A file the app made there itself (launcher.txt, its settings) is the app's: the shell may not chmod it ("Operation not permitted"), and the app needs no help to read it
    out = adb(serial, 'shell', f"chmod -R a+rwX {sh_quote(d)} 2>&1; chmod a+rwx {sh_quote(d.rsplit('/', 1)[0])} 2>&1", check=False, timeout=600)
    bad = [ln for ln in out.splitlines() if ln.strip() and 'Operation not permitted' not in ln]
    if bad: raise BuildError(f'opening {d} to the app failed: {"; ".join(bad)[:400]}')


@survives_drops
def install(serial, apk, logs):   # an update (-r): the app's data, saves included, stay. Never uninstalled here: that would delete the saves
    if not KEYSTORE.is_file(): raise BuildError(f'no signing key {KEYSTORE}: the app on the phone could not be updated')
    try: adb(serial, 'install', '-r', apk, log=logs / 'adb_install.log')
    except BuildError as e:
        if 'INSTALL_FAILED_UPDATE_INCOMPATIBLE' in str(e):
            raise BuildError(f'{APP} ({PKG}) on the phone was signed with another key than {KEYSTORE}. Uninstalling it deletes its saves and game files: '
                             f'back up {REMOTE} and the saves first (the launcher\'s Back up saves), then uninstall it by hand and run this again') from e
        raise


def push_image(serial, rom, remote, log):   # the RomFS image → remote, kept when the phone holds the same one
    # there whole, the same size and the same first and last MiB: kept. Not adb push --sync, which also compares modification times: push_resumable's image is
    # assembled on the phone (cat >>), so its time is the copy's, and --sync sent the whole image again on every install (Danganronpa V3's 6.7 GB)
    if remote_size(serial, remote) == rom.stat().st_size and same_ends(serial, rom, remote): say(f'{remote.rsplit("/", 1)[1]}: on the phone already (same size, first and last MiB)')
    else: push_resumable(serial, rom, remote, log)


# ---------------- Saves from the computer ----------------
# adb can't write the app's internal storage, where the saves are (saves/<title ID>), so a save to swap in goes to files/import/<title ID>/. The launcher takes it at its
# start or when it comes back to the front (LauncherSaves.incoming), finds the save in it as an import from Android's file picker does (Saves.java: a DroidPlay backup,
# yuzu and its successors, Ryujinx, JKSV, EdiZon, Checkpoint, or the folder as it is), asks, keeps the game's save in files/backups/<time>-<title ID>/ and swaps the new
# one in. --import-save sends a folder under its own name (which can say whose save it is) or an archive's files; --restore-backup sends a game's save from a backup that
# Back up saves to this computer pulled, in the backup's own layout (saves/<title ID>/, xattrs.tsv)
IMPORT = f'{REMOTE}/import'
SAVE_DIR = re.compile(r'(?i)(0[1-7][0-9a-f]{14})(_device)?')   # Saves.TITLE: a title ID's folder, never a Ryujinx save ID (00…) or a system save's (80…)


def save_title_ids(root, own_name=True):   # the title IDs a save's files give, as Saves.java reads them: folder names (root's own too, with own_name), Checkpoint's 0x<id>, EdiZon's json, JKSV's meta, Ryujinx's ExtraData0
    ids = set()
    for p in [root] * own_name + [*root.rglob('*')]:
        if p.is_dir():
            m = re.fullmatch(r'(?i)(?:0x)?(0[1-7][0-9a-f]{14})(?:_device| .*)?', p.name)
            if m: ids.add(m[1].upper())
        elif p.name == 'edizon_save_metadata.json':
            m = re.search(r'"title_id"\s*:\s*"(0[1-7][0-9A-Fa-f]{14})"', p.read_text(encoding='utf-8', errors='replace'))
            if m: ids.add(m[1].upper())
        elif p.name in ('.nx_save_meta.bin', 'ExtraData0'):   # JKSV: "JKSV", a revision byte, then the title ID; Ryujinx: the title ID first
            b = p.read_bytes()[:13]; at = 5 if p.name.startswith('.') else 0
            if len(b) >= at + 8 and (at == 0 or b[:4] == b'JKSV') and any(b[at:at + 8]): ids.add(f'{struct.unpack_from("<Q", b, at)[0]:016X}')
    return ids


def unpack_save(src, dst):   # an archive's files → dst: Python's zipfile (Stored, Deflate, bzip2, LZMA), else the Mac's tar (bsdtar: RAR, 7z)
    import zipfile
    shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True); method = None
    try:
        with zipfile.ZipFile(src) as z: z.extractall(dst)   # names that would leave dst are cut down to stay inside it
        return
    except NotImplementedError as e: method = e   # Deflate64, which Windows' own zip uses for big files: bsdtar (libarchive 3.7) doesn't read it either
    except zipfile.BadZipFile: pass   # not a zip
    shutil.rmtree(dst); dst.mkdir()
    tar = shutil.which('bsdtar') or 'tar'
    try: r = subprocess.run([tar, '-xf', str(src), '-C', str(dst)], capture_output=True, text=True, errors='replace')
    except OSError as e: raise BuildError(f"{src.name} isn't a zip, and there's no tar here to unpack it ({e}): unpack it with another tool and send the folder") from None
    if r.returncode and method: raise BuildError(f"{src.name} is packed with a compression Python and tar don't read ({method}): unpack it with Windows' Explorer "
                                                 "(Extract all), which wrote it, or another tool, then send the folder")
    if r.returncode:
        raise BuildError(f"{src.name} can't be unpacked here ({(r.stderr or r.stdout).strip()[-300:] or f'tar exit status {r.returncode}'}): unpack it with another tool and send the folder")


def send_save(serial, gid, local, parent, name, logs):
    dst = f'{IMPORT}/{gid}'
    adb(serial, 'shell', f'rm -rf {sh_quote(dst)} && mkdir -p {sh_quote(dst)}')
    push_dir(serial, local, parent, name, logs / 'adb_push_save.log')
    adb(serial, 'shell', f'find {sh_quote(dst)} -name {MANIFEST} -delete', check=False)   # a copy as a tar leaves its manifest, which isn't the save's
    open_tree(serial, dst)
    # the launcher takes it when it comes to the front: brought there now, unless a game is being played (a jump to the launcher would interrupt it). Single-top
    # (0x20000000), so a launcher in front already gets the intent (onNewIntent): a plain am start only brings its task forward, and it never looked
    if not adb(serial, 'shell', f'pidof {PKG}:game', check=False).strip(): adb(serial, 'shell', 'am', 'start', '-f', '0x20000000', '-n', f'{PKG}/org.nxnative.android.Launcher', check=False)


@survives_drops
@says_when_phone_full
def import_save(serial, gid, src, work, logs):   # a save folder or archive → files/import/<gid>/ on the phone
    gid = gid.upper(); src = Path(src).expanduser()
    if not src.exists(): raise BuildError(f'no such file or folder: {src}')
    if src.is_file(): local = work / 'save_import' / gid; unpack_save(src, local); parent, name = IMPORT, gid
    else: local, parent, name = src, f'{IMPORT}/{gid}', src.name
    if not any(f.is_file() for f in local.rglob('*')): raise BuildError(f'{src} holds no files')
    ids = save_title_ids(local, own_name=src.is_dir())   # an archive's folder here is named by gid
    if ids and gid not in ids:
        say(f'[RED] {src.name} gives the title ID{"s" if len(ids) > 1 else ""} {", ".join(sorted(ids))}, not {gid}: it may be another game\'s save. '
            'The app on the phone shows what it found and asks before swapping it in')
    send_save(serial, gid, local, parent, name, logs)
    say(f'sent to {IMPORT}/{gid}: {APP} on the phone shows the save it found for {gid} and asks before swapping it in (it keeps the save there in files/backups/ first)')


def backup_games(folder):   # title ID → (the backup folder, its saves/<id>[_device] folders): the newest by name of the backups under folder holding that game (Launcher.backup's layout)
    out = {}
    for saves in sorted(p for p in [Path(folder), *Path(folder).rglob('saves')] if p.name == 'saves' and p.is_dir()):
        parts = {}
        for k in saves.iterdir():
            m = SAVE_DIR.fullmatch(k.name)
            if m and k.is_dir() and any(f.is_file() for f in k.rglob('*')): parts.setdefault(m[1].upper(), []).append(k)
        for gid, ks in parts.items(): out[gid] = (saves.parent, ks)   # sorted: a later backup (its time) replaces an earlier one
    return out


@survives_drops
@says_when_phone_full
def restore_backup(serial, folder, gid, work, logs):   # a game's save (gid), or every game's, from a backup on this computer → files/import/<id>/ on the phone
    games = backup_games(folder)
    if not games: raise BuildError(f'{folder} holds no save backup of {APP}: a folder with saves/<title ID>/ in it, as Back up saves makes')
    if gid and gid.upper() not in games: raise BuildError(f'{folder} holds no save of {gid.upper()}; it has {", ".join(sorted(games))}')
    on = set(adb(serial, 'shell', f'ls {sh_quote(REMOTE + "/games")} 2>/dev/null', check=False).upper().split())
    for g in [gid.upper()] if gid else sorted(games):
        if g not in on: say(f'{g}: not on the phone, so its save is left out'); continue
        root, ks = games[g]; local = work / 'save_restore' / g; shutil.rmtree(local, ignore_errors=True)
        for k in ks: shutil.copytree(k, local / 'saves' / (g + ('_device' if k.name.lower().endswith('_device') else '')))
        if (root / 'xattrs.tsv').is_file(): shutil.copy2(root / 'xattrs.tsv', local / 'xattrs.tsv')
        send_save(serial, g, local, IMPORT, g, logs)
        say(f'{g}: the save in {root} sent to {IMPORT}/{g}: {APP} on the phone asks before putting it back (it keeps the save there in files/backups/ first)')


@survives_drops
@says_when_phone_full
def push_game(serial, gid, game, patched, spv, font, aoc, defaults, work, logs, meta):
    """The game's files → files/games/<gid>/ (the RomFS with --sync: a repeat copies only what changed), as the phone's Prepare lays them out (phone_pack.py)"""
    dst = f'{REMOTE}/games/{gid}'
    # each device's copy logs, and the tar archives and RomFS pieces named after them, in a folder of its own: two installs at once (one per device) shared
    # adb_push_spv.tar, and one's cleanup removed the archive the other was sending. Named by phone_id.safe (a Wi-Fi phone's serial, 192.168.1.20:37123, has a
    # colon), after the phone's ID, not its serial, which changes with its port
    logs = logs / f'push_{phone_id.safe(phone_key(serial))}'; logs.mkdir(parents=True, exist_ok=True)
    parts = ['font', 'code'] + ['shaders'] * bool(spv) + ['RomFS'] + ['DLC'] * aoc.is_dir() + ['launcher files', 'permissions']
    def part(name, step=None):   # the part in the step's name; the count is the part's files or bytes (counting), or the parts when it has none
        bi.PROG.set(step=f'{step or name} · part {parts.index(name) + 1} of {len(parts)}'); bi.PROG.set(done=parts.index(name), total=len(parts), unit='parts')
    adb(serial, 'shell', 'rm', '-rf', f'{dst}/code', f'{dst}/font', f'{dst}/{patched.name}'); adb(serial, 'shell', 'mkdir', '-p', dst)
    # an install cut short (the phone full, the cable out) can leave a folder's archive (push_tar) or a RomFS piece (push_resumable) behind: gigabytes that kept the
    # phone full, and that no install reuses. RomFS.img.partial stays, as the next copy goes on from it
    adb(serial, 'shell', f'rm -f {sh_quote(dst)}/.*.tar {sh_quote(dst + "/RomFS.img.piece")} {sh_quote(dst + "/aoc")}/*.piece', check=False)
    part('font'); push_dir(serial, font, dst, 'font', logs / 'adb_push_font.log')
    part('code'); push_dir(serial, patched, dst, 'code', logs / 'adb_push_code.log')
    if spv:   # one file (phone_pack.py pack_spv_store), then the folder an earlier install copied file by file moved aside (one rename) and removed apart from the
        # install: unlinking its tens of thousands of files through FUSE takes minutes, and the host reads the pack alone once it is there
        part('shaders', 'shaders · packing them into one file')
        pack = pp.pack_spv_store(spv, Path(spv).with_name(pp.SPV_PACK), say, lambda done, total: bi.PROG.set(done=done, total=total, unit='files', note='packing the shaders into one file'),
                                 local_room)
        part('shaders', 'shaders (one file; only a changed one is copied again)')
        push_image(serial, pack, f'{dst}/{pp.SPV_PACK}', logs / 'adb_push_spv.log')
        # the upscaler networks' HMMA helper lowered (dm/android/tools/spv_hmma.py): spv.over beside the pack, read in place of its entries (gfx_vk_draw.inc over_init). A
        # module translated since spv_android.py takes the pass is in the pack already, with its NPU parts (spv_android.py npu_cut), and has no helper left, so neither
        # tool writes it again: these two serve a build translated before
        over = Path(spv).with_name('spv.over'); shutil.rmtree(over, ignore_errors=True)
        bi.run([sys.executable, REPO / 'dm/android/tools/spv_hmma.py', spv, over], logs / 'spv_hmma.log')
        # and each network cut in three, its matrix work apart, for the NPU (dm/android/tools/spv_npu_split.py, only the modules spv_hmma found the helper in; the host
        # runs them with DM_VK_NPU, gfx_vk_npu.inc). Not fatal: a network without its parts runs whole
        bi.run([sys.executable, REPO / 'dm/android/tools/spv_npu_split.py', spv, over, '--keys-from', over], logs / 'spv_npu_split.log', fatal=False)
        for f in Path(spv).iterdir():   # the parts translation cut (spv_android.py npu_cut), which the pack leaves out (npu_part)
            if pp.npu_part(f.name): shutil.copyfile(f, over / f.name)
        adb(serial, 'shell', 'rm', '-rf', f'{dst}/spv.over')
        if any(over.glob('*.spv')): push_dir(serial, over, dst, 'spv.over', logs / 'adb_push_spv_over.log')
        adb(serial, 'shell', f'cd {sh_quote(dst)} && if [ -d spv ]; then mv spv .spv.old.$$; fi; if ls -d .spv.old.* >/dev/null 2>&1; then '
                             'setsid nohup sh -c "rm -rf .spv.old.*" </dev/null >/dev/null 2>&1 & fi', check=False)
    part('RomFS', 'RomFS (a large game takes a while; only a changed image is copied again)')
    rom = bi.rfs.source(game)   # the extraction's RomFS image (RomFS.img: the host reads it as it is, hle_fs.c), or a RomFS folder from an older extraction
    if bi.rfs.is_image(rom):   # not rom.is_file(): romfs.Path takes an image as its root folder
        # a RomFS.img folder left by an earlier push would make adb fail ("Is a directory"); a RomFS.img file stays, for --sync
        adb(serial, 'shell', f"rm -rf {sh_quote(dst + '/RomFS')}; if [ -d {sh_quote(dst + '/RomFS.img')} ]; then rm -rf {sh_quote(dst + '/RomFS.img')}; fi")
        push_image(serial, Path(str(rom)), f'{dst}/RomFS.img', logs / 'adb_push_romfs.log')
    else:
        adb(serial, 'shell', 'rm', '-f', f'{dst}/RomFS.img')
        push_dir(serial, rom, dst, 'RomFS', logs / 'adb_push_romfs.log', sync=True)
    if aoc.is_dir(): part('DLC'); push_dir(serial, aoc, dst, 'aoc', logs / 'adb_push_aoc.log', sync=True)
    part('launcher files')
    # the launcher (dm/android/java Launcher.java): the game's icon and control data (name, version, languages), its defaults (phone_pack.py defaults_text) and
    # game.json; env.txt is the player's and stays as it is (a key it sets wins over the settings screen)
    for f in ('icon.jpg', 'control.nacp'):
        if (game / f).is_file(): adb(serial, 'push', game / f, f'{dst}/{f}')
    # the game profile's pipeline seed (gfx_vk_draw.inc prewarm_thread, DM_VK_PREWARM_SEED): pipelines of this build recorded on a device, made at the first start before play meets them
    for name in ('pipelines.keys4', 'pipelines_cs.txt'):   # (and its compute shaders' keys)
        seed = REPO / 'dm/games' / gid / name
        if seed.is_file(): adb(serial, 'push', seed, f'{dst}/{name}')
        else: adb(serial, 'shell', 'rm', '-f', f'{dst}/{name}', check=False)
    dflt = work / 'android_defaults.txt'; dflt.write_text(defaults, encoding='utf-8', newline='\n')
    adb(serial, 'push', dflt, f'{dst}/defaults.txt')
    gj = work / 'android_game.json'; gj.write_text(json.dumps(meta, indent=1), encoding='utf-8', newline='\n')
    adb(serial, 'push', gj, f'{dst}/game.json')
    part('permissions'); open_tree(serial, dst)


def title_id(text):   # --title-id / TITLE_ID → the title ID as a number, or None when empty; anything else than 16 hex digits is a BuildError
    t = (text or '').strip()
    if not t: return None
    if not re.fullmatch(r'0[0-9A-Fa-f]{15}', t): raise BuildError(f'--title-id / TITLE_ID: {t!r} is no title ID (16 hex digits, e.g. 0100E870163CA000)')
    return int(t, 16)


def scan(src, keys, env, nsz=True, want=None):
    """The game in src as build_ipa_from_nsp.py's main finds it: (folder, title ID, fam, kind). src is a folder of NSPs / XCIs (kind None), a dump folder ('folder')
    or a NUP container ('nup': a .nup file, or the one .nup in the folder); the folder is where <title ID>_build goes. A NUP and a dump are not encrypted: no keys.
    want: the game to pack when the folder holds several (--title-id / TITLE_ID), as build_ipa_from_nsp.py's: a cartridge with more than one game (Batman: Arkham
    Trilogy) stopped with the scan's "more than one game" error, which names an option this script didn't have"""
    nup = bi.nup_file(src)
    folder = src.parent if src.is_file() else src
    if nup:
        app, fam = bi.scan_nup(nup, want)
        say(f'a NUP: {nup.name}, {app:016X}, {len(fam["updates"])} update(s), {len(fam["dlc"])} DLC')
        if fam['base'] is None: say(bi.pack_nup.NO_BASE)
        return folder, app, fam, 'nup'
    if bi.dump_folder(folder):
        app, fam = bi.scan_dump(folder, want)
        say(f'a dump folder: {app:016X}, {len(fam["updates"])} update(s), {len(fam["dlc"])} DLC')
        return folder, app, fam, 'folder'
    if not keys: raise BuildError('give -k <prod.keys>: the game is in NSP / XCI files, which are encrypted')
    with bi.package_reader(REPO, keys, env) as packages:
        app, fam = bi.scan_nsps(folder, packages.contents, want)
        packages.check_keys(fam)
    if nsz: fam = bi.decompress_nsz(folder, app, fam, keys, env)
    return folder, app, fam, None


# ---------------- main ----------------
def main(argv):
    ap = argparse.ArgumentParser(description=f'Pack Ocarina Native\'s game on this Mac ({APP} + the game files on the phone)')
    ap.add_argument('nsp_dir', nargs='?'); ap.add_argument('-k', '--keys', help='your prod.keys (NSP / XCI files only)')
    ap.add_argument('-p', '--package', help='the version to pack (v0 = the base game; default: the newest in the folder)')
    ap.add_argument('-l', '--language', default='en-US', help='the game language (a code or a name; English by default)')
    ap.add_argument('--sdk', help='the Android SDK (default ANDROID_HOME)'); ap.add_argument('--serial', help='the adb device (default: the only one)')
    ap.add_argument('--no-push', action='store_true', help='build the APK only; do not install it or copy the game files to the phone')
    ap.add_argument('--push-only', action='store_true', help='install the app and copy a game built before to the phone, without building the game')
    ap.add_argument('--wait-device', type=float, default=0, help='wait up to this many seconds for a phone another build or tool holds (default: stop at once)')
    ap.add_argument('--reconnect-wait', type=float, default=180.0, help='wait up to this many seconds for a phone adb lost on the way, over Wi-Fi or USB, then go on (default 180)')
    ap.add_argument('--apk-only', action='store_true', help='build the game\'s host again from this checkout (no game files needed), pack the app with it and install it: '
                    'the game on the phone gets the runtime of this checkout')
    ap.add_argument('--keep-hosts', action='store_true', help='with --apk-only or --push-only: pack the game\'s host as it was built, without building it again from this checkout first')
    ap.add_argument('--title', help='the title ID for --import-save and --restore-backup')
    ap.add_argument('--title-id', default=os.environ.get('TITLE_ID', ''), help='the game to pack when the folder holds several: its title ID, 16 hex digits '
                    '(default: the TITLE_ID environment variable)')
    ap.add_argument('--import-save', metavar='PATH', help="send a save folder or archive (an emulator's, a JKSV / EdiZon / Checkpoint backup, a PC port's) for --title to the phone, "
                    'where the app asks before swapping it in')
    ap.add_argument('--restore-backup', metavar='FOLDER', help="send a game's save (--title) or every game's from a backup Back up saves pulled to this computer, to put back on the phone")
    ap.add_argument('--progress', choices=('auto', 'bar', 'lines', 'off'), default='auto', help='stage lines on the console')
    ap.add_argument('--allow-damaged', action='store_true', help='pack files that fail the NCA hash check as read')
    a = ap.parse_args(argv)
    # adb is run by name: --sdk's platform-tools go on PATH too. The import-time tool_paths() only knew the SDK found without the options, so on a Mac with no
    # ANDROID_HOME and no adb on PATH, --sdk built the app and then stopped at its install with "No such file or directory: 'adb'"
    if a.sdk: tool_paths(a.sdk)
    global WAIT_DEVICE; WAIT_DEVICE = a.wait_device
    global RECONNECT_WAIT; RECONNECT_WAIT = a.reconnect_wait
    bi.PROG.mode = bi.progress_mode(a.progress); bi.ALLOW_DAMAGED = a.allow_damaged
    if a.apk_only or a.import_save or a.restore_backup:
        logs = data_dir() / 'logs'; logs.mkdir(parents=True, exist_ok=True)
        serial = a.serial or os.environ.get('ANDROID_SERIAL') or pick_device()
        if a.import_save or a.restore_backup:
            if a.import_save and a.restore_backup: raise BuildError('--import-save and --restore-backup go one at a time')
            if a.title and not re.fullmatch(r'[0-9A-Fa-f]{16}', a.title) or a.import_save and not a.title:
                raise BuildError(f'{"--import-save" if a.import_save else "--restore-backup"} needs --title <the game\'s 16-digit title ID>' + ('' if a.import_save else ' (or none: every game)'))
            work = data_dir() / 'saves_sent'; work.mkdir(parents=True, exist_ok=True)
            bi.PROG.plan(1); bi.PROG.stage('send the save')
            with phone(serial, 'build_android_from_nsp.py: sending a save'):
                if a.import_save: import_save(serial, a.title, a.import_save, work, logs)
                else: restore_backup(serial, a.restore_backup, a.title, work, logs)
            shutil.rmtree(work, ignore_errors=True); bi.PROG.end(); return
        sdk, env, hosts = sdk_dir(a.sdk), dict(os.environ), library()
        if not hosts: raise BuildError(f'no game host built on this computer yet ({data_dir()}): build the game first')
        bi.PROG.plan(2 + (not a.keep_hosts) * len(hosts))
        if not a.keep_hosts:
            for gid in hosts: rebuild_host(sdk, gid, logs, env)
        bi.PROG.stage('APK'); apk = make_apk(sdk, logs, env); bi.PROG.end(str(apk))
        bi.PROG.stage('install')
        with phone(serial, 'build_android_from_nsp.py: installing the app'): install(serial, apk, logs)
        bi.PROG.end(serial)
        return
    if not a.nsp_dir: raise BuildError('give the NSP folder or the .nup file (or --apk-only / --import-save / --restore-backup)')
    src, keys = Path(a.nsp_dir).expanduser().resolve(), Path(a.keys).expanduser().resolve() if a.keys else None
    if not src.exists(): raise BuildError(f'not a folder: {src}')
    if keys and not keys.is_file(): raise BuildError(f'no such file: {keys}')
    # zbic: a code module built for system 22.0.0 on (Switch 2 games such as Ocarina of Time) has ZBIC segments, which stop the build at its first read without it (droidplay#16).
    # compression.zstd: the shader split decompresses zstd files (Python 3.14's)
    missing = [m for m in ('lz4.block', 'capstone', 'zbic', 'compression.zstd') if not bi._importable(m)]
    if missing: raise BuildError(f'the current Python ({sys.executable}) is missing modules: {", ".join(missing)} (Python 3.14 with pip install lz4 capstone zbic)')
    sys.path.insert(0, str(REPO / 'dm/games')); import game as gamemod
    sys.path.insert(0, str(REPO / 'dm/tools')); import nacp
    sdk = sdk_dir(a.sdk)
    env = dict(os.environ); bi.configure_dotnet(env)
    nsp_dir, app, fam, kind = scan(src, keys, env, nsz=False, want=title_id(a.title_id))   # NSZ files are decompressed once the profile is known: a game this Mac can't pack stops first
    g = gamemod.by_title(app)
    if g is None: raise BuildError(f'no game profile for {app:016X} in dm/games: {APP} packs the game its profile is for')
    say(f'game profile: {g.id} ({g.get("name", "")})')
    builds = g.builds(); have = bi.nsp_versions(fam)
    pkg_ver = a.package or max(have, key=bi.vnum)
    if pkg_ver not in have: raise BuildError(f'version {pkg_ver} is not in the folder, which holds {", ".join(sorted(have, key=bi.vnum))}')
    # only a version and build the profile registers, with every version its shader tables were made from, as the phone's Prepare (phone_pack.py open_game, extract_code):
    # one game, one build
    registered = ', '.join(f'{v} {b["display"]}' for v, b in builds.items())
    if pkg_ver not in builds: raise BuildError(f'{pkg_ver} is not a version game profile {g.id} registers ({registered}): pack one of those (-p)')
    sv = g.words('shader_versions') or [pkg_ver]   # the shaders are split from every version the profile's shader tables were made from
    if gone := [v for v in sv if v not in have]: raise BuildError(f'the folder has no {", ".join(gone)}, whose files game profile {g.id}\'s shader tables were made from')
    if kind is None: fam = bi.decompress_nsz(nsp_dir, app, fam, keys, env)
    work = nsp_dir / f'{g.id}_build'; logs = work / 'logs'; ex = work / 'extract'
    global _work; _work = work
    ex.mkdir(parents=True, exist_ok=True); (work / 'tmp').mkdir(exist_ok=True)
    env.update(DM_GAME=g.id, DM_ROOT=str(work), WORK=str(work / 'tmp'), DM_TARGET='android', PYTHONUTF8='1')
    patched = work / f'patched_android_{pkg_ver}'
    serial = None if a.no_push else a.serial or os.environ.get('ANDROID_SERIAL')
    if not a.no_push and not serial:   # the phone now; none connected fails at the install, unless only the phone is wanted
        try: serial = pick_device()
        except BuildError:
            if a.push_only: raise
    if a.push_only:   # what an earlier build left: the extraction, the rewrite, the shaders, the font and the host in the library
        game, spv, font = ex / pkg_ver, work / 'spv', work / 'font'
        need = built_before(game, patched, font)
        if need or g.id not in library(): raise BuildError(f'{g.id} {pkg_ver} was not built on this computer yet ({", ".join(map(str, need)) or "no host in the library"}): build it first')
        if not spv.is_dir(): spv = None
        bi.PROG.plan(2 + (not a.keep_hosts))
        if not a.keep_hosts: rebuild_host(sdk, g.id, logs, env)
    else:
        picks = bi.pick_nsps(fam, have, sorted(set(sv) | {pkg_ver}, key=bi.vnum))
        bi.PROG.plan(6 + (not kind) + len(set(sv) - {pkg_ver}) + bool(fam['dlc']) + (not a.no_push))   # an extraction per other shader version, the DLC's
        nx = None
        if not kind: bi.PROG.stage('build nx_extract'); nx = build_nx_extract(work, logs, env); bi.PROG.end()   # a NUP or a dump folder is read without it
        def extract(v):   # one version into extract/<v>: a NUP's packages, a dump's folders, or the NSPs through nx_extract
            b, u = picks[v]
            if kind == 'nup': return bi.extract_nup(ex, v, u or b, b, app, fam['nup'])
            if kind == 'folder': return bi.extract_dump(ex, v, u or b, app)
            return bi.extract(nx, keys, ex, v, b, u, logs, g, app)
        game = extract(pkg_ver)
        bi.check_formats({pkg_ver: game})   # a .zs file that is not a zstd stream stops the build (--allow-damaged: listed, packed as it is): a NUP has no NCA hashes to fail
        if bad := bi.build_mismatch(game, pkg_ver, g): raise BuildError(f'not the builds game profile {g.id} registers: {"; ".join(bad)}')
        bi.rewrite(sys.executable, REPO, game / 'ExeFS', patched, env, logs, g)
        # the DLC in the folder: <id>_build/aoc/<index>.img, which push_game copies to the game's aoc/ and the host mounts and reports as owned (DM_AOC_DIR)
        aoc = bi.extract_aoc(nx, keys, REPO, work, app, fam, logs)
        dlc_roms = sorted(p for p in aoc.iterdir() if p.is_dir() or p.suffix == '.img') if aoc else []
        sdirs = {v: (game if v == pkg_ver else extract(v)) for v in sv}
        spv = build_shaders(sv, sdirs, work, logs, env, g, dlc_roms)
        bi.PROG.stage('Android host'); so, loader, ndk = build_host(sdk, g.id, work, logs, env); st = build_selftest(ndk, work, logs, env)
        library_add(g.id, so, loader, st, {'title_id': g.id, 'name': nacp.name(game / 'control.nacp') or g.get('name', ''), 'version': pkg_ver,
                                           'display': nacp.version(game / 'control.nacp')})
        bi.PROG.end(str(so))
        font = button_font(work, logs, env)
    lang = pp.game_language(pp.language_code(a.language) or 'en-US', a.language != 'en-US', nacp.languages(game / 'control.nacp'))
    label = nacp.name(game / 'control.nacp') or g.get('name', '') or g.id
    bi.PROG.stage('APK'); apk = make_apk(sdk, logs, env); bi.PROG.end(str(apk))
    if a.no_push:
        say(f'done: {data_dir() / "nxnative.apk"}. On the phone: install it, then copy {patched} to {REMOTE}/games/{g.id}/code and {bi.rfs.source(game)} to {REMOTE}/games/{g.id}/'); return
    bi.PROG.stage('install and copy to the phone')
    serial = serial or pick_device()
    with phone(serial, f'build_android_from_nsp.py: installing {label} ({g.id})'):
        bi.PROG.set(step='installing the app (an update keeps its data)'); install(serial, apk, logs)   # words that hold for a first install too, with no adb call to tell them apart
        adb(serial, 'shell', 'am', 'force-stop', PKG)
        rom = bi.rfs.source(game)
        push_game(serial, g.id, game, patched, spv, font, work / 'aoc', pp.defaults_text(g, lang), work, logs,
                  {'title_id': g.id, 'name': label, 'version': pkg_ver, 'display': nacp.version(game / 'control.nacp'),
                   'romfs_bytes': Path(rom).stat().st_size if bi.rfs.is_image(rom) else None})
    bi.PROG.end(f'{REMOTE}/games/{g.id}')
    say(f'done: open {APP} on the phone and pick "{label}". Log: {REMOTE}/log.txt (adb logcat -s OcarinaNative)')


if __name__ == '__main__':
    try: main(sys.argv[1:])
    except (BuildError, pp.Error) as e:
        bi.PROG.close(ok=False); bi.PROG.say(f'[RED] {e}'); sys.exit(1)
    except OSError as e:   # a full disk anywhere: said plainly, not as a traceback
        if e.errno != errno.ENOSPC: raise
        bi.PROG.close(ok=False); bi.PROG.say(f'[RED] {disk_full(e.filename or _work)}'); sys.exit(1)
    finally: bi.PROG.close(ok=False)
