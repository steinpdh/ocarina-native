#!/usr/bin/env python3
# Stages what the packing app carries (README.md here), for build_apk.py --pack <out dir>:
#   lib/                the native libraries, for lib/arm64-v8a/: libocn_pack.so (pack/pack_jni.c), python.org's libpython3.14.so with the libraries its modules
#                       load (libcrypto_python.so, libssl_python.so, libsqlite3_python.so), libcapstone.so, libocn_unpack.so, libocn_spirv.so, libdmsh_xlate.so
#   assets/python.zip   Python's standard library (lib/python3.14 with lib-dynload), without its tests and what no tool here uses (Tk, IDLE, ensurepip, ...)
#   assets/tools.zip    the repository's files phone_pack.py prepare uses, as the repository lays them out (repo_files): the scripts it runs and every module they
#                       import, the game profile, the patch files (patch_nso.py loads sdk_patches.py and every profile's patches.py, and hashes them all into
#                       build_src.sha256, which must be the Mac's) and dmsh_abi.h (dmsh_abi.py reads it); and Capstone's Python binding as site/capstone
#   assets/fonts/       nintendo_ext.ttf and standard.ttf, when --fonts names a folder with them
#   assets/NOTICES.txt  the licences of what it carries: Python's (from its prefix), the translator's Ryujinx source (dm/third_party/ryujinx), and each
#                       --notice "<what>=<licence file>" (Capstone's, Zstandard's, SPIRV-Tools', .NET's, the fonts'). README.md lists what is still missing
#   assets/version.txt  the SHA-256 of all of it: PackService.java unpacks the archives again when it differs from the copy it unpacked
# The archives are written the same way each time (sorted, fixed times), so an unchanged stage has the same version.
# Usage: stage_pack.py --python <python.org's Android prefix> --pack-lib <libocn_pack.so> --capstone <build_capstone.sh's out dir> --unpack <libocn_unpack.so>
#        --spirv <libocn_spirv.so> --xlate <libdmsh_xlate.so> --game <title ID> [--fonts <dir>] [--notice "<what>=<file>" ...] <out dir>
import argparse, ast, hashlib, os, shutil, sys, zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY_LIBS = ('libpython3.14.so', 'libcrypto_python.so', 'libssl_python.so', 'libsqlite3_python.so')
# Python's library: what no tool here imports, and the test modules
PY_SKIP = {'test', 'idlelib', 'tkinter', 'turtledemo', 'ensurepip', 'pydoc_data', 'venv', '__pycache__', 'site-packages', 'lib2to3', 'unittest/test'}
PY_SKIP_DYNLOAD = ('_test', '_xxtestfuzz', '_ctypes_test', 'xxlimited', 'xxsubtype', '_tkinter')
STAMP = (2026, 1, 1, 0, 0, 0)


# The scripts phone_pack.py prepare runs: itself, and those it starts (runpy, or an interpreter each: patch_nso.py; spv_build.py starts spv_android.py)
ENTRIES = ('dm/android/tools/phone_pack.py', 'dm/tools/patch_nso.py', 'dm/android/tools/spv_build.py', 'dm/android/tools/spv_android.py', 'dm/android/tools/spv_hmma.py',
           'dm/android/tools/spv_npu_split.py')
# where their imports are found on the phone, after the importing script's own folder: PackService.java's PYTHONPATH (the zbic and lz4 stand-ins), then phone_pack.py's
SEARCH = ('dm/android/ondevice/py', 'dm/android/tools', 'dm/gfx/tools', 'dm/tools', 'dm/games', 'scripts')
# imports the repository does not hold, besides the standard library's: Capstone's binding (site/capstone, from --capstone), and modules only a computer's run of
# the same tools imports (a zstd backport before Python 3.14, fontTools for making fonts, importlib_resources for Capstone before Python 3.9)
ELSEWHERE = {'capstone', 'backports', 'fontTools', 'importlib_resources'}


def imports(f):   # the top-level names f imports: import statements anywhere in it, and __import__ / importlib.import_module of a constant name
    out = set()
    for n in ast.walk(ast.parse(f.read_text(encoding='utf-8'), str(f))):
        if isinstance(n, ast.Import): out |= {a.name.split('.')[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0: out.add(n.module.split('.')[0])
        elif isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) and \
                (isinstance(n.func, ast.Name) and n.func.id == '__import__' or isinstance(n.func, ast.Attribute) and n.func.attr == 'import_module'):
            out.add(n.args[0].value.split('.')[0])
    return out


def repo_files(game):
    """The repository's files for tools.zip, as (path under the repository): the scripts phone_pack.py prepare runs and every module they import, found as on the
    phone, and the files they read. Stops (SystemExit) on one that is missing, or an import found nowhere: an app packed without it would stop on the phone, at the
    step that needs it"""
    # the patch files patch_nso.py loads (its SHARED, and every profile's), walked as scripts are: they import the rewriter's encoders
    patches = [Path('dm/tools/sdk_patches.py')] + sorted(p.relative_to(REPO) for p in (REPO / 'dm/games').glob('*/patches.py'))
    out, todo, missing = set(), [Path(e) for e in ENTRIES] + patches, {}
    def need(rel):
        if not (REPO / rel).is_file(): sys.exit(f'[RED] stage_pack.py: {rel} is missing (phone_pack.py prepare needs it)')
        out.add(Path(rel))
    while todo:
        f = todo.pop()
        if f in out: continue
        need(f)
        for top in sorted(imports(REPO / f)):
            if top in sys.stdlib_module_names or top in ELSEWHERE: continue
            found = next((c for d in (f.parent.as_posix(), *SEARCH) for c in (Path(d) / f'{top}.py', Path(d) / top / '__init__.py') if (REPO / c).is_file()), None)
            if found is None: missing.setdefault(top, f)
            elif found.name == '__init__.py':   # a package (the lz4 stand-in): all of it
                out.update(p.relative_to(REPO) for p in (REPO / found.parent).rglob('*.py') if '__pycache__' not in p.parts)
            else: todo.append(found)
    if missing: sys.exit('[RED] stage_pack.py: imports found nowhere in the repository: ' + ', '.join(f'{m} (by {f})' for m, f in sorted(missing.items())))
    profile = REPO / 'dm/games' / game
    if not (profile / 'game.tsv').is_file(): sys.exit(f'[RED] stage_pack.py: no game profile {game}')
    out.update(p.relative_to(REPO) for p in profile.iterdir() if p.is_file() and p.name != 'README.md')   # its tables, android_defaults.txt, pipeline seed
    need('dm/gfx/nvn/dmsh_abi.h')
    return sorted(out)


def put(z, arc, data):
    zi = zipfile.ZipInfo(arc, STAMP); zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16
    z.writestr(zi, data)


def python_zip(prefix, dst):
    lib = Path(prefix) / 'lib'
    with zipfile.ZipFile(dst, 'w') as z:
        for f in sorted((lib / 'python3.14').rglob('*')):
            rel = f.relative_to(lib)
            parts = rel.parts[1:]
            if not f.is_file() or any(p in PY_SKIP for p in parts) or '/'.join(parts[:2]) in PY_SKIP or parts[0].startswith('config-3.14'): continue
            if parts[0] == 'lib-dynload' and f.name.startswith(PY_SKIP_DYNLOAD): continue
            put(z, str(Path('lib') / rel), f.read_bytes())


def tools_zip(game, capstone_py, dst):
    with zipfile.ZipFile(dst, 'w') as z:
        for rel in repo_files(game): put(z, str(rel), (REPO / rel).read_bytes())
        for f in sorted(Path(capstone_py).rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts: put(z, str(Path('site/capstone') / f.relative_to(capstone_py)), f.read_bytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for o in ('--python', '--pack-lib', '--capstone', '--unpack', '--spirv', '--xlate', '--game'): ap.add_argument(o, required=True)
    ap.add_argument('--fonts'); ap.add_argument('--notice', action='append', default=[]); ap.add_argument('out')
    a = ap.parse_args()
    out = Path(a.out); shutil.rmtree(out, ignore_errors=True); (out / 'lib').mkdir(parents=True); (out / 'assets').mkdir()
    libs = [Path(a.python) / 'lib' / n for n in PY_LIBS] + [Path(a.pack_lib), Path(a.capstone) / 'lib/libcapstone.so', Path(a.unpack), Path(a.spirv), Path(a.xlate)]
    for f in libs:
        if not f.is_file(): sys.exit(f'[RED] stage_pack.py: {f} is missing')
        shutil.copyfile(f, out / 'lib' / f.name)
    want = {'libocn_pack.so', 'libcapstone.so', 'libocn_unpack.so', 'libocn_spirv.so', 'libdmsh_xlate.so'}
    if not want <= {f.name for f in libs}: sys.exit(f'[RED] stage_pack.py: the libraries must be named {", ".join(sorted(want))}')
    capstone_py = Path(a.capstone) / 'py/capstone'
    if not (capstone_py / '__init__.py').is_file(): sys.exit(f'[RED] stage_pack.py: no Capstone binding in {capstone_py}')
    python_zip(a.python, out / 'assets/python.zip')
    tools_zip(a.game, capstone_py, out / 'assets/tools.zip')
    if a.fonts:
        (out / 'assets/fonts').mkdir()
        for n in ('nintendo_ext.ttf', 'standard.ttf'):
            if (Path(a.fonts) / n).is_file(): shutil.copyfile(Path(a.fonts) / n, out / 'assets/fonts' / n)
    notices = [('Python 3.14 (python.org\'s Android build)', Path(a.python) / 'lib/python3.14/LICENSE.txt'),
               ('Ryujinx\'s shader translator (the shader translation)', REPO / 'dm/third_party/ryujinx/LICENSE.txt')]
    for n in a.notice:
        what, _, f = n.partition('=')
        if not what or not f: sys.exit(f'[RED] stage_pack.py: --notice takes "<what>=<licence file>", not {n!r}')
        notices.append((what, Path(f)))
    text = []
    for what, f in notices:
        if not f.is_file(): sys.exit(f'[RED] stage_pack.py: no licence file {f} for {what}')
        text.append(f'{"=" * 78}\n{what}\n{"=" * 78}\n\n{f.read_text(encoding="utf-8", errors="replace").strip()}\n\n')
    (out / 'assets/NOTICES.txt').write_text(''.join(text), encoding='utf-8')
    h = hashlib.sha256()
    for f in sorted(p for p in out.rglob('*') if p.is_file()): h.update(str(f.relative_to(out)).encode() + b'\0' + f.read_bytes())
    (out / 'assets/version.txt').write_text(h.hexdigest() + '\n')
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    print(f'{out}: {size / 1e6:.0f} MB ({", ".join(f"{p.name} {p.stat().st_size / 1e6:.1f} MB" for p in sorted((out / "lib").iterdir()))}; '
          f'python.zip {(out / "assets/python.zip").stat().st_size / 1e6:.1f} MB, tools.zip {(out / "assets/tools.zip").stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
