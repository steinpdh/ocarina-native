#!/usr/bin/env python3
# The packing app's steps on the phone (dm/android/ondevice/README.md): from the player's .nup to what the host loads, in the app's one process, starting no
# programs (an app can't). Each step's output is the Mac's byte for byte. prepare is what the app runs (PackService.java); code and split are its first steps
# on their own, for tests:
#   code   the game's version out of the .nup with pack_nup.py's own reader (every file checked against its SHA-256), checked against the profile's build rows;
#          its ExeFS into <work dir>/ExeFS; then patch_nso.py on each module, each in an interpreter of its own (the rewriter is a script with module-level
#          state), all at once, each serial inside (DM_REWRITE_J=1: its fork pool is the Mac's)
#   split  the shader split of a version the profile registers, as the Mac's Android build makes it (DM_SPLIT_FROM_MAP: only the files the shader map names,
#          1,124 of Ocarina's 186,587, 268 MB): those files out of the .nup into <work dir>/split_romfs, chosen by the split's own rule (shader_split.from_map),
#          then shader_split.py as a module, its pool interpreters; the tables it makes checked against the profile's, row for row, as the Mac checks them
#   prepare  everything the launcher's game folder holds, in this order, each step stamped in <work dir> so a Prepare stopped partway (paused, or the app
#          ended) goes on from the step it was in: the RomFS read in place (pack_nup.in_place: every file of the .nup checked against its SHA-256 first, so a
#          damaged copy stops in a minute, not after the shaders), the code, the split, the shaders (spv_build.py, which keeps every shader it finished), the
#          upscaler networks' parts (spv_hmma.py, spv_npu_split.py), the shaders' pack, then the launcher's files (control data, icon, fonts, pipeline seed,
#          defaults.txt, game.json). It reports where it is in <report dir>/status.json, and its lines go to <report dir>/prepare.log (--report; the work dir
#          by default): the app keeps them where adb and the player can read them, and the rest in its own storage. Once the game is ready, the work
#          folder keeps only its stamps and the rewriter's logs (IN_WORK: about 4 GB of Ocarina's, most of it the translated shaders that spv.pack holds).
#          A step runs again when its stamp or its output in the game folder is missing, from the step that makes what it needs (todo), and the shaders of a
#          ready game's pack go back into the work folder first (seed_spv), so that another app's tools translate only what they change
# patch_nso.py starts itself again (os.execve) when a module's patch sites outgrow the patch area; in an app that would replace the app, so here the call
# ends that module's run and it runs again in a new interpreter with the size it asked for (Ocarina's modules fit the first time).
# DM_GAME names the profile. The phone needs Capstone (LIBCAPSTONE_PATH), the zbic and lz4 stand-ins of dm/android/ondevice/py on the path, and
# PYTHONMALLOC=mimalloc: Android's allocator (Scudo) gives each size class 256 MB, and the rewrite of Ocarina's main keeps more of Capstone's 1,864-byte
# instruction details than that (it failed at 4 GB, class after class filled; the Mac's malloc has no such limit, and with mimalloc it peaks at 4.7 GB).
# Usage: phone_pack.py code <game.nup> <work dir> <code dir>
#        phone_pack.py split <game.nup> <work dir> <package dir>   (after code: it reads <work dir>/ExeFS/main)
#        phone_pack.py prepare <game.nup> <work dir> <game dir> --xlate <libdmsh_xlate.so> [--fonts <dir>] [--report <dir>] [-j N] [--allow-damaged]
#        (exit 1 on error)
# <game.nup> may be fd:<descriptor>, a descriptor of the file the app holds open (Android's file picker gives no path).
import json, os, shutil, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (REPO / 'dm/gfx/tools', REPO / 'dm/tools', REPO / 'dm/games', REPO / 'scripts', HERE):   # (HERE: the tools prepare runs, which import what is beside them)
    if str(p) not in sys.path: sys.path.insert(0, str(p))


class Error(Exception): pass


# ---------------- What the Mac's build (scripts/build_android_from_nsp.py) makes the same way, with these: the shaders' pack, defaults.txt, the language ----------------
SPV_PACK, SPK_MAGIC, SPK_NAME, SPK_DATA, SPK_HEAD = 'spv.pack', b'OCNSPVP1', 32, 4096, 56   # the shaders' pack: spv_pack.h's layout
SPARE = 64 << 20   # left free on the pack's drive besides the pack


def size_text(n): return f'{n / 1e9:.1f} GB' if n >= 1e9 else f'{max(n, 0) / 1e6:.0f} MB'


def room(f, need, what):   # room for a file of need bytes at f (what it holds now counts, as it is overwritten), or a plain stop
    try: free = shutil.disk_usage(f.parent).free
    except OSError: return
    have = f.stat().st_size if f.is_file() else 0
    if free + have < need + SPARE:
        raise Error(f'{size_text(free)} free where {what} goes ({f}): it needs {size_text(need)}, plus {size_text(SPARE)} left free. Free up '
                    f'{size_text(need + SPARE - free - have)} there, then try again')


def spv_digest(files):   # the folder's files by name, size and modification time → 32 bytes (the pack's header holds them)
    import hashlib
    h = hashlib.sha256()
    for f in files: st = f.stat(); h.update(f'{f.name}\t{st.st_size}\t{st.st_mtime_ns}\n'.encode())
    return h.digest()


def npu_part(name):   # an upscaler network's part for the NPU, which spv_android.py cuts into the spv folder (<key>.npu_in.spv ... <key>.npu.json): it goes to the phone in
    # the shaders' overlay (spv.over, where the launcher looks for it: LauncherNpu.hasParts), not the pack, whose names are SPK_NAME - 1 bytes (<key>.npu_mid.qcom.spv: 33)
    return len(name) > 21 and name[16:21] == '.npu_' or name[16:] == '.npu.json'


STEADY = 64 << 20   # bytes


class Steady:
    """Writes that wait for the storage every STEADY bytes, with OCN_STEADY_WRITES=1 (PackService.java, on a Snapdragon 8 Gen 2); nothing without it. An app's update takes
    the 3.5 GB of shaders out of the game's pack as 103,000 files and packs them again at once. The kernel lets 1-2 GB of that stand unwritten, which it can't reclaim: on
    the Odin 2 Portal, whose top 4 GB are a Movable zone, the Normal zone then stayed at its low mark, the memory stall rose, and the low-memory killer ended the Prepare
    itself. add(n, sync, *read): n bytes were written; at the limit sync() waits for them, and the pages of the files in read (descriptors, all on storage) are let go"""
    def __init__(self): self.on, self.n = os.environ.get('OCN_STEADY_WRITES') == '1', 0

    def add(self, n, sync, *read):
        if not self.on: return
        self.n += n
        if self.n < STEADY: return
        self.n = 0; sync()
        for fd in read: self.drop(fd)

    def drop(self, fd):
        if self.on and hasattr(os, 'posix_fadvise'): os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def pack_spv_store(spv, dst, say=print, progress=None, room=room):
    """The spv folder → dst (spv_pack.h's layout), unless dst holds the folder as it is already → dst. progress(done, total) while it packs; room(f, need, what)
    checks the drive first (the Mac's build gives its own, which names the drive)"""
    import struct
    spv, dst = Path(spv), Path(dst)
    if any(p.is_dir() for p in spv.iterdir()): raise Error(f'{spv} has folders in it, and the shaders\' pack holds one folder\'s files')
    files = sorted((f for f in spv.iterdir() if f.is_file() and not f.name.startswith('.') and not npu_part(f.name)), key=lambda f: f.name.encode())
    long = [f.name for f in files if len(f.name.encode()) >= SPK_NAME]
    if long: raise Error(f'{len(long)} shader file names are {SPK_NAME} bytes or longer, which the shaders\' pack can\'t name (the first: {long[0]})')
    digest = spv_digest(files)
    if dst.is_file():
        with open(dst, 'rb') as f: head = f.read(SPK_HEAD)
        if head[:8] == SPK_MAGIC and head[24:SPK_HEAD] == digest: say(f'{dst.name}: the shaders as packed already ({len(files):,} files)'); return dst
    sizes = [f.stat().st_size for f in files]
    room(dst, SPK_DATA + sum(-(-n // 16) * 16 for n in sizes) + 48 * len(files), 'the shaders\' pack')
    tmp, ents, off, steady = dst.with_name(dst.name + '.new'), [], SPK_DATA, Steady()
    try:
        with open(tmp, 'wb') as o:
            o.write(bytes(SPK_DATA))
            for i, f in enumerate(files):
                if progress and i % 2000 == 0: progress(i, len(files))
                with open(f, 'rb') as r: data = r.read(); steady.drop(r.fileno())
                pad = -len(data) % 16
                o.write(data + bytes(pad)); ents.append((f.name.encode(), off, len(data))); off += len(data) + pad
                steady.add(len(data) + pad, lambda: (o.flush(), os.fsync(o.fileno())), o.fileno())
            o.write(b''.join(struct.pack('<32sQII', n, a, k, k) for n, a, k in ents))
            o.seek(0); o.write(SPK_MAGIC + struct.pack('<IIQ', 1, len(ents), off) + digest)
        os.replace(tmp, dst)
    finally: tmp.unlink(missing_ok=True)
    say(f'{dst.name}: {len(files):,} shader files in one, {size_text(dst.stat().st_size)}')
    return dst


def defaults_text(g, lang):   # the game folder's defaults.txt: the game language, then the profile's android_defaults.txt; the launcher reads it before it sets its own
    import game
    return f'DM_LANG={lang}\n' + game.android_defaults(g)


LANG_NEAR = {'en-US': 'en-GB', 'en-GB': 'en-US', 'fr': 'fr-CA', 'fr-CA': 'fr', 'es': 'es-419', 'es-419': 'es', 'pt': 'pt-BR', 'pt-BR': 'pt'}   # the same language for another region


def language_code(s):
    """A game language as typed (a code such as ja / zh-Hans, any case, _ for -, or its name such as Japanese) → its language code (nacp.LANGUAGES); None when it is none of them"""
    import nacp
    k = s.strip().lower().replace('_', '-')
    for c, n in nacp.LANGUAGES:
        if k in (c.lower(), n.lower()): return c
    return {'en': 'en-US', 'english': 'en-US', 'zh-cn': 'zh-Hans', 'zh-tw': 'zh-Hant'}.get(k)   # the settings' older codes for Chinese


def game_language(want, asked, have):
    """The language code to pack: want when the game supports it, else the same language for another region (en-GB for en-US, es for es-419, ...); have: the game's
    languages (empty: unknown, want as is). A language the game lacks stops the build when it was asked for; English, the default, then falls back to the game's first"""
    import nacp
    if not have or want in have: return want
    if LANG_NEAR.get(want) in have: return LANG_NEAR[want]
    if asked: raise Error(f'the game has no {want} ({dict(nacp.LANGUAGES)[want]}); its languages: {language_list(have)} (--language)')
    return have[0]


def language_list(codes):
    import nacp
    names = dict(nacp.LANGUAGES)
    return ', '.join(f'{c} ({names[c]})' for c in codes)


def profile():
    import game
    if not os.environ.get('DM_GAME'): raise Error('DM_GAME must name the game profile')
    return game.load(os.environ['DM_GAME'])


def open_game(path, g):
    """The .nup at path → (Nup, its package of the version the profile registers, that version). The highest registered version it holds is taken"""
    import pack_nup
    n = pack_nup.Nup(path)
    try:
        app, base, vers, _ = pack_nup.scan(n)
        if app != g.title_id: raise Error(f'{Path(path).name} holds {app:016X}, not {g.title_id:016X}')
        known = {int(v.lstrip('v')): v for v in g.builds()}   # build rows name versions as v<number>
        have = sorted(v for v in vers if v in known)
        if not have:
            raise Error(f'{Path(path).name} holds version{"s" if len(vers) != 1 else ""} {", ".join(map(str, sorted(vers))) or "0 only"}; '
                        f'this app plays {", ".join(sorted(known.values()))}')
        return n, vers[have[-1]], known[have[-1]]
    except BaseException:
        n.close(); raise


def extract_code(n, k, ver, g, exefs):
    """The version's ExeFS into exefs (pack_nup.exefs: checked against the .nup's hashes, kept when it is there already), each module the profile's build row
    names checked against its build ID (the first 16 bytes) → the modules to rewrite, in load order"""
    import nso, pack_nup
    pack_nup.exefs(n, k, Path(exefs))
    for m, want in g.builds()[ver].items():
        if m == 'display': continue
        f = Path(exefs) / m
        if not f.is_file(): raise Error(f'{ver} has no {m} module')
        got = nso.load(f.read_bytes(), m).build_id[:16].hex()
        if got != want.lower(): raise Error(f'{m} module {got} is not the build {want} of {ver}')
    return g.modules_in(exefs)


RUN = '''
import os, runpy, sys
sys.path[:] = {path!r}
sys.argv = [{script!r}, {src!r}, {out!r}, {name!r}]
os.environ['DM_REWRITE_PROGRESS'] = {log!r} + '.progress'   # this interpreter's own copy of the environment, read by patch_nso.py as it starts
class Again(BaseException): pass
def again(exe, argv, env): raise Again(env.get('DM_PATCH_FRONT', ''))
os.execve = again
status = 'ok'
with open({log!r}, 'w', buffering=1) as log:
    sys.stdout = sys.stderr = log
    try: runpy.run_path({script!r}, run_name='__main__')
    except Again as e: status = 'again ' + e.args[0]
    except SystemExit as e:
        if e.code not in (None, 0): status = f'exit {{e.code}}'
    except BaseException as e:
        import traceback; traceback.print_exc(); status = f'{{type(e).__name__}}: {{e}}'
    finally: sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
with open({log!r} + '.status', 'w') as f: f.write(status)
'''


def rewrite(exefs, out, mods, logs, say=print, progress=None):
    """patch_nso.py on each module of exefs into out, each in its own interpreter, all at once → {module: seconds}. progress(part done, modules done),
    if given, about twice a second while they run: each module's own progress (patch_nso.py's DM_REWRITE_PROGRESS file), weighted by its size"""
    import concurrent.interpreters as ci
    os.environ.update(DM_TARGET='android', DM_REWRITE_J='1', PYTHONUTF8='1')   # read by each interpreter as it starts
    os.environ.setdefault('WORK', str(Path(logs)))
    Path(out).mkdir(parents=True, exist_ok=True); Path(logs).mkdir(parents=True, exist_ok=True)
    script, path = str(REPO / 'dm/tools/patch_nso.py'), [str(REPO / 'dm/tools')] + sys.path
    took, todo = {}, list(mods)
    if todo:
        interps = {m: ci.create() for m in todo}
        for i in interps.values(): i.exec('import ctypes')   # one at a time: CPython 3.14.10's ctypes race between interpreters (interp_pool.py)
        def one(m):
            t = time.monotonic()
            log = str(Path(logs) / f'rewrite_{m}.log')
            interps[m].exec(RUN.format(path=path, script=script, src=str(Path(exefs) / m), out=str(out), name=m, log=log))
            took[m] = time.monotonic() - t
        threads = [threading.Thread(target=one, args=(m,)) for m in todo]
        for m in todo: (Path(logs) / f'rewrite_{m}.log.progress').unlink(missing_ok=True)
        for t in threads: t.start()
        size = {m: max((Path(exefs) / m).stat().st_size, 1) for m in todo}
        def part(m):
            if m in took: return 1.0
            try: d, t = (Path(logs) / f'rewrite_{m}.log.progress').read_text().split(); return min(int(d) / max(int(t), 1), 1.0)
            except (OSError, ValueError): return 0.0
        while (alive := next((t for t in threads if t.is_alive()), None)) is not None:
            if progress: progress(sum(size[m] * part(m) for m in todo) / sum(size.values()), len(took))
            alive.join(0.5)
        for t in threads: t.join()
        for i in interps.values(): i.close()
        again = []
        for m in todo:
            st = (Path(logs) / f'rewrite_{m}.log.status').read_text()
            if st.startswith('again ') and 'DM_PATCH_FRONT' not in os.environ: again.append((m, st.split()[1]))
            elif st != 'ok': raise Error(f'patch_nso.py on {m}: {st} (log: {Path(logs) / f"rewrite_{m}.log"})')
        for m, front in again:   # one at a time, with the size it asked for in the environment its new interpreter starts with
            say(f'{m}: the patch area needs {front}; rewriting again')
            os.environ['DM_PATCH_FRONT'] = front
            try: took.update(rewrite(exefs, out, [m], logs, say))
            finally: del os.environ['DM_PATCH_FRONT']
    return took


def code(nup, work, out, say=print):
    g = profile()
    n, k, ver = open_game(nup, g)
    t = time.monotonic()
    try: mods = extract_code(n, k, ver, g, Path(work) / 'ExeFS')
    finally: n.close()
    say(f'{g.id} {ver}: ExeFS read and checked in {time.monotonic() - t:.1f} s; modules {" ".join(mods)}')
    took = rewrite(Path(work) / 'ExeFS', out, mods, Path(work) / 'logs', say)
    say('rewritten: ' + ', '.join(f'{m} {s:.1f} s' for m, s in took.items()))


SPLIT_TABLES = ('shader_map.tsv', 'shader_facts.tsv', 'shader_pairs.tsv', 'pso_pairs.tsv')   # the split's outputs, in build_ipa_from_nsp.py split_shaders' order
TARGETED_UNCHECKED = ('shader_pairs.tsv',)   # what a split of only the map's files cannot make whole (build_ipa_from_nsp.py, split_from_map)
SPLIT_BY_NAME = ('Pack/ZsDic.pack.zs',)   # what the split opens by its path, outside its list of files: the zstd dictionaries (shader_split.zs_dicts)


def safe_rel(r):
    parts = r.split('/')
    if any(p in ('', '.', '..') or '\0' in p for p in parts): raise Error(f'unsafe RomFS path {r!r} in the .nup')
    return r


def split_inputs(n, k, g, dest):
    """The RomFS files the profile's shader map names, by the split's own rule (shader_split.from_map), and those it opens by name, out of the .nup into dest,
    each checked against its SHA-256 → (files, bytes)"""
    import shutil, shader_split
    files = []
    def walk(d, pre):
        for name, isdir, i in n.children(d):
            r = safe_rel(pre + os.fsdecode(name))
            if isdir: walk(i, r + '/')
            else: files.append((i, r))
    walk(k.romfs, '')
    kept = shader_split.from_map(files, str(g.table('shader_map.tsv')))
    kept += [(i, r) for i, r in files if r in SPLIT_BY_NAME and (i, r) not in kept]
    shutil.rmtree(dest, ignore_errors=True)
    size = 0
    for i, r in kept:
        f = Path(dest) / r
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, 'wb') as out: size += n.copy(i, out)
    return len(kept), size


def data_rows(b):   # a table's data rows, without its # lines (build_ipa_from_nsp.py data_rows)
    return [l for l in b.splitlines() if not l.startswith(b'#')]


def table_rows(name, b):   # a split table's data rows as the profile keeps them: a shader map's RomFS paths as their hashes on either side (shader_split.py hash_sources;
    # build_ipa_from_nsp.py table_rows), so the split's own map and a profile's, which names the game's files only by hash, compare row for row
    import shader_split
    return data_rows(shader_split.hash_sources(b) if name == 'shader_map.tsv' else b)


def split(nup, work, pkg, say=print):
    """The shader split into pkg (its tables in <work dir>/tables), as the Mac's Android build makes it for a registered version"""
    import shutil, shader_split
    g = profile()
    n, k, ver = open_game(nup, g)
    t = time.monotonic()
    try: count, size = split_inputs(n, k, g, Path(work) / 'split_romfs')
    finally: n.close()
    say(f'{count:,} RomFS files ({size / 1e6:.0f} MB) out of the .nup and checked in {time.monotonic() - t:.1f} s')
    tables = Path(work) / 'tables'
    shutil.rmtree(tables, ignore_errors=True); tables.mkdir(parents=True)
    shutil.rmtree(pkg, ignore_errors=True)
    argv, os.environ['DM_SPLIT_FROM_MAP'] = sys.argv, str(g.table('shader_map.tsv'))
    sys.argv = ['shader_split.py', str(Path(work) / 'split_romfs'), str(Path(work) / 'ExeFS/main'), str(pkg)] + [str(tables / t) for t in SPLIT_TABLES]
    t = time.monotonic()
    try: shader_split.main()
    except SystemExit as e:
        if e.code not in (None, 0): raise Error(f'shader_split.py stopped: {e.code}') from None
    finally: sys.argv = argv; del os.environ['DM_SPLIT_FROM_MAP']
    say(f'split in {time.monotonic() - t:.1f} s')
    names = [t for t in SPLIT_TABLES if t not in TARGETED_UNCHECKED and (t != 'pso_pairs.tsv' or g.table(t).is_file())]
    diff = [t for t in names if table_rows(t, (tables / t).read_bytes()) != table_rows(t, g.table(t).read_bytes())]
    if diff: raise Error(f'the split shader tables differ from game profile {g.id}\'s: {", ".join(diff)} (the split\'s are in {tables})')
    shutil.rmtree(Path(work) / 'split_romfs', ignore_errors=True)
    say(f'tables checked against the profile: {", ".join(names)}')


VERSION = 1   # of prepare's steps and stamps: a change to what a step makes raises it, so an earlier Prepare's stamps are not taken
STEPS = ('romfs', 'code', 'split', 'shaders', 'npu', 'pack', 'files')
STEP_NAMES = {'romfs': "Checking the game's files", 'code': "Rewriting the game's code", 'split': 'Finding the shaders', 'shaders': 'Translating the shaders',
              'npu': 'Preparing the upscaler for the NPU', 'pack': 'Packing the shaders', 'files': 'Finishing'}
ROMFS_IMAGE = 'RomFS.nup.img'   # front_android.c takes it for DM_ROMFS; the app gives the .nup as DM_ROMFS_BASE (dm/host/romfs_image.h)
IN_WORK = ('ExeFS', 'code.new', 'split_romfs', 'tables', 'pkg', 'spv', 'spv.seed', 'spv.over', 'tmp')   # what the work folder holds that a ready game no longer needs
IN_GAME = {'romfs': ROMFS_IMAGE, 'code': 'code', 'pack': 'spv.pack', 'files': 'game.json'}   # each step's output in the game folder
MAKES = {'code': 'ExeFS', 'split': 'pkg', 'shaders': 'spv', 'npu': 'spv.over'}   # what a step leaves in the work folder for a later one
NEEDS = {'split': ('code',), 'shaders': ('split',), 'npu': ('shaders',), 'pack': ('shaders', 'npu')}   # the steps whose work a step reads


def todo(work, game, keys):
    """The steps a Prepare runs, keys being each step's stamp (one for all, or a dict): from the first step whose stamp or game-folder output is missing, to the end
    (what comes after a step is made from it), or from an earlier one that makes what that step needs, when a finished run removed it (IN_WORK); none when the
    game is ready"""
    work, game = Path(work), Path(game)
    if isinstance(keys, str): keys = dict.fromkeys(STEPS, keys)
    def ok(s): f = work / f'done.{s}'; return f.is_file() and f.read_text() == keys[s] and (s not in IN_GAME or (game / IN_GAME[s]).exists())
    i = next((i for i, s in enumerate(STEPS) if not ok(s)), None)
    if i is None: return []
    while True:
        gone = [STEPS.index(p) for p in NEEDS.get(STEPS[i], ()) if not (work / MAKES[p]).exists()]
        if not gone: return list(STEPS[i:])
        i = min(gone)


def fonts_digest(fonts):   # the fonts the files step copies (another app's fonts make that step again)
    import hashlib
    h = hashlib.sha256()
    for name in ('nintendo_ext.ttf', 'standard.ttf'):
        f = Path(fonts) / name if fonts else None
        h.update(name.encode() + b'\0' + (f.read_bytes() if f and f.is_file() else b'-'))
    return h.hexdigest()[:16]


def seed_spv(game, work, say):
    """A ready game's translations back into <work>/spv, which a finished run removed: the shaders of its spv.pack, and the upscaler networks' parts of its
    spv.over (npu_part), as the shaders step left them. spv_build.py then keeps every shader whose record still matches, and translates the rest. → how many files"""
    import struct
    pack, spv, tmp = game / SPV_PACK, work / 'spv', work / 'spv.seed'
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(); steady = Steady()
    try:
        with open(pack, 'rb') as f:
            head = f.read(SPK_HEAD)
            if len(head) < SPK_HEAD or head[:8] != SPK_MAGIC: raise ValueError('not a shader pack')
            ver, count, at = struct.unpack_from('<IIQ', head, 8)
            if ver != 1: raise ValueError(f'version {ver}')
            f.seek(at); table = f.read(48 * count)
            if len(table) != 48 * count: raise ValueError('its index is cut short')
            for i in range(count):
                raw, off, length, stored = struct.unpack_from('<32sQII', table, 48 * i)
                name = raw.rstrip(b'\0').decode('ascii')
                if not name or name.startswith('.') or '/' in name or '\\' in name or stored != length: raise ValueError(f'entry {i} ({name!r})')
                f.seek(off); data = f.read(length)
                if len(data) != length: raise ValueError(f'{name} is cut short')
                (tmp / name).write_bytes(data); steady.add(length, os.sync, f.fileno())   # (sync: the many small files at once, as an fsync each would take minutes)
        n = count
        over = game / 'spv.over'
        if over.is_dir():
            for p in over.iterdir():
                if npu_part(p.name): shutil.copyfile(p, tmp / p.name); n += 1
    except (OSError, ValueError, UnicodeDecodeError, struct.error) as e:
        shutil.rmtree(tmp, ignore_errors=True)
        say(f'[RED] the shaders of {pack} could not be taken back ({e}): every shader is translated again')
        return 0
    tmp.rename(spv)
    return n


class Status:
    """<report>/status.json, replaced whole each time: {"state": running|done|failed, "step", "index", "steps", "name", "phase", "done", "total", "unit", "started",
    "error"}. phase: the part of a step its counts are of (spv_build.py's 'step:' lines), or empty"""
    def __init__(self, report):
        self.path, self.d, self.last = Path(report) / 'status.json', {'state': 'running', 'steps': len(STEPS), 'started': time.time()}, 0.0
        try:   # a run that goes on after a pause keeps its first start (the launcher removes status.json when a .nup is picked)
            old = json.loads(self.path.read_text(encoding='utf-8'))
            if old.get('state') != 'done' and isinstance(old.get('started'), (int, float)): self.d['started'] = old['started']
        except (OSError, ValueError): pass

    def set(self, force=False, **k):
        self.d.update(k)
        if not force and time.monotonic() - self.last < 0.5: return
        self.last = time.monotonic()
        tmp = self.path.with_suffix('.tmp'); tmp.write_text(json.dumps(self.d), encoding='utf-8'); os.replace(tmp, self.path)

    def step(self, name):
        self.set(force=True, step=name, index=STEPS.index(name) + 1, name=STEP_NAMES[name], phase='', done=0, total=0, unit='')


class Lines:
    """stdout while a step runs: every line to the log; spv_build.py's 'progress: <done>/<total>' and 'step: <part>' (each part counts again) to the status"""
    def __init__(self, log, st): self.log, self.st, self.buf, self.red = log, st, '', ''   # red: the last [RED] line, a tool's own reason when it stops (run_script)
    def write(self, b):
        self.log.write(b); self.buf += b
        *done, self.buf = self.buf.split('\n')
        for ln in done:
            if ln.startswith('progress: '):
                d, _, t = ln[10:].partition('/')
                if d.isdigit() and t.isdigit(): self.st.set(done=int(d), total=int(t), unit='shaders')
            elif ln.startswith('step: '): self.st.set(force=True, phase=ln[6:].strip(), done=0, total=0)
            elif ln.startswith('[RED] '): self.red = ln[6:].strip()
        return len(b)
    def flush(self): self.log.flush()


def tools_digest():   # the tools a Prepare's steps run, so a changed app makes them again (the shaders keep their own per-shader record: spv_build.py)
    import hashlib
    h = hashlib.sha256(str(VERSION).encode())
    for d in ('dm/tools', 'dm/gfx/tools', 'dm/android/tools', 'dm/games', 'scripts'):
        for f in sorted((REPO / d).rglob('*')):
            if f.is_file() and f.suffix in ('.py', '.tsv', '.txt', '.keys4', '.metal', '.json') and '__pycache__' not in f.parts:
                h.update(str(f.relative_to(REPO)).encode() + b'\0' + f.read_bytes())
    return h.hexdigest()[:16]


SHADERS_ROOM = 10_000_000_000   # free on the work folder's drive before a first Prepare: what spv_build.py asks for (room: 8.6 GB for the game's shaders) and what the steps before it leave there


def space_text(need, free): return (f'Not enough free space: translating the shaders needs about {size_text(need)} free for a while, and there are {size_text(free)}. '
                                    f'Free {size_text(need - free + 50_000_000)} more, then start Prepare again. What is done already is kept')


def first_room(work, game):
    """A first Prepare without room for the shaders' step stops before the steps ahead of it: on an AYN Thor they took six minutes, then it stopped there. One that has
    translated shaders already (an update, a run that goes on) needs less and is left to spv_build.py's own check"""
    if (work / 'spv').exists() or (game / 'spv.pack').is_file(): return
    try: free = shutil.disk_usage(work).free
    except OSError: return
    if free < SHADERS_ROOM: raise Error(space_text(SHADERS_ROOM, free))


def why_stopped(script, code, red):   # what the launcher shows when a tool stops: the reason it gave (its last [RED] line), not its exit code alone
    import re
    m = re.search(r'not enough free space .* has ([0-9.]+) GB free, and they need about ([0-9.]+) GB there', red)
    if m: return space_text(float(m[2]) * 1e9, float(m[1]) * 1e9)
    return red or f'{Path(script).name} stopped: {code}'


def run_script(script, argv, fatal=True):   # a tool's script in this process, as its program would run (the app may not start one)
    import runpy
    old = sys.argv
    if isinstance(sys.stdout, Lines): sys.stdout.red = ''
    sys.argv = [str(script)] + [str(a) for a in argv]
    try: runpy.run_path(str(script), run_name='__main__')
    except SystemExit as e:
        if e.code not in (None, 0):
            if fatal: raise Error(why_stopped(script, e.code, getattr(sys.stdout, 'red', ''))) from None
            print(f'[RED] {Path(script).name} stopped: {e.code}')
    finally: sys.argv = old


def launcher_files(n, k, base, g, ver, game, fonts, say):
    """What the launcher reads beside the game: its control data and icon, the fonts, the profile's pipeline seed, defaults.txt and game.json
    (build_android_from_nsp.py push_game's 'launcher files', and its fonts)"""
    import nacp, pack_nup
    game = Path(game)
    pack_nup.control(k, game, pack_nup.app_package(n) if base is None else None)
    font = game / 'font'; shutil.rmtree(font, ignore_errors=True); font.mkdir()
    for name in ('nintendo_ext.ttf', 'standard.ttf'):
        if fonts and (Path(fonts) / name).is_file(): shutil.copyfile(Path(fonts) / name, font / name)
        else: say(f'[RED] no {name} to put in the game\'s fonts' + (": the game uses the device's" if name == 'standard.ttf' else ': button icons show as "?"'))
    for name in ('pipelines.keys4', 'pipelines_cs.txt'):
        if (g.dir / name).is_file(): shutil.copyfile(g.dir / name, game / name)
        else: (game / name).unlink(missing_ok=True)
    nacp_path = game / 'control.nacp'
    lang = game_language('en-US', False, nacp.languages(nacp_path))
    (game / 'defaults.txt').write_text(defaults_text(g, lang), encoding='utf-8', newline='\n')
    label = nacp.name(nacp_path) or g.get('name', '') or g.id
    # romfs_bytes: no RomFS image of the game's files (RomFS.nup.img reads them from the .nup); nup_bytes: the .nup's size, which the launcher shows as the game's
    meta = {'title_id': g.id, 'name': label, 'version': ver, 'display': nacp.version(nacp_path), 'romfs_bytes': None, 'nup_bytes': len(n.mm)}
    (game / 'game.json').write_text(json.dumps(meta, indent=1), encoding='utf-8', newline='\n')


def prepare(nup, work, game, xlate, fonts=None, j=None, allow_damaged=False, report=None):
    """From the .nup to the launcher's game folder (see the top of this file); every line to <report>/prepare.log, the progress to <report>/status.json"""
    import pack_nup
    work, game, report = Path(work), Path(game), Path(report or work)
    os.umask(0o007)   # the app's is 077, and the code and spv.over folders move from its own storage to the game folder with their modes: adb could not read them
    for d in (work, game, report): d.mkdir(parents=True, exist_ok=True)
    st = Status(report)
    log = open(report / 'prepare.log', 'a', buffering=1, encoding='utf-8')
    out, err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = Lines(log, st)
    def say(m): print(m, flush=True)
    try:
        g = profile()
        n, k, ver = open_game(nup, g)
        _, base, _, _ = pack_nup.scan(n)
        key = f'{n.toc_sha.hex()} {tools_digest()}'
        keys = dict.fromkeys(STEPS, key); keys['files'] = f'{key} {fonts_digest(fonts)}'
        j = j or os.cpu_count() or 4
        say(f'prepare {time.strftime("%Y-%m-%d %H:%M:%S")}: {g.id} {ver} from {nup}, {j} workers, stamp {key}')
        def stamp(name): (work / f'done.{name}').write_text(keys[name])
        steps = todo(work, game, keys)
        if not steps: say('prepare: the game is ready already')
        elif 'shaders' in steps: first_room(work, game)
        for name in STEPS:
            if name not in steps: say(f'{name}: done before'); continue
            st.step(name); t = time.monotonic()
            for later in STEPS[STEPS.index(name):]: (work / f'done.{later}').unlink(missing_ok=True)   # what comes after a step is made from it
            if name == 'romfs':
                def prog(stage, done, total): st.set(done=done, total=total, unit='bytes')
                r = pack_nup.in_place(n, pack_nup.romfs_of(k, base), game / ROMFS_IMAGE, say=say, progress=prog)
                say(f'romfs: {r[0]:,} files read in place ({r[1] / 1e9:.2f} GB), {r[2]:,} unpacked ({r[3] / 1e9:.2f} GB)')
                if r[4]:
                    rows = '\n'.join(f'  {p} ({size:,} bytes, starts {head.hex() or "(nothing)"})' for p, size, head in r[4][:20])
                    msg = f'{len(r[4])} file(s) whose bytes do not start as their names promise, so this copy of the game is damaged:\n{rows}'
                    if not allow_damaged: raise Error(f'{msg}\nPrepare again from a good copy of the game')
                    say(f'[RED] {msg}\nkept as they are')
            elif name == 'code':
                mods = extract_code(n, k, ver, g, work / 'ExeFS')
                def prog(part, n): st.set(done=int(1000 * part), total=1000, unit='%', phase=f'{n} of {len(mods)} parts done')
                prog(0.0, 0); st.set(force=True)
                new = work / 'code.new'; shutil.rmtree(new, ignore_errors=True)
                took = rewrite(work / 'ExeFS', new, mods, work / 'logs', say, prog)
                say('code: rewritten: ' + ', '.join(f'{m} {s:.1f} s' for m, s in took.items()))
                shutil.rmtree(game / 'code', ignore_errors=True); shutil.move(str(new), str(game / 'code'))
            elif name == 'split':
                n.close(); n = None
                split(nup, work, work / 'pkg', say)
                n, k, ver = open_game(nup, g)
            elif name == 'shaders':
                for old in work.glob('tmp/spv_*'): shutil.rmtree(old, ignore_errors=True)   # what a run the app ended left (spv_build.py removes its own when it can)
                (work / 'tmp').mkdir(exist_ok=True); os.environ['WORK'] = str(work / 'tmp')
                if not (work / 'spv').exists() and (game / 'spv.pack').is_file():   # (the game folder is this game's; spv_build.py checks each shader it keeps)
                    t1 = time.monotonic(); got = seed_spv(game, work, say)
                    if got: say(f'shaders: {got:,} files of the game\'s pack taken back in {time.monotonic() - t1:.1f} s, to keep what still holds')
                run_script(HERE / 'spv_build.py', [work / 'pkg', work / 'spv', '--xlate', xlate, '--facts', g.table('shader_facts.tsv'), '-j', j])
            elif name == 'npu':
                over = work / 'spv.over'; shutil.rmtree(over, ignore_errors=True)
                run_script(HERE / 'spv_hmma.py', [work / 'spv', over])
                run_script(HERE / 'spv_npu_split.py', [work / 'spv', over, '--keys-from', over], fatal=False)   # not fatal, as on the Mac: a network without its parts runs whole
                for f in (work / 'spv').iterdir():
                    if npu_part(f.name): shutil.copyfile(f, over / f.name)
            elif name == 'pack':
                pack_spv_store(work / 'spv', game / SPV_PACK, say)
                shutil.rmtree(game / 'spv.over', ignore_errors=True)
                if any((work / 'spv.over').glob('*.spv')): shutil.copytree(work / 'spv.over', game / 'spv.over')
            elif name == 'files':
                launcher_files(n, k, base, g, ver, game, fonts, say)
            stamp(name); say(f'{name}: {time.monotonic() - t:.1f} s')
        if n: n.close()
        if steps:
            for d in IN_WORK: shutil.rmtree(work / d, ignore_errors=True)
            for d in work.glob('spill.*'): shutil.rmtree(d, ignore_errors=True)   # shader_split.py's, which a run the app ended left (it removes its own at exit)
            say(f'work folder emptied: {", ".join(IN_WORK)}, spill.*')
        st.set(force=True, state='done', step='', name='Ready', done=0, total=0, unit='')
        say(f'prepare: done in {time.time() - st.d["started"]:.0f} s')
    except BaseException as e:
        import traceback
        if not isinstance(e, Error): traceback.print_exc()
        st.set(force=True, state='failed', error=str(e) if isinstance(e, Error) else f'{type(e).__name__}: {e}')
        raise
    finally:
        sys.stdout, sys.stderr = out, err
        log.close()


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    try:
        if a[:1] == ['prepare']:
            import argparse
            ap = argparse.ArgumentParser(prog='phone_pack.py prepare')
            ap.add_argument('nup'); ap.add_argument('work'); ap.add_argument('game'); ap.add_argument('--xlate', required=True); ap.add_argument('--fonts')
            ap.add_argument('-j', type=int); ap.add_argument('--allow-damaged', action='store_true'); ap.add_argument('--report')
            o = ap.parse_args(a[1:])
            prepare(o.nup, o.work, o.game, o.xlate, o.fonts, o.j, o.allow_damaged, o.report)
            return
        steps = {'code': code, 'split': split}
        if len(a) != 4 or a[0] not in steps: sys.exit('usage: phone_pack.py code|split <game.nup> <work dir> <output dir>, or prepare (see the top of the file)')
        steps[a[0]](a[1], a[2], a[3])
    except Error as e: sys.exit(f'[RED] phone_pack.py: {e}')


if __name__ == '__main__':
    main()
