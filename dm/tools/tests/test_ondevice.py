"""The packing app's forms of the shader build (dm/android/ondevice): everything in one process, which may not start programs. Checked: interp_pool.py's pools of
interpreters (Python 3.14) run jobs in order; spv_android.pool picks them in the app (DM_SPV_POOL=interp stands for Android here); spv_build.py runs its post-pass in its own
process there; spirv_lib.py and xlate_lib.py, given a built library (SPIRV_LIB: libocn_spirv; DM_XLATE_LIB: libdmsh_xlate, build_spirv_tools.sh / build_xlate.sh with mac),
give what the programs give. libocn_unpack (OCN_UNPACK_LIB: build_unpack.sh with mac) through the app's zbic and lz4.block gives what PyPI's give. And what the app carries (stage_pack.py): every module the Prepare (phone_pack.py) can import is in its tools archive, and its steps are
the ones the launcher's Prepare screen names. No game files."""
import concurrent.futures as cf
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'dm/android/tools'))
import interp_pool   # noqa: E402  # pyright: ignore[reportMissingImports]  # dm/android/tools, put on the path above
import spv_android as sa   # noqa: E402  # pyright: ignore[reportMissingImports]
import spirv_lib   # noqa: E402  # pyright: ignore[reportMissingImports]
import xlate_lib   # noqa: E402  # pyright: ignore[reportMissingImports]
from test_spv_build import FRAGMENT, Harness   # noqa: E402

HAVE_INTERP = hasattr(cf, 'InterpreterPoolExecutor')


@unittest.skipUnless(HAVE_INTERP, 'Python 3.14 or later: InterpreterPoolExecutor')
class Pools(unittest.TestCase):
    def test_a_pool_of_interpreters_runs_jobs_in_order(self):
        with interp_pool.pool(3) as ex: self.assertEqual(list(ex.map(math.sqrt, [4, 9, 16, 25, 36])), [2, 3, 4, 5, 6])

    def test_the_app_way_picks_them(self):
        with mock.patch.dict(os.environ, {'DM_SPV_POOL': 'interp'}):
            self.assertTrue(sa.in_app())
            with sa.pool(2) as ex: self.assertIsInstance(ex, cf.InterpreterPoolExecutor)
        with mock.patch.dict(os.environ, {'DM_SPV_POOL': ''}):
            if sys.platform != 'android': self.assertFalse(sa.in_app())

    def test_malloc_caches_is_for_android_only(self):   # mallopt is bionic's
        if sys.platform != 'android':
            with mock.patch.object(interp_pool, '_caches', False): interp_pool.malloc_caches(); self.assertFalse(interp_pool._caches)


@unittest.skipUnless(HAVE_INTERP, 'Python 3.14 or later: InterpreterPoolExecutor')
class InApp(Harness):   # spv_build.py the app's way: the translator stand-in as before, the post-pass in this process (no Python started)
    def test_the_post_pass_runs_in_this_process(self):
        with mock.patch.object(sa, 'pool_size', lambda j, n: 2):   # (5 shaders: a pool of 2, as a game's thousands get one)
            text = self.build({'WORK': str(self.work), 'DM_SPV_POOL': 'interp'})
        self.assertEqual(self.lines, '')   # no post-pass process
        self.assertIn('spv_android: 5 shaders', text)
        self.assertEqual(sorted(p.name[:-9] for p in self.out.glob('*.res.json')), self.keys())
        self.assertIn('5 translated', text)


@unittest.skipUnless(os.environ.get('SPIRV_LIB'), 'SPIRV_LIB not set (libocn_spirv: dm/android/ondevice/build_spirv_tools.sh <sources> <out> mac)')
class SpirvLib(unittest.TestCase):
    def test_the_optimizer_gives_what_spirv_opt_gives(self):
        out, msg = spirv_lib.opt([*sa.OPT_PS, '--target-env=vulkan1.1'], FRAGMENT)
        self.assertIsNotNone(out, msg); self.assertEqual(out[:4], FRAGMENT[:4])
        exe = sa.spirv_tool('spirv-opt', 'SPIRV_OPT')
        if exe:
            r = subprocess.run([exe, *sa.OPT_PS, '--target-env=vulkan1.1', '-', '-o', '-'], input=FRAGMENT, capture_output=True)
            self.assertEqual(out, r.stdout)

    def test_the_validator(self):
        self.assertEqual(spirv_lib.val('vulkan1.1', FRAGMENT), (True, ''))
        ok, msg = spirv_lib.val('vulkan1.1', FRAGMENT[:-8])   # the function's end cut off
        self.assertFalse(ok); self.assertIn('error', msg)

    def test_a_flag_the_library_does_not_take_is_an_error(self):   # the tools' flags changed without ocn_spirv.cpp
        with self.assertRaises(ValueError): spirv_lib.opt(['--print-all'], FRAGMENT)
        with self.assertRaises(ValueError): spirv_lib.opt(['-o', 'x.spv'], FRAGMENT)

    def test_the_tools_use_it(self):
        self.assertEqual(sa.spirv_opt(), spirv_lib.IN_PROCESS); self.assertEqual(sa.spirv_val(), spirv_lib.IN_PROCESS)


@unittest.skipUnless(os.environ.get('DM_XLATE_LIB'), 'DM_XLATE_LIB not set (libdmsh_xlate: dm/android/ondevice/build_xlate.sh <out> mac)')
class XlateLib(unittest.TestCase):
    def test_its_source_is_the_locks(self):
        r = xlate_lib.run(os.environ['DM_XLATE_LIB'], ['--source-sha'])
        lock = dict(l.split('\t', 1) for l in (REPO / 'dm/gfx/tools/dmsh_chain.lock').read_text().splitlines() if '\t' in l)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, lock['xlate_source'].strip()))

    def test_a_missing_job_file_is_its_error_not_a_crash(self):
        r = xlate_lib.run(os.environ['DM_XLATE_LIB'], [str(REPO / 'no such job.json'), str(REPO / 'no such folder')])
        self.assertNotEqual(r.returncode, 0)
        r2 = xlate_lib.run(os.environ['DM_XLATE_LIB'], ['--source-sha'])   # and the library still runs after it
        self.assertEqual(r2.returncode, 0)


def _stand_in(name, path):   # a module of dm/android/ondevice/py under its own name, beside PyPI's of the same name
    import importlib.util
    py = REPO / 'dm/android/ondevice/py'
    if str(py) not in sys.path: sys.path.append(str(py))   # for their _ocn_unpack; after the venv's, so PyPI's zbic and lz4 stay what `import` finds
    spec = importlib.util.spec_from_file_location(name, py / path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _samples():   # inputs without game files: empty, one byte, text, noise, and runs that reach far back
    import random
    r = random.Random(7)
    text = b''.join(b'%d: the quick brown fox jumps over the lazy dog\n' % i for i in range(4000))
    noise = bytes(r.getrandbits(8) for _ in range(70000))
    runs = b''.join(bytes([r.randrange(4)]) * r.randrange(1, 300) + noise[:r.randrange(0, 900)] for _ in range(600))
    return {'empty': b'', 'one': b'x', 'text': text, 'noise': noise, 'runs': runs, 'large': text * 8 + runs}


@unittest.skipUnless(os.environ.get('OCN_UNPACK_LIB'), 'OCN_UNPACK_LIB: the Mac build of libocn_unpack (build_unpack.sh ... mac)')
class Unpack(unittest.TestCase):   # libocn_unpack through the app's zbic and lz4.block, as a black box against PyPI's (which the APK does not carry)
    def test_zbic_gives_what_pypis_gives(self):
        try: import zbic
        except ImportError: self.skipTest("PyPI's zbic")
        ours = _stand_in('ocn_zbic', 'zbic.py')
        for name, data in _samples().items():
            for level in (1, 19):
                with self.subTest(name, level=level):
                    z = zbic.compress(data, level)
                    self.assertEqual(ours.decompress(z), zbic.decompress(z))
                    self.assertEqual(ours.decompress(z), data)

    def test_damaged_zbic_is_its_error(self):
        try: import zbic
        except ImportError: self.skipTest("PyPI's zbic")
        ours = _stand_in('ocn_zbic', 'zbic.py')
        z = zbic.compress(_samples()['text'], 3)
        for bad in (z[:4] + b'\0' * 8, z[:len(z) // 2], b'\x28\xb5\x2f\xfd' + z[4:], z[:20] + bytes(b ^ 0x5A for b in z[20:60]) + z[60:]):
            with self.assertRaises(ours.error): ours.decompress(bad)

    def test_lz4_gives_what_pypis_gives(self):
        try: import lz4.block as pypi
        except ImportError: self.skipTest("PyPI's lz4")
        ours = _stand_in('ocn_lz4_block', 'lz4/block.py')
        for name, data in _samples().items():
            for mode in ('default', 'high_compression'):
                with self.subTest(name, mode=mode):
                    c = pypi.compress(data, mode=mode, store_size=False)
                    self.assertEqual(ours.decompress(c, uncompressed_size=len(data)), data)
                    self.assertEqual(ours.decompress(pypi.compress(data, mode=mode)), data)   # its size in front (store_size)
        d = _samples()['text'][:20000]; data = d[5000:9000] + _samples()['noise'][:3000] + d[100:4000]
        c = pypi.compress(data, store_size=False, dict=d)
        self.assertEqual(ours.decompress(c, uncompressed_size=len(data), dict=d), data)

    def test_lz4_refuses_a_cut_block_as_pypis_does(self):   # LZ4's end-of-block rules: a block cut after a run of literals was taken as a shorter one before
        try: import lz4.block as pypi
        except ImportError: self.skipTest("PyPI's lz4")
        ours = _stand_in('ocn_lz4_block', 'lz4/block.py')
        def run(m, b, n):
            try: return m.decompress(b, uncompressed_size=n)
            except Exception: return None   # noqa: BLE001  (each module's own error)
        for name in ('text', 'runs', 'one'):
            data = _samples()[name]; c = pypi.compress(data, store_size=False)
            for k in range(max(1, len(c) - 300), len(c) + 1):   # the end, where the rules are
                for n in (len(data), len(data) + 64):
                    with self.subTest(name, cut=k, room=n):
                        self.assertEqual(run(ours, c[:k], n), run(pypi, c[:k], n))

    def test_damaged_lz4_is_its_error(self):
        try: import lz4.block as pypi
        except ImportError: self.skipTest("PyPI's lz4")
        ours = _stand_in('ocn_lz4_block', 'lz4/block.py')
        data = _samples()['text']; c = pypi.compress(data, store_size=False)
        for bad, size in ((c[:len(c) // 2], len(data)), (c, len(data) - 1), (b'\xf0' + b'\xff' * 4, 100), (b'\x0f\xff\xff', 1 << 20)):
            with self.assertRaises(ours.LZ4BlockError): ours.decompress(bad, uncompressed_size=size)


class PrepareStatus(unittest.TestCase):   # phone_pack.py prepare's status.json, which the launcher's Prepare screen and the service's notification read
    def test_a_step_is_written_at_once_and_counts_at_most_twice_a_second(self):
        import json, tempfile
        import phone_pack   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            st = phone_pack.Status(d); f = Path(d) / 'status.json'
            st.step('shaders')
            j = json.loads(f.read_text())
            self.assertEqual((j['state'], j['step'], j['index'], j['steps'], j['name']), ('running', 'shaders', 4, 7, 'Translating the shaders'))
            st.set(done=5, total=10, unit='shaders')   # within half a second of the step: kept for the next write
            self.assertEqual(json.loads(f.read_text())['done'], 0)
            st.set(force=True, state='done')
            j = json.loads(f.read_text())
            self.assertEqual((j['state'], j['done'], j['total']), ('done', 5, 10))
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ['status.json'])   # replaced whole: no temporary file left

    def test_the_translations_progress_lines_reach_the_status(self):
        import io, json, tempfile
        import phone_pack   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            st = phone_pack.Status(d); st.step('shaders'); st.last = 0.0
            log = io.StringIO(); out = phone_pack.Lines(log, st)
            out.write('translating 42848 shaders\nprogress: 12'); out.write('/42848\nnot progress: 1/2\n')
            self.assertEqual(log.getvalue(), 'translating 42848 shaders\nprogress: 12/42848\nnot progress: 1/2\n')
            j = json.loads((Path(d) / 'status.json').read_text())
            self.assertEqual((j['done'], j['total'], j['unit'], j['phase']), (12, 42848, 'shaders', ''))
            out.write('step: final pass\n')   # a part of the step counts again
            j = json.loads((Path(d) / 'status.json').read_text())
            self.assertEqual((j['phase'], j['done'], j['total']), ('final pass', 0, 0))


class PrepareStops(unittest.TestCase):   # what the launcher shows when a step stops: the tool's own reason, in words a player can act on
    def test_a_full_drive_is_named(self):   # spv_build.py's check and its line, as they are
        import contextlib, io, tempfile
        from unittest import mock
        import phone_pack, spv_build   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            log = io.StringIO(); st = phone_pack.Status(d); out = phone_pack.Lines(log, st)
            with contextlib.redirect_stdout(out), mock.patch.object(spv_build.shutil, 'disk_usage', return_value=mock.Mock(free=6_500_000_000)), self.assertRaises(SystemExit) as e:
                spv_build.room(d, d, 42848, 541_000_000, 0)
            t = phone_pack.why_stopped('dm/android/tools/spv_build.py', e.exception.code, out.red)
            self.assertEqual(t, 'Not enough free space: translating the shaders needs about 8.6 GB free for a while, and there are 6.5 GB. Free 2.1 GB more, then start Prepare again. What is done already is kept')

    def test_another_reason_or_none(self):
        import phone_pack   # pyright: ignore[reportMissingImports]
        self.assertEqual(phone_pack.why_stopped('a/spv_build.py', 1, 'spv_build: the translator is missing'), 'spv_build: the translator is missing')
        self.assertEqual(phone_pack.why_stopped('a/spv_build.py', 1, ''), 'spv_build.py stopped: 1')

    def test_a_tools_last_red_line_is_the_reason(self):
        import contextlib, io, tempfile
        import phone_pack   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'tool.py'; f.write_text("print('[RED] first'); print('[RED] the reason'); print('after'); raise SystemExit(1)\n")
            out = phone_pack.Lines(io.StringIO(), phone_pack.Status(d)); out.red = 'from the step before'
            with contextlib.redirect_stdout(out), self.assertRaisesRegex(phone_pack.Error, '^the reason$'): phone_pack.run_script(f, [])
            f.write_text('raise SystemExit(1)\n')
            with contextlib.redirect_stdout(out), self.assertRaisesRegex(phone_pack.Error, '^tool.py stopped: 1$'): phone_pack.run_script(f, [])

    def test_the_room_is_checked_before_the_first_step(self):
        import tempfile
        from unittest import mock
        import phone_pack   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            work, game = Path(d) / 'w', Path(d) / 'g'; work.mkdir(); game.mkdir()
            def room(free):
                with mock.patch.object(phone_pack.shutil, 'disk_usage', return_value=mock.Mock(free=free)): phone_pack.first_room(work, game)
            room(10_000_000_000)
            with self.assertRaisesRegex(phone_pack.Error, 'about 10.0 GB free for a while, and there are 6.5 GB. Free 3.[56] GB more'): room(6_500_000_000)
            (game / 'spv.pack').write_bytes(b''); room(1_000_000_000)   # an update: spv_build.py's own check counts what it keeps


class PrepareSteps(unittest.TestCase):   # which of phone_pack.py prepare's steps a run does, as the launcher starts it again: after a pause, when done, after an update
    def test_a_step_runs_again_from_what_it_needs(self):
        import tempfile
        import phone_pack   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            work, game, key = Path(d) / 'work', Path(d) / 'game', 'toc tools'
            work.mkdir(); game.mkdir()
            keys = dict.fromkeys(phone_pack.STEPS, key); keys['files'] = key + ' fonts'
            todo = lambda k=keys: phone_pack.todo(work, game, k)
            self.assertEqual(todo(), list(phone_pack.STEPS))   # a first run
            (game / phone_pack.ROMFS_IMAGE).write_bytes(b''); (game / 'code').mkdir(); (work / 'ExeFS').mkdir(); (work / 'pkg').mkdir()
            for s in ('romfs', 'code', 'split'): (work / f'done.{s}').write_text(keys[s])
            (work / 'spv').mkdir()
            self.assertEqual(todo(), ['shaders', 'npu', 'pack', 'files'])   # paused while translating: on from the shaders
            (work / 'spv.over').mkdir(); (game / 'spv.pack').write_bytes(b''); (game / 'game.json').write_text('{}')
            for s in ('shaders', 'npu', 'pack', 'files'): (work / f'done.{s}').write_text(keys[s])
            self.assertEqual(todo(), [])   # done
            for x in phone_pack.IN_WORK: shutil.rmtree(work / x, ignore_errors=True)
            self.assertEqual(todo(), [])   # done, its work folder emptied: still ready
            self.assertEqual(todo(dict(keys, files=key + ' other fonts')), ['files'])   # other fonts: the last step alone, which needs nothing of the work folder
            self.assertEqual(todo('toc other tools'), list(phone_pack.STEPS))   # an app with other tools prepares again
            (game / 'spv.pack').unlink()
            self.assertEqual(todo(), ['code', 'split', 'shaders', 'npu', 'pack', 'files'])   # the pack lost: from the code, whose ExeFS the split needs
            (work / 'ExeFS').mkdir(); (work / 'pkg').mkdir()
            self.assertEqual(todo(), ['shaders', 'npu', 'pack', 'files'])   # ... or from the shaders, when the split's package is there

    def test_a_ready_games_translations_go_back_as_they_were(self):
        import tempfile
        import phone_pack   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            work, game, spv = Path(d) / 'work', Path(d) / 'game', Path(d) / 'work/spv'
            spv.mkdir(parents=True); game.mkdir()
            files = {'00000000000000aa.spv': b'\x03\x02\x23\x07' * 5, '00000000000000aa.res.json': b'{"a": 1}', '00000000000000bb.d.spv': b'x' * 33,
                     '00000000000000cc.npu_in.spv': b'in', '00000000000000cc.npu.json': b'{}'}
            for n, b in files.items(): (spv / n).write_bytes(b)
            (spv / '.spv_build.stamp').write_text('kept out of the pack')
            phone_pack.pack_spv_store(spv, game / phone_pack.SPV_PACK)
            (game / 'spv.over').mkdir()
            for n in files:
                if phone_pack.npu_part(n): shutil.copyfile(spv / n, game / 'spv.over' / n)
            (game / 'spv.over' / '00000000000000dd.spv').write_bytes(b'an override, not a part')
            shutil.rmtree(spv)
            lines = []
            self.assertEqual(phone_pack.seed_spv(game, work, lines.append), len(files))
            self.assertEqual({p.name: p.read_bytes() for p in spv.iterdir()}, files)
            self.assertFalse((work / 'spv.seed').exists())
            shutil.rmtree(spv); (game / phone_pack.SPV_PACK).write_bytes(b'OCNSPVP1' + bytes(48))   # a damaged pack: nothing taken, everything translated again
            self.assertEqual(phone_pack.seed_spv(game, work, lines.append), 0)
            self.assertFalse(spv.exists()); self.assertFalse((work / 'spv.seed').exists()); self.assertIn('[RED]', lines[-1])


class SplitCheck(unittest.TestCase):   # phone_pack.py split: the split's tables against the profile's, row for row
    def test_a_profiles_hashed_map_matches_the_splits_paths(self):   # the profile's map names the game's files by hash (shader_split.hash_source), the split's by path
        import phone_pack   # pyright: ignore[reportMissingImports]
        with mock.patch.dict(os.environ, {'DM_GAME': '0400486024DEC000'}): import shader_split   # pyright: ignore[reportMissingImports]  (it loads a profile when imported)
        rows = b'vs_x.bin\t0\tvertex\t00000000000000aa\t/Effect/a.bin#BNSH@0x0#var0\nvs_x.bin\t1\tvertex\t00000000000000bb\tmain#BNSH@0x10#var0\n'
        split, profile = b'# the split\'s\n' + rows, b'# the profile\'s\n' + shader_split.hash_sources(rows)
        self.assertNotIn(b'Effect', profile)
        self.assertEqual(phone_pack.table_rows('shader_map.tsv', split), phone_pack.table_rows('shader_map.tsv', profile))
        self.assertEqual(phone_pack.table_rows('shader_map.tsv', profile), phone_pack.table_rows('shader_map.tsv', profile))   # hashed on both sides: the same
        self.assertNotEqual(phone_pack.table_rows('shader_map.tsv', split.replace(b'/a.bin', b'/b.bin')), phone_pack.table_rows('shader_map.tsv', profile))
        self.assertEqual(phone_pack.table_rows('shader_facts.tsv', b'# x\n/a\tb\n'), [b'/a\tb'])   # the other tables as they are


class Stage(unittest.TestCase):   # dm/android/ondevice/stage_pack.py: the tools the packing app carries
    # Modules no step of the Prepare imports on a phone: backports' zstd (Python before 3.14), fontTools (making fonts on a computer; the app carries them made),
    # importlib_resources (Capstone's binding before Python 3.9); and Capstone's binding, which tools.zip carries as site/capstone
    NOT_ON_PHONE = {'backports', 'fontTools', 'importlib_resources', 'capstone'}

    def test_tools_zip_is_what_the_prepare_imports(self):   # every module the Prepare imports is carried, and nothing else (a walk of its own, not stage_pack.py's)
        import ast, re
        sys.path.insert(0, str(REPO / 'dm/android/ondevice'))
        import stage_pack   # pyright: ignore[reportMissingImports]
        files = {p.as_posix() for p in stage_pack.repo_files('0400486024DEC000')}
        # where: the importing file's own folder, then PackService.java's PYTHONPATH, then phone_pack.py's
        dirs = ['dm/android/ondevice/py', 'dm/android/tools', 'dm/gfx/tools', 'dm/tools', 'dm/games', 'scripts']
        def find(top, here):
            for d in [here] + dirs:
                for c in (f'{d}/{top}.py', f'{d}/{top}/__init__.py'):
                    if c in files: return c
            return None
        # from: phone_pack.py, the scripts it runs (run_script, and patch_nso.py in an interpreter each), and the patch files patch_nso.py loads (its SHARED, every profile's)
        src = (REPO / 'dm/android/tools/phone_pack.py').read_text(encoding='utf-8')
        todo = ['dm/android/tools/phone_pack.py'] + [f'dm/android/tools/{s}' for s in re.findall(r"run_script\(HERE / '(\w+\.py)'", src)] + \
            re.findall(r"REPO / '(dm/tools/\w+\.py)'", src) + ['dm/tools/sdk_patches.py'] + [p.relative_to(REPO).as_posix() for p in (REPO / 'dm/games').glob('*/patches.py')]
        self.assertIn('dm/tools/patch_nso.py', todo); self.assertIn('dm/android/tools/spv_build.py', todo)
        seen, missing = set(), {}
        while todo:
            f = todo.pop()
            if f in seen: continue
            seen.add(f)
            if f.endswith('/__init__.py'): seen |= {c for c in files if c.startswith(f[:-len('__init__.py')])}   # a package (the lz4 stand-in): all of it
            for n in ast.walk(ast.parse((REPO / f).read_text(encoding='utf-8'))):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else []
                for m in names:
                    top = m.split('.')[0]
                    if top in sys.stdlib_module_names or top in self.NOT_ON_PHONE: continue
                    c = find(top, f.rsplit('/', 1)[0])
                    if c is None: missing.setdefault(top, f)
                    elif c not in seen: todo.append(c)
        self.assertEqual(missing, {}, 'modules the Prepare imports that stage_pack.py does not carry (module: its first importer)')
        self.assertEqual(sorted(seen - files), [], 'scripts the Prepare runs that stage_pack.py does not carry')
        self.assertEqual(sorted({f for f in files if f.endswith('.py')} - seen), [], 'Python files tools.zip carries that the Prepare never imports')
        profile = {p.relative_to(REPO).as_posix() for p in (REPO / 'dm/games/0400486024DEC000').iterdir() if p.is_file() and p.name != 'README.md'}
        self.assertEqual({f for f in files if not f.endswith('.py')}, profile - {f for f in profile if f.endswith('.py')} | {'dm/gfx/nvn/dmsh_abi.h'})   # dmsh_abi.py reads it
        for mac in ('scripts/build_ipa_from_nsp.py', 'scripts/build_android_from_nsp.py', 'dm/android/tools/build_apk.py'): self.assertNotIn(mac, files)   # the Mac's packing alone

    def test_a_module_found_nowhere_stops_the_stage(self):   # an app packed without it would stop on the phone, at the step that imports it
        import tempfile
        sys.path.insert(0, str(REPO / 'dm/android/ondevice'))
        import stage_pack   # pyright: ignore[reportMissingImports]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for e in stage_pack.ENTRIES: (root / e).parent.mkdir(parents=True, exist_ok=True); (root / e).write_text('import json\n')
            (root / 'dm/tools/sdk_patches.py').write_text(''); (root / 'dm/gfx/nvn').mkdir(parents=True); (root / 'dm/gfx/nvn/dmsh_abi.h').write_text('')
            (root / 'dm/games/0400486024DEC000').mkdir(parents=True); (root / 'dm/games/0400486024DEC000/game.tsv').write_text('')
            (root / 'dm/tools/helper.py').write_text('import nowhere_module\n')
            (root / stage_pack.ENTRIES[0]).write_text('import helper\n')
            with mock.patch.object(stage_pack, 'REPO', root):
                with self.assertRaisesRegex(SystemExit, r'nowhere_module \(by dm/tools/helper.py\)'): stage_pack.repo_files('0400486024DEC000')
                (root / 'dm/tools/helper.py').write_text('')
                self.assertIn(Path('dm/tools/helper.py'), stage_pack.repo_files('0400486024DEC000'))
                (root / 'dm/gfx/nvn/dmsh_abi.h').unlink()
                with self.assertRaisesRegex(SystemExit, 'dmsh_abi.h is missing'): stage_pack.repo_files('0400486024DEC000')

    def test_the_prepare_screen_names_its_steps(self):
        import re
        import phone_pack   # pyright: ignore[reportMissingImports]
        java = (REPO / 'dm/android/java/org/nxnative/android/LauncherPrepare.java').read_text(encoding='utf-8')
        names = re.findall(r'"([^"]+)"', re.search(r'STEPS = \{(.*?)\};', java, re.S).group(1))
        self.assertEqual(names, [phone_pack.STEP_NAMES[s] for s in phone_pack.STEPS])


if __name__ == '__main__':
    unittest.main()
