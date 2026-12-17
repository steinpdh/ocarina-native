"""The game's host built again from this checkout before the app is packed (scripts/build_android_from_nsp.py rebuild_host: --apk-only and --push-only, unless
--keep-hosts): built from the repository's profile whatever the console set, the library's host, loader and self test replaced, its meta kept with a new built time,
the self test rewritten for Android; and the order of --apk-only's stages. No NDK, phone or game files needed: the host build is a stand-in."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

# test_android_cli's copy of the script, not a second one: loading it again replaces functions of build_ipa_from_nsp (shared through sys.modules) with ones that
# read this copy's data_dir, which test_android_cli's own patches then miss
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_android_cli import ba   # noqa: E402

GID = '0400486024DEC000'   # Ocarina of Time, the app's game


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp)
        self.said = []
        for cm in (mock.patch.object(ba.bi, 'PROG', mock.Mock()), mock.patch.object(ba, 'say', self.said.append), mock.patch.object(ba, 'data_dir', lambda: self.tmp / 'data')):
            cm.__enter__(); self.addCleanup(cm.__exit__, None, None, None)

    def meta(self, gid=GID):
        return json.loads((self.tmp / 'data/hosts' / gid / 'meta.json').read_text(encoding='utf-8'))

    def built(self, gid=GID):   # a library entry as a build leaves it
        b = self.tmp / 'build'; b.mkdir(exist_ok=True)
        so = b / f'libdmhost_{gid}.so'; so.write_bytes(b'old host'); loader = b / 'libnxloader.so'; loader.write_bytes(b'old loader')
        st = b / 'st'; st.mkdir(exist_ok=True); (st / 'main.patched.bin').write_bytes(b'old st')
        ba.library_add(gid, so, loader, st, {'title_id': gid, 'name': 'Ocarina', 'version': 'v131072', 'display': '1.0.2'})


class Rebuild(Base):
    def setUp(self):
        super().setUp(); self.builds = []; self.selftest_env = {}
        def build_host(sdk, gid, work, logs, env):   # the CMake build's stand-in
            self.builds.append((gid, env.get('DM_GAMES_DIR'), env.get('DM_GAMES_FIRST'), work, logs))
            so = work / 'android_host' / f'libdmhost_{gid}.so'; so.parent.mkdir(parents=True, exist_ok=True); so.write_bytes(f'new host {gid}'.encode())
            (work / 'android_host/libnxloader.so').write_bytes(b'new loader')
            return so, work / 'android_host/libnxloader.so', Path('ndk')
        def build_selftest(ndk, work, logs, env):
            self.selftest_env = env; d = work / 'android_selftest/patched'; d.mkdir(parents=True, exist_ok=True); (d / 'main.patched.bin').write_bytes(b'new st'); return d
        for cm in (mock.patch.object(ba, 'build_host', build_host), mock.patch.object(ba, 'build_selftest', build_selftest)):
            cm.__enter__(); self.addCleanup(cm.__exit__, None, None, None)

    def test_the_library_gets_this_checkouts_host(self):
        self.built(); before = self.meta()
        ba.rebuild_host(Path('sdk'), GID, self.tmp / 'logs', {'DM_GAMES_DIR': '/elsewhere', 'DM_GAMES_FIRST': '1', 'PATH': '/usr/bin'})
        (gid, games_dir, first, work, logs), = self.builds
        self.assertEqual((gid, games_dir, first), (GID, None, None))   # the repository's profile, whatever the console set
        self.assertEqual((work, logs), (self.tmp / 'data/host_build', self.tmp / 'logs/hosts' / GID))
        lib = self.tmp / 'data'
        self.assertEqual((lib / 'hosts' / GID / f'libdmhost_{GID}.so').read_bytes(), f'new host {GID}'.encode())
        self.assertEqual((lib / 'loader/libnxloader.so').read_bytes(), b'new loader')
        self.assertEqual((lib / 'selftest/main.patched.bin').read_bytes(), b'new st')
        after = self.meta()
        self.assertEqual({k: v for k, v in after.items() if k != 'built'}, {k: v for k, v in before.items() if k != 'built'})   # what the build recorded stays
        self.assertEqual((self.selftest_env.get('DM_TARGET'), self.selftest_env.get('PYTHONUTF8')), ('android', '1'))
        self.assertEqual(ba.bi.PROG.stage.call_args.args[0], 'game host')


class Stages(Base):
    def run_apk_only(self, *extra):
        calls = []
        self.built()
        with mock.patch.object(ba, 'sdk_dir', lambda a: Path('sdk')), mock.patch.object(ba, 'rebuild_host', lambda sdk, gid, logs, env: calls.append(('host', gid))), \
             mock.patch.object(ba, 'make_apk', lambda *a: calls.append(('apk',)) or Path('app.apk')), mock.patch.object(ba, 'install', lambda s, apk, logs: calls.append(('install', s))), \
             mock.patch.object(ba, 'phone', mock.MagicMock()):
            ba.main(['--apk-only', '--serial', 'ZY22K7GVGP', '--progress', 'off', *extra])
        return calls, [c.args[0] for c in ba.bi.PROG.stage.call_args_list]

    def test_update_the_app_builds_the_host_first(self):
        calls, stages = self.run_apk_only()
        self.assertEqual(calls, [('host', GID), ('apk',), ('install', 'ZY22K7GVGP')])
        self.assertEqual(stages, ['APK', 'install'])   # (the host's own stage is rebuild_host's, a stand-in here)

    def test_keep_hosts_packs_them_as_they_are(self):
        calls, stages = self.run_apk_only('--keep-hosts')
        self.assertEqual(calls, [('apk',), ('install', 'ZY22K7GVGP')])
        self.assertEqual(stages, ['APK', 'install'])

    def test_no_library_no_update(self):
        with mock.patch.object(ba, 'phone', mock.MagicMock()), self.assertRaisesRegex(ba.BuildError, 'build the game first'):
            ba.main(['--apk-only', '--serial', 'ZY22K7GVGP', '--progress', 'off'])


if __name__ == '__main__':
    unittest.main()
