"""The Mac pack's shader stage (scripts/build_android_from_nsp.py build_shaders) around the shader split (build_ipa_from_nsp.py split_shaders, stubbed here): a split
error stops the build instead of packing the game without shaders (droidplay-core#307), and the translation reads the profile's shader facts. A translation that stops
(spv_build.py, stubbed too) stops the build, instead of packing the shaders translated so far, and a full disk is said plainly there and at the command line's exit,
naming the drive that filled and what to free (droidplay-core#307); a translator that makes nothing stops it too, with spv_build.py run for real."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
# The script as test_android_cli loaded it: loading it binds build_ipa_from_nsp.build_nx_extract to its own function, so a second copy would take that over from those tests
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_android_cli  # noqa: E402
import test_spv_build  # noqa: E402  # its shader records, for a real spv_build.py run
ba = test_android_cli.ba
GID = '0400486024DEC000'   # Ocarina of Time, the app's game


class Profile:   # the parts of game.py's profile that build_shaders reads
    def __init__(self, d): self.dir = Path(d); self.id = GID
    def table(self, name): return self.dir / name


class BuildShaders(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.work = self.tmp / 'work'; self.logs = self.work / 'logs'; self.logs.mkdir(parents=True)
        self.registered = Profile(REPO / 'dm/games' / GID)
        self.ran = []; self.translation_stops = False; self.log_text = 'IndexError: list index out of range\n'; self.printed = []
        def run(cmd, log, env=None, on_line=None):   # spv_build.py: its output folder and its last line, or what bi.run raises for its exit code
            self.ran.append([str(c) for c in cmd]); (self.work / 'spv').mkdir(exist_ok=True)
            if on_line:   # what spv_build.py prints as it runs, line by line
                for ln in self.printed: on_line(ln)
            if self.translation_stops:   # the post-pass stopped at an empty .spv after a few shaders were done (Pokopia's log)
                (self.work / 'spv' / '0123456789abcdef.spv').write_bytes(b'\3\2\x23\7'); Path(log).write_text(self.log_text)
                raise ba.BuildError(f'spv_build.py exit code 1 (full output: {log})')
            Path(log).write_text('spv_build: 3 translated\n')
        for p in (mock.patch.object(ba.bi, 'run', side_effect=run), mock.patch.object(ba.bi, 'PROG', mock.MagicMock()),
                  mock.patch.object(ba.bi.rfs, 'source', side_effect=lambda p: p), mock.patch.object(ba, 'say')):
            p.start(); self.addCleanup(p.stop)

    def tearDown(self): import shutil; shutil.rmtree(self.tmp, ignore_errors=True)

    def build(self, g, split):
        with mock.patch.object(ba.bi, 'split_shaders', side_effect=split) as sp:
            r = ba.build_shaders(['v131072'], {'v131072': self.tmp / 'v131072'}, self.work, self.logs, {}, g)
        return r, sp

    def test_a_registered_profiles_table_mismatch_stops_the_build(self):
        def split(*a, **k): raise ba.BuildError(f"the split shader tables differ from game profile {GID}'s:\nshader_map.tsv: 13057 rows, the split 13072")
        with self.assertRaises(ba.BuildError) as cm: self.build(self.registered, split)
        msg = str(cm.exception)
        self.assertIn('the split shader tables differ', msg); self.assertIn('not packed', msg); self.assertIn('shader_split.log', msg)
        self.assertEqual(self.ran, [])   # no translation, and no shaderless pack
        self.assertFalse(any('packed without shaders' in str(c) for c in ba.say.call_args_list))


    def test_a_translation_that_stops_stops_the_build(self):   # #307: Pokopia's build packed "the shaders translated so far" and went on to the install
        self.translation_stops = True
        with self.assertRaises(ba.BuildError) as cm: self.build(self.registered, lambda *a, **k: None)
        msg = str(cm.exception)
        self.assertIn('spv_build.py exit code 1', msg); self.assertIn('Shader translation failed, so the game is not packed', msg)
        self.assertIn(str(self.logs / 'spv_build.log'), msg)
        self.assertFalse(any('translated so far' in str(c) and 'packed with' in str(c) for c in ba.say.call_args_list), ba.say.call_args_list)
        self.assertTrue((self.work / 'spv' / '0123456789abcdef.spv').exists())   # the shaders done are kept: the next build skips them

    def test_a_full_disk_in_the_translation_is_said_plainly(self):   # spv_build.py's own line, or a tool's text, in its log: the drive, its free space, what to free
        self.translation_stops = True
        own = "[RED] spv_build: the disk is full: the translator could not write 3 shaders' output in its first pass (0123456789abcdef: IOException: No space left on device : '/Volumes/g/tmp/x.spv'). The drive with /Volumes/g/tmp has 0.0 GB free"
        for name, text in (('spv_build line', f'spv_build: 2 vertex shaders\n{own}\n'), ('traceback', 'OSError: [Errno 28] No space left on device\n')):
            with self.subTest(log=name):
                self.log_text = text
                with self.assertRaises(ba.BuildError) as cm: self.build(self.registered, lambda *a, **k: None)
                msg = str(cm.exception)
                self.assertIn('This computer ran out of disk space: the drive ', msg); self.assertIn(' free (writing ', msg); self.assertIn('_build folder', msg)
                self.assertIn('Shader translation failed, so the game is not packed', msg)
                if name == 'spv_build line': self.assertIn(own[6:], msg)   # its own reason, first

    def test_a_full_disk_names_the_drive_that_filled(self):   # not <id>_build's: runner-a's check filled a small drive mounted at <id>_build/tmp, and the message named the other
        self.translation_stops = True
        tmp = self.work / 'tmp' / 'spv_u8kizb6u' / 'out'; err = tmp / '1f8fd67ad5e3e355.res.json'
        own = (f"[RED] spv_build: the disk is full: the translator could not write 7 shaders' output in its first pass (1f8fd67ad5e3e355: IOException: No space left on device : "
               f"'{err}'). The drive with {tmp} has 0.0 GB free, before this run's temporary files are removed. Nothing more is translated: free some space and build again")
        small = self.work / 'tmp'; small.mkdir()   # the mount point stays; the run's spv_* folder in it is gone
        def on_small(p): p = Path(os.path.abspath(p)); return p == small or small in p.parents
        for name, text, path in (('spv_build line', own, tmp), ('traceback', f"OSError: [Errno 28] No space left on device: '{err}'", err)):
            with self.subTest(log=name):
                self.log_text = f'spv_build: 2 vertex shaders\n{text}\n'
                with mock.patch.object(ba, 'drive_of', side_effect=lambda p: '/Volumes/small' if on_small(p) else '/Volumes/1TB'), \
                     mock.patch.object(ba.shutil, 'disk_usage', side_effect=lambda p: SimpleNamespace(total=1 << 40, used=0, free=1_000_000_000 if on_small(p) else 755 << 30)):
                    with self.assertRaises(ba.BuildError) as cm: self.build(self.registered, lambda *a, **k: None)
                self.assertIn(f'This computer ran out of disk space: the drive /Volumes/small has 1.0 GB free (writing {path})', str(cm.exception))

    def test_a_nearly_full_drive_is_taken_for_a_full_disk(self):   # the log says nothing of the disk, but the drive has 100 MB left
        self.translation_stops = True
        with mock.patch.object(ba.shutil, 'disk_usage', return_value=SimpleNamespace(total=1 << 40, used=1 << 40, free=100_000_000)):
            with self.assertRaises(ba.BuildError) as cm: self.build(self.registered, lambda *a, **k: None)
        self.assertIn('has 100 MB free', str(cm.exception))

    def test_another_stop_says_nothing_of_the_disk(self):
        self.translation_stops = True
        with mock.patch.object(ba.shutil, 'disk_usage', return_value=SimpleNamespace(total=1 << 40, used=0, free=500 << 30)):
            with self.assertRaises(ba.BuildError) as cm: self.build(self.registered, lambda *a, **k: None)
        self.assertNotIn('disk space', str(cm.exception)); self.assertIn('Shader translation failed', str(cm.exception))

    def test_too_little_room_says_the_shaders_were_not_translated(self):   # spv_build.py's free-space check stopped it before it started
        self.translation_stops = True
        line = ("[RED] spv_build: not enough free space to translate 131,426 shaders (4,400 MB in the package): the drive with /Volumes/g/0400486024DEC000_build/spv has 61.0 GB free, "
                "and they need about 90.1 GB there")
        self.log_text = line + '\n'
        with mock.patch.object(ba.shutil, 'disk_usage', return_value=SimpleNamespace(total=1 << 40, used=0, free=61 << 30)):
            with self.assertRaises(ba.BuildError) as cm: self.build(self.registered, lambda *a, **k: None)
        msg = str(cm.exception)
        self.assertIn(line[6:], msg); self.assertIn('The game is not packed: its shaders were not translated.', msg)
        self.assertNotIn('Shader translation failed', msg); self.assertNotIn('ran out of disk space', msg)

    def test_the_steps_after_the_first_pass_are_shown_with_their_counts(self):   # #437: Z-A's 28,603 shaders sat at 100 % for an hour with nothing said
        self.printed = ['progress: 0/4', 'progress: 4/4', 'step: checking vertex shaders', 'progress: 0/2', 'progress: 2/2', 'step: final pass', 'progress: 0/4',
                        'spv_build: 4 translated']
        self.build(self.registered, lambda *a, **k: None)
        sets = [c.kwargs for c in ba.bi.PROG.set.call_args_list]
        self.assertEqual(sets, [{'done': 0, 'total': 4, 'unit': 'shaders'}, {'done': 4, 'total': 4, 'unit': 'shaders'}, {'step': 'checking vertex shaders'},
                                {'done': 0, 'total': 2, 'unit': 'shaders'}, {'done': 2, 'total': 2, 'unit': 'shaders'}, {'step': 'final pass'},
                                {'done': 0, 'total': 4, 'unit': 'shaders'}])

    def test_a_translation_with_red_lines_still_packs(self):   # a shader the translator can't handle is a line in the log, and spv_build.py exits 0
        out, _ = self.build(self.registered, lambda *a, **k: None)
        self.assertEqual(out, self.work / 'spv')


    def test_the_translation_reads_the_profiles_facts(self):
        _, sp = self.build(self.registered, lambda *a, **k: None)
        self.assertIn(str(self.registered.table('shader_facts.tsv')), self.ran[0])
        self.assertEqual(sp.call_args.args[2:4], ([self.tmp / 'v131072'], [self.tmp / 'v131072/ExeFS/main']))


    def test_no_versions_no_split(self):
        with mock.patch.object(ba.bi, 'split_shaders') as sp:
            self.assertIsNone(ba.build_shaders([], {}, self.work, self.logs, {}, self.registered))
        sp.assert_not_called()


class NoneTranslated(unittest.TestCase):
    """build_shaders with spv_build.py run as a build runs it, over three shaders, and a translator that runs and makes nothing: dotnet with the translator's dll moved
    aside, as runner-a's check had it. spv_build.py ended '0 translated, …, 30 failed' with exit code 0, and the build packed the game without shaders
    (droidplay-core#307's follow-up). A stand-in script takes the dll's place, printing dotnet's first line and exiting 1"""
    GONE = 'Could not execute because the specified command or file was not found.'

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp, True)
        self.work = self.tmp / 'work'; self.logs = self.work / 'logs'; (self.work / 'tmp').mkdir(parents=True)
        pkg = self.work / 'shader/pkg'; pkg.mkdir(parents=True); (pkg / 'ps_0.bin').write_bytes(b''.join(test_spv_build.record(i) for i in range(3)))
        self.xlate = self.tmp / 'xlate'; self.xlate.write_text(f'#!/bin/sh\necho "{self.GONE}" >&2\nexit 1\n'); self.xlate.chmod(0o755)
        real = ba.bi.run
        def run(cmd, log, env=None, on_line=None):   # the run as build_shaders asks for it, the stand-in in the dll's place
            cmd = [str(c) for c in cmd]; cmd[cmd.index('--xlate') + 1] = str(self.xlate)
            return real(cmd, log, env=env)
        for p in (mock.patch.object(ba.bi, 'run', side_effect=run), mock.patch.object(ba.bi, 'PROG', mock.MagicMock()), mock.patch.object(ba.bi, 'split_shaders'),
                  mock.patch.object(ba.bi.rfs, 'source', side_effect=lambda p: p), mock.patch.object(ba, 'say')):
            p.start(); self.addCleanup(p.stop)

    def test_the_build_stops_and_says_the_game_is_not_packed(self):
        env = dict(os.environ, WORK=str(self.work / 'tmp'), DM_SPV_SPACE_CHECK='0')   # as main sets WORK; the room check would want 2 GB free here
        with self.assertRaises(ba.BuildError) as cm:
            ba.build_shaders(['v131072'], {'v131072': self.tmp / 'v131072'}, self.work, self.logs, env, Profile(REPO / 'dm/games' / GID))
        msg = str(cm.exception)
        self.assertIn('spv_build.py exit code 1', msg)
        self.assertIn(f'spv_build: no shader was translated: the translator made none of the 3 shaders it was given, and gave a reason for none of them (exit code 1: {self.GONE})', msg)
        self.assertIn('Shader translation failed, so the game is not packed', msg); self.assertNotIn('disk space', msg)
        log = (self.logs / 'spv_build.log').read_text(encoding='utf-8')
        self.assertIn('spv_build: 0 translated, 0 already there (0 given their constant buffer extents), 3 failed', log); self.assertEqual(log.count('no output from the translator'), 3)
        self.assertEqual(list((self.work / 'spv').glob('*.res.json')), []); self.assertEqual(list((self.work / 'tmp').iterdir()), [])


class DiskFull(unittest.TestCase):   # the message a full disk gets anywhere in the build (build_android_from_nsp.py disk_full) and the command line's exit
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_it_names_the_drive_its_free_space_and_what_to_free(self):
        f = self.tmp / 'logs/push_S/adb_push_romfs.piece'
        msg = ba.disk_full(f)
        self.assertIn(f'the drive {ba.drive_of(self.tmp)} has ', msg); self.assertIn(f'(writing {f})', msg)   # a file not there yet: its folder's drive
        self.assertIn('move the game\'s folder to a drive with more room', msg)
        self.assertIn('This computer ran out of disk space: the drive is full.', ba.disk_full(None))

    def test_leftover_translation_folders_in_the_system_temp_folder_are_named(self):   # every failed translation before spv_build.py used WORK left one
        (self.tmp / 'spv_a1').mkdir(); (self.tmp / 'spv_b2').mkdir(); (self.tmp / 'spv_note.txt').write_text('')
        with mock.patch.object(ba.tempfile, 'gettempdir', return_value=str(self.tmp)):
            self.assertIn(f'2 spv_… folders in {self.tmp} were left by failed shader translations of earlier versions', ba.disk_full(self.tmp))
            shutil.rmtree(self.tmp / 'spv_a1'); shutil.rmtree(self.tmp / 'spv_b2')
            self.assertNotIn('spv_…', ba.disk_full(self.tmp))

    def test_the_command_line_says_a_full_disk_plainly(self):   # Pokopia's build ended in a traceback, OSError: [Errno 28], from push_resumable's piece.write_bytes
        f = self.tmp / 'adb_push_romfs.piece'
        code = '\n'.join([
            'import argparse, errno, runpy, sys',
            'def full(self, args=None, namespace=None):',
            f'    raise OSError(errno.ENOSPC, "No space left on device", {str(f)!r})',
            'argparse.ArgumentParser.parse_args = full',
            "sys.argv = ['build_android_from_nsp.py', 'game']",
            f'runpy.run_path({str(ba.__file__)!r}, run_name="__main__")',
        ])
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, encoding='utf-8', timeout=120)
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 1, out)
        self.assertIn('[RED] This computer ran out of disk space: the drive ', out); self.assertIn(f'(writing {f})', out)
        self.assertNotIn('Traceback', out)


if __name__ == '__main__':
    unittest.main()
