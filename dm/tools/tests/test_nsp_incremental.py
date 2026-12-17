"""The Mac pack's reuse of its rewrite and shader split (scripts/build_ipa_from_nsp.py rewrite, split_shaders): a step runs again exactly when an input changed, a split
is checked against the profile's tables row for row and stops on a difference (the targeted split first: test_split_targeted). Real fingerprints and mock tool runs;
no game files or keys needed."""
import os
from pathlib import Path
import shutil
import importlib.util
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'dm/games'))
import game
spec = importlib.util.spec_from_file_location('build_ipa_from_nsp', REPO / 'scripts/build_ipa_from_nsp.py')
nsp = importlib.util.module_from_spec(spec); spec.loader.exec_module(nsp)

TID = 0x0100AAAA00000000
BID, BID2 = 'ab' * 16, 'cd' * 16


def nso(path, bid):   # an NSO header: the build ID at +0x40
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'NSO0' + bytes(0x3c) + bytes.fromhex(bid) + bytes(0x10))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()).resolve(); self.addCleanup(shutil.rmtree, self.tmp)
        self.src = self.tmp / 'games' / f'{TID:016X}'; self.src.mkdir(parents=True)
        (self.src / 'game.tsv').write_text('\n'.join([f'title_id\t{TID:016X}', f'program_id\t{TID:016X}', 'name\tTest Game', 'modules\tmain',
                                                      f'build\tv0\t1.0.0\tmain={BID}', 'package\tv0', 'shader_versions\tv0']) + '\n')
        self.ex = self.tmp / 'extract/v0'; nso(self.ex / 'ExeFS/main', BID)
        (self.ex / 'RomFS').mkdir(); (self.ex / 'RomFS/a.bin').write_bytes(b'romfs')
        for cm in (mock.patch.dict(os.environ, {'DM_GAMES_DIR': str(self.tmp / 'games')}), mock.patch.object(nsp, 'PROG', mock.Mock()), mock.patch.object(nsp, 'say', lambda m: None)):
            cm.__enter__(); self.addCleanup(cm.__exit__, None, None, None)

    def redump(self, path):   # identical bytes and size, but a fresh extraction timestamp
        before = path.stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))


class SplitShaders(Base):
    NAMES = ('shader_map.tsv', 'shader_facts.tsv', 'shader_pairs.tsv', 'pso_pairs.tsv')

    def setUp(self):
        super().setUp()
        self.repo = self.tmp / 'repo'
        for f in ('dm/gfx/tools/shader_split.py', 'dm/games/game.py'):
            p = self.repo / f; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('v1')
        self.pkg = self.tmp / 'work/shader/pkg'; self.logs = self.tmp / 'logs'; self.logs.mkdir()
        self.splits, self.rows, self.log = 0, 'derived', 'shaders: 3 (3 vertex)\n'
        for n in self.NAMES: (self.src / n).write_text(f'# older header\n{n}\t{self.rows}\n')
        cm = mock.patch.object(nsp, 'run', self.split); cm.__enter__(); self.addCleanup(cm.__exit__, None, None, None)

    def split(self, cmd, log, env=None, cwd=None, on_line=None, ok=(), fatal=True):   # shader_split.py: the package and the four tables, deterministic for the same rows
        self.splits += 1; self.last_cmd = cmd
        out = Path(cmd[4]); out.mkdir(parents=True); (out / 'main.bin').write_bytes(self.rows.encode())
        for n, t in zip(self.NAMES, cmd[5:]): Path(t).write_text(self.table(n))
        Path(log).write_text(self.log)
        return 0

    def table(self, n): return f'# split header\n{n}\t{self.rows}\n'

    def go(self, dlc_roms=()):
        return nsp.split_shaders(sys.executable, self.repo, [self.ex / 'RomFS'], [self.ex / 'ExeFS/main'], self.pkg, {'DM_SPLIT_TARGETED': '0'},
                                 self.logs, game.Game(self.src), dlc_roms)

    def test_registered_tables_are_compared(self):
        self.go(); self.assertEqual(self.splits, 1)
        self.go(); self.assertEqual(self.splits, 1)
        self.assertEqual((self.src / 'shader_map.tsv').read_text(), '# older header\nshader_map.tsv\tderived\n')   # the profile's tables are not written
        self.rows = 'other'; (self.ex / 'RomFS/b.bin').write_bytes(b'more')
        with self.assertRaisesRegex(nsp.BuildError, 'differ from game profile'): self.go()
        self.assertEqual((self.src / 'shader_map.tsv').read_text(), '# older header\nshader_map.tsv\tderived\n')
        with self.assertRaisesRegex(nsp.BuildError, 'differ from game profile'): self.go()   # a failed check is not reused
        self.assertEqual(self.splits, 3)

    def test_inputs_split_again(self):
        changes = {'manual table': lambda: (self.src / 'shader_facts_manual.tsv').write_text('k\t{"manual": 3}\n'),
                   'main': lambda: nso(self.ex / 'ExeFS/main', BID2),
                   'RomFS': lambda: (self.ex / 'RomFS/b.bin').write_bytes(b'more'),
                   'tool': lambda: (self.repo / 'dm/gfx/tools/shader_split.py').write_text('v2'),
                   'extraction setting': lambda: (self.src / 'game.tsv').write_text((self.src / 'game.tsv').read_text() + 'shader_key_skip\t0x770+0x78\n')}
        self.go()
        for i, (what, change) in enumerate(changes.items(), 2):
            with self.subTest(what):
                change(); self.go(); self.assertEqual(self.splits, i)
                self.go(); self.assertEqual(self.splits, i)

    def test_transitive_reader_dependency_changes_reextract(self):
        (self.repo / 'dm/gfx/tools/shader_split.py').write_text('import reader\n')
        (self.repo / 'dm/gfx/tools/reader.py').write_text('from reader_bits import FORMAT\n')
        helper = self.repo / 'dm/tools/reader_bits.py'; helper.parent.mkdir(parents=True)
        helper.write_text('FORMAT = 1\n')
        self.go()
        helper.write_text('FORMAT = 2\n')
        self.go(); self.assertEqual(self.splits, 2)
        helper.unlink()
        self.go(); self.assertEqual(self.splits, 3)

    def test_translation_tools_and_notes_keep_the_split(self):
        self.go()
        for name in ('dmsh_build.py', 'dmsh_chain.py', 'unrelated_reader.py'):
            (self.repo / 'dm/gfx/tools' / name).write_text('version = 2\n')
            self.go(); self.assertEqual(self.splits, 1, name)
        for name in ('README.md', 'bf_want.tsv'):
            (self.src / name).write_text('changed\n')
            self.go(); self.assertEqual(self.splits, 1, name)

    def test_redumped_romfs_keeps_the_split(self):   # the RomFS key is its paths and sizes: the registered build pins the content
        self.go(); self.redump(self.ex / 'RomFS/a.bin'); self.go()
        self.assertEqual(self.splits, 1)

    def test_missing_or_modified_package_is_not_reused(self):
        self.go()
        output = self.pkg / 'main.bin'
        output.unlink()
        self.go(); self.assertEqual(self.splits, 2)
        self.assertEqual(output.read_bytes(), b'derived')
        output.write_bytes(b'corrupt')
        self.go(); self.assertEqual(self.splits, 3)
        self.assertEqual(output.read_bytes(), b'derived')

    def test_dlc_shaders_are_passed_and_invalidate_the_split(self):
        self.go(); self.assertEqual(self.splits, 1)
        dlc = self.tmp / 'work/aoc/7'; dlc.mkdir(parents=True)
        asset = dlc / 'shader.archive'; asset.write_bytes(b'new shader')
        self.go(dlc_roms=[dlc]); self.assertEqual(self.splits, 2)
        self.assertEqual(self.last_cmd[-1], str(dlc))
        self.assertEqual(self.last_cmd[2:4], [str(self.ex / 'RomFS'), str(self.ex / 'ExeFS/main')])   # DLC has no main: the base RomFS/main pairing stays
        self.go(dlc_roms=[dlc]); self.assertEqual(self.splits, 2)
        asset.write_bytes(b'updated DLC shader')
        self.go(dlc_roms=[dlc]); self.assertEqual(self.splits, 3)
        self.go(); self.assertEqual(self.splits, 4)   # removing the DLC removes its shaders from the union

    def test_unreadable_files_stop(self):   # the profile's tables were split from every file: one that does not read now is a reader change
        self.log = '[RED] 2 file(s) could not be read, their shaders are left out (first: /a.dict: not in the layout)\nshaders: 3 (3 vertex)\n'
        with self.assertRaisesRegex(nsp.BuildError, r'^2 file\(s\) could not be read'): self.go()

    def test_no_shaders_stop(self):
        self.log = 'shaders: 0 (0 vertex)\n'
        with self.assertRaisesRegex(nsp.BuildError, 'found no shaders'): self.go()

    def test_damaged_never_reuses(self):
        with mock.patch.object(nsp, 'ALLOW_DAMAGED', True): self.go(); self.go()
        self.assertEqual(self.splits, 2)
        self.go(); self.assertEqual(self.splits, 3)   # a damaged run leaves no key behind


class RewriteWorkers(Base):
    def test_explicit_workers_override_the_automatic_module_budget(self):
        g = game.Game(self.src)
        for value, expected in (('1', '1'), ('3', '3'), ('', '14')):
            with self.subTest(value=value):
                out = self.tmp / f'patched-{value or "auto"}'
                env = {'DM_GAME': str(self.src), 'DM_REWRITE_J': value}
                with mock.patch.object(nsp, 'patch_files', return_value=[]), \
                     mock.patch.object(nsp.os, 'cpu_count', return_value=14), mock.patch.object(nsp.time, 'sleep'), \
                     mock.patch.object(nsp.subprocess, 'Popen', return_value=mock.Mock(returncode=0, poll=lambda: 0)) as popen:
                    nsp.rewrite(Path(sys.executable), REPO, self.ex / 'ExeFS', out, env, self.tmp / 'logs', g)
                self.assertEqual(popen.call_args.kwargs['env']['DM_REWRITE_J'], expected)
                self.assertEqual(env['DM_REWRITE_J'], value)

    def test_invalid_workers_fail_before_rewriting(self):
        for value in ('0', '-1', 'many'):
            with self.subTest(value=value), mock.patch.object(nsp.subprocess, 'Popen') as popen:
                with self.assertRaisesRegex(nsp.BuildError, 'DM_REWRITE_J must be a positive integer'):
                    nsp.rewrite(Path(sys.executable), REPO, self.ex / 'ExeFS', self.tmp / 'patched',
                                {'DM_REWRITE_J': value}, self.tmp / 'logs', game.Game(self.src))
                popen.assert_not_called()


if __name__ == '__main__': unittest.main()
