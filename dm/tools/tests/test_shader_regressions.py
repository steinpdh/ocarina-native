"""Shader regressions between two builds of a game's shader libraries (dm/gfx/tools/shader_regressions.py; GitHub issue #272): a shader that translated in the newest other
b-*/ of the same game and fails now is listed, new keys and shaders that failed before are not, and another game's stamped library is never the previous build. Build reports
only: no game files, translator or Metal needed.
Also what a shader that built lost (losses, report_losses), which never stops a build."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
TOOL = REPO / 'dm/gfx/tools/shader_regressions.py'
spec = importlib.util.spec_from_file_location('shader_regressions', TOOL)
sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)

FAIL = 'NotSupportedException: MSL 2.3 image atomics require IGN with a discarded result'


class Base(unittest.TestCase):
    def setUp(self):
        self.lib = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.lib)
        self.mtime = 1_000_000

    def build(self, chain, rows, game=None):   # a library folder with dmsh_build.py's report; each later call is newer
        d = self.lib / ('b-' + chain); d.mkdir()
        (d / sr.REPORT).write_text(json.dumps([{'key': k, 'st': st, 'err': err} for k, st, err in rows]))
        if game: (d / 'inputs.tsv').write_text(f'game\t{game}\ninputs\t0123456789ab\n')
        self.mtime += 10; os.utime(d / sr.REPORT, (self.mtime, self.mtime))

    def tool(self, chain):
        return subprocess.run([sys.executable, str(TOOL), str(self.lib), chain], capture_output=True, text=True)


class Compare(Base):
    def test_lists_only_shaders_that_were_ok(self):
        self.build('old', [('a', 'ok', ''), ('b', 'ok', ''), ('c', 'translation failed', 'x')])
        self.build('new', [('a', 'ok', ''), ('b', 'translation failed', FAIL), ('c', 'translation failed', 'x'), ('d', 'metal failed', 'y')])
        self.assertEqual(sr.compare(str(self.lib), 'new'), ('b-old', [('b', 'translation failed', FAIL)]))
        r = self.tool('new')
        self.assertEqual(r.returncode, 1)
        self.assertEqual(r.stdout.splitlines(), ['shader regressions against b-old: 1', f'[RED] b: translated in b-old, translation failed in b-new: {FAIL}'])

    def test_newest_other_build(self):
        self.build('older', [('a', 'ok', '')])
        self.build('old', [('a', 'translation failed', 'x')])
        self.build('new', [('a', 'translation failed', 'x')])
        self.assertEqual(sr.compare(str(self.lib), 'new'), ('b-old', []))
        self.assertEqual(self.tool('new').returncode, 0)

    def test_other_game_skipped(self):   # one chain version serves every game: only the stamp tells the games apart
        self.build('mine', [('a', 'ok', '')], game='010069C01AB82000')
        self.build('theirs', [('a', 'ok', '')], game='01006000040C2000')
        self.build('new', [('a', 'translation failed', FAIL)], game='010069C01AB82000')
        self.assertEqual(sr.compare(str(self.lib), 'new')[0], 'b-mine')

    def test_nothing_to_compare(self):
        self.build('new', [('a', 'translation failed', FAIL)])
        (self.lib / 'cas').mkdir(); (self.lib / 'b-empty').mkdir()   # dmsh_build.py's compile cache, a folder without a report
        r = self.tool('new')
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn('no earlier build', r.stdout)

    def test_no_report(self):
        self.assertEqual(self.tool('new').returncode, 2)


HANDLE = 'translator: Failed to find handle source for bindless access of type "%s".'


class Losses(unittest.TestCase):
    def report(self, refls):
        out = io.StringIO()
        with contextlib.redirect_stdout(out): sr.report_losses(refls)
        return out.getvalue().splitlines()

    def test_only_deleted_accesses_count_among_the_notes(self):
        deleted, lost = sr.losses({'notes': [HANDLE % 'texture2D', HANDLE % 'texture2D', HANDLE % 'imageBuffer', 'translator: Bindless handle taken from the one c[2] handle among its phi inputs.', 'not in the answer table, queries use defaults'],
                                   'entries_lost': ['layer']})
        self.assertEqual(deleted, {'texture2D': 2, 'imageBuffer': 1}); self.assertEqual(lost, {'layer': 1})
        self.assertEqual(sr.losses({'notes': []}), ({}, {}))

    def test_each_shader_has_its_red_line_and_the_summary_counts_per_kind(self):
        lines = self.report([{'dm_ctl': 'bbbb', 'notes': [HANDLE % 'texture2D'] * 2, 'entries_lost': ['integer output', 'dual source']},
                             {'dm_ctl': 'cccc', 'notes': []},
                             {'dm_ctl': 'aaaa', 'notes': [HANDLE % 'textureCube']}])
        self.assertEqual(lines, ['[RED] aaaa: the translator deleted 1 bindless accesses (textureCube 1): their results read 0',
                                 '[RED] bbbb: the translator deleted 2 bindless accesses (texture2D 2): their results read 0',
                                 '[RED] bbbb: its library builds only without its integer output, dual source entry points: the draws that need them fail or go without',
                                 '[RED] lost without failing: 3 bindless accesses deleted in 2 shaders (texture2D 2, textureCube 1), 1 shaders without extra entry points (dual source 1, integer output 1)'])

    def test_nothing_lost_prints_no_red(self):
        self.assertEqual(self.report([{'dm_ctl': 'a', 'notes': []}]), ['lost without failing: nothing'])

    def test_the_summary_is_one_red_line(self):   # one line, last, which a build's log is searched for
        self.assertRegex(self.report([{'dm_ctl': 'a', 'notes': [HANDLE % 'texture2D']}])[-1], r'^\[RED\] lost without failing: ')


if __name__ == '__main__': unittest.main()
