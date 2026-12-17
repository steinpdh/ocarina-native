"""shader_split: a file no reader can read is left out with a red line, and the split goes on (PR #282: one archive of a revision its reader did not know ended a whole
split with nothing written). The readers check a layout before reading it (field, span), so a damaged file is named, not an IndexError: here a BAHS file cut before the
header fields bahs_shaders reads. No game files needed."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'dm/gfx/tools'))
_had = os.environ.get('DM_GAME'); os.environ['DM_GAME'] = '0400486024DEC000'   # shader_split loads a profile at import; other tests expect no default game
import shader_split as ss
if _had is None: del os.environ['DM_GAME']
else: os.environ['DM_GAME'] = _had

CUT = b'BAHS' + bytes(4)   # the magic, then nothing: the code region's length and start (+0x18) are past the end


class ScanFile(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(lambda: __import__('shutil').rmtree(self.tmp))

    def scan(self, path, rel):
        out = io.StringIO()
        with contextlib.redirect_stdout(out): r = ss.scan_file((str(path), rel))
        return r, out.getvalue()

    def test_red_line_of_a_reader(self):
        p = self.tmp / 'a.bahs'; p.write_bytes(CUT)
        (rel, keys, pairs, extra), out = self.scan(p, 'sub/a.bahs')
        self.assertEqual((rel, keys, pairs, extra[0]), ('sub/a.bahs', {}, set(), 'unreadable'))
        self.assertTrue(extra[1].startswith('/sub/a.bahs BAHS header: 0x8 bytes at 0x18 lie outside'), extra[1])
        self.assertEqual(out.count('/sub/a.bahs'), 1); self.assertTrue(out.startswith('[RED] /sub/a.bahs BAHS header') and out.endswith('(its shaders are left out)\n'))

    def test_exception_of_a_reader(self):
        p = self.tmp / 'a.bahs'; p.write_bytes(CUT)
        with mock.patch.object(ss, 'bahs_shaders', side_effect=IndexError('list index out of range')):
            (_, _, _, extra), out = self.scan(p, 'a.bahs')
        self.assertEqual(extra, ('unreadable', 'a.bahs: IndexError: list index out of range', 1))
        self.assertEqual(out, '[RED] a.bahs: IndexError: list index out of range (its shaders are left out)\n')

    def test_interrupt_is_not_taken(self):
        p = self.tmp / 'a.bahs'; p.write_bytes(CUT)
        with mock.patch.object(ss, 'bahs_shaders', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt): self.scan(p, 'a.bahs')

    def test_split_goes_on(self):   # the whole split: the unreadable file is reported once more at the end, the tables are written and the split exits 0
        rom = self.tmp / 'RomFS'; (rom / 'sub').mkdir(parents=True)
        (rom / 'sub/a.bahs').write_bytes(CUT); (rom / 'b.bin').write_bytes(b'no shaders')
        main = self.tmp / 'main'; main.write_bytes(b'NSO0' + bytes(0xfc))   # an NSO header of three empty segments
        out = [self.tmp / n for n in ('pkg', 'map.tsv', 'facts.tsv', 'pairs.tsv', 'pso.tsv')]
        r = subprocess.run([sys.executable, REPO / 'dm/gfx/tools/shader_split.py', rom, main, *out], capture_output=True, text=True,
                           env=dict(os.environ, DM_GAME='0400486024DEC000', J='2'))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('\n[RED] 1 file(s) could not be read, their shaders are left out (first: /sub/a.bahs BAHS header', '\n' + r.stdout)
        self.assertIn('shaders: 0 (', r.stdout)
        for p in out: self.assertTrue(p.exists(), p)


if __name__ == '__main__': unittest.main()
