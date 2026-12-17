"""The packing steps' progress (scripts/build_ipa_from_nsp.py Progress, build_android_from_nsp.py --progress): the human modes' lines, a failed stage's ✗ line and a
failed step's log tail; no game files or keys needed (temporary files only in a temporary folder)."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[3] / 'scripts/build_ipa_from_nsp.py'
spec = importlib.util.spec_from_file_location('build_ipa_from_nsp', SCRIPT)
nsp = importlib.util.module_from_spec(spec); spec.loader.exec_module(nsp)


class HumanModes(unittest.TestCase):
    def test_lines(self):
        for mode in ('bar', 'lines', 'off'):
            with self.subTest(mode=mode), contextlib.redirect_stdout(io.StringIO()) as out:
                prog = nsp.Progress(mode); prog.plan(1)
                prog.stage('compile', done=0, total=10); ticker = prog.ticker
                prog.set(step='writing', done=1); prog.say('message'); prog.close()
                if ticker: ticker.join(2); self.assertFalse(ticker.is_alive())
            text = out.getvalue()
            self.assertIn('message', text)
            self.assertIn('✓ [1/1] compile', text)
            with contextlib.redirect_stdout(io.StringIO()) as out2:
                prog = nsp.Progress(mode); prog.plan(1); prog.stage('archive'); prog.end('failed', ok=False); prog.close()
            self.assertIn('✗ [1/1] archive', out2.getvalue())
            self.assertEqual('\r' in text, mode == 'bar')
            self.assertEqual(ticker is None, mode == 'off')

    def test_failed_step(self):   # the log holds the tool's output, and its last lines are said under the stage's ✗ line
        with contextlib.redirect_stdout(io.StringIO()) as out, tempfile.TemporaryDirectory() as tmp:
            prog = nsp.Progress('lines'); old, nsp.PROG = nsp.PROG, prog
            try:
                prog.plan(1); prog.stage('child')
                log = Path(tmp) / 'child.log'
                with self.assertRaisesRegex(nsp.BuildError, 'exit code 7'):
                    nsp.run([sys.executable, '-c', 'import sys; print("out"); print("err", file=sys.stderr); sys.exit(7)'], log)
                self.assertEqual(sorted(log.read_text().split()), ['err', 'out'])
            finally: prog.close(); nsp.PROG = old
        text = out.getvalue()
        self.assertIn('✗ [1/1] child', text); self.assertIn('out', text); self.assertIn('err', text)

    def test_modes(self):
        self.assertEqual(nsp.progress_mode('lines'), 'lines')
        with self.assertRaises(nsp.BuildError): nsp.progress_mode('json')


if __name__ == '__main__':
    unittest.main()
