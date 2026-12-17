"""dm/android/fault_window.h, the freeze windows of raw global memory's chunk placements and the pool file's swaps (gfx_vk_gmem_lazy.inc, gfx_vk_fileback.inc):
dm/android/tests/t_fault_window.c built with the system's C compiler and run. A thread writes a page while another opens and closes windows over it: the fault handler
must disown none of the writes (the old rule, which looked only at the window open when it looked, disowned thousands in 200,000 windows on the Mac, each a crash
in the game), and a page read-only for another reason inside the last window is run again once, then disowned (no loop). Skipped without a C compiler."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
CC = (['xcrun', 'clang'] if sys.platform == 'darwin' and shutil.which('xcrun') else
      [c] if (c := shutil.which('clang') or shutil.which('cc') or shutil.which('gcc')) else None)


@unittest.skipIf(CC is None or os.name == 'nt', 'no C compiler')
class FaultWindow(unittest.TestCase):
    def test_no_write_disowned(self):
        assert CC is not None   # (skipped without one; pyright doesn't follow skipIf)
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / 't_fault_window'
            subprocess.run(CC + ['-O1', '-Wall', '-Werror', '-pthread', str(REPO / 'dm/android/tests/t_fault_window.c'), '-o', str(exe)], check=True)
            r = subprocess.run([str(exe), '50000'], capture_output=True, text=True, timeout=120)
        f = dict(zip(*[iter(r.stdout.split())] * 2))
        self.assertEqual(f.get('new'), '0', r.stdout)
        self.assertEqual(f.get('tail'), 'ok', r.stdout)
        self.assertEqual(r.returncode, 0, r.stdout)


if __name__ == '__main__':
    unittest.main()
