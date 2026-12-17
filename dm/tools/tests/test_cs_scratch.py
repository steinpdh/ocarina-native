"""Compute dispatches that use scratch memory and run side by side (dm/android/gfx_vk_pstats.inc cs_scratch_order): dm/android/tests/t_indq.c and its kernel
t_indq.comp, built with the Android NDK (glslc and clang; skipped without it). With DM_TEST_SERIAL=<adb serial> it runs on that device: four kernels whose
private arrays (in scratch memory) differ in size, a full barrier after each dispatch, must read back every word; the same without barriers is only reported.
On Qualcomm's Adreno 830 driver 0x80320048 (0.800.72) private words come back wrong there, the reason the host puts a full barrier between any two dispatches
that use scratch memory; a driver that keeps them shows 0 bad rounds."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from test_spv_readonly import NDK, HOST, EXE, REPO   # noqa: E402


class CsScratch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if NDK is None: raise unittest.SkipTest('no Android NDK')
        cls.tmp = Path(tempfile.mkdtemp())
        bin_ = NDK / 'toolchains/llvm/prebuilt' / HOST / 'bin'
        cc = bin_ / ('aarch64-linux-android29-clang' + ('.cmd' if os.name == 'nt' else ''))
        cls.exe, cls.spv = cls.tmp / 't_indq', cls.tmp / 't_indq.spv'
        subprocess.run([NDK / 'shader-tools' / HOST / f'glslc{EXE}', '--target-env=vulkan1.1', REPO / 'dm/android/tests/t_indq.comp', '-o', cls.spv], check=True)
        subprocess.run([cc, '-O1', '-Wall', '-Werror', REPO / 'dm/android/tests/t_indq.c', '-lvulkan', '-o', cls.exe], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_built(self):
        self.assertTrue(self.exe.is_file() and self.spv.stat().st_size > 0)

    @unittest.skipUnless(os.environ.get('DM_TEST_SERIAL'), 'DM_TEST_SERIAL not set')
    def test_on_a_device(self):
        serial = os.environ['DM_TEST_SERIAL']
        adb = shutil.which('adb') or str(Path(os.environ.get('ANDROID_HOME', '')) / 'platform-tools' / f'adb{EXE}')
        d = '/data/local/tmp/dm_cs_scratch'
        subprocess.run([adb, '-s', serial, 'shell', 'mkdir', '-p', d], check=True)
        try:
            for f in (self.exe, self.spv): subprocess.run([adb, '-s', serial, 'push', f, d], check=True, capture_output=True)

            def on_device(ways, sizes):   # 40 rounds, loops of 64 and up
                r = subprocess.run([adb, '-s', serial, 'shell', f'cd {d} && chmod 755 t_indq && ./t_indq t_indq.spv 40 64 {ways} {sizes}; echo "exit $?"'],
                                   capture_output=True, text=True, timeout=600)
                print(r.stdout.strip()); return r.stdout
            barred = on_device(2, '512,1024,512,256')   # indirect, a full barrier after each dispatch
            self.assertRegex(barred, r'a barrier after each: 40 rounds, 0 bad')
            self.assertTrue(barred.strip().endswith('exit 0'), barred)
            free = on_device(4, '16,512,16,256')   # direct, no barriers, a kernel without scratch between two that use it: reported only
            m = re.search(r'no barriers: 40 rounds, (\d+) bad', free)
            self.assertIsNotNone(m, free)
            print(f'without barriers: {m.group(1)} of 40 rounds bad (Qualcomm 0.800.72: about half)')
        finally:
            subprocess.run([adb, '-s', serial, 'shell', 'rm', '-r', d], capture_output=True)


if __name__ == '__main__':
    unittest.main()
