"""Which way raw global memory places the game's pools (dm/android/gfx_vk_gmem.inc gm_feat_take), cut out of the source and built for the PC: AHardwareBuffers wherever the driver
offers them, since a pool's range is never without a mapping there; placed maps where it doesn't, or with DM_VK_RAW_GMEM_AHB=0; and the extensions the device is made with. Skipped without the NDK (its Vulkan headers) or
a C compiler."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rec_desc import compiler   # noqa: E402
from test_spv_readonly import NDK, HOST, REPO   # noqa: E402

BEFORE = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define EXPORT __attribute__((visibility("default")))
#define LOG(...) do { } while (0)
static int g_gm_mode, g_gm_has_placed, g_gm_has_ahb, g_gm_both;
static struct { VkBool32 bufferDeviceAddress; } g_gm_bdq; static struct { VkBool32 memoryMapPlaced; } g_gm_mpq;
'''
AFTER = r'''
static int g_ext;
EXPORT int route(int placed, int ahb, int bda) {   // -> the route's number, 0 when raw global memory is off
    const char *e[8]; uint32_t n = 0; g_gm_has_placed = placed; g_gm_has_ahb = ahb; g_gm_bdq.bufferDeviceAddress = bda; g_gm_mpq.memoryMapPlaced = placed;
    int on = gm_feat_take(e, &n); g_ext = 0; for (uint32_t i = 0; i < n; i++) g_ext |= strstr(e[i], "map_memory_placed") ? 1 : strstr(e[i], "android_hardware_buffer") ? 2 : 0;
    return on ? g_gm_mode : 0;
}
EXPORT int ext(void) { return g_ext; }   // the routes whose extensions the device is made with: 1 placed maps, 2 AHardwareBuffers
'''


@unittest.skipIf(NDK is None or not compiler(), 'no Android NDK (its Vulkan headers) or no C compiler')
class Route(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert NDK is not None
        cls.tmp = Path(tempfile.mkdtemp()); inc = cls.tmp / 'inc'; inc.mkdir()
        for d in ('vulkan', 'vk_video'):
            p = NDK / 'toolchains/llvm/prebuilt' / HOST / 'sysroot/usr/include' / d
            if p.is_dir(): shutil.copytree(p, inc / d)
        s = (REPO / 'dm/android/gfx_vk_gmem.inc').read_text(encoding='utf-8'); at = s.index('static int gm_feat_take(')
        src = cls.tmp / 'g.c'; src.write_text(BEFORE + s[at:s.index('\n}\n', at) + 3] + AFTER, encoding='utf-8')
        subprocess.run([*compiler(), '-shared', '-fPIC', '-O1', '-w', '-Werror=implicit-function-declaration', '-I', inc, src, '-o', cls.tmp / 'g.so'], check=True)
        cls.lib = ctypes.CDLL(str(cls.tmp / 'g.so'))

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.tmp, ignore_errors=True)

    def route(self, env, placed, ahb, bda=1):
        old = os.environ.get('DM_VK_RAW_GMEM_AHB')
        try:
            if env is None: os.environ.pop('DM_VK_RAW_GMEM_AHB', None)
            else: os.environ['DM_VK_RAW_GMEM_AHB'] = env
            return self.lib.route(placed, ahb, bda)
        finally:
            if old is None: os.environ.pop('DM_VK_RAW_GMEM_AHB', None)
            else: os.environ['DM_VK_RAW_GMEM_AHB'] = old

    def test_hardware_buffers_first(self):
        for env in (None, '', '1'):
            with self.subTest(env=env): self.assertEqual([self.route(env, 1, 1), self.route(env, 0, 1), self.route(env, 1, 0), self.route(env, 0, 0)], [2, 2, 1, 0])

    def test_placed_when_asked(self): self.assertEqual([self.route('0', 1, 1), self.route('0', 0, 1), self.route('0', 1, 0)], [1, 2, 1])   # (no placed maps: the other route all the same)

    def test_both_enabled_for_the_try(self):   # AHardwareBuffers chosen: the placed route's extensions too, where they exist, for a device whose try at the start fails (gm_ahb_works)
        for env, placed, ahb, want in ((None, 1, 1, 3), (None, 0, 1, 2), (None, 1, 0, 1), ('0', 1, 1, 1)):
            with self.subTest(env=env, placed=placed, ahb=ahb): self.route(env, placed, ahb); self.assertEqual(self.lib.ext(), want)

    def test_no_device_address(self): self.assertEqual(self.route(None, 1, 1, 0), 0)


if __name__ == '__main__':
    unittest.main()
