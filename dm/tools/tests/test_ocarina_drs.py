"""Ocarina of Time's render-size stubs (dm/games/0400486024DEC000/patches.py) executed on ARM64, without game files.

- The level stub (drs_controller) under the factor the loader writes at state +0x10 (rows over the game's own 810 in handheld mode): each handheld level's rows pick that
  level, and a factor above 1.0 holds level 0, the largest.
- The view-size stubs (render_scale_status_body, render_scale_store_body; the factor at state +0x294, the last scaled value at +0x290): the status stub asks for new sizes
  until the game holds the scaled value, the store stub multiplies the game's scale and holds it to the frame buffer's size, 0 and 1.0 run the game's own code, and both
  keep x16, x17, the flags and (the store) q30 and q31.
"""
import ctypes
import importlib.util
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('ocarina_patches', Path(__file__).resolve().parents[2] / 'games/0400486024DEC000/patches.py')
assert spec is not None and spec.loader is not None
import sys   # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # nso_asm, which the profile imports
patch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)

MOV_X16_X1 = 0xaa0103f0   # mov x16,x1: the state page from the caller, in place of the stubs' ADRP
OWN, OUTPUT = 810, 1080   # the handheld 3D views' own rows (level 0, 0.75 of the output's) and the output's
LEVELS = (0.75, 0.71112, 0.66667, 0.62223, 0.58334, 0.53334, 0.5, 0.4445)   # the handheld palette's ResolutionReduceScale (game note, Render scale)
LEVEL_ROWS = (810, 768, 720, 672, 630, 576, 540, 480)   # the rows the launcher lists for them (android_defaults.txt DM_RENDER_SIZES)
ABOVE_ROWS = (900, 960, 1080)   # and above the game's own

ASM = '''.text
.p2align 2
.globl _call_level
_call_level:                    // x0 = the controller, x1 = the state page; w0 = the level
    mov x16, x1
{level}
.globl _call_status
_call_status:                   // x0 = the update's answer (status in bits 32-39), x1 = the state page, x2 = the object (x20), x3 = out: x16, x17, nzcv after; w0 = the status left in w8
    stp x29, x30, [sp, #-48]!
    stp x20, x21, [sp, #16]
    mov x20, x2
    mov x21, x3
    mov x16, #0x1111
    mov x17, #0x2222
    mov x9, #0x90000000
    msr nzcv, x9
{status}
    str x16, [x21]
    str x17, [x21, #8]
    mrs x9, nzcv
    str x9, [x21, #16]
    mov w0, w8
    ldp x20, x21, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.globl _call_store
_call_store:                    // s0 = the game's scale, x1 = the state page, x2 = the object (x20), x3 = out: x16, x17, nzcv, pad, q30, q31 after; s0 = the scale as stored
    stp x29, x30, [sp, #-48]!
    stp x20, x21, [sp, #16]
    mov x20, x2
    mov x21, x3
    mov x16, #0x1111
    mov x17, #0x2222
    mov x9, #0x60000000
    msr nzcv, x9
    movi v30.16b, #0x5a
    movi v31.16b, #0xa5
{store}
    str x16, [x21]
    str x17, [x21, #8]
    mrs x9, nzcv
    str x9, [x21, #16]
    stp q30, q31, [x21, #32]
    ldp x20, x21, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
'''


def bits(f): return struct.unpack('<I', struct.pack('<f', f))[0]
def f32(f): return struct.unpack('<f', struct.pack('<f', f))[0]   # as a float holds it


@unittest.skipUnless(platform.system() == 'Darwin' and platform.machine() == 'arm64' and shutil.which('clang'), 'needs macOS on ARM64 and clang')
class OcarinaRenderSizeStubs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        words = lambda ws: '\n'.join(f'    .long 0x{w:08x}' for w in ws)
        cls.tmp = tempfile.TemporaryDirectory()
        src, lib = Path(cls.tmp.name) / 'stubs.s', Path(cls.tmp.name) / 'stubs.dylib'
        src.write_text(ASM.format(level=words(patch.drs_controller), status=words(patch.render_scale_status_body(MOV_X16_X1)), store=words(patch.render_scale_store_body(MOV_X16_X1))))
        subprocess.run(['clang', '-arch', 'arm64', '-dynamiclib', '-o', str(lib), str(src)], check=True)
        cls.lib = ctypes.CDLL(str(lib))
        cls.lib.call_level.argtypes, cls.lib.call_level.restype = [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_uint32
        cls.lib.call_status.argtypes, cls.lib.call_status.restype = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_uint32
        cls.lib.call_store.argtypes, cls.lib.call_store.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float], ctypes.c_float

    @classmethod
    def tearDownClass(cls):
        del cls.lib
        cls.tmp.cleanup()

    def setUp(self):
        self.state = ctypes.create_string_buffer(0x1000)   # the frame step state page
        self.obj = ctypes.create_string_buffer(0x1000)     # the object the view-size update works on (x20): its scale at +0xe5c
        self.out = ctypes.create_string_buffer(64)

    def put(self, buf, off, fmt, value): struct.pack_into(fmt, buf, off, value)
    def get(self, buf, off, fmt): return struct.unpack_from(fmt, buf, off)[0]

    def controller(self, scales):
        """The dynamic-resolution controller as the level function walks it: the sead list's sentinel at +0x190 (its first node at +0x198), the count at +0x1a0, each node's
        next at +8, each level's scale 8 bytes before its node"""
        c = ctypes.create_string_buffer(0x200); nodes = ctypes.create_string_buffer(24 * len(scales))   # a level: scale, priority, then its node (prev, next)
        base, sentinel = ctypes.addressof(nodes), ctypes.addressof(c) + 0x190
        for i, s in enumerate(scales):
            struct.pack_into('<fI', nodes, 24 * i, s, 0)
            struct.pack_into('<QQ', nodes, 24 * i + 8, sentinel if i == 0 else base + 24 * (i - 1) + 8, sentinel if i == len(scales) - 1 else base + 24 * (i + 1) + 8)
        struct.pack_into('<QQI', c, 0x190, base + 24 * (len(scales) - 1) + 8, base + 8, len(scales))
        self.keep = nodes
        return c

    def level(self, c, factor):
        self.put(self.state, 0x10, '<f', factor)
        return self.lib.call_level(ctypes.addressof(c), ctypes.addressof(self.state))

    def test_level_stub_takes_each_listed_size_and_holds_level_0_above_the_games_own(self):
        c = self.controller(LEVELS)
        for want, rows in enumerate(LEVEL_ROWS):
            self.assertEqual(self.level(c, rows / OWN), want, f'{rows} rows')   # the loader's factor: rows over the game's own (loader.c DM_RENDER_ROWS)
        for rows in ABOVE_ROWS:
            self.assertEqual(self.level(c, rows / OWN), 0, f'{rows} rows')
        self.assertEqual(self.level(c, 2.0), 0)
        self.assertEqual(self.level(c, 1.0), 0)   # no factor, dynamic resolution off (state +0x40 0): full size

    def status(self, answer_status, factor_bits, last_bits, held_bits):
        self.put(self.state, 0x294, '<I', factor_bits); self.put(self.state, 0x290, '<I', last_bits); self.put(self.obj, 0xe5c, '<I', held_bits)
        w8 = self.lib.call_status(answer_status << 32 | 0x3f400000, ctypes.addressof(self.state), ctypes.addressof(self.obj), ctypes.addressof(self.out))
        self.assertEqual(struct.unpack_from('<QQQ', self.out), (0x1111, 0x2222, 0x90000000), 'x16, x17 and the flags are kept')
        self.assertEqual((self.get(self.state, 0x294, '<I'), self.get(self.state, 0x290, '<I'), self.get(self.obj, 0xe5c, '<I')), (factor_bits, last_bits, held_bits), 'the status stub writes nothing')
        return w8

    def test_status_stub_asks_for_new_sizes_until_the_game_holds_the_scaled_value(self):
        up = bits(OUTPUT / OWN)
        for s in (0, 1, 2):   # no factor, or 1.0 with nothing scaled: the update's own answer
            self.assertEqual(self.status(s, 0, 0, bits(0.75)), s)
            self.assertEqual(self.status(s, bits(1.0), 0, bits(0.75)), s)
            for none in (bits(31.0), bits(64.0), bits(-1.5), 0x7fc00000):   # 31.0 or more, negative, not a number
                self.assertEqual(self.status(s, none, 0, bits(0.75)), s)
        # A factor whose scaled value the game does not hold: status 0 (new sizes this frame), except a status of 1, which stays
        self.assertEqual([self.status(s, up, 0, bits(0.75)) for s in (0, 1, 2)], [0, 1, 0])
        self.assertEqual([self.status(s, up, bits(1.0), bits(0.75)) for s in (0, 1, 2)], [0, 1, 0])   # the game set its own scale again
        # Held: the update's own answer
        self.assertEqual([self.status(s, up, bits(1.0), bits(1.0)) for s in (0, 1, 2)], [0, 1, 2])
        # Back to 1.0 after a scaled size: once more, at the game's own
        self.assertEqual([self.status(s, bits(1.0), bits(1.0), bits(1.0)) for s in (0, 1, 2)], [0, 1, 0])

    def store(self, scale, factor_bits, last_bits=0):
        self.put(self.state, 0x294, '<I', factor_bits); self.put(self.state, 0x290, '<I', last_bits); self.put(self.obj, 0xe5c, '<I', 0xdeadbeef)
        s0 = self.lib.call_store(None, ctypes.addressof(self.state), ctypes.addressof(self.obj), ctypes.addressof(self.out), scale)
        self.assertEqual(struct.unpack_from('<QQQ', self.out), (0x1111, 0x2222, 0x60000000), 'x16, x17 and the flags are kept')
        self.assertEqual(self.out.raw[32:64], b'\x5a' * 16 + b'\xa5' * 16, 'q30 and q31 are kept')
        self.assertEqual(self.get(self.state, 0x294, '<I'), factor_bits)
        self.assertEqual(self.get(self.obj, 0xe5c, '<f'), s0, 'the game stores what the stub leaves in s0')
        return s0, self.get(self.state, 0x290, '<I')

    def test_store_stub_multiplies_the_games_scale_up_to_the_frame_buffer(self):
        own = f32(0.75)   # level 0's scale as the game stores it in handheld mode: 810 of the output's 1080 rows
        for none in (0, bits(1.0), bits(31.0), bits(-0.5), 0x7fc00000):   # the game's own code, and nothing scaled recorded
            self.assertEqual(self.store(own, none, last_bits=bits(0.9)), (own, 0))
        for rows in ABOVE_ROWS:
            factor = f32(rows / OWN); s0, last = self.store(own, bits(factor))
            self.assertEqual((s0, last), (min(f32(own * factor), 1.0), bits(min(f32(own * factor), 1.0))))
            self.assertAlmostEqual(s0 * OUTPUT, rows, delta=0.001)   # that many of the output's rows, to a float's last bit (the game then takes its upscaler's next size: game note)
        self.assertEqual(self.store(own, bits(OUTPUT / OWN))[0], 1.0)   # the output's own size exactly: held to the frame buffer
        self.assertEqual(self.store(own, bits(2.0)), (1.0, bits(1.0)))
        self.assertEqual(self.store(f32(0.5), bits(1.25)), (0.625, bits(0.625)))   # a lower level's scale is multiplied as well (the level stub holds level 0 under a factor)
        self.assertEqual(self.store(own, bits(0.5)), (0.375, bits(0.375)))         # below 1.0 is the stub's too; the loader writes 1.0 there for a size below the game's own

    def test_the_two_stubs_settle_in_one_frame(self):
        up, own = bits(OUTPUT / OWN), f32(0.75)
        self.assertEqual(self.status(2, up, 0, bits(own)), 0)            # a steady level: the stub asks for new sizes
        s0, last = self.store(own, up)                                    # that frame's store
        self.assertEqual(self.status(2, up, last, bits(s0)), 2)          # held from then on
        self.assertEqual(self.status(2, bits(1.0), last, bits(s0)), 0)   # the factor back at 1.0: once more
        self.assertEqual(self.store(own, bits(1.0), last_bits=last), (own, 0))
        self.assertEqual(self.status(2, bits(1.0), 0, bits(own)), 2)


if __name__ == '__main__':
    unittest.main()
