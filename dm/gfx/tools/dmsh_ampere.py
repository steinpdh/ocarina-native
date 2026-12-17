#!/usr/bin/env python3
"""Switch 2 (NVN2) shaders: what the build reads of their control section. The code itself is Ampere machine code, which the translator decodes and emits
natively (dmsh_xlate job arch sm86: Ryujinx.Graphics.Shader's Decoders/DecoderAmpere.cs and Instructions/InstEmitAmpere*.cs).

An NVN2 control section has version 0xc9 (NVN's have version 1 and are 0x880 bytes); its length at +0x30 in BNSH files (0 elsewhere), the register count at +0x4c,
compute's thread group at +0x58. +0x38 is the length of the instructions (the 0x80-byte SPH version 4 of the graphics stages included), +0x40 that rounded up to
0x100, +0x44 the code area's: between the last two lies the shader's c1 constant segment (0x100 bytes in vertex shaders, none in pixel shaders), as NVN's
+0x700 / +0x704 delimit it."""
import struct

CTL_MAGIC, CTL_VERSION = 0x98761234, 0xc9


def is_nvn2(ctl):
    """An NVN2 control section: magic, version 0xc9"""
    return len(ctl) >= 0x48 and struct.unpack_from('<II', ctl) == (CTL_MAGIC, CTL_VERSION)


def code_len(ctl):   # the code area
    return struct.unpack_from('<I', ctl, 0x44)[0]


def inst_len(ctl):   # the instructions (SPH included)
    return struct.unpack_from('<I', ctl, 0x38)[0]


def c1_segment(ctl, code):   # the c1 constant segment at the end of the code area
    a, e = struct.unpack_from('<II', ctl, 0x40)
    return code[a:e] if a <= e <= len(code) else b''


LOCAL_MEMORY = 0x50   # a compute, task or mesh shader's local memory, in bytes a warp of 32 threads (see local_memory)
LMEM_DEFAULT = 0x1000   # the translator's local memory a thread when it is not told (Ryujinx's IGpuAccessor.QueryComputeLocalMemorySize)


def local_memory(ctl):
    """An NVN2 compute, task or mesh shader's local memory (the LDL / STL space the compiler spills registers to), in bytes a thread: control +0x50, which
    holds it for a warp of 32 threads. A graphics stage carries its own in the SPH, which the translator reads; for these three it cannot see it, and gave
    each 4 KiB (LMEM_DEFAULT), so the words past it were read and written outside the array. Ocarina of Time's eleven shaders above 4 KiB: +0x50 / 32 is the
    last word their code addresses, plus one, rounded up to 16 bytes, in every one (compute 63c503a42355558a 4,752 bytes, word 1,187; mesh 976d6a27ba1e8925
    7,680, word 1,917; 1a0ac6f99265b586 7,472, word 1,865; a32c06e84701a32b 9,104, word 2,275). → 0 for a section too short to have it"""
    return struct.unpack_from('<I', ctl, LOCAL_MEMORY)[0] // 32 if len(ctl) >= LOCAL_MEMORY + 4 else 0


EARLY_FRAGMENT_TESTS = 0x5b   # a pixel shader's early fragment tests byte (see early_fragment_tests)


def early_fragment_tests(ctl):
    """An NVN2 pixel shader's early fragment tests flag: control byte +0x5b (NVN1 keeps it at +0x718, which dmsh_build.early_fragment_tests reads). The NVN2 driver
    reads the pixel shader's flags as single bytes at +0x58..+0x62, a getter each (ldr x8, [x0, #8]; ldrb w0, [x8, #0x5b]; ret), at the same slot in the sdk's seven
    vtables, one per control section version, so the byte means the same in every version. Ampere's SPH has no such bit (NVK sends a fragment shader's
    early_fragment_tests as the 3D method SET_API_MANDATED_EARLY_Z). Measurements: docs/reference/shaders.md, Early fragment tests from the control section"""
    return len(ctl) > EARLY_FRAGMENT_TESTS and ctl[EARLY_FRAGMENT_TESTS] != 0
