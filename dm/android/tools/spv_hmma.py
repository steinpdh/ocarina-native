"""The upscaler networks' HMMA helper lowered at its call sites (BananaNative's hmma_lds, vendored in bn_spv.py), written as an overlay of rewritten modules beside a
build's translated shaders: <out>/<key>.spv for every compute module of <spv dir> that has the translator's dmsh_hmma16816_f16 helper. The host reads them in place of the
pack's entries (gfx_vk_draw.inc over_init: <DM_SPV_DIR>.over on the phone), so the pass reaches the phone without the shader pack being written and copied again.

The helper emulates the Switch 2's tensor instruction (HMMA.16816, f16) one word at a time through a scratch array: per call 8 stores, 64 single-word loads with their
half-to-float conversions and 64 FMAs. Ocarina of Time's upscaler networks call it 176-192 times a thread, and fa3033d05c0a41d6 took 25.6 ms of a 60 ms frame on the Odin 3's
Adreno 830 with Qualcomm's driver. hmma_lds gathers each warp's tiles as uvec4 rows through workgroup memory, converts them once and reuses up to HMMA_KEEP tiles between calls;
the arithmetic is the translator's, so the result is the same bits (BananaNative: Ocarina of Time's 7c511cc23ff85d14 57.2 -> 6.1 ms on Qualcomm's driver, 7.2 on Turnip).
Each module also gets a form for Qualcomm's own driver, <key>.qcom.spv, whose rows of A come from the lane's quad by quad broadcasts (hmma_lds quad): faster there
(fa3033d05c0a41d6 5.76 -> 5.05 ms) and slower on Turnip (13.7 -> 24.4 ms), so the host reads it in place of <key>.spv on Qualcomm's driver only (gfx_vk_draw.inc spv_file).

    python3 dm/android/tools/spv_hmma.py <spv dir> <out dir> [--spirv-val <path>]   (default: $SPIRV_VAL, spirv-val on PATH or the NDK's)
Each rewritten module (both forms) must pass spirv-val (Vulkan 1.1, or 1.2 from SPIR-V 1.4); one that does not is left out of the overlay and named. Exit 1 when any failed."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bn_spv  # noqa: E402
import spirv_lib  # noqa: E402

NAME = b'dmsh_hmma16816_f16'
MARK = 'dm_hmma_lds'   # an OpSourceExtension the rewritten module carries: spv_shlds.h leaves its shuffles to the driver (on Turnip they spill between the tensor work)


def rewrite(data, quad=False):   # → (the rewritten module, calls lowered), or (None, 0) when the module has no helper of the translator's shape; quad: the form for Qualcomm's driver
    if NAME not in data: return None, 0
    m = bn_spv.Module(data)
    n = bn_spv.hmma_lds(m, quad=quad)
    if not n: return None, 0
    words = bn_spv.lit_string(MARK)   # in the debug section: before the first OpSource / OpName / OpString, else before the annotations
    at = next(k for k, x in enumerate(m.ins) if x[0] & 0xffff in (3, 5, 6, 7, 71, 72) or 19 <= x[0] & 0xffff <= 52)
    m.ins.insert(at, [(1 + len(words)) << 16 | 4, *words]); m.index()
    return m.data(), n


def valid(val, data, tmp):   # val: spirv-val's path, or spirv_lib.IN_PROCESS (spv_android.spirv_val)
    env = 'vulkan1.2' if int.from_bytes(data[4:8], 'little') >= 0x10400 else 'vulkan1.1'
    if val == spirv_lib.IN_PROCESS: ok, err = spirv_lib.val(env, data); return ok, err.strip()[:300]
    p = Path(tmp) / 'm.spv'; p.write_bytes(data)
    r = subprocess.run([val, '--target-env', env, str(p)], capture_output=True, text=True)
    return r.returncode == 0, r.stderr.strip()[:300]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('spv'); ap.add_argument('out'); ap.add_argument('--spirv-val')
    a = ap.parse_args(argv)
    if not a.spirv_val: import spv_android; a.spirv_val = spv_android.spirv_val()   # $SPIRV_VAL, PATH or the NDK's (imported here: spv_android.py imports this module)
    if not a.spirv_val: sys.exit('spirv-val not found: give --spirv-val')
    src, out = Path(a.spv), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = calls = bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for p in sorted(src.glob('*.spv')):
            if len(p.stem) != 16: continue   # the translated modules (<key>.spv), not the variants (.tf, .z ...)
            data = p.read_bytes()
            for name, quad in ((p.name, False), (f'{p.stem}.qcom.spv', True)):
                new, n = rewrite(data, quad)
                if not new: break
                ok, err = valid(a.spirv_val, new, tmp)
                if not ok: bad += 1; print(f'{name}: spirv-val failed, left out: {err}'); continue
                (out / name).write_bytes(new); done += 1; calls += n
    print(f'{done} modules rewritten ({calls} HMMA calls lowered) into {out}; {bad} failed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
