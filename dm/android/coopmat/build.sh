#!/bin/sh
# The driver experiment's shaders (gfx_vk_coopmat.inc) → cm_spv.h: sh build.sh (glslangValidator 14 or later: GL_KHR_cooperative_matrix)
set -e
cd "$(dirname "$0")"
T=$(mktemp -d)
glslangValidator -V --quiet --target-env vulkan1.1 -DSCOPE=gl_ScopeSubgroup -o "$T/cm_subgroup.spv" cm.comp
glslangValidator -V --quiet --target-env vulkan1.1 -DSCOPE=gl_ScopeWorkgroup -o "$T/cm_workgroup.spv" cm.comp
glslangValidator -V --quiet --target-env vulkan1.1 -DFT=float16_t -DK_MAX=64 -o "$T/sc16.spv" sc.comp
glslangValidator -V --quiet --target-env vulkan1.1 -DFT=float -DK_MAX=64 -o "$T/sc32.spv" sc.comp
python3 - "$T" > cm_spv.h <<'PY'
import struct, sys
from pathlib import Path
print('// Made by coopmat/build.sh from cm.comp and sc.comp: do not edit')
for n in ('cm_subgroup', 'cm_workgroup', 'sc16', 'sc32'):
    d = (Path(sys.argv[1]) / f'{n}.spv').read_bytes(); w = struct.unpack(f'<{len(d)//4}I', d)
    print(f'static const uint32_t {n}_spv[] = {{')
    for i in range(0, len(w), 12): print('    ' + ', '.join(f'0x{x:08x}' for x in w[i:i+12]) + ',')
    print('};')
PY
rm -rf "$T"
