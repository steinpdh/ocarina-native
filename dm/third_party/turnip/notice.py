#!/usr/bin/env python3
# The notice that goes with the Turnip driver the APK carries (build.sh): every file the library was built from (ninja's inputs of the library and each object's
# dependencies), sorted by its license, read from its SPDX line or its header; the copyright lines of each group; and each license's text from Mesa's licenses/
# folder or from the file that carries it. A file whose license is not one of those known here stops the build: a new Mesa may bring one that needs a look.
#   notice.py <meson build dir> <mesa source dir> <what the source is> <patches dir>   (the notice on stdout)
import os, re, subprocess, sys, collections

B, S, SOURCE, PATCHES = sys.argv[1:5]
LIB = 'src/freedreno/vulkan/libvulkan_freedreno.so'

def inputs():
    ins = subprocess.run(['ninja', '-C', B, '-t', 'inputs', LIB], capture_output=True, text=True, check=True).stdout.split()
    files = set()
    for o in (i for i in ins if i.endswith('.o')):
        for l in subprocess.run(['ninja', '-C', B, '-t', 'deps', o], capture_output=True, text=True, check=True).stdout.splitlines()[1:]:
            l = l.strip()
            if l: files.add(os.path.normpath(os.path.join(B, l)))
    s = os.path.realpath(S); b = os.path.realpath(B)
    return sorted(f for f in map(os.path.realpath, files) if os.path.exists(f) and (f.startswith(s + '/') or f.startswith(b + '/')))

# license groups: (name, Mesa's license file or None, matcher on (path under the source or build dir, the file's head))
def kind(rel, head, built):
    m = re.search(r'SPDX-License-Identifier:\s*([^\n*]+)', head)
    spdx = m.group(1).strip().rstrip('*/').strip() if m else ''
    if spdx in ('MIT', 'MIT OR Apache-2.0', 'Apache-2.0 OR MIT') or 'Permission is hereby granted, free of charge' in head or re.search(r'License:\s*MIT', head): return 'MIT'
    if spdx == 'Apache-2.0' or 'Licensed under the Apache License, Version 2.0' in head: return 'Apache-2.0'
    if spdx.startswith('GPL-2.0') and 'Linux-syscall-note' in spdx: return 'Linux-syscall-note'
    if 'Berkeley SoftFloat' in head: return 'SoftFloat'
    if 'xxHash' in head and 'BSD 2-Clause' in head: return 'xxHash'
    if rel.startswith('src/util/blake3/'): return 'BLAKE3'
    if 'SGI Free Software B License' in head: return 'SGI-B-2.0'
    if 'contains no copyrightable information' in head or 'No copyright claimed' in head: return 'none claimed'
    if built or not (spdx or re.search(r'copyright|licen[cs]e', head, re.I)): return 'MIT'   # generated from Mesa's sources, or Mesa's own without a header (docs/license.rst: MIT)
    return None

groups = collections.defaultdict(list); unknown = []
for f in inputs():
    built = f.startswith(os.path.realpath(B) + '/')
    rel = os.path.relpath(f, os.path.realpath(B if built else S))
    head = open(f, errors='replace').read(8000)
    k = kind(rel, head, built)
    if k is None: unknown.append(rel); continue
    groups[k].append((rel, head))
if unknown:
    sys.exit('notice.py: a license not known here in: ' + ', '.join(unknown[:20]))

def copyrights(items):
    seen = []
    for _, head in items:
        for l in head.splitlines():
            l = re.sub(r'^[\s/*#;!-]+|[\s*/]+$', '', l)
            if re.match(r'(?i)copyright\b|\(c\)|©', l) and not re.search(r'(?i)copyright (notice|holders?|owner)', l) and l not in seen: seen.append(l)
    return seen

def text(p): return open(os.path.join(S, p), errors='replace').read().strip()

def header_text(items, start, stop):   # the license as the file's own header states it
    h = items[0][1]; i = h.find(start); j = h.find(stop, i)
    return '\n'.join(re.sub(r'^\s*\*\s?', '', l) for l in h[i:j].splitlines()).strip()

patches = sorted(p for p in os.listdir(PATCHES) if p.endswith('.patch')) if os.path.isdir(PATCHES) else []
out = [f"""Ocarina Native's Turnip Vulkan driver (libvulkan_freedreno.so)

This driver is Turnip, Mesa's Vulkan driver for Qualcomm Adreno GPUs (https://mesa3d.org), built from {SOURCE}
{('with these changes: ' + ', '.join(patches)) if patches else 'without changes'} (dm/third_party/turnip in Ocarina Native's source). Mesa is the work of many authors; the files it was built from carry the
licenses below, each followed by its text.
"""]
order = [('MIT', 'licenses/MIT'), ('Apache-2.0', 'licenses/Apache-2.0'), ('SoftFloat', None), ('xxHash', None), ('BLAKE3', None), ('SGI-B-2.0', 'licenses/SGI-B-2.0'),
         ('Linux-syscall-note', 'licenses/exceptions/Linux-Syscall-Note'), ('none claimed', None)]
about = {'MIT': 'Most of Mesa, and the Khronos Group\'s Vulkan and SPIR-V headers (offered under Apache-2.0 or MIT; MIT taken here)',
         'Apache-2.0': 'Headers of the Android Open Source Project and of the Khronos Group',
         'SoftFloat': 'Berkeley SoftFloat Release 3e (src/util/softfloat.c), BSD 3-clause',
         'xxHash': 'xxHash (src/util/xxhash.h), BSD 2-clause',
         'BLAKE3': 'BLAKE3 1.8.2 (src/util/blake3), offered under CC0 1.0 or Apache-2.0 (Apache-2.0 taken here; its text is above)',
         'SGI-B-2.0': 'An OpenGL ES header of the Khronos Group under the SGI Free Software License B 2.0',
         'Linux-syscall-note': "The Linux kernel's KGSL interface header (src/freedreno/vulkan/msm_kgsl.h), GPL-2.0 with the Linux syscall note, which "
                               'lets programs use the kernel\'s interface without the GPL covering them',
         'none claimed': 'Kernel interface headers whose authors claim no copyright'}
for k, lf in order:
    items = groups.get(k)
    if not items: continue
    out.append('=' * 60 + f'\n{about[k]}: {len(items)} file{"s" if len(items) > 1 else ""}\n' + '=' * 60)
    cr = copyrights(items) if k not in ('SoftFloat', 'xxHash') else []   # those two: in their header's text below
    if cr: out.append('\n'.join(cr))
    if k == 'SoftFloat': out.append(header_text(items, 'Copyright', '*/'))
    elif k == 'xxHash': out.append(header_text(items, 'Copyright', 'You can contact'))
    elif lf: out.append(text(lf))
print('\n\n'.join(out))
