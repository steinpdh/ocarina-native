#!/usr/bin/env python3
"""kmi.py <modules folder> <out.S>: the running kernel's interface numbers that the NPU switch's module (dm/android/npu/cdsp_on.c) needs, read from the phone's
own modules, written as the module's metadata in assembly (dm/android/npu/cdsp_on_kmi.S, which dm/android/CMakeLists.txt assembles into ocn_cdsp_on.ko).

A module loads only if it carries the running kernel's exact numbers: the vermagic string, the checksum (CRC) of every kernel function it imports and of
struct module's layout (module_layout), the size of struct module with the offsets of its init and exit pointers, and the control-flow integrity form of the
kernel's indirect calls: with kCFI (clang's, in Android's GKI kernels since 6.1) the type hash in the word before init_module and cleanup_module; with the
earlier clang CFI (Android 13's 5.15 kernels, whose modules each have a __cfi_check) a __cfi_check of the module's own at the start of a page, which the kernel
calls for any indirect call into the module, init_module's included (kernel/cfi.c: a module without one is refused at the call). The vendor's
modules on the phone were built against that kernel, so each number is taken as the vote of all of them; any disagreement stops the script.

The modules folder: a copy of the phone's /vendor_dlkm/lib/modules (or /vendor/lib/modules), kept outside this repository. On 2026-12-11/12 the Odin 3's
firmware 1.0.0.187 (61 modules) and the Odin 3 Portal's 1.0.0.256 (293) gave the same numbers (kernel 6.6.87-android15-8); on 2026-12-18 the Odin 2 Portal's
Odin2Portal_V1.0.0.338 (296 modules, kernel 5.15.123-android13-8, clang CFI) gave cdsp_on_kmi_kalama.S.
--check: compare with an existing .S instead of writing it (exit 1 when it differs).
"""
import collections, glob, os, struct, sys

MODNAME = "ocn_cdsp_on"
LICENSE = "Dual MIT/GPL"   # GPL-compatible for the kernel (include/linux/license.h), MIT as this repository
IMPORTS = ["module_layout", "_printk", "of_find_node_opts_by_path", "of_find_property", "of_platform_device_create", "of_device_is_compatible"]


def sections(b):
    shoff = struct.unpack_from("<Q", b, 0x28)[0]
    entsize, num, strndx = struct.unpack_from("<HHH", b, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * entsize) for i in range(num)]   # name, type, flags, addr, offset, size, link, info, align, entsize
    names = [b[hdrs[strndx][4] + h[0]:].split(b"\0", 1)[0].decode() for h in hdrs]
    return hdrs, names


def read(path, votes):
    with open(path, "rb") as f:
        b = f.read()
    if b[:4] != b"\x7fELF":
        return
    hdrs, names = sections(b)
    sec = dict(zip(names, hdrs))
    if "__versions" in sec:   # struct modversion_info: unsigned long crc; char name[56]
        o, n = sec["__versions"][4], sec["__versions"][5]
        for i in range(0, n, 64):
            name = b[o + i + 8:o + i + 64].split(b"\0", 1)[0].decode()
            if name in IMPORTS:
                votes["crc " + name][struct.unpack_from("<Q", b, o + i)[0]] += 1
    if ".modinfo" in sec:
        o, n = sec[".modinfo"][4], sec[".modinfo"][5]
        for kv in b[o:o + n].split(b"\0"):
            if kv.startswith(b"vermagic="):
                votes["vermagic"][kv[9:].decode()] += 1
    if ".symtab" not in sec or ".gnu.linkonce.this_module" not in sec:
        return
    st = sec[".symtab"]; strs = hdrs[st[6]]
    syms = []
    for i in range(0, st[5], 24):
        nm, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", b, st[4] + i)
        syms.append((b[strs[4] + nm:].split(b"\0", 1)[0].decode(), shndx, value))
    votes["this_module size"][sec[".gnu.linkonce.this_module"][5]] += 1
    rela = sec.get(".rela.gnu.linkonce.this_module")
    if rela:
        for i in range(0, rela[5], 24):
            off, info, addend = struct.unpack_from("<QQq", b, rela[4] + i)
            nm = syms[info >> 32][0]
            if nm in ("init_module", "cleanup_module"):
                votes[nm + " offset"][off] += 1
    old_cfi = any(nm == "__cfi_check" for nm, _, _ in syms)
    votes["cfi"]["clang CFI" if old_cfi else "kCFI"] += 1
    for nm, shndx, value in syms:   # the kCFI type hash: the 32-bit word just before the function
        if not old_cfi and nm in ("init_module", "cleanup_module") and 0 < shndx < len(hdrs) and value >= 4 and hdrs[shndx][1] == 1:
            votes[nm + " kcfi"][struct.unpack_from("<I", b, hdrs[shndx][4] + value - 4)[0]] += 1


def numbers(folder):
    votes = collections.defaultdict(collections.Counter)
    files = sorted(glob.glob(os.path.join(folder, "*.ko")))
    for p in files:
        read(p, votes)
    pick = {}
    for k in sorted(votes):
        top = votes[k].most_common()
        print(f"  {k}: " + ", ".join(f"{hex(v) if isinstance(v, int) else v} x{n}" for v, n in top[:3]))
        if len(top) > 1:
            sys.exit(f"stop: the phone's modules disagree on {k}")
        pick[k] = top[0][0]
    need = ["vermagic", "cfi", "this_module size", "init_module offset", "cleanup_module offset"] + ["crc " + s for s in IMPORTS]
    if pick.get("cfi") == "kCFI":
        need += ["init_module kcfi", "cleanup_module kcfi"]
    missing = [k for k in need if k not in pick]
    if missing:
        sys.exit(f"stop: not found in the phone's modules: {missing}")
    return len(files), pick


def assembly(pick):
    if pick["cfi"] == "clang CFI":
        L = [f"// Written by dm/android/tools/kmi.py from the phone's own modules: the kernel's interface numbers for {MODNAME} (cdsp_on.c).",
             f"// Kernel {pick['vermagic'].split()[0]}, clang CFI: the module's own __cfi_check, page-aligned, lets the kernel's checked calls into it through.",
             # BTI landing pads (hint #34, bti c) for the kernel's indirect calls, as the phone's modules have
             ".section .text, \"ax\", @progbits", ".balign 4096", ".global __cfi_check", ".type __cfi_check, %function", "__cfi_check:", "    hint #34", "    ret",
             ".size __cfi_check, . - __cfi_check",
             ".section .init.text, \"ax\", @progbits", ".balign 4", ".global init_module", ".type init_module, %function", "init_module:", "    hint #34", "    b ocn_cdsp_init",
             ".section .exit.text, \"ax\", @progbits", ".balign 4", ".global cleanup_module", ".type cleanup_module, %function", "cleanup_module:", "    hint #34", "    b ocn_cdsp_exit"]
        return tail(pick, L)
    L = [f"// Written by dm/android/tools/kmi.py from the phone's own modules: the Odin 3 kernel's interface numbers for {MODNAME} (cdsp_on.c).",
         f"// Kernel {pick['vermagic'].split()[0]}: firmware 1.0.0.187 (Odin 3) and 1.0.0.256 (Odin 3 Portal) agree.",
         # the hash word, then the entry: a BTI landing pad (hint #34, bti c) for the kernel's indirect call, as the phone's modules have (paciasp, also one)
         ".section .init.text, \"ax\", @progbits", ".balign 4", f".word {pick['init_module kcfi']:#010x}   // kCFI type hash of int (*)(void)",
         ".global init_module", ".type init_module, %function", "init_module:", "    hint #34", "    b ocn_cdsp_init",
         ".section .exit.text, \"ax\", @progbits", ".balign 4", f".word {pick['cleanup_module kcfi']:#010x}   // kCFI type hash of void (*)(void)",
         ".global cleanup_module", ".type cleanup_module, %function", "cleanup_module:", "    hint #34", "    b ocn_cdsp_exit"]
    return tail(pick, L)


def tail(pick, L):
    L += [".section .modinfo, \"a\", @progbits", f".asciz \"name={MODNAME}\"", f".asciz \"vermagic={pick['vermagic']}\"", f".asciz \"license={LICENSE}\"",
         ".section __versions, \"a\", @progbits", ".balign 8"]
    for s in IMPORTS:
        L += [f".quad {pick['crc ' + s]:#010x}", f".asciz \"{s}\"", ".balign 64, 0"]
    size = pick["this_module size"]
    L += [".section .gnu.linkonce.this_module, \"aw\", @progbits", ".balign 64", ".global __this_module", ".type __this_module, %object", "__this_module:",
          "    .space 0x18", f"    .asciz \"{MODNAME}\"",   # struct module: state, list (0x0..0x17), then char name[]
          f"    .org __this_module + {pick['init_module offset']:#x}", "    .quad init_module",
          f"    .org __this_module + {pick['cleanup_module offset']:#x}", "    .quad cleanup_module",
          f"    .org __this_module + {size:#x}", f".size __this_module, {size:#x}",
          # the arm64 module loader wants these sections to exist (it sizes them itself)
          ".section .plt, \"ax\", @progbits", ".space 64", ".section .init.plt, \"ax\", @progbits", ".space 64",
          ".section .text.ftrace_trampoline, \"ax\", @progbits", ".space 64",
          ".section .note.GNU-stack, \"\", @progbits", ""]
    return "\n".join(L)


def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    if len(args) != 2:
        sys.exit(__doc__)
    n, pick = numbers(args[0])
    print(f"modules read: {n}")
    text = assembly(pick)
    if "--check" in sys.argv:
        same = os.path.isfile(args[1]) and open(args[1]).read() == text
        print("same as " + args[1] if same else "differs from " + args[1]); sys.exit(0 if same else 1)
    open(args[1], "w").write(text)
    print(f"wrote {args[1]}")


if __name__ == "__main__":
    main()
