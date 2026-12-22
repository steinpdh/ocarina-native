"""The NPU switch's kernel module and root script (dm/android/npu; NpuSwitch.java): the module built as dm/android/CMakeLists.txt builds it carries the Odin 3
kernel's numbers from cdsp_on_kmi.S where the kernel looks for them, kmi.py writes that file again from the phone's own modules (DM_KMI_DIR: a copy of the
phone's /vendor_dlkm/lib/modules, kept outside the repository), and the script ends as the launcher waits for it."""
import os, re, shutil, struct, subprocess, sys, tempfile, unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
NPU = REPO / 'dm/android/npu'
sys.path.insert(0, str(REPO / 'dm/android/tools'))
import kmi   # noqa: E402

SDK = Path(os.environ.get('ANDROID_HOME') or Path.home() / 'Library/Android/sdk')
NDK_BIN = next(iter(sorted(SDK.glob('ndk/*/toolchains/llvm/prebuilt/*/bin'), reverse=True)), None)
CFLAGS = ['-O2', '-ffreestanding', '-fno-builtin', '-fno-stack-protector', '-mgeneral-regs-only', '-fno-pic', '-fno-asynchronous-unwind-tables', '-fno-ident']


def kmi_numbers():   # what cdsp_on_kmi.S says
    s = (NPU / 'cdsp_on_kmi.S').read_text()
    words = re.findall(r'\.word (0x[0-9a-f]+)', s)
    return {'init kcfi': int(words[0], 16), 'exit kcfi': int(words[1], 16), 'vermagic': re.search(r'vermagic=([^"]+)"', s).group(1),
            'crcs': {n: int(c, 16) for c, n in re.findall(r'\.quad (0x[0-9a-f]+)\n\.asciz "([^"]+)"', s)},
            'init at': int(re.search(r'\+ (0x[0-9a-f]+)\n    \.quad init_module', s).group(1), 16),
            'exit at': int(re.search(r'\+ (0x[0-9a-f]+)\n    \.quad cleanup_module', s).group(1), 16),
            'size': int(re.search(r'\.size __this_module, (0x[0-9a-f]+)', s).group(1), 16)}


class Module(unittest.TestCase):
    def test_cmake_builds_it_with_these_flags(self):   # the test below builds what CMake builds
        cm = (REPO / 'dm/android/CMakeLists.txt').read_text()
        for f in CFLAGS + ['--target=aarch64-linux-gnu', 'cdsp_on.c', 'cdsp_on_kmi.S', 'ld.lld -r -o ocn_cdsp_on.ko', 'add_custom_target(ocn_cdsp_on ']:
            self.assertIn(f, cm)

    @unittest.skipUnless(NDK_BIN and (NDK_BIN / 'clang').exists(), "needs the Android NDK's clang (ANDROID_HOME, or the Mac's default)")
    def test_the_module_carries_the_kernels_numbers(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            subprocess.run([NDK_BIN / 'clang', '--target=aarch64-linux-gnu', *CFLAGS, '-c', NPU / 'cdsp_on.c', '-o', t / 'c.o'], check=True)
            subprocess.run([NDK_BIN / 'clang', '--target=aarch64-linux-gnu', '-c', NPU / 'cdsp_on_kmi.S', '-o', t / 'k.o'], check=True)
            subprocess.run([NDK_BIN / 'ld.lld', '-r', '-o', t / 'm.ko', t / 'c.o', t / 'k.o'], check=True)
            b = (t / 'm.ko').read_bytes()
        self.assertEqual(b[:4], b'\x7fELF'); self.assertEqual(struct.unpack_from('<HH', b, 16), (1, 183))   # relocatable, AArch64
        hdrs, names = kmi.sections(b); sec = dict(zip(names, hdrs)); want = kmi_numbers()
        info = b[sec['.modinfo'][4]:sec['.modinfo'][4] + sec['.modinfo'][5]].split(b'\0')
        self.assertIn(b'name=ocn_cdsp_on', info); self.assertIn(b'license=Dual MIT/GPL', info); self.assertIn(b'vermagic=' + want['vermagic'].encode(), info)
        self.assertEqual(set(want['crcs']), set(kmi.IMPORTS))
        votes = __import__('collections').defaultdict(__import__('collections').Counter)
        p = Path(tempfile.mkstemp(suffix='.ko')[1])
        try: p.write_bytes(b); kmi.read(str(p), votes)   # the module read as kmi.py reads the phone's: the same numbers come back out
        finally: p.unlink()
        got = {k: v.most_common(1)[0][0] for k, v in votes.items()}
        self.assertEqual(got['vermagic'], want['vermagic']); self.assertEqual(got['this_module size'], want['size'])
        self.assertEqual((got['init_module offset'], got['cleanup_module offset']), (want['init at'], want['exit at']))
        self.assertEqual((got['init_module kcfi'], got['cleanup_module kcfi']), (want['init kcfi'], want['exit kcfi']))
        for s in kmi.IMPORTS: self.assertEqual(got['crc ' + s], want['crcs'][s], s)
        st = sec['.init.text']   # the hash word, then bti c: the kernel calls init_module indirectly (kCFI, BTI)
        self.assertEqual(struct.unpack_from('<II', b, st[4]), (want['init kcfi'], 0xd503245f))
        for s in ('.plt', '.init.plt', '.text.ftrace_trampoline'): self.assertIn(s, sec)   # the arm64 module loader wants them

    @unittest.skipUnless(os.environ.get('DM_KMI_DIR'), "needs DM_KMI_DIR, a copy of the phone's own modules (outside the repository)")
    def test_kmi_writes_the_same_file_from_the_phones_modules(self):
        r = subprocess.run([sys.executable, REPO / 'dm/android/tools/kmi.py', os.environ['DM_KMI_DIR'], NPU / 'cdsp_on_kmi.S', '--check'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class KalamaModule(unittest.TestCase):   # the Odin 2 Portal's build: its 5.15 kernel checks indirect calls into a module with the module's own __cfi_check
    def test_cmake_builds_it(self):
        cm = (REPO / 'dm/android/CMakeLists.txt').read_text()
        for f in ['cdsp_on_kmi_kalama.S', '-DCOMPAT=\\"qcom,kalama-cdsp-pas\\"', 'ld.lld -r -o ocn_cdsp_on_kalama.ko', 'add_custom_target(ocn_cdsp_on_kalama ']:
            self.assertIn(f, cm)

    @unittest.skipUnless(NDK_BIN and (NDK_BIN / 'clang').exists(), "needs the Android NDK's clang (ANDROID_HOME, or the Mac's default)")
    def test_its_cfi_check_starts_a_page_and_its_numbers_are_the_kernels(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            subprocess.run([NDK_BIN / 'clang', '--target=aarch64-linux-gnu', *CFLAGS, '-DCOMPAT="qcom,kalama-cdsp-pas"', '-c', NPU / 'cdsp_on.c', '-o', t / 'c.o'], check=True)
            subprocess.run([NDK_BIN / 'clang', '--target=aarch64-linux-gnu', '-c', NPU / 'cdsp_on_kmi_kalama.S', '-o', t / 'k.o'], check=True)
            subprocess.run([NDK_BIN / 'ld.lld', '-r', '-o', t / 'm.ko', t / 'c.o', t / 'k.o'], check=True)
            b = (t / 'm.ko').read_bytes()
        hdrs, names = kmi.sections(b); sec = dict(zip(names, hdrs))
        self.assertEqual(sec['.text'][8], 4096)   # the section on a page, so the kernel finds the check at the start of one
        st = sec['.symtab']; strs = hdrs[st[6]]; syms = {}
        for i in range(0, st[5], 24):
            nm, info, other, shndx, value, size = struct.unpack_from('<IBBHQQ', b, st[4] + i)
            syms[b[strs[4] + nm:].split(b'\0', 1)[0].decode()] = (shndx, value)
        shndx, value = syms['__cfi_check']
        self.assertEqual(names[shndx], '.text'); self.assertEqual(value % 4096, 0)
        self.assertEqual(b[hdrs[shndx][4] + value:hdrs[shndx][4] + value + 8], bytes.fromhex('5f2403d5c0035fd6'))   # bti c; ret: lets every checked call through
        self.assertIn(b'qcom,kalama-cdsp-pas', b); self.assertNotIn(b'qcom,sun-cdsp-pas', b)
        s = (NPU / 'cdsp_on_kmi_kalama.S').read_text()
        self.assertIn('vermagic=5.15.123-g94ea6c79c823 SMP preempt mod_unload modversions aarch64', s)
        self.assertNotIn('kCFI type hash', s)


class Script(unittest.TestCase):
    def test_script_is_shell_and_ends_as_the_launcher_waits(self):
        s = (NPU / 'npu_on.sh').read_text()
        if shutil.which('sh'): subprocess.run(['sh', '-n', NPU / 'npu_on.sh'], check=True)
        self.assertRegex(s, r'''trap '(dl_back; )?echo "== end"' EXIT'''); self.assertIn('echo "== on"', s)
        self.assertLess(s.index('trap'), s.index('exit 1'))   # every way out says == end
        j = (REPO / 'dm/android/java/org/nxnative/android/NpuSwitch.java').read_text()
        for name in re.findall(r'"(ocn_cdsp_on\.ko|npu_on\.sh|npu_on\.log)"', j): self.assertIn(name, s + 'npu_on.sh')
        self.assertIn('"ocn_cdsp_on_kalama.ko"', j); self.assertIn('"npu_on_kalama.sh"', j)   # the 8 Gen 2's, copied under the names above
        self.assertIn('"== end"', j); self.assertIn('"\\n== on"', j)
        for stop in re.findall(r'echo "stop: ([^"]+)"', s): self.assertTrue(stop)   # the launcher shows a stop line's words

    def test_the_8_gen_2s_script_is_its_own(self):   # and the Odin 3's knows nothing of it
        s = (NPU / 'npu_on.sh').read_text(); k = (NPU / 'npu_on_kalama.sh').read_text()
        for w in ('kalama', 'adsprpc-smd', 'download_mode'): self.assertNotIn(w, s); self.assertIn(w, k)
        if shutil.which('sh'): subprocess.run(['sh', '-n', NPU / 'npu_on_kalama.sh'], check=True)
        self.assertIn("""trap 'dl_back; echo "== end"' EXIT""", k); self.assertIn('echo "== on"', k); self.assertIn('[ -f "$D/ocn_cdsp_on.ko" ]', k)

    def test_the_apk_carries_them(self):
        b = (REPO / 'dm/android/tools/build_apk.py').read_text()
        self.assertIn("'assets/npu/' + os.path.basename(m)", b); self.assertIn("'assets/npu/' + sh", b)   # each module with its own script
        p = (REPO / 'scripts/build_android_from_nsp.py').read_text()
        self.assertEqual(p.count('*npu_module('), 1)   # the app (make_apk)


if __name__ == '__main__':
    unittest.main()
