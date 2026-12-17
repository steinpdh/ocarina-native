"""The launcher's driver package import (dm/android/java/org/nxnative/android/LauncherDriver.java), run on a JVM over the SDK's android.jar stubs: what it takes from an
AdrenoTools package's zip (meta.json and the .so files, by their names alone, within a size limit), the check that the driver is a 64-bit ARM library, and the folder
name a package gets. Synthetic packages only: no phone and no driver."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
import zipfile

from test_android_saves import ANDROID_JAR, JDK

REPO = Path(__file__).resolve().parents[3]

DRIVER = r'''package org.nxnative.android;
import java.io.*;
public class DriverCheck {
    public static void main(String[] a) throws Exception {
        switch (a[0]) {
        case "unzip":
            try (InputStream in = new FileInputStream(a[1])) { System.out.println(LauncherDriver.unzip(in, new File(a[2]), Long.parseLong(a[3]))); }
            catch (IOException e) { System.out.println("error: " + e.getMessage()); }
            break;
        case "elf64": System.out.println(LauncherDriver.elf64(new File(a[1]))); break;
        case "folder": { LauncherDriver.Pkg p = new LauncherDriver.Pkg(); p.vendor = a[1]; p.name = a[2]; System.out.println(LauncherDriver.folder(p)); break; }
        case "read": { LauncherDriver.Pkg p = LauncherDriver.read(new File(a[1])); System.out.println(p == null ? "null" : p.value); break; }
        }
    }
}
'''

# org.json is only a stub in android.jar: for read(), a stand-in that takes a flat object of string values (what an AdrenoTools meta.json holds), ahead of the stubs
JSON = r'''package org.json;
import java.util.*; import java.util.regex.*;
public class JSONObject {
    final Map<String, String> m = new HashMap<>();
    public JSONObject(String s) throws JSONException {
        if (!s.trim().startsWith("{")) throw new JSONException("not an object");
        Matcher k = Pattern.compile("\"([^\"]*)\"\\s*:\\s*(\"([^\"]*)\"|[^,}\\s]+)").matcher(s);
        while (k.find()) m.put(k.group(1), k.group(3) != null ? k.group(3) : k.group(2));
    }
    public String optString(String k, String d) { String v = m.get(k); return v != null ? v : d; }
}
'''


def elf(machine: int, cls: int = 2) -> bytes:   # an ELF header's first 20 bytes: class (2: 64-bit), little-endian, e_type 3 (shared object), e_machine
    return b'\x7fELF' + bytes([cls, 1, 1, 0]) + bytes(8) + struct.pack('<HH', 3, machine) + bytes(44)


@unittest.skipUnless(JDK and ANDROID_JAR, 'needs a JDK (JAVA_HOME, or javac on PATH) and the Android SDK (ANDROID_HOME, or the Mac\'s default)')
class DriverPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert JDK is not None and ANDROID_JAR is not None
        cls.build = Path(tempfile.mkdtemp())
        src = cls.build / 'src'; out = cls.build / 'out'; src.mkdir(); out.mkdir()
        (src / 'DriverCheck.java').write_text(DRIVER)
        (src / 'org/json').mkdir(parents=True); (src / 'org/json/JSONObject.java').write_text(JSON)
        (src / 'org/json/JSONException.java').write_text('package org.json;\npublic class JSONException extends Exception { public JSONException(String s) { super(s); } }\n')
        javas = [str(p) for p in (REPO / 'dm/android/java').rglob('*.java')] + [str(src / 'DriverCheck.java')]
        subprocess.run([JDK[0], '-source', '8', '-target', '8', '-Xlint:none', '-nowarn', '-encoding', 'UTF-8', '-bootclasspath', str(ANDROID_JAR), '-cp', str(ANDROID_JAR),
                        '-d', str(out), *javas], check=True, capture_output=True)
        shim = cls.build / 'json'; shim.mkdir()   # compiled apart from the launcher's classes (they use more of org.json), first on the run's class path
        subprocess.run([JDK[0], '-source', '8', '-target', '8', '-Xlint:none', '-nowarn', '-d', str(shim), str(src / 'org/json/JSONObject.java'), str(src / 'org/json/JSONException.java')],
                       check=True, capture_output=True)
        cls.classes = f'{shim}{os.pathsep}{out}'

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.build)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp)

    def run_java(self, *args) -> 'list[str]':
        assert JDK is not None
        r = subprocess.run([JDK[1], '-cp', f'{self.classes}{os.pathsep}{ANDROID_JAR}', 'org.nxnative.android.DriverCheck', *map(str, args)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.splitlines()

    def zip_of(self, name: str, files: 'dict[str, bytes]') -> Path:
        z = self.tmp / name
        with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as w:
            for n, data in files.items(): w.writestr(n, data)
        return z

    def test_only_meta_and_libraries_by_their_names(self):   # a release's zip: a folder inside, a readme, hidden files; nothing lands outside the folder it unpacks to
        z = self.zip_of('turnip.zip', {'Turnip/meta.json': b'{"libraryName": "libvulkan_freedreno.so"}', 'Turnip/libvulkan_freedreno.so': elf(183),
                                       'Turnip/README.md': b'x', 'Turnip/.hidden.so': b'x', '__MACOSX/Turnip/._meta.json': b'x', '../../outside.so': elf(183), 'Turnip/sub/': b''})
        out = self.tmp / 'pkg'; out.mkdir()
        self.assertEqual(self.run_java('unzip', z, out, 1 << 20), ['3'])
        self.assertEqual(sorted(p.name for p in out.iterdir()), ['libvulkan_freedreno.so', 'meta.json', 'outside.so'])
        self.assertFalse((self.tmp / 'outside.so').exists())

    def test_two_files_of_one_name_and_the_size_limit(self):
        z = self.zip_of('two.zip', {'a/meta.json': b'{}', 'b/meta.json': b'{}'})
        out = self.tmp / 'two'; out.mkdir()
        self.assertEqual(self.run_java('unzip', z, out, 1 << 20), ['error: The zip holds two files named meta.json.'])
        z = self.zip_of('big.zip', {'meta.json': b'{}', 'vulkan.big.so': b'\0' * 200_000})
        out = self.tmp / 'big'; out.mkdir()
        self.assertTrue(self.run_java('unzip', z, out, 100_000)[0].startswith('error: The package is larger than'))

    def test_only_a_64_bit_arm_library_is_a_driver(self):
        for name, data, ok in [('arm64.so', elf(183), True), ('x86_64.so', elf(62), False), ('arm32.so', elf(40, 1), False), ('text.so', b'not an ELF file at all', False), ('short.so', b'\x7fELF', False)]:
            with self.subTest(name):
                (self.tmp / name).write_bytes(data)
                self.assertEqual(self.run_java('elf64', self.tmp / name), ['true' if ok else 'false'])

    def test_folder_names(self):   # the package's folder under drivers/: vendor and name, what a path can hold, no leading dot
        self.assertEqual(self.run_java('folder', 'Qualcomm', '891.17'), ['Qualcomm-891.17'])
        self.assertEqual(self.run_java('folder', 'Mesa', 'Turnip Gen8 V41'), ['Mesa-Turnip_Gen8_V41'])
        self.assertEqual(self.run_java('folder', '', '../../x'), ['x'])
        self.assertEqual(self.run_java('folder', '', '...'), ['driver'])
        self.assertEqual(len(self.run_java('folder', 'V' * 50, 'N' * 50)[0]), 60)

    def test_a_package_being_added_is_read(self):   # add() unzips into drivers/.add and reads it there before the rename: every Add failed while read() refused dot folders
        z = self.zip_of('Turnip_Gen8_V41_patched.zip', {'meta.json': b'{"name": "Turnip Gen8 V41", "vendor": "Mesa", "libraryName": "libvulkan_freedreno.so"}',
                                                        'libvulkan_freedreno.so': elf(183)})
        add = self.tmp / 'drivers' / '.add'; add.mkdir(parents=True)
        self.assertEqual(self.run_java('unzip', z, add, 1 << 20), ['2'])
        self.assertEqual(self.run_java('read', add), ['drivers/.add/libvulkan_freedreno.so'])
        (add / 'libvulkan_freedreno.so').unlink()   # meta.json naming a library the folder lacks
        self.assertEqual(self.run_java('read', add), ['null'])


if __name__ == '__main__':
    unittest.main()
