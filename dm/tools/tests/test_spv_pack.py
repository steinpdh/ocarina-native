"""The translated shaders as one file: dm/android/tools/phone_pack.py pack_spv_store (the phone's Prepare and the Mac pack both use it) writes the spv folder as
spv.pack, and dm/android/spv_pack.h (the host's reader, built here with the Mac's C compiler) finds and reads every file of it as the folder held it, refuses what is
not a pack, and the writer keeps a pack whose folder has not changed. No phone or game files needed."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('phone_pack', REPO / 'dm/android/tools/phone_pack.py')
assert spec and spec.loader
pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)

# reads the pack argv[1]: each name given after it is printed with its length and the bytes' FNV-1a hash, or "none"; "open <result>: <why>" first
READER = r'''
#include "spv_pack.h"
int main(int argc, char **argv) {
    spk k; char why[120] = ""; int r = spk_open(&k, argv[1], why, sizeof why);
    printf("open %d: %s\n", r, why); if (r <= 0) return 0;
    for (int i = 2; i < argc; i++) {
        const spk_ent *e = spk_find(&k, argv[i]); size_t n = 0; char *b = e ? spk_read(&k, e, &n) : NULL;
        if (!b) { printf("%s none\n", argv[i]); continue; }
        uint64_t h = 1469598103934665603ull; for (size_t j = 0; j < n; j++) h = (h ^ (uint8_t)b[j]) * 1099511628211ull;
        printf("%s %zu %016llx %d\n", argv[i], n, (unsigned long long)h, b[n] == 0); free(b);
    }
    return 0;
}
'''


def fnv(b):
    h = 1469598103934665603
    for c in b: h = ((h ^ c) * 1099511628211) & (1 << 64) - 1
    return f'{h:016x}'


@unittest.skipUnless(shutil.which('cc'), 'no C compiler')
class SpvPack(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp)
        src = self.tmp / 'reader.c'; src.write_text(READER)
        self.exe = self.tmp / 'reader'
        subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-I', str(REPO / 'dm/android'), str(src), '-o', str(self.exe)], check=True)
        self.spv = self.tmp / 'spv'; self.spv.mkdir()
        self.files = {}
        for i in range(300):   # names as the translator's: a key and the suffixes, of every size (an empty file and ones that need padding too)
            for suf in ('.spv', '.z.spv', '.res.json', '.pvs.z.spv') if i % 7 == 0 else ('.spv', '.res.json'):
                name = f'{i * 0x9e3779b97f4a7c15 & (1 << 64) - 1:016x}{suf}'
                data = os.urandom((i * 37 + len(suf)) % 3000) if suf != '.res.json' else b'{"stage": "vs", "n": %d}' % i
                (self.spv / name).write_bytes(data); self.files[name] = data
        (self.spv / '.nxnative_manifest').write_text('not a shader\n')

    def read(self, pack, *names):
        out = subprocess.run([str(self.exe), str(pack), *names], capture_output=True, text=True, check=True).stdout.splitlines()
        return out[0], out[1:]

    def test_every_file_reads_back(self):
        pack = pp.pack_spv_store(self.spv, self.tmp / 'spv.pack')
        head, rows = self.read(pack, *sorted(self.files), '.nxnative_manifest', 'ffffffffffffffff.zz.spv', 'x' * 40)
        self.assertEqual(head, 'open 1: ')
        want = [f'{n} {len(d)} {fnv(d)} 1' for n, d in sorted(self.files.items())] + ['.nxnative_manifest none', 'ffffffffffffffff.zz.spv none', 'x' * 40 + ' none']
        self.assertEqual(rows, want)

    def test_kept_while_the_folder_is_the_same(self):
        pack = pp.pack_spv_store(self.spv, self.tmp / 'spv.pack'); t = pack.stat().st_mtime_ns
        self.assertEqual(pp.pack_spv_store(self.spv, pack).stat().st_mtime_ns, t)
        first = next(iter(sorted(self.files))); (self.spv / first).write_bytes(b'changed!'); os.utime(self.spv / first, ns=(1, 1))
        with open(pack, 'rb') as f: old = f.read(pp.SPK_HEAD)
        pp.pack_spv_store(self.spv, pack)
        with open(pack, 'rb') as f: self.assertNotEqual(f.read(pp.SPK_HEAD), old)   # the install's same-file check reads the first MiB
        self.assertEqual(self.read(pack, first)[1], [f'{first} 8 {fnv(b"changed!")} 1'])

    def test_steady_writes_make_the_same_pack(self):   # OCN_STEADY_WRITES=1 (a Snapdragon 8 Gen 2's Prepare): it waits for the storage in between, and nothing else changes
        import unittest.mock as mock
        plain = pp.pack_spv_store(self.spv, self.tmp / 'plain.pack').read_bytes()
        game, work = self.tmp / 'game', self.tmp / 'work'; game.mkdir(); work.mkdir()
        with mock.patch.object(pp, 'STEADY', 10000), mock.patch.object(pp.os, 'fsync', wraps=os.fsync) as one, mock.patch.object(pp.os, 'sync') as every:
            pp.pack_spv_store(self.spv, game / pp.SPV_PACK); pp.seed_spv(game, work, print)
            self.assertEqual((one.call_count, every.call_count), (0, 0))   # not asked for: as ever
            (game / pp.SPV_PACK).unlink(); shutil.rmtree(work / 'spv')
            with mock.patch.dict(os.environ, OCN_STEADY_WRITES='1'):
                self.assertEqual(pp.pack_spv_store(self.spv, game / pp.SPV_PACK).read_bytes(), plain)
                self.assertGreater(one.call_count, 10)
                self.assertEqual(pp.seed_spv(game, work, print), len(self.files)); self.assertGreater(every.call_count, 10)
        self.assertEqual({f.name: f.read_bytes() for f in (work / 'spv').iterdir()}, self.files)

    def test_not_a_pack(self):
        self.assertEqual(self.read(self.tmp / 'missing.pack')[0], 'open 0: ')
        bad = self.tmp / 'bad.pack'; bad.write_bytes(b'PK\x03\x04' + bytes(100))
        self.assertTrue(self.read(bad)[0].startswith('open -1: not a shader pack'))
        pack = pp.pack_spv_store(self.spv, self.tmp / 'spv.pack'); cut = self.tmp / 'cut.pack'; cut.write_bytes(pack.read_bytes()[:-100])
        self.assertTrue(self.read(cut)[0].startswith('open -1: cut short'))

    def test_npu_parts_stay_out_of_the_pack(self):   # spv_android.py cuts them into the folder; they reach the phone in spv.over (one's name is 33 bytes)
        k = next(iter(sorted(self.files)))[:16]
        for suf in ('.npu_in.spv', '.npu_mid.spv', '.npu_mid.qcom.spv', '.npu_out.spv', '.npu.json'): (self.spv / f'{k}{suf}').write_bytes(b'part')
        pack = pp.pack_spv_store(self.spv, self.tmp / 'spv.pack')
        self.assertEqual(self.read(pack, f'{k}.npu_in.spv', f'{k}.npu.json')[1], [f'{k}.npu_in.spv none', f'{k}.npu.json none'])
        self.assertEqual(self.read(pack, f'{k}.spv')[1], [f'{k}.spv {len(self.files[k + ".spv"])} {fnv(self.files[k + ".spv"])} 1'])
        self.assertFalse(pp.npu_part(f'{k}.spv') or pp.npu_part(f'{k}.qcom.spv') or pp.npu_part(f'{k}.res.json'))

    def test_refuses_what_it_cannot_name(self):
        (self.spv / ('a' * 32 + '.spv')).write_bytes(b'x')
        with self.assertRaises(pp.Error): pp.pack_spv_store(self.spv, self.tmp / 'spv.pack')


if __name__ == '__main__':
    unittest.main()
