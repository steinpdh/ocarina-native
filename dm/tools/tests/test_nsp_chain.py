"""The chain version header (dm/gfx/nvn/dmsh_chain.h, one version for every game) is current: a chain change committed without dmsh_chain.py --header fails here
(AGENTS.md). And the row the packing step's error names when a split table differs from the profile's (scripts/build_ipa_from_nsp.py table_difference). No game files
needed."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / 'scripts/build_ipa_from_nsp.py'
spec = importlib.util.spec_from_file_location('build_ipa_from_nsp', SCRIPT)
nsp = importlib.util.module_from_spec(spec); spec.loader.exec_module(nsp)


class Header(unittest.TestCase):
    def test_committed_current(self):   # a chain change committed without dmsh_chain.py --header
        env = {k: v for k, v in os.environ.items() if k != 'DM_GAME'}   # the version needs no game
        r = subprocess.run([sys.executable, str(REPO / 'dm/gfx/tools/dmsh_chain.py')], env=env, capture_output=True, text=True, check=True)
        m = re.search(r'#define DMSH_CHAIN "(.*)"', (REPO / 'dm/gfx/nvn/dmsh_chain.h').read_text())
        self.assertEqual(m and m.group(1), r.stdout.split()[-1], 'dm/gfx/nvn/dmsh_chain.h is stale: run dm/gfx/tools/dmsh_chain.py --header and commit it')


class TableDifference(unittest.TestCase):   # the row the build error names when a split table differs from the profile's (GitHub issue #1263)
    HEAD = b'# header\n'

    def test_changed_row(self):
        got = nsp.table_difference('shader_map.tsv', self.HEAD + b'a\nvs\t1\n', b'# another header\na\nms\t0\n')
        self.assertEqual(got, 'shader_map.tsv: 1 row(s) only in the profile, 1 only in the split\n  profile: vs\t1\n  split:   ms\t0')

    def test_inserted_row_is_the_only_one_named(self):
        got = nsp.table_difference('t.tsv', self.HEAD + b'a\nb\nc\n', self.HEAD + b'new\na\nb\nc\n')
        self.assertEqual(got, 't.tsv: 0 row(s) only in the profile, 1 only in the split\n  split:   new')

    def test_repeated_row_counts(self):
        self.assertIn('1 row(s) only in the profile', nsp.table_difference('t.tsv', b'a\na\n', b'a\n'))

    def test_order_only(self):
        self.assertEqual(nsp.table_difference('t.tsv', b'a\nb\n', b'b\na\n'), 't.tsv: the same rows in another order')


if __name__ == '__main__':
    unittest.main()
