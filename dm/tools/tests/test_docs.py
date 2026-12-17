"""The repository's own Markdown stays navigable: every relative link and #anchor resolves (GitHub's heading anchors), and AGENTS.md stays short.
Third-party trees are left out. No game files needed."""
from pathlib import Path
import re
import subprocess
import unicodedata
import unittest
from urllib.parse import unquote

REPO = Path(__file__).resolve().parents[3]
SKIP = ('third_party', 'node_modules')
AGENTS_WORDS = 1500


def slug(h):   # GitHub's heading anchor: lower case, punctuation dropped except - and _, spaces to -
    h = re.sub(r'<[^>]+>', '', h).strip().lower()
    h = ''.join(c for c in h if c in ' -_' or unicodedata.category(c)[0] in 'LN')
    return h.replace(' ', '-')


def md_files():
    try:
        out = subprocess.run(['git', 'ls-files', '-co', '--exclude-standard', '*.md'], cwd=REPO, capture_output=True, text=True, check=True).stdout.split('\n')
        files = [REPO / p for p in out if p]
    except (OSError, subprocess.CalledProcessError):
        files = [p for p in REPO.rglob('*.md') if '.git' not in p.relative_to(REPO).parts]
    return sorted(p for p in files if p.is_file() and not any(s in p.relative_to(REPO).parts for s in SKIP))


ANCHORS = {}


def anchors(path):   # the anchors GitHub gives the headings of a Markdown file (repeated headings get -1, -2, …)
    if path not in ANCHORS:
        seen, out, fence = {}, set(), False
        for line in path.read_text(errors='replace').split('\n'):
            if line.startswith('```'): fence = not fence
            if fence: continue
            m = re.match(r'#{1,6}\s+(.*?)\s*#*$', line)
            if not m: continue
            s = slug(m.group(1)); n = seen.get(s, 0); seen[s] = n + 1
            out.add(s if n == 0 else f'{s}-{n}')
        ANCHORS[path] = out
    return ANCHORS[path]


def links(path):   # (line number, target) of every inline link outside code
    text = re.sub(r'```.*?```', lambda m: '\n' * m.group(0).count('\n'), path.read_text(errors='replace'), flags=re.S)
    for n, line in enumerate(text.split('\n'), 1):
        line = re.sub(r'`[^`]*`', '', line)
        for m in re.finditer(r'\]\(([^)\s]+)(?:\s+"[^"]*")?\)', line):
            yield n, m.group(1).strip('<>')


class Links(unittest.TestCase):
    def test_relative_links_and_anchors_resolve(self):
        bad = []
        for p in md_files():
            for n, t in links(p):
                if re.match(r'[a-z][a-z0-9+.-]*:', t, re.I): continue   # http:, https:, mailto:
                file, _, anchor = t.partition('#')
                dest = (p.parent / unquote(file)).resolve() if file else p
                where = f'{p.relative_to(REPO)}:{n}: {t}'
                if not dest.exists(): bad.append(f'{where} (no such file)'); continue
                if anchor and dest.suffix == '.md' and unquote(anchor).lower() not in anchors(dest): bad.append(f'{where} (no such heading)')
        self.assertEqual(bad, [], '\n'.join(bad))


class Length(unittest.TestCase):
    def test_agents_stays_short(self):
        self.assertLessEqual(len((REPO / 'AGENTS.md').read_text().split()), AGENTS_WORDS, 'AGENTS.md: keep it to the rules; how to build and test is in CONTRIBUTING.md')


if __name__ == '__main__':
    unittest.main()
