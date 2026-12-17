"""The rewriter's per-build patch files (dm/tools/sdk_patches.py, dm/games/<id>/patches.py, loaded by dm/tools/patch_nso.py): no build ID is claimed twice, every entry has
the form patch_nso.py expects, a game's file names only builds of its own profile's non-sdk modules, sdk_patches.py only sdk modules some profile ships; and the NSP script's
rewrite step keys its reuse on the patch files of the game's builds only. No game files needed (temporary files only in a temporary folder)."""
import ast
import glob
import importlib.util
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'dm/tools')); sys.path.insert(0, str(REPO / 'dm/games'))
import game   # noqa: E402
import docs_patches   # noqa: E402

FILES = [REPO / 'dm/tools/sdk_patches.py'] + sorted((REPO / 'dm/games').glob('*/patches.py'))


def load(path, n):
    spec = importlib.util.spec_from_file_location(f'patches_{n}', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


MODS = {p: load(p, n) for n, p in enumerate(FILES)}
HEX = re.compile(r'[0-9a-f]+$')

# Execute the driver's actual file discovery and registry without loading a game image.
source = REPO / 'dm/tools/patch_nso.py'; tree = ast.parse(source.read_text())
start = next(i for i, n in enumerate(tree.body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'SHARED')   # the shared files, then PATCH_FILES
end = next(i for i, n in enumerate(tree.body[start:], start) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'BUILD_ID')
REGISTRY_CODE = compile(ast.Module(body=tree.body[start:end], type_ignores=[]), str(source), 'exec')


def builds_of(g):   # {build ID: module name} of a profile's build rows (a profile or its title ID)
    return {bid: m for row in (game.load(g) if isinstance(g, str) else g).builds().values() for m, bid in row.items() if m != 'display'}


class Registry(unittest.TestCase):
    def test_no_build_claimed_twice(self):
        for kind in ('CUTS', 'OBS', 'FRAME_STEP', 'CAPABILITIES'):
            seen = {}
            for p, m in MODS.items():
                for bid in getattr(m, kind, {}):
                    self.assertNotIn(bid, seen, f'{kind} of {bid} in {seen.get(bid)} and {p}'); seen[bid] = p

    def test_entry_forms(self):
        for p, m in MODS.items():
            for bid, cuts in getattr(m, 'CUTS', {}).items():
                self.assertRegex(bid, r'^[0-9a-f]{32}$')
                for off, ob, nb, why in cuts:
                    self.assertTrue(isinstance(off, int) and HEX.match(ob) and HEX.match(nb) and len(ob) == len(nb) and len(ob) % 8 == 0 and why, f'{p} {bid} {off:#x}')
            for bid, gates in getattr(m, 'OBS', {}).items():
                for off, oid, word, why in gates:
                    self.assertTrue(isinstance(off, int) and isinstance(oid, int) and HEX.match(word) and len(word) == 8 and why, f'{p} {bid} {off:#x}')
            for bid, fn in getattr(m, 'FRAME_STEP', {}).items():
                self.assertTrue(callable(fn), f'{p} {bid}')
            for bid, names in getattr(m, 'CAPABILITIES', {}).items():
                self.assertRegex(bid, r'^[0-9a-f]{32}$')
                self.assertEqual(len(names), len(set(names)))
                for name in names: self.assertRegex(name, r'^[A-Z][A-Z0-9_]*$')
            self.assertFalse({k for k in vars(m) if k.isupper() and k not in ('CUTS', 'OBS', 'FRAME_STEP', 'CAPABILITIES', 'MATCH_CUTS', 'MATCH_FRAME_STEP', 'BINDING')} - set(dir(__import__('nso_asm'))),
                             f'{p}: a table patch_nso.py does not read')
            # every patch file states each patch's binding (docs_patches.py "Binding"), and no goal is tighter than the binding now
            self.assertTrue(getattr(m, 'BINDING', None), f'{p}: no BINDING (dm/tools/docs_patches.py, "Binding")')
            for e in m.BINDING: self.assertIsNone(docs_patches.binding_error(e, own=p.name == 'patches.py'), f'{p}')

    def test_unreviewed_goals_stay_in_a_games_own_build_bound_patches(self):
        e = {'what': 'a cut', 'now': 'build', 'goal': 'unreviewed', 'purpose': 'memory', 'why': 'found at bring-up'}
        self.assertIsNone(docs_patches.binding_error(e, own=True))
        self.assertIsNotNone(docs_patches.binding_error(e))   # sdk_patches.py, host rows, translator rules and switches review theirs
        self.assertIsNotNone(docs_patches.binding_error(dict(e, now='game'), own=True))
        self.assertIsNotNone(docs_patches.binding_error(dict(e, blocked='why'), own=True))
        self.assertEqual(docs_patches.status(e), 'unreviewed')
        reviewed = (dict(e, goal='sdk'), [], {'a', 'b'})
        self.assertLess(docs_patches.payoff(reviewed), docs_patches.payoff((e, [], {'a', 'b', 'c'})))   # after every reviewed gap

    def test_function_match_rules(self):
        from nso_match import validate
        for p, m in MODS.items():
            for module, rules in getattr(m, 'MATCH_CUTS', {}).items():
                if p.name == 'sdk_patches.py':   # SDK-wide: Nintendo's sdk module of any game
                    self.assertEqual(module, 'sdk')
                else:
                    self.assertEqual(p.name, 'patches.py')
                    self.assertIn(module, game.load(p.parent.name).words('modules'))
                    self.assertNotEqual(module, 'sdk', 'SDK fixes belong in sdk_patches.py, for every game')
                self.assertTrue(rules)
                for rule in rules: validate(rule)

    def test_function_matched_frame_steps(self):
        # one frame step per main, in a game's own patches.py; its stub writes only inside the function it was matched by and the other functions it names (docs_patches.frame_step_sites
        # with that base), and writes no site in another function it could not find (ctx.others[label] None)
        from nso_match import validate_stub
        for p, m in MODS.items():
            for module, rules in getattr(m, 'MATCH_FRAME_STEP', {}).items():
                self.assertEqual((p.name, module), ('patches.py', 'main'), f'{p}')
                self.assertTrue(rules); self.assertEqual(len({r['name'] for r in rules}), 1, f'{p}: a main has one frame step')
                for rule in rules:
                    validate_stub(rule)
                    sites, _, in_others, _ = docs_patches.frame_step_sites(rule['stub'], base=0x100000, others=rule.get('others', {}))
                    self.assertTrue(sites, f'{p}: {rule["name"]} writes no site')
                    for off, why in sites: self.assertTrue(0x100000 <= off < 0x100000 + rule['size'], f'{p}: {rule["name"]} site {off:#x} outside its function')
                    for label, got in in_others.items():   # a function named only as a precondition (its fields read) has no site
                        for off, why in got: self.assertTrue(0 <= off < rule['others'][label]['size'], f'{p}: {label} site {off:#x} outside its function')
                    if rule.get('others'):   # none found: the stub leaves those parts out
                        rest, words = [], []   # here() follows what was emitted, for a stub that checks its own layout (Ocarina of Time's unlocked branch)
                        ctx = docs_patches.types.SimpleNamespace(here=lambda: 0x8000000 + 4 * len(words), emit=words.append, site=lambda off, orig: None, put=lambda off, w, why, rest=rest: rest.append(off),
                                                                 state=0x9000000, render_scale=0, base=0x100000, others={label: None for label in rule['others']}, capabilities=set(),
                                                                 counter=lambda reg, off: [words.append(0) for _ in range(5)])   # a gate's words, as docs_patches.frame_step_sites
                        rule['stub'](ctx)
                        self.assertTrue(all(0x100000 <= off < 0x100000 + rule['size'] for off in rest), f'{p}: {rule["name"]} writes outside its function without its others')

    def test_ocarina_movie_player_takes_two_pictures_a_frame(self):
        # its movie player advances at most the pictures a frame its constructor sets (1 for the game's one caller), so a frame of two vsyncs left the picture behind the sound for
        # good. One cut of one word in the constructor: cinc w8, w28, ge (1, or 2 for an argument of 2 or more) → mov w8, #2, into the register both stores take (the limit, and
        # twice it for the queue). Not 3: no value of the constructor's, and the game stopped at the movie's start with it
        m = MODS[REPO / 'dm/games/0400486024DEC000/patches.py']
        rules = m.MATCH_CUTS['main']
        self.assertEqual(len(rules), 3)
        (delta, old, new, why), = rules[0]['cuts']
        self.assertEqual((old, new), ('88b79c1a', '48008052'), why)
        self.assertEqual(int(old[:2], 16) & 31, int(new[:2], 16) & 31, why)   # the same destination register
        self.assertLess(delta, rules[0]['size'])
        self.assertTrue(any(e['what'].startswith('movie pictures a frame') for e in m.BINDING))


    def test_ocarina_movie_update_caps_at_three(self):
        # the update's cap is its one read of the limit (ldr w9, [x0, #0x20]); 3 goes there into the same register, so a frame of three vsyncs can take three pictures while the
        # constructor's limit (2) keeps sizing the pool and the inputs
        m = MODS[REPO / 'dm/games/0400486024DEC000/patches.py']
        rule, = [r for r in m.MATCH_CUTS['main'] if r['name'] == m.movie_cap]
        (delta, old, new, why), = rule['cuts']
        self.assertEqual((old, new), ('092040b9', '69008052'), why)
        self.assertEqual(int(old[:2], 16) & 31, int(new[:2], 16) & 31, why)   # w9 both
        self.assertLess(delta, rule['size'])
        self.assertTrue(any(e['what'].startswith('movie update cap') for e in m.BINDING))


    def test_ocarina_movie_frame_counts_pictures(self):
        # the movie's frame, which its event's timeline (subtitles, voice, logo) follows, gained 1 per frame drawn, half the pictures once the player takes two a frame. Both draws
        # replace ldr w8, [x20, #0x2f8]; add w8, w8, #1 with ldr x8, [x20, #0x10]; ldr w8, [x8, #0xc] (the player's pictures taken), keeping the store after them
        m = MODS[REPO / 'dm/games/0400486024DEC000/patches.py']
        rule, = [r for r in m.MATCH_CUTS['main'] if r['name'] == m.movie_frame]
        self.assertEqual(len(rule['functions']), 2)
        for fn in rule['functions']:
            (delta, old, new, why), = fn['cuts']
            self.assertEqual((old, new), ('88fa42b908050011', '880a40f9080d40b9'), why)
            self.assertLess(delta + 8, fn['size'])
        self.assertTrue(any(e['what'].startswith('movie frame') for e in m.BINDING))

    def test_ocarina_level_stub_takes_a_render_scale(self):
        # Ocarina of Time's level-function stub (dynamic_resolution): with both functions found it is placed at the level function's start, marks the build with a render-scale
        # stub (RENDER_SCALE 1: the launchers offer the slider) and the DYNAMIC_RESOLUTION capability, and its code reads the host's scale (state +0x10) before the climb's own
        # switch (state +0x40), the climb's words kept whole after it; with the update's function not found, nothing is placed and nothing marked
        m = MODS[REPO / 'dm/games/0400486024DEC000/patches.py']
        def run(others):
            words, puts = [], []
            ctx = docs_patches.types.SimpleNamespace(here=lambda: 0x8000000 + 4 * len(words), emit=words.append, site=lambda off, orig: None, put=lambda off, w, why: puts.append((off, why)),
                                                     state=0x9000000, render_scale=0, base=0x100000, others=others, capabilities=set())
            m.dynamic_resolution(ctx); return ctx, words, puts
        ctx, words, puts = run({'dynamic resolution': 0x8065e0, 'dynamic resolution update': 0x805aa0})
        self.assertEqual((ctx.render_scale, ctx.capabilities, [off for off, _ in puts]), (1, {'DYNAMIC_RESOLUTION'}, [0x8065e0]))
        self.assertIn('DM_RENDER_SCALE', puts[0][1])
        self.assertEqual(words[1], 0xb9401211, 'ldr w17,[x16,#0x10]: the render scale is read first')   # words[0] is the ADRP of the state page
        climb = words.index(0xb9404211); self.assertGreater(climb, 1, 'the climb (ldr w17,[x16,#0x40]) comes after the render-scale pick')
        self.assertEqual(words[climb:climb + 4], [0xb9404211, 0x35000071, 0x2a1f03e0, 0xd65f03c0], 'the climb starts as before: off, level 0')
        self.assertEqual(words[-2:], [0x2a0203e0, 0xd65f03c0], 'and ends as before: the current level')
        self.assertEqual(words.count(0xd65f03c0), 7, 'every path returns')   # the nearest level and no levels, then the climb's 5
        ctx, words, puts = run({'dynamic resolution': 0x8065e0, 'dynamic resolution update': None})
        self.assertEqual((ctx.render_scale, ctx.capabilities, words, puts), (0, set(), [], []))

    def test_ocarina_shadow_tier_stub_reads_the_state(self):
        # Ocarina of Time's shadow tier stub (shadow_tier): with the graphics mode setup found, one site at its handheld branch's mov x1, xzr (+0x44), a jump to a stub that
        # loads the tier at state +0x298 into x1, takes a value above 2 (unsigned: a negative too) as 0 and returns to the instruction after the site; the build is marked
        # SHADOW_TIER. Without the function nothing is placed
        import nso_asm
        from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM
        m = MODS[REPO / 'dm/games/0400486024DEC000/patches.py']
        def run(others):
            words, puts, sites = [], [], []
            ctx = docs_patches.types.SimpleNamespace(here=lambda: 0x8000000 + 4 * len(words), emit=words.append, site=lambda off, orig: sites.append((off, orig)),
                                                     put=lambda off, w, why: puts.append((off, w, why)), state=0x9000000, render_scale=0, base=0x100000, others=others, capabilities=set())
            m.shadow_tier(ctx); return ctx, words, puts, sites
        fn = 0xe830d0
        ctx, words, puts, sites = run({'shadow tier': fn})
        self.assertEqual((ctx.capabilities, sites), ({'SHADOW_TIER'}, [(fn + 0x44, 'e1031faa')]))   # mov x1, xzr
        self.assertEqual((words[0], words[-1]), (nso_asm.ADRP(1, 0x8000000, 0x9000000), nso_asm.B(0x8000010, fn + 0x48)), 'the state page in x1; back after the site')
        self.assertEqual([(off, w) for off, w, _ in puts], [(fn + 0x44, [nso_asm.B(fn + 0x44, 0x8000000)])])
        self.assertIn('state +0x298', puts[0][2])
        md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
        self.assertEqual([(i.mnemonic, i.op_str) for i in md.disasm(b''.join(w.to_bytes(4, 'little') for w in words[1:4]), 0)],
                         [('ldr', 'w1, [x1, #0x298]'), ('cmp', 'w1, #2'), ('csel', 'w1, w1, wzr, ls')])
        ctx, words, puts, sites = run({'shadow tier': None})
        self.assertEqual((ctx.capabilities, words, puts, sites), (set(), [], [], []))

    def test_ocarina_view_size_stubs_raise_the_render_scale(self):
        # Ocarina of Time's view-size stubs (render_scale): with the level stub placed and the view-size update found, two sites in that function (its test of the
        # dynamic-resolution status and its scale store), each a jump to a stub that reads the factor at state +0x294 (not the level stub's +0x10) and returns to the
        # instruction after its site; the build is then marked RENDER_SCALE 2 and RENDER_VIEW_SCALE. Without the function, or without the level stub that holds level 0
        # under a factor above 1.0, nothing is placed and the marks stay as they were
        import nso_asm
        m = MODS[REPO / 'dm/games/0400486024DEC000/patches.py']
        def run(others):
            words, puts, sites = [], [], []
            ctx = docs_patches.types.SimpleNamespace(here=lambda: 0x8000000 + 4 * len(words), emit=words.append, site=lambda off, orig: sites.append((off, orig)),
                                                     put=lambda off, w, why: puts.append((off, w, why)), state=0x9000000, render_scale=0, base=0x100000, others=others, capabilities=set())
            m.dynamic_resolution(ctx); n = len(words); k = len(puts)
            m.render_scale(ctx); return ctx, n, words, puts[k:], sites[k:]
        fn = 0x31d3200
        ctx, n, words, puts, sites = run({'dynamic resolution': 0x8065e0, 'dynamic resolution update': 0x805aa0, 'render scale': fn})
        self.assertEqual((ctx.render_scale, ctx.capabilities), (2, {'DYNAMIC_RESOLUTION', 'RENDER_VIEW_SCALE'}))
        self.assertEqual(sites, [(fn + 0xce4, '089c60d3'), (fn + 0xd48, '805e0ebd')])   # ubfx x8,x0,#32,#8; str s0,[x20,#0xe5c]
        at = lambda i: 0x8000000 + 4 * i
        status, store = words[n:n + 25], words[n + 25:]
        self.assertEqual(len(store), 24)
        self.assertEqual([(off, w) for off, w, _ in puts], [(fn + 0xce4, [nso_asm.B(fn + 0xce4, at(n))]), (fn + 0xd48, [nso_asm.B(fn + 0xd48, at(n + 25))])])
        self.assertEqual((status[-1], store[-1]), (nso_asm.B(at(n + 24), fn + 0xce8), nso_asm.B(at(n + 48), fn + 0xd4c)), 'each returns after its site')
        self.assertEqual((status[0], status[4], store[2]), (0xd3609c08, nso_asm.ADRP(16, at(n + 4), 0x9000000), nso_asm.ADRP(16, at(n + 27), 0x9000000)), 'the original ubfx, then the state page in x16')
        self.assertEqual((status.count(0xb9429611), store.count(0xbd42961e), store.count(0xbd0e5e80)), (2, 1, 1), 'the factor at state +0x294; the original store')
        self.assertFalse({0xb9401211, 0xbd40121e} & set(status + store), 'not the level stub\'s +0x10')
        for _, _, why in puts: self.assertIn('state +0x294', why)
        ctx, n, words, puts, sites = run({'dynamic resolution': 0x8065e0, 'dynamic resolution update': 0x805aa0, 'render scale': None})
        self.assertEqual((ctx.render_scale, ctx.capabilities, words[n:], puts), (1, {'DYNAMIC_RESOLUTION'}, [], []))
        ctx, n, words, puts, sites = run({'dynamic resolution': 0x8065e0, 'dynamic resolution update': None, 'render scale': fn})
        self.assertEqual((ctx.render_scale, ctx.capabilities, words, puts), (0, set(), [], []))

    def test_sdk_wide_rules_change_what_their_names_say(self):
        # the rules were taken from registered SDK cuts, and the builds they reproduce exactly have no row any more: each cut replaces the constant its rule names (0x3fe00000, the node
        # area; 0x400000, 0x2000000 and 0x40000000, the alignments of the 4 MB, 32 MB and 1 GB classes; as movz or orr from wzr) with the reviewed one (62 MB; SDK 20's 2 MB) in the same register
        m = MODS[REPO / 'dm/tools/sdk_patches.py']
        words = {m.node_area: ({'08fca752', '09fca752', 'e8230b32', 'e9230b32'}, {'087ca052', '097ca052'}),
                 m.alignment: ({'0808a052', 'e8030a32', '0b40a052', 'eb030732', '0a00a852', 'ea030232'}, {'0804a052', '0b04a052', '0a04a052'})}
        for rule in m.MATCH_CUTS['sdk']:
            old_words, new_words = words[rule['name']]
            for delta, old, new, why in rule['cuts']:
                self.assertIn(old, old_words, why); self.assertIn(new, new_words, why)
                self.assertEqual(int(old[:2], 16) & 31, int(new[:2], 16) & 31, why)

    def test_game_files_name_their_own_builds(self):
        for p, m in MODS.items():
            if p.name != 'patches.py' or not (p.parent / 'game.tsv').is_file(): continue
            own = builds_of(p.parent.name)
            for kind in ('CUTS', 'OBS', 'FRAME_STEP', 'CAPABILITIES'):
                for bid in getattr(m, kind, {}):
                    self.assertIn(bid, own, f'{p}: {kind} of {bid}, which is no build of profile {p.parent.name}')
                    self.assertNotEqual(own[bid], 'sdk', f'{p}: {bid} is an sdk build; its patches go in dm/tools/sdk_patches.py')

    def test_sdk_file_names_sdk_builds(self):
        sdk = {bid for g in game.all_games() for bid, m in builds_of(g).items() if m == 'sdk'}
        m = MODS[REPO / 'dm/tools/sdk_patches.py']
        self.assertFalse(getattr(m, 'OBS', {}) or getattr(m, 'FRAME_STEP', {}))
        for bid in m.CUTS: self.assertIn(bid, sdk, f'sdk_patches.py: {bid} is no sdk build of any profile')


class ExternalRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.tmp)
        self.tools = self.tmp / 'repo/tools'; self.tools.mkdir(parents=True)
        (self.tools / 'sdk_patches.py').write_text('')
        self.gid = '0100000000000000'
        self.external = self.tmp / 'profiles'

    def patch_file(self, root, text):
        p = root / self.gid / 'patches.py'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
        return p

    def registry(self, roots=None):
        ns: dict[str, Any] = dict(__file__=str(self.tools / 'patch_nso.py'), os=os, glob=glob, importlib=importlib)   # exec adds the registry's tables to these globals
        with mock.patch.dict(os.environ, DM_GAMES_DIR=os.pathsep.join(map(str, roots or [self.external]))):
            exec(REGISTRY_CODE, ns)
        return ns['PATCHES'], ns['PATCH_WHERE']

    def test_external_registered_patches_are_loaded(self):
        bid = '5e' * 16
        p = self.patch_file(self.external, f"CUTS = {{'{bid}': []}}\nOBS = {{'{bid}': []}}\nFRAME_STEP = {{'{bid}': lambda ctx: None}}\n")
        tables, where = self.registry()
        for kind in ('CUTS', 'OBS', 'FRAME_STEP'):
            self.assertIn(bid, tables[kind]); self.assertEqual(Path(where[kind, bid]), p)

    def test_shared_rules_merge_by_module(self):
        (self.tools / 'sdk_patches.py').write_text("MATCH_CUTS = {'sdk': ['sdk rule', 'second sdk rule'], 'main': ['main rule']}\n")
        tables, _ = self.registry()
        self.assertEqual(tables['SDK_MATCH_CUTS'], {'sdk': ['sdk rule', 'second sdk rule'], 'main': ['main rule']})

    def test_repository_patches_under_bracketed_directory(self):
        tools = self.tmp / 'game [0400486024DEC000][v131072]' / 'dm/tools'; tools.mkdir(parents=True)
        (tools / 'sdk_patches.py').write_text('')
        bid = '6a' * 16
        patch = self.patch_file(tools.parent / 'games', f"FRAME_STEP = {{'{bid}': lambda ctx: None}}\n")
        with mock.patch.object(self, 'tools', tools):
            tables, where = self.registry()
        self.assertIn(bid, tables['FRAME_STEP'])
        self.assertEqual(Path(where['FRAME_STEP', bid]).resolve(), patch.resolve())

    def test_derived_profile_keeps_repository_match_rules(self):
        self.patch_file(self.tools.parent / 'games', "MATCH_CUTS = {'main': ['repository']}\n")
        self.patch_file(self.external, "MATCH_CUTS = {'main': ['external']}\n")
        tables, _ = self.registry()
        self.assertEqual(tables['MATCH_CUTS'][self.gid], {'main': ['repository']})

    def test_frame_step_rules_are_scoped_like_match_rules(self):
        self.patch_file(self.tools.parent / 'games', "MATCH_FRAME_STEP = {'main': ['repository']}\n")
        self.patch_file(self.external, "MATCH_FRAME_STEP = {'main': ['external']}\n")
        tables, _ = self.registry()
        self.assertEqual(tables['MATCH_FRAME_STEP'][self.gid], {'main': ['repository']})

    def test_external_rules_cannot_enroll_a_repository_profile(self):
        (self.tools.parent / 'games' / self.gid).mkdir(parents=True)
        self.patch_file(self.external, "MATCH_CUTS = {'main': ['external']}\n")
        tables, _ = self.registry()
        self.assertNotIn(self.gid, tables['MATCH_CUTS'])

    def test_provisional_profile_can_supply_match_rules(self):
        self.patch_file(self.external, "MATCH_CUTS = {'main': ['external']}\n")
        tables, _ = self.registry()
        self.assertEqual(tables['MATCH_CUTS'][self.gid], {'main': ['external']})

    def test_provisional_rules_follow_the_first_profile(self):
        second = self.tmp / 'second'
        self.patch_file(second, "MATCH_CUTS = {'main': ['second']}\n")
        first = self.patch_file(self.external, "MATCH_CUTS = {'main': ['first']}\n")
        tables, _ = self.registry([self.external, second])
        self.assertEqual(tables['MATCH_CUTS'][self.gid], {'main': ['first']})
        first.unlink()   # a selected profile with no rules must not inherit another directory's rules
        tables, _ = self.registry([self.external, second])
        self.assertNotIn(self.gid, tables['MATCH_CUTS'])

    def test_repeated_roots_do_not_load_a_file_twice(self):
        self.patch_file(self.external, "CUTS = {'" + '5e' * 16 + "': []}\n")
        alias = self.tmp / 'alias'; alias.symlink_to(self.external, target_is_directory=True)
        tables, _ = self.registry([self.external, self.external, alias])
        self.assertEqual(len(tables['CUTS']), 1)

    def test_distinct_files_cannot_claim_the_same_build(self):
        text = "CUTS = {'" + '5e' * 16 + "': []}\n"
        self.patch_file(self.tools.parent / 'games', text)
        self.patch_file(self.external, text)
        with self.assertRaisesRegex(AssertionError, 'in both'):
            self.registry()


class RewriteKey(unittest.TestCase):
    def test_patch_files_of_the_games_builds(self):
        spec = importlib.util.spec_from_file_location('build_ipa_from_nsp', REPO / 'scripts/build_ipa_from_nsp.py')
        nsp = importlib.util.module_from_spec(spec); spec.loader.exec_module(nsp)
        tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, tmp)
        gid = '0400486024DEC000'   # Ocarina of Time: its patches.py names no build ID (its cuts are MATCH_CUTS), so it counts as the selected game's file
        for bid, m in builds_of(gid).items():
            if m in ('main', 'sdk'): (tmp / m).write_bytes(b'NSO0' + bytes(0x3c) + bytes.fromhex(bid))
        got = nsp.patch_files(REPO, tmp, ['main', 'sdk'], gid)
        self.assertEqual(got, [REPO / 'dm/tools/sdk_patches.py', REPO / 'dm/games' / gid / 'patches.py'])
        (tmp / 'main').write_bytes(b'NSO0' + bytes(0x3c) + bytes(16)); (tmp / 'sdk').write_bytes(b'NSO0' + bytes(0x3c) + bytes(16))
        sdk_wide = [REPO / 'dm/tools/sdk_patches.py']   # its SDK-wide MATCH_CUTS apply to any build, so it always counts
        self.assertEqual(nsp.patch_files(REPO, tmp, ['main', 'sdk']), sdk_wide)   # an unregistered build: no game's patch file counts
        self.assertEqual(nsp.patch_files(REPO, tmp, ['main', 'sdk'], gid), sdk_wide + [REPO / 'dm/games' / gid / 'patches.py'])
        g = game.load(gid)
        self.assertNotIn(REPO / 'dm/games' / gid / 'patches.py', nsp.split_profile_inputs(g)[2][1])   # only the rewrite step reads it

    def test_patch_files_of_a_provisional_profile(self):
        spec = importlib.util.spec_from_file_location('build_ipa_from_nsp', REPO / 'scripts/build_ipa_from_nsp.py')
        nsp = importlib.util.module_from_spec(spec); spec.loader.exec_module(nsp)
        tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, tmp)
        bid = '5e' * 16   # a build that no repository profile knows
        (tmp / 'exe').mkdir(); (tmp / 'exe/main').write_bytes(b'NSO0' + bytes(0x3c) + bytes.fromhex(bid))
        mine, other = tmp / 'profiles/0100000000000000/patches.py', tmp / 'profiles/0100000000000001/patches.py'
        for f, text in ((mine, f"CUTS = {{'{bid}': []}}\n"), (other, "CUTS = {'" + '6f' * 16 + "': []}\n")):
            f.parent.mkdir(parents=True); f.write_text(text)
        sdk_wide = [REPO / 'dm/tools/sdk_patches.py']
        with mock.patch.dict(os.environ, {'DM_GAMES_DIR': str(tmp / 'profiles')}):
            self.assertEqual(nsp.patch_files(REPO, tmp / 'exe', ['main']), sdk_wide + [mine])   # of the games' files, only the one that names the module's build
            self.assertEqual(nsp.patch_files(REPO, tmp / 'exe', ['main'], '0100000000000001'), sdk_wide + [mine, other])   # the selected game's file counts for any build
        with mock.patch.dict(os.environ, {'DM_GAMES_DIR': ''}):
            self.assertEqual(nsp.patch_files(REPO, tmp / 'exe', ['main']), sdk_wide)
        with mock.patch.dict(os.environ, {'DM_GAMES_DIR': os.pathsep.join([str(tmp / 'profiles')] * 2)}):
            self.assertEqual(nsp.patch_files(REPO, tmp / 'exe', ['main']), sdk_wide + [mine])


if __name__ == '__main__':
    unittest.main()
