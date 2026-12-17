#!/usr/bin/env python3
# The phone's shader translator (build_xlate.sh) against the Mac's, shader by shader: both run the same translator jobs, and their outputs (<key>.spv, <key>.res.json)
# are compared byte for byte.
#
# The jobs are made by spv_build.py's own job maker from a shader package (shader_split.py's pkg folder) and the profile's shader_facts.tsv, with relative paths,
# so the same folder runs on the Mac and, pushed, on the phone (run each translator from inside it).
#
# The folder holds shader code from the game: keep it in the game's work folder ($OCN_WORK), and remove it from the phone after the run.
#
# Usage:
#   xlate_compare.py jobs <package dir> <shader_facts.tsv> <out dir> [--every N | --keys FILE] [--chunks C]
#       → <out>/code/<key>.bin and <out>/jobs/job_<i>.json: every N-th key of the package in key order (default 21), or the keys FILE lists (one a line),
#         in C job files (default 8)
#   xlate_compare.py package <package dir> <out package dir> [--every N | --keys FILE]
#       → a package of the same shaders (the same records, in files of the same names), for spv_build.py runs
#   xlate_compare.py compare <a out dir> <b out dir>
#       → counts of identical, different and missing files; the keys that differ, which differ in their first 16 bytes; exit 1 on any difference
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import spv_build   # noqa: E402


def make_jobs(a):
    facts = {}
    for ln in open(a.facts, encoding='utf-8'):
        if ln.strip() and not ln.startswith('#'):
            k, v = ln.rstrip('\n').split('\t', 1); facts[k] = json.loads(v)
    recs = {}
    for f in sorted(Path(a.package).glob('*.bin')):
        stage = f.name[:2]
        if stage not in ('vs', 'ps', 'gs', 'tc', 'te', 'cs', 'ts', 'ms'): continue
        for rec in spv_build.records(f.read_bytes()):
            code, ctl = spv_build.split(rec)
            if ctl[:4] != spv_build.CTL_MAGIC: continue
            recs.setdefault(spv_build.key_of(ctl, code), (stage, code, ctl))
    keys = sorted(set(open(a.keys).read().split()) & set(recs)) if a.keys else sorted(recs)[::a.every]
    out = Path(a.out); (out / 'code').mkdir(parents=True, exist_ok=True); (out / 'jobs').mkdir(exist_ok=True)
    os.chdir(out)   # the job maker writes code/<key>.bin and names it so: relative to the folder
    jobs, skipped, stages = [], 0, {}
    for k in keys:
        stage, code, ctl = recs[k]
        j, _ = spv_build.job(k, stage, code, ctl, 'code', facts)
        if not j: skipped += 1; continue
        jobs.append(j); stages[stage] = stages.get(stage, 0) + 1
    for i in range(a.chunks):
        Path(f'jobs/job_{i}.json').write_text(json.dumps(jobs[i::a.chunks]), encoding='utf-8')
    print(f'{len(jobs)} jobs of {len(recs)} shaders ({"the keys listed" if a.keys else f"every {a.every}th key"}; {skipped} the job maker skipped) in {a.chunks} files: '
          + ', '.join(f'{s} {n}' for s, n in sorted(stages.items())))


def package(a):
    keep = set(open(a.keys).read().split()) if a.keys else None
    allkeys, per = set(), {}
    for f in sorted(Path(a.package).glob('*.bin')):
        for rec in spv_build.records(f.read_bytes()):
            code, ctl = spv_build.split(rec)
            if ctl[:4] != spv_build.CTL_MAGIC: continue
            k = spv_build.key_of(ctl, code); allkeys.add(k); per.setdefault(f.name, []).append((k, rec))
    if keep is None: keep = set(sorted(allkeys)[::a.every])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); n, seen = 0, set()
    for name, recs in per.items():
        mine = [r for k, r in recs if k in keep and not (k in seen or seen.add(k))]
        if mine: (out / name).write_bytes(b''.join(mine)); n += len(mine)
    print(f'{n} shaders of {len(allkeys)} in {len(list(out.glob("*.bin")))} package files')


def compare(a):
    da, db = Path(a.a), Path(a.b)
    names = {p.name for p in da.iterdir()} | {p.name for p in db.iterdir()}
    same, diff, only_a, only_b = 0, [], [], []
    for n in sorted(names):
        pa, pb = da / n, db / n
        if not pb.exists(): only_a.append(n); continue
        if not pa.exists(): only_b.append(n); continue
        if pa.read_bytes() == pb.read_bytes(): same += 1
        else: diff.append(n)
    print(f'{same} identical, {len(diff)} different, {len(only_a)} only in {da.name}, {len(only_b)} only in {db.name}')
    for n in diff[:20]: print('  differs:', n)
    for n in only_a[:10]: print(f'  only in {da.name}:', n)
    for n in only_b[:10]: print(f'  only in {db.name}:', n)
    return 1 if diff or only_a or only_b else 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    j = sub.add_parser('jobs'); j.add_argument('package'); j.add_argument('facts'); j.add_argument('out')
    j.add_argument('--every', type=int, default=21); j.add_argument('--keys'); j.add_argument('--chunks', type=int, default=8)
    k = sub.add_parser('package'); k.add_argument('package'); k.add_argument('out'); k.add_argument('--every', type=int, default=21); k.add_argument('--keys')
    c = sub.add_parser('compare'); c.add_argument('a'); c.add_argument('b')
    a = ap.parse_args()
    if a.cmd == 'jobs': make_jobs(a); return 0
    if a.cmd == 'package': package(a); return 0
    return compare(a)


if __name__ == '__main__':
    sys.exit(main())
