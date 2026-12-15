#!/usr/bin/env python3
"""Python reimplementation of aggregation.js, run on results/data.json.

Prints each view's overall numbers for the 8 models next to mean rank, a few
spot checks against the design doc, and then compares every number (overall,
per family, per set) with the JS output. The JS is run with Deno (Node is not
installed); without Deno the comparison is skipped and says so.

Usage: python check_aggregation.py [--data PATH] [--plain]
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'results', 'data.json')
EPS = 1e-12
SCALE = {'geval_mean': {'b': 1.0, 'c': 5.0}}


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def use_plain(s, o):
    return bool(o.get('plain') and s.get('plain'))


def value(s, m, o):
    r = (s.get('res') or {}).get(m)
    if not r:
        return None
    v = r.get('hl2') if use_plain(s, o) else r.get('hl')
    return v if isnum(v) else None


def baseline(s, o):
    if s['headline'] in SCALE and not use_plain(s, o):
        return SCALE[s['headline']]['b']
    b = s.get('base')
    if not b:
        return None
    x = b.get('v2') if use_plain(s, o) else b.get('v')
    return x if isnum(x) else None


def majority(s, o):
    if use_plain(s, o):
        return None
    b = s.get('base')
    return b['maj'] if b and isnum(b.get('maj')) else None


def ceiling(s, o):
    if s['headline'] in SCALE and not use_plain(s, o):
        return SCALE[s['headline']]['c']
    return 1.0 if s['hib'] else 0.0


def norm_score(s, m, o):
    v, b, c = value(s, m, o), baseline(s, o), ceiling(s, o)
    if v is None or b is None:
        return None
    d = c - b
    if (d <= EPS) if s['hib'] else (d >= -EPS):
        return None
    x = (v - b) / d
    f = o.get('floor', -1)
    if f is not None and x < f:
        x = f
    return x


def at_or_below(v, b, hib, tol):
    t = tol * abs(b) + EPS
    return v <= b + t if hib else v >= b - t


def aggregate(vid, sets, models, o, usable, score, deflist='common'):
    mode = o.get('setList', deflist)
    gb = o.get('groupBy', 'family')
    used, per_set = [], {}
    acc = {m: [0.0, 0] for m in models}
    gacc = {}
    for s in sets:
        if mode == 'common' and not all(usable(s, m, o) for m in models):
            continue
        c = score(s, models, o)
        if all(c[m] is None for m in models):
            continue
        used.append(s['key'])
        per_set[s['key']] = c
        g = s[gb]
        gacc.setdefault(g, {m: [0.0, 0] for m in models})
        for m in models:
            if c[m] is None:
                continue
            acc[m][0] += c[m]; acc[m][1] += 1
            gacc[g][m][0] += c[m]; gacc[g][m][1] += 1
    fin = lambda a: {'value': a[0] / a[1] if a[1] else None, 'n': a[1]}
    return {'id': vid, 'sets': used, 'overall': {m: fin(acc[m]) for m in models},
            'groups': {g: {m: fin(a[m]) for m in models} for g, a in gacc.items()}, 'perSet': per_set}


has_value = lambda s, m, o: value(s, m, o) is not None
has_ns = lambda s, m, o: norm_score(s, m, o) is not None


def mean_rank(sets, models, o):
    def score(s, ids, o):
        out = {m: None for m in ids}
        vals = [(m, value(s, m, o)) for m in ids if value(s, m, o) is not None]
        if len(vals) < 2:
            return out
        for m, v in vals:
            out[m] = 1 + sum(1 for _, w in vals if (w > v + EPS if s['hib'] else w < v - EPS))
        return out
    return aggregate('rank', sets, models, o, has_value, score, 'own')


def normalised(sets, models, o):
    return aggregate('ns', sets, models, o, has_ns, lambda s, ids, o: {m: norm_score(s, m, o) for m in ids})


def above_base(sets, models, o):
    which, tol = o.get('baseline', 'naive'), o.get('tol', 0.10)
    bof = (lambda s: majority(s, o)) if which == 'maj' else (lambda s: baseline(s, o))

    def score(s, ids, o):
        b = bof(s)
        out = {}
        for m in ids:
            v = value(s, m, o)
            out[m] = None if v is None or b is None else (0 if at_or_below(v, b, s['hib'], tol) else 1)
        return out
    return aggregate('above', sets, models, o, lambda s, m, o: has_value(s, m, o) and bof(s) is not None, score)


def near_best(sets, models, o):
    delta = o.get('delta', 0.05)

    def score(s, ids, o):
        ns = {m: norm_score(s, m, o) for m in ids}
        have = [x for x in ns.values() if x is not None]
        best = max(have) if have else None
        return {m: None if ns[m] is None else (1 if ns[m] >= best - delta - EPS else 0) for m in ids}
    return aggregate('nearbest', sets, models, o, has_ns, score)


def clear_win(sets, models, o):
    delta = o.get('delta', 0.05)

    def score(s, ids, o):
        ns = {m: norm_score(s, m, o) for m in ids}
        have = [m for m in ids if ns[m] is not None]
        out = {}
        for m in ids:
            if ns[m] is None or len(have) < 2:
                out[m] = None
                continue
            t = 0.0
            for p in have:
                if p == m:
                    continue
                d = ns[m] - ns[p]
                t += 1 if d > delta + EPS else (0 if d < -delta - EPS else 0.5)
            out[m] = t / (len(have) - 1)
        return out
    return aggregate('clearwin', sets, models, o, has_ns, score)


def z_score(sets, models, o):
    def score(s, ids, o):
        out = {m: None for m in ids}
        xs = [(m, v if s['hib'] else -v) for m in ids for v in [value(s, m, o)] if v is not None]
        if len(xs) < 2:
            return out
        mu = sum(v for _, v in xs) / len(xs)
        sd = math.sqrt(sum((v - mu) ** 2 for _, v in xs) / len(xs))
        for m, v in xs:
            out[m] = (v - mu) / sd if sd > EPS else 0.0
        return out
    return aggregate('z', sets, models, o, has_value, score)


VIEWS = [('ns', 'Normalised score', normalised), ('above', 'Above baseline', above_base),
         ('nearbest', 'Near the best', near_best), ('clearwin', 'Clear-win rate', clear_win),
         ('rank', 'Mean rank', mean_rank), ('z', 'Mean z-score', z_score)]

# option sets compared against the JS: defaults, unbounded NS, common-list rank, plain twin, a hidden-model subset
CASES = [
    ('default', None, {}),
    ('unbounded', None, {'floor': None}),
    ('rank-common', None, {'setList': 'common'}),
    ('plain', None, {'plain': True}),
    ('own-list', None, {'setList': 'own'}),
    ('majority', None, {'baseline': 'maj'}),
    ('hide-r2', ['Qwen2.5-Omni-7B', 'Kimi-Audio-7B-Instruct', 'AudioFlamingo3', 'AudioFlamingo-Next', 'DeSTA2.5-Audio'], {}),
]

JS_RUNNER = r"""
const src = await Deno.readTextFile(Deno.args[0]);
const FSAgg = new Function(src + '\nreturn FSAgg;')();
const D = JSON.parse(await Deno.readTextFile(Deno.args[1]));
const cases = JSON.parse(await Deno.readTextFile(Deno.args[2]));
const out = {};
for (const [name, models, opts] of cases) {
  const ids = models || D.models.map(m => m.id);
  out[name] = {};
  for (const v of FSAgg.VIEWS) out[name][v.id] = v.fn(D.sets, ids, opts);
}
console.log(JSON.stringify(out));
"""


def run_py(D, models, opts):
    return {vid: fn(D['sets'], models, opts) for vid, _, fn in VIEWS}


def compare(a, b, path, errs):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            errs.append(f'{path}: keys differ {sorted(set(a) ^ set(b))[:5]}')
        for k in set(a) & set(b):
            compare(a[k], b[k], f'{path}.{k}', errs)
    elif isinstance(a, list) and isinstance(b, list):
        if a != b:
            errs.append(f'{path}: lists differ ({len(a)} vs {len(b)})')
    elif a is None or b is None:
        if a is not b:
            errs.append(f'{path}: {a!r} vs {b!r}')
    elif isnum(a) and isnum(b):
        if abs(a - b) > 1e-9 * max(1.0, abs(a)):
            errs.append(f'{path}: {a} vs {b}')
    elif a != b:
        errs.append(f'{path}: {a!r} vs {b!r}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--plain', action='store_true', help='print the table with the plain ASR twin')
    a = ap.parse_args()
    D = json.load(open(a.data))
    models = [m['id'] for m in D['models']]
    label = {m['id']: m['label'] for m in D['models']}
    o = {'plain': a.plain}

    res = run_py(D, models, o)
    unb = normalised(D['sets'], models, dict(o, floor=None))
    rkc = mean_rank(D['sets'], models, dict(o, setList='common'))
    print(f"data built {D.get('built')}; {len(D['sets'])} sets; plain twin: {a.plain}")
    print(f"common sets used: NS {len(res['ns']['sets'])}, above {len(res['above']['sets'])}, "
          f"nearbest {len(res['nearbest']['sets'])}, clearwin {len(res['clearwin']['sets'])}, z {len(res['z']['sets'])}; "
          f"rank (own lists) {len(res['rank']['sets'])}")
    hdr = f"{'model':<14}{'rank':>7}{'rank*':>7}{'NS':>7}{'NS unb':>8}{'above':>7}{'nearbest':>9}{'clearwin':>9}{'z':>7}"
    print(hdr)
    order = sorted(models, key=lambda m: -res['ns']['overall'][m]['value'])
    for m in order:
        g = lambda v: res[v]['overall'][m]['value']
        print(f"{label[m]:<14}{g('rank'):7.2f}{rkc['overall'][m]['value']:7.2f}{g('ns'):7.3f}"
              f"{unb['overall'][m]['value']:8.3f}{100*g('above'):6.1f}%{100*g('nearbest'):8.1f}%"
              f"{100*g('clearwin'):8.1f}%{g('z'):7.2f}")
    print("rank = page's mean rank (own set lists); rank* = mean rank over the common set list")

    # spot checks against the design doc
    print('\nspot checks vs the doc:')
    cells = [(s, m, norm_score(s, m, {'floor': None})) for s in D['sets'] for m in models]
    cells = [c for c in cells if c[2] is not None]
    below = [c for c in cells if c[2] < -1]
    from collections import Counter
    print(f"  cells below -1 NS before flooring: {len(below)} (doc: 91); by metric {dict(Counter(c[0]['headline'] for c in below))}")
    fm = next(s for s in D['sets'] if s['key'] == 'Modulation__FMRateEstimation')
    print(f"  Covo-Audio FM-rate: MAE {value(fm, 'Covo-Audio-Chat', {}):.1f}, unbounded NS {norm_score(fm, 'Covo-Audio-Chat', {'floor': None}):.1f} (doc: 364 Hz, -110)")
    nomod = [s for s in D['sets'] if not s['key'].startswith('Modulation__') or s['headline'] != 'mae']
    nm = normalised(nomod, models, {'floor': None})
    print('  unbounded NS without the Modulation MAE sets (doc: 0.35 0.29 0.19 0.16 0.09 0.11 0.07 0.00): ' +
          ', '.join(f"{label[m]} {nm['overall'][m]['value']:.2f}" for m in order))
    ex = [s for s in D['sets'] if s['headline'] == 'pc_wer'][0]
    m0 = models[0]
    v, b = value(ex, m0, {}), baseline(ex, {})
    print(f"  hand check {ex['key']} / {label[m0]}: pc_wer {v}, base {b}, 1 - v/b = {1 - v / b:.5f}, normScore = {norm_score(ex, m0, {}):.5f}")

    # JS comparison
    deno = shutil.which('deno') or os.path.expanduser('~/.deno/bin/deno')
    if not os.path.exists(deno):
        print('\nDeno not found: JS comparison skipped.')
        return
    with tempfile.TemporaryDirectory() as td:
        runner = os.path.join(td, 'run.js'); open(runner, 'w').write(JS_RUNNER)
        cf = os.path.join(td, 'cases.json'); json.dump([[n, ms, op] for n, ms, op in CASES], open(cf, 'w'))
        p = subprocess.run([deno, 'run', '--quiet', f'--allow-read={td},{HERE},{os.path.abspath(a.data)}', runner,
                            os.path.join(HERE, 'aggregation.js'), os.path.abspath(a.data), cf],
                           capture_output=True, text=True)
    if p.returncode:
        print('\nDeno run failed:\n' + p.stderr[-2000:])
        return
    js = json.loads(p.stdout)
    total, errs = 0, []
    for name, ms, op in CASES:
        py = run_py(D, ms or models, op)
        for vid in py:
            j = dict(js[name][vid]); j.pop('models', None)
            compare(py[vid], j, f'{name}.{vid}', errs)
            total += sum(len(c) for c in py[vid]['perSet'].values())
    print(f"\nJS (Deno) vs Python: {len(CASES)} option cases x {len(VIEWS)} views, {total} per-set numbers plus all "
          f"overall/family values compared: {'all match' if not errs else str(len(errs)) + ' mismatches'}")
    for e in errs[:20]:
        print('  ' + e)


if __name__ == '__main__':
    main()
