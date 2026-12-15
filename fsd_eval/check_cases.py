"""Check a task's example cases: python3 -m fsd_eval.check_cases <key> [<key> ...] | --all

tasks/<key>/cases.jsonl, one case per line:
    {"eval_id": "<an id in eval.jsonl>", "prediction": "<model output>",
     "expect": "correct" | "incorrect" | "fail" | "scored",
     "expect_value": <float, optional; per-item value such as WER, compared to 1e-6>,
     "note": "<why: what this case shows>"}
The same cases are shown on the atlas Evaluation page. Every task needs at least 3 'fail' cases and at
least 3 of each other status its form can produce (correct + incorrect, or scored).
Also checks that the task's metrics run on (gold answers, all-fail outputs) without error.
"""
import json
import math
import sys
from collections import Counter

from . import build, core


def check(key, run_metrics=True):
    items = {it['eval_id']: it for it in build.load_items(key)}
    te = build.load_task_eval(key)
    cases = [json.loads(l) for l in open(build.EVAL + 'tasks/' + key + '/cases.jsonl', encoding='utf-8') if l.strip()]
    bad, cnt = [], Counter()
    for i, c in enumerate(cases):
        it = items.get(c['eval_id'])
        if it is None:
            bad.append('case %d: eval_id %s not in eval.jsonl' % (i, c['eval_id']))
            continue
        r = core.score_item(it, c['prediction'])
        cnt[r['status']] += 1
        if r['status'] != c['expect']:
            bad.append('case %d (%r): got %s (%s), expected %s' % (i, c['prediction'][:60], r['status'], r['detail'],
                                                                  c['expect']))
        elif c.get('expect_value') is not None and (r['value'] is None or abs(r['value'] - c['expect_value']) > 1e-6):
            bad.append('case %d: value %s, expected %s' % (i, r['value'], c['expect_value']))
    if cnt['fail'] < 3:
        bad.append('only %d fail cases (need 3)' % cnt['fail'])
    if cnt['scored'] == 0 and (cnt['correct'] < 3 or cnt['incorrect'] < 3):
        bad.append('need 3 correct and 3 incorrect cases (have %d / %d)' % (cnt['correct'], cnt['incorrect']))
    if cnt['scored'] and cnt['scored'] < 3:
        bad.append('need 3 scored cases (have %d)' % cnt['scored'])
    if run_metrics:
        from . import metrics
        its = list(items.values())
        for name, preds in (('gold', [it['gold'] for it in its]), ('all-fail', [''] * len(its))):
            res = [core.score_item(it, p) for it, p in zip(its, preds)]
            try:
                metrics.compute(te['metrics'], its, res)
            except Exception as e:  # noqa: BLE001
                bad.append('metrics fail on %s outputs: %r' % (name, e))
    return cases, cnt, bad


def main():
    keys = sys.argv[1:]
    if keys == ['--all']:
        import os
        keys = sorted(k for k in os.listdir(build.EVAL + 'tasks') if os.path.exists(build.EVAL + 'tasks/' + k + '/cases.jsonl'))
    n_bad = 0
    for k in keys:
        cases, cnt, bad = check(k)
        print('%-60s %3d cases %s %s' % (k, len(cases), dict(cnt), 'OK' if not bad else 'FAIL'))
        for b in bad:
            print('    ' + b)
        n_bad += bool(bad)
    sys.exit(1 if n_bad else 0)


if __name__ == '__main__':
    main()
