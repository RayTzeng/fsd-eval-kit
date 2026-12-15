"""Score model outputs on the FullSpectrum eval suite.

    python3 -m fsd_eval.run_eval --pred outputs.jsonl [--pred more.jsonl] [--keys K1,K2 | --lane L3]
                                 [--include-draft] [--comet-gpu auto|N] [--llm-judge [--judge-gpus auto|0,1|cpu]
                                 [--judge-host HOST]] --out reports/<model>

outputs.jsonl: one line per answered item, {"eval_id": "...", "prediction": "<raw model output>"}.
An item with no prediction counts as a failure (reported separately as 'missing' too); with --only-predicted the
scored items are those with a prediction record (subset runs such as 100 items per set).

Writes <out>/report.json (everything), <out>/report.md (one table row per task, then one per taxonomy Task)
and <out>/items/<key>.jsonl (per-item parse + verdict, for error analysis).
By default only tasks whose task_eval.json status is 'approved' are scored; --include-draft adds drafts.
Model-based metrics (added 2026-11-24, defaults unchanged):
  --comet-gpu auto|N  run COMET-22 (translation units) on an idle GPU (auto = least memory used; N = that GPU if idle);
                      without it COMET runs on CPU. A busy GPU is never shared: it falls back to CPU.
  --llm-judge         compute G-Eval, the headline of the three summarisation units, with the LOCAL judge Qwen3.5-27B
                      (transformers, greedy; metric_ext/geval.py; judgments cached in <out>/geval_cache.jsonl). Without
                      it geval_mean is NaN ("not run") and only ROUGE is reported for those units. (2026-11-25: was
                      the optional claude-sonnet-5 API judge.)
  --judge-gpus G      GPUs for the judge: 'auto' (default; the 2 idle GPUs with the least memory used), a list
                      such as '0,1' (used only if all are idle), or 'cpu' (small test judges only). Busy GPUs are never
                      shared; if too few are idle, G-Eval is not computed and geval_status says why.
  --judge-host HOST   run the judge over ssh on HOST, staging through FSD_EVAL_JUDGE_STAGE (a folder both machines see)
                      and using FSD_EVAL_JUDGE_PYTHON on that host.
  FSD_EVAL_SKIP_MODEL_METRICS=1 in the environment skips every model metric (COMET, FENSE, G-Eval reported as NaN).
Per-class PSDS F1 of the event units is written to <out>/items/<key>.psds_per_class.json (not in report.md).
"""
import argparse
import json
import math
import os
from collections import OrderedDict, defaultdict

from . import build, core, metrics


def load_preds(paths):
    p = {}
    for f in paths:
        with open(f, encoding='utf-8') as fh:
            for l in fh:
                if l.strip():
                    x = json.loads(l)
                    p[x['eval_id']] = x.get('prediction')
    return p


def fmt(v):
    if isinstance(v, float):
        if math.isnan(v):
            return 'nan'
        return '%.4f' % v
    return str(v)


def score_task(key, preds, out_dir=None, only_predicted=False):
    te = build.load_task_eval(key)
    items = build.load_items(key)
    if only_predicted:   # score the subset the model was run on (e.g. 100 or 200 items per set); missing items excluded
        items = [it for it in items if it['eval_id'] in preds]
    res, missing = [], 0
    for it in items:
        if it['eval_id'] not in preds:
            missing += 1
        res.append(core.score_item(it, preds.get(it['eval_id'])))
    n = len(items)
    fails = sum(r['status'] == 'fail' for r in res)
    m = metrics.compute(te['metrics'], items, res)
    rep = OrderedDict(key=key, dataset=te['dataset'], task=te['task'], taxonomy_task=te['taxonomy_task'],
                      family=te['family'], status=te['status'], n=n, missing=missing,
                      failure_rate=fails / max(n, 1), headline=te['headline'], metrics=m)
    if out_dir:
        os.makedirs(out_dir + '/items', exist_ok=True)
        with open('%s/items/%s.jsonl' % (out_dir, key), 'w', encoding='utf-8') as fh:
            for it, r in zip(items, res):
                fh.write(json.dumps(dict(eval_id=it['eval_id'], prediction=preds.get(it['eval_id']),
                                         gold=it['gold'], **r), ensure_ascii=False, default=str) + '\n')
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', action='append', required=True)
    ap.add_argument('--keys')
    ap.add_argument('--lane')
    ap.add_argument('--include-draft', action='store_true')
    ap.add_argument('--only-predicted', action='store_true',
                    help='score only the items that have a prediction record (subset runs); sets with none are skipped')
    ap.add_argument('--out', required=True)
    ap.add_argument('--comet-gpu', default=None, help="'auto' or a GPU index; default CPU")
    ap.add_argument('--llm-judge', action='store_true',
                    help='compute G-Eval (summarisation headline) with the local Qwen3.5-27B judge')
    ap.add_argument('--judge-gpus', default=None, help="judge GPUs: 'auto' (default), e.g. '0,1', or 'cpu'")
    ap.add_argument('--judge-host', default=None, help='run the judge over ssh on this host')
    a = ap.parse_args()
    os.environ['FSD_EVAL_OUT'] = a.out   # side files of model/per-class aggregators (psds_f1 per-class F1)
    if a.comet_gpu is not None:
        os.environ['FSD_EVAL_COMET_GPU'] = str(a.comet_gpu)
    if a.llm_judge:
        os.environ['FSD_EVAL_LLM_JUDGE'] = '1'
        os.environ.setdefault('FSD_EVAL_JUDGE_CACHE', os.path.join(a.out, 'geval_cache.jsonl'))
        if a.judge_gpus is not None:
            os.environ['FSD_EVAL_JUDGE_GPUS'] = a.judge_gpus
        if a.judge_host is not None:
            os.environ['FSD_EVAL_JUDGE_HOST'] = a.judge_host
    preds = load_preds(a.pred)
    pred_keys = defaultdict(set)
    for i in preds:
        pred_keys[i.rsplit('__', 1)[0]].add(i)
    U = build.units()
    keys = a.keys.split(',') if a.keys else sorted(U)
    if a.lane:
        keys = [k for k in keys if U[k].get('lane') == a.lane]
    os.makedirs(a.out, exist_ok=True)
    reps, skipped = [], []
    for k in keys:
        f = build.EVAL + 'tasks/' + k + '/task_eval.json'
        if not os.path.exists(f):
            skipped.append((k, U[k]['status']))
            continue
        st = json.load(open(f))['status']
        if st != 'approved' and not (a.include_draft and st == 'draft'):
            skipped.append((k, st))
            continue
        if a.only_predicted and not any(i.startswith(k + '__') for i in pred_keys.get(k, ())):
            skipped.append((k, 'no predictions'))
            continue
        try:
            reps.append(score_task(k, preds, a.out, a.only_predicted))
        except Exception as e:  # noqa: BLE001 - one broken aggregator must not lose the whole report
            import traceback
            skipped.append((k, 'scoring error: %s: %s' % (type(e).__name__, e)))
            print('SCORING ERROR %s\n%s' % (k, traceback.format_exc()[-1500:]))
    # taxonomy Task level: macro mean of the headline over its Subtasks when they share the headline metric
    by_task = defaultdict(list)
    for r in reps:
        by_task[r['taxonomy_task']].append(r)
    tasks = []
    for t, rs in sorted(by_task.items()):
        names = {r['headline']['name'] for r in rs}
        row = OrderedDict(taxonomy_task=t, subtasks=[r['key'] for r in rs],
                          failure_rate=sum(r['failure_rate'] for r in rs) / len(rs))
        if len(names) == 1:
            nm = names.pop()
            vals = [r['metrics'].get(nm) for r in rs]
            row['headline'] = nm
            row['value'] = sum(vals) / len(vals) if all(isinstance(v, (int, float)) for v in vals) else None
        else:
            row['headline'] = 'mixed: ' + ', '.join(sorted(names))
            row['value'] = None
        tasks.append(row)
    json.dump(dict(tasks=reps, taxonomy_tasks=tasks, skipped=skipped), open(a.out + '/report.json', 'w'),
              indent=1, default=str)
    L = ['# Eval report', '', '| Task (dataset) | n | headline | value | failure rate | other metrics |', '|---|---|---|---|---|---|']
    for r in reps:
        hn = r['headline']['name']
        other = ', '.join('%s %s' % (k, fmt(v)) for k, v in r['metrics'].items() if k != hn)
        L.append('| %s (%s) | %d | %s | %s | %.3f | %s |' % (r['task'], r['dataset'], r['n'], hn, fmt(r['metrics'].get(hn)),
                                                          r['failure_rate'], other))
    L += ['', '## Taxonomy Tasks (macro mean over Subtasks)', '', '| Task | Subtasks | headline | value | failure rate |',
          '|---|---|---|---|---|']
    for t in tasks:
        L.append('| %s | %d | %s | %s | %.3f |' % (t['taxonomy_task'], len(t['subtasks']), t['headline'],
                                                  fmt(t['value']) if t['value'] is not None else '-', t['failure_rate']))
    if skipped:
        L += ['', 'Not scored: %d tasks (no eval set yet, not approved, or no test split).' % len(skipped)]
    open(a.out + '/report.md', 'w').write('\n'.join(L) + '\n')
    print('scored %d tasks -> %s/report.md' % (len(reps), a.out))


if __name__ == '__main__':
    main()
