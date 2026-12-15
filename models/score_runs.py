"""Score the model runs of 2026-11-25 on the approved eval sets.

    python3 models/score_runs.py [--approved approved_sets.txt] [--models A,B] [--passes 1 | 1,2] [--model-metrics]

Kit version: paths come from fsd_eval/config.py (FSD_RUNS_DIR, FSD_REPORTS_DIR, FSD_EVAL_ROOT), and the approved sets are
the frozen list approved_sets.txt (the 315 sets the published results cover) instead of the atlas review documents.

For each run directory <RUNS>/<model>/<variant>/pass<P>/ it:
  1. reads every preds_*.jsonl and keeps the LAST record per eval_id (redone items supersede earlier ones);
  2. writes $FSD_REPORTS_DIR/<model>__<variant>__p<passes>/preds.jsonl as {eval_id, prediction} (an errored item has
     prediction null and so counts as a failure);
  3. runs fsd_eval.run_eval --only-predicted --include-draft on the APPROVED sets only (approved_sets.txt).
Passes are pooled: --passes 1,2 scores the union (200 items per set).
The variant 'native' (AF3 / AF-Next, multi-audio items only) is scored as 'main' with its multi-audio items replaced:
reports for <model>__native... cover the full set, so the two variants compare item for item.
Without --model-metrics, FSD_EVAL_SKIP_MODEL_METRICS=1 (COMET/FENSE/G-Eval NaN); with it, COMET and FENSE run on CPU.

--variants V1,V2 (added 2026-12-03 for the no-audio reference runs): score exactly these variant directories instead
of the default (main, plus native merged into main). Each listed variant is read from its own
<RUNS>/<model>/<variant>/pass<P>/ and scored on its own records only (main is NOT merged in), into
reports/<model>__<variant>__p<passes><tag>; 'main' and 'native' keep their default meaning. A model without that
variant directory (e.g. Gemma has no silent30) is skipped. Example:
    --variants silent30 --tag _noaudio          -> Qwen2.5-Omni-7B__silent30__p1_noaudio
    --variants text_forced --models Gemma-3-12B-it
--same-items (with --variants): per model, restrict every listed variant to the eval_ids answered (record present) in
ALL of them, e.g. --variants main,silent30 --same-items scores main on exactly the silent items.
With --variants the run summary goes to reports/summary<tag>__<V1+V2>.json, so lanes scoring different variants with
the same tag do not overwrite each other; without it, reports/summary<tag>.json as before.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KIT)
from fsd_eval import config  # noqa: E402

RUNS = config.RUNS_DIR
OUT = config.REPORTS_DIR
SKIP_DIRS = {'smoke', 'parity', 'logs', 'tools', 'mirror', 'ckpt_thinker', 'sched', 'locks', 'smoke0'}


def last_records(paths):
    recs = {}
    for p in paths:
        for l in open(p, encoding='utf-8'):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            # newest answer wins: redone items live in another shard file than their first answer, and glob order
            # is arbitrary; an error-free record beats an errored one (DESTA monitor finding, 2026-11-27)
            o = recs.get(r['eval_id'])
            if o is None or ((r.get('error') is None, r.get('at') or '') >= (o.get('error') is None, o.get('at') or '')):
                recs[r['eval_id']] = r
    return recs


def approved(path=None):
    """The frozen approved list (approved_sets.txt), derived on 2026-12-15 from the review snapshot of 2026-12-03 the
    same way the original approved() did; 'stale' is kept for the summary format and is always empty here."""
    return set(config.approved_sets(path)), set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--approved', default=None, help='file of approved set keys (default: <kit>/approved_sets.txt)')
    ap.add_argument('--models')
    ap.add_argument('--passes', default='1')
    ap.add_argument('--model-metrics', action='store_true')
    ap.add_argument('--common', action='store_true',
                    help='score every model on the same items: those answered (record present) by all models listed')
    ap.add_argument('--tag', default='', help='suffix for report dir names (e.g. _common)')
    ap.add_argument('--comet-gpu', help="passed to run_eval (with --model-metrics): 'auto' or a GPU index")
    ap.add_argument('--llm-judge', action='store_true', help='passed to run_eval: compute G-Eval with the local judge')
    ap.add_argument('--judge-host', help='passed to run_eval: run the judge over ssh on this host')
    ap.add_argument('--judge-gpus', help="passed to run_eval: 'auto' or e.g. '0,1'")
    ap.add_argument('--only-keys', help='comma list: score only these sets (e.g. the model-metric sets)')
    ap.add_argument('--variants', help='comma list of variant dirs to score instead of the default main(+native); '
                                       'see the docstring')
    ap.add_argument('--same-items', action='store_true',
                    help='with --variants: restrict each model\'s variants to the eval_ids present in all of them')
    a = ap.parse_args()
    passes = [int(p) for p in a.passes.split(',')]
    ok, stale = approved(a.approved)
    print('approved sets: %d' % len(ok))
    models = a.models.split(',') if a.models else sorted(d for d in os.listdir(RUNS)
                                                         if os.path.isdir(os.path.join(RUNS, d)) and d not in SKIP_DIRS
                                                         and d != 'locks' and not d.startswith('smoke'))
    common_ids = None
    if a.common:
        for m in models:
            ids = set()
            for P in passes:
                ids |= set(last_records(glob.glob('%s/%s/main/pass%d/preds_*.jsonl' % (RUNS, m, P))))
            common_ids = ids if common_ids is None else common_ids & ids
        print('common items across %d models: %d' % (len(models), len(common_ids)))
    summary = []
    for m in models:
        main_recs = {}
        for P in passes:
            main_recs.update(last_records(glob.glob('%s/%s/main/pass%d/preds_*.jsonl' % (RUNS, m, P))))
        variants = {'main': main_recs}
        nat = {}
        for P in passes:
            nat.update(last_records(glob.glob('%s/%s/native/pass%d/preds_*.jsonl' % (RUNS, m, P))))
        if nat:
            variants['native'] = dict(main_recs, **nat)
        if a.variants:
            sel = {}
            for v in a.variants.split(','):
                if v in variants:
                    sel[v] = variants[v]
                    continue
                vr = {}
                for P in passes:
                    vr.update(last_records(glob.glob('%s/%s/%s/pass%d/preds_*.jsonl' % (RUNS, m, v, P))))
                sel[v] = vr
            if a.same_items and sel:
                ids = set.intersection(*(set(r) for r in sel.values()))
                sel = {v: {i: r for i, r in recs.items() if i in ids} for v, recs in sel.items()}
            variants = sel
        for v, recs in variants.items():
            if common_ids is not None:
                recs = {i: r for i, r in recs.items() if i in common_ids}
            if not recs:
                continue
            tag = '%s__%s__p%s%s' % (m, v, ''.join(map(str, passes)), a.tag)
            od = os.path.join(OUT, tag)
            os.makedirs(od, exist_ok=True)
            with open(od + '/preds.jsonl', 'w', encoding='utf-8') as fh:
                for i, r in recs.items():
                    fh.write(json.dumps(dict(eval_id=i, prediction=r.get('prediction')), ensure_ascii=False) + '\n')
            keys = sorted({r['key'] for r in recs.values()} & ok)
            if a.only_keys:
                keys = [k for k in keys if k in set(a.only_keys.split(','))]
            env = dict(os.environ)
            if not a.model_metrics:
                env['FSD_EVAL_SKIP_MODEL_METRICS'] = '1'
            cmd = [sys.executable, '-m', 'fsd_eval.run_eval', '--pred', od + '/preds.jsonl', '--keys', ','.join(keys),
                   '--include-draft', '--only-predicted', '--out', od]
            if a.model_metrics and a.comet_gpu:
                cmd += ['--comet-gpu', a.comet_gpu]
            if a.llm_judge:
                cmd += ['--llm-judge'] + (['--judge-host', a.judge_host] if a.judge_host else []) + \
                       (['--judge-gpus', a.judge_gpus] if a.judge_gpus else [])
            r = subprocess.run(cmd, cwd=KIT, env=env, capture_output=True, text=True)
            print(tag, 'records', len(recs), 'sets', len(keys), (r.stdout.strip().splitlines() or [''])[-1],
                  r.stderr[-500:] if r.returncode else '')
            summary.append(dict(tag=tag, model=m, variant=v, passes=passes, records=len(recs), sets=len(keys),
                                errors=sum(x.get('error') is not None for x in recs.values())))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(approved=sorted(ok), stale=sorted(stale), runs=summary, common=a.common,
                   n_common=len(common_ids) if common_ids is not None else None),
              open(OUT + '/summary%s%s.json' % (a.tag, '__' + a.variants.replace(',', '+') if a.variants else ''), 'w'),
              indent=1)


if __name__ == '__main__':
    main()
