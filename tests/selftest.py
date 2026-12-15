"""Kit self-test: re-score published model outputs and compare with the published numbers.

    python tests/selftest.py                 rule-based metrics on 3 sets (WER, accuracy, cpWER); needs only the main venv
    python tests/selftest.py --comet         + COMET-22 on CoVoST2 de-en (needs setup.sh --comet; CPU, ~3 min)
    python tests/selftest.py --fense         + FENSE on AudioCaps captioning (needs setup.sh --fense; CPU, ~1 min)

Inputs: tests/fixtures/qwen25omni7b_5sets.preds.jsonl (Qwen2.5-Omni-7B answers from the published run) and
tests/fixtures/expected_qwen25omni7b.json (the published report values). The eval rows come from FSD_EVAL_ROOT
(default <kit>/release/_rows/eval); no audio is needed. Exits 1 on any mismatch.

Rule-based metrics must match exactly (|diff| < 1e-9). COMET-22 was published from a GPU run; on CPU it agrees to
about 1e-4, so model metrics are compared with a tolerance of 2e-3 (FENSE runs on CPU in both cases).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(KIT, 'tests', 'fixtures')
RULE_SETS = ['LibriSpeech__ASR', 'TUT2017__AcousticSceneClassification', 'AMI__MultiTalkerASR']
MODEL_KEYS = {'comet22', 'fense', 'sbert_sim', 'fer', 'fense_std', 'sbert_sim_std', 'fer_std'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--comet', action='store_true')
    ap.add_argument('--fense', action='store_true')
    a = ap.parse_args()
    sys.path.insert(0, KIT)
    from fsd_eval import config
    if not os.path.isdir(os.path.join(config.EVAL_ROOT, 'tasks')):
        sys.exit('eval rows not found: set FSD_EVAL_ROOT to the release _rows/eval folder (now %s)' % config.EVAL_ROOT)
    exp = json.load(open(os.path.join(FIX, 'expected_qwen25omni7b.json')))['sets']
    sets = list(RULE_SETS) + (['CoVoST2__SpeechTranslation_de-en'] if a.comet else []) + \
        (['AudioCaps__ConciseAudioCaptioning'] if a.fense else [])
    env = dict(os.environ)
    if not (a.comet or a.fense):
        env['FSD_EVAL_SKIP_MODEL_METRICS'] = '1'
    bad = 0
    with tempfile.TemporaryDirectory(prefix='fsd_selftest_') as out:
        cmd = [sys.executable, '-m', 'fsd_eval.run_eval', '--pred', os.path.join(FIX, 'qwen25omni7b_5sets.preds.jsonl'),
               '--keys', ','.join(sets), '--include-draft', '--only-predicted', '--out', out]
        p = subprocess.run(cmd, cwd=KIT, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout[-2000:], p.stderr[-3000:])
            sys.exit('run_eval failed')
        got = {t['key']: t for t in json.load(open(os.path.join(out, 'report.json')))['tasks']}
    for k in sets:
        e, g = exp[k], got.get(k)
        if g is None:
            print('FAIL %-45s not scored' % k)
            bad += 1
            continue
        model_on = (a.comet and k.startswith('CoVoST2')) or (a.fense and k.startswith('AudioCaps'))
        checked, diffs = 0, []
        for m, v in e['metrics'].items():
            if m in MODEL_KEYS and not model_on:
                continue
            w = g['metrics'].get(m)
            tol = 2e-3 if m in MODEL_KEYS else 1e-9
            if not isinstance(w, (int, float)) or (isinstance(w, float) and math.isnan(w)) or abs(w - v) > tol:
                diffs.append('%s: published %r, now %r' % (m, v, w))
            checked += 1
        if g['n'] != e['n'] or abs(g['failure_rate'] - e['failure_rate']) > 1e-12:
            diffs.append('n/failure_rate: published %s/%s, now %s/%s' % (e['n'], e['failure_rate'], g['n'], g['failure_rate']))
        hl = e['headline']
        print('%s %-45s n=%d  %s=%.6f  (%d metrics compared)' % ('ok  ' if not diffs else 'FAIL', k, g['n'], hl,
                                                                g['metrics'].get(hl, float('nan')), checked))
        for d in diffs:
            print('      ' + d)
        bad += bool(diffs)
    print('self-test %s' % ('PASSED' if not bad else 'FAILED (%d sets)' % bad))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
