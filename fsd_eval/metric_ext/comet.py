"""COMET-22 for speech translation (issues 2026-11-24, item 1). A neural metric, by user decision 2026-11-24.

comet22(batch_size=16)
  COMET-22 (Rei et al., WMT 2022; checkpoint Unbabel/wmt22-comet-da, pinned below) on every item:
    src = item['score']['src']   the source-language transcript (from the test row's metadata, set by the builder)
    mt  = the parsed output      (a failure is an empty hypothesis, as for BLEU)
    ref = item['gold']
  Returns comet22 = the system score (mean of the segment scores, COMET's own system_score), on COMET's 0-1 scale.

comet_segment_scores(triples, batch_size) is the shared entry point (also used by metric_ext/longform_st.py).

Runtime
  - COMET lives in its own venv (FSD_COMET_PYTHON, default <kit>/.venvs/comet made by setup.sh: torch 2.5.1, unbabel-comet
    2.2.7) because installing it into the main venv would downgrade transformers. It is called through a subprocess running that venv's python on
    fsd_eval/metric_ext/_comet_worker.py (the leading underscore keeps metrics.py from importing it).
  - Device: CPU by default. FSD_EVAL_COMET_GPU=auto (run_eval --comet-gpu auto) picks the idle GPU with the least memory
    used (idle = no compute process, < 500 MiB used, < 5 % utilisation) and falls back to CPU when none is idle;
    FSD_EVAL_COMET_GPU=<index> asks for that GPU but still falls back to CPU if it is busy. Another user's job is never
    shared or preempted.
  - FSD_EVAL_SKIP_MODEL_METRICS=1 skips every model-based aggregator: comet22 is then NaN and comet22_status says why.
    check_cases should run with it set (INSTALL.md), so the suite's checks need neither the COMET venv nor a GPU.
  - If the venv or the checkpoint is missing, comet22 is NaN with the reason in comet22_status (and on stderr); the
    rule-based metrics of the unit are unaffected.
"""
import json
import os
import subprocess
import sys
import tempfile


from .. import config as _cfg

COMET_REPO, COMET_REV = 'Unbabel/wmt22-comet-da', '2760a223ac957f30acfb18c8aa649b01cf1d75f2'
COMET_PY = _cfg.COMET_PY
# the pinned checkpoint: FSD_COMET_CKPT, else its place in the Hugging Face cache (setup.sh downloads it there)
COMET_CKPT = os.environ.get('FSD_COMET_CKPT') or os.path.join(
    _cfg.hf_hub(), 'models--Unbabel--wmt22-comet-da', 'snapshots', COMET_REV, 'checkpoints', 'model.ckpt')
COMET_BATCH = 16
EVAL_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SKIP_ENV = 'FSD_EVAL_SKIP_MODEL_METRICS'
GPU_ENV = 'FSD_EVAL_COMET_GPU'


def skip_models():
    return os.environ.get(SKIP_ENV, '').strip() not in ('', '0', 'false', 'False')


def idle_gpu(want=None):
    """Index of an idle GPU (least memory used), or None. want = a specific index to check."""
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=30)
        a = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if q.returncode != 0:
        return None
    busy = {l.strip() for l in a.stdout.splitlines() if l.strip()}
    idle = []
    for l in q.stdout.splitlines():
        p = [x.strip() for x in l.split(',')]
        if len(p) < 4:
            continue
        try:
            idx, uuid, mem, util = int(p[0]), p[1], float(p[2]), float(p[3])
        except ValueError:
            continue
        if uuid not in busy and mem < 500 and util < 5:
            idle.append((mem, idx))
    if want is not None:
        return want if any(i == want for _, i in idle) else None
    return min(idle)[1] if idle else None


def _device():
    v = os.environ.get(GPU_ENV, '').strip().lower()
    if v == 'auto':
        return idle_gpu()
    if v.isdigit():
        return idle_gpu(int(v))
    return None


def comet_segment_scores(triples, batch_size=COMET_BATCH):
    """triples = [{'src', 'mt', 'ref'}, ...] -> (segment scores list or None, status text)."""
    if skip_models():
        return None, 'skipped (%s=1)' % SKIP_ENV
    if not os.path.exists(COMET_PY):
        return None, 'unavailable: COMET venv not found at ' + COMET_PY
    if not os.path.exists(COMET_CKPT):
        return None, 'unavailable: checkpoint not found at ' + COMET_CKPT
    if not triples:
        return [], 'ok (no items)'
    gpu = _device()
    env = dict(os.environ)
    env.setdefault('HF_HOME', _cfg.hf_home())
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu is None else str(gpu)
    with tempfile.TemporaryDirectory(prefix='fsd_comet_') as td:
        inp, out = os.path.join(td, 'in.json'), os.path.join(td, 'out.json')
        with open(inp, 'w', encoding='utf-8') as fh:
            json.dump([dict(src=t['src'], mt=t['mt'], ref=t['ref']) for t in triples], fh, ensure_ascii=False)
        cmd = [COMET_PY, '-m', 'fsd_eval.metric_ext._comet_worker', inp, out, COMET_CKPT, str(batch_size),
               '1' if gpu is not None else '0']
        p = subprocess.run(cmd, cwd=EVAL_DIR, env=env, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(out):
            msg = 'error: COMET worker exited %d: %s' % (p.returncode, (p.stderr or '')[-800:])
            print('[comet22] ' + msg, file=sys.stderr)
            return None, msg
        res = json.load(open(out, encoding='utf-8'))
    return res['scores'], 'ok (%s, batch %d)' % ('GPU %d' % gpu if gpu is not None else 'CPU', batch_size)


def system_score(scores):
    return sum(scores) / len(scores) if scores else float('nan')


# imported here, after the helpers, so that metric_ext modules importing them (geval, longform_st) work whichever module
# is imported first (metrics.py imports every metric_ext module at its end)
from ..metrics import metric  # noqa: E402


@metric('comet22')
def comet22(items, results, batch_size=COMET_BATCH, **_):
    triples = []
    for it, r in zip(items, results):
        src = it['score'].get('src')
        if src is None:
            raise KeyError('item %s has no score.src (source transcript) for COMET' % it.get('eval_id'))
        triples.append(dict(src=src, mt=(r.get('parsed') or '') if r['status'] != 'fail' else '', ref=it['gold']))
    scores, status = comet_segment_scores(triples, batch_size)
    if scores is None:
        if not status.startswith('skipped'):
            print('[comet22] ' + status, file=sys.stderr)
        return {'comet22': float('nan'), 'comet22_status': status}
    return {'comet22': system_score(scores), 'comet22_status': status}
