"""G-Eval for speech summarisation with a LOCAL judge (issues round 2, 2026-11-25, Lane 1): the headline of the three
summarisation units (MediaSum Concise / Detailed SpeechSummarization, Spoken-DREAM SpeechDialogueSummarization), with
ROUGE as the secondary. Model-based, by user decision 2026-11-25. Replaces the 2026-11-24 claude-sonnet-5 API judge.

geval(judge_model='Qwen/Qwen3.5-27B', revision=JUDGE_REV, max_new_tokens=8, n_gpus=2)
  G-Eval (Liu et al., EMNLP 2023, "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment"): the judge reads one
  dimension's prompt (task introduction, evaluation criteria, evaluation steps, then the source document and the
  summary) and answers with a 1-5 score. The four SummEval dimensions are judged separately:
    geval_coherence, geval_consistency, geval_fluency, geval_relevance   mean score over items (1-5)
    geval_mean            mean of the four (the HEADLINE; higher is better)
    geval_n_judged, geval_weighted_share, geval_judge_unparsed, geval_judge_model, geval_status
  Score of one judgment (as in the paper, "where the logits allow it"): at the first generated token that is one of
  the digits 1-5, the judge's next-token probabilities of the five digits, renormalised over them, give the
  probability-weighted score sum_k k * p(k). If no generated token is a 1-5 digit, the first 1-5 number in the greedy
  reply is used as an integer score (counted in 1 - geval_weighted_share); if there is none, the judgment is left out
  of that dimension's mean (geval_judge_unparsed).
  Source document: the unit's geval_sources.jsonl ({"eval_id", "document"}: the speaker-attributed transcript of the
  recording, written by the builder), because the text judge cannot hear the audio. Prompts: the unit's
  geval_prompt.json (written by the builder from PROMPTS below). A failure or an empty output scores 1 on every
  dimension without a judge call. Fluency uses 1-5 (the paper used 1-3), so that all four share one scale.

Judge: Qwen3.5-27B (snapshot JUDGE_REV in the shared HF cache), transformers (AutoModelForCausalLM = the text-only
Qwen3_5ForCausalLM), bf16, chat template with thinking disabled, batch size 1, greedy decoding (do_sample=False, i.e.
temperature 0), at most 8 new tokens. Runs in a subprocess (metric_ext/_geval_worker.py, standalone):
  - local (default): the current python (or FSD_EVAL_JUDGE_PYTHON), on CUDA_VISIBLE_DEVICES = the chosen GPUs;
  - FSD_EVAL_JUDGE_HOST=<host> (run_eval --judge-host): over ssh on that host, with the worker and its inputs staged in
    FSD_EVAL_JUDGE_STAGE (a folder both machines see, e.g. shared NFS) and the python FSD_EVAL_JUDGE_PYTHON on that host
    (default 'python3'; torch 2.5.1, transformers 5.18.0 were used). HF_HOME is passed as set here.
GPUs: FSD_EVAL_JUDGE_GPUS (run_eval --judge-gpus) = 'auto' (the n_gpus idle GPUs with the least memory used; idle = no
compute process, < 500 MiB, < 5 % utilisation, as for COMET; re-checked for up to 60 s), a list '0,1' (used only if
every one is idle), or 'cpu'
(only sensible for a small judge, e.g. FSD_EVAL_JUDGE_MODEL=Qwen/Qwen3.5-9B for a code-path test). A busy GPU is never
shared or preempted: when not enough GPUs are idle, nothing is judged and geval_status says why (no CPU fallback for
the 27B judge, which would take days).
Reproducibility: greedy, batch 1, fixed weights and prompts, so a re-run on the same hardware and library versions
gives the same judgments (GPU kernels can differ in the last bits across GPU models; the probability-weighted score
moves by far less than its 0.01 report precision then). Every judgment is cached in FSD_EVAL_JUDGE_CACHE (run_eval sets
<out>/geval_cache.jsonl), keyed on md5(model | revision | dimension | full prompt), so re-scoring the same outputs is
exact and free.

When it runs: ONLY when FSD_EVAL_LLM_JUDGE=1 (run_eval --llm-judge sets it) and FSD_EVAL_SKIP_MODEL_METRICS is not set.
Otherwise every geval_* value is NaN and geval_status says why, so check_cases and a default report never load a model.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from ..metrics import metric
from .comet import skip_models, SKIP_ENV

EVAL_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_geval_worker.py')
ENABLE_ENV = 'FSD_EVAL_LLM_JUDGE'
CACHE_ENV = 'FSD_EVAL_JUDGE_CACHE'
GPUS_ENV = 'FSD_EVAL_JUDGE_GPUS'
HOST_ENV = 'FSD_EVAL_JUDGE_HOST'
PY_ENV = 'FSD_EVAL_JUDGE_PYTHON'
MODEL_ENV = 'FSD_EVAL_JUDGE_MODEL'          # override for code-path tests only (e.g. Qwen/Qwen3.5-9B)
REV_ENV = 'FSD_EVAL_JUDGE_REVISION'
from .. import config as _cfg

HUB = _cfg.hf_hub()
STAGE = _cfg.JUDGE_STAGE
LOCAL_PY = sys.executable
REMOTE_PY = 'python3'
TASKS_DIR = _cfg.eval_dir() + 'tasks'      # geval_prompt.json / geval_sources.jsonl live in tasks/<key>/
JUDGE_MODEL = 'Qwen/Qwen3.5-27B'
JUDGE_REV = 'fc05daec18b0a78c049392ed2e771dde82bdf654'
DIMS = ('coherence', 'consistency', 'fluency', 'relevance')

_INTRO = ('You will be given one summary written for a recording of a spoken conversation (an interview or a '
          'dialogue). A transcript of the recording is given as the source document.\n\n'
          'Your task is to rate the summary on one metric.\n\n'
          'Please make sure you read and understand these instructions carefully. Please keep this document open while '
          'reviewing, and refer to it as needed.\n\n')
_TAIL = ('\n\nExample:\n\n\nSource Text:\n\n{document}\n\n\nSummary:\n\n{summary}\n\n\n'
         'Evaluation Form (scores ONLY):\n\n- {Dim}: (answer with a single number from 1 to 5)')
PROMPTS = {
    'coherence': _INTRO + (
        'Evaluation Criteria:\n\n'
        'Coherence (1-5) - the collective quality of all sentences. The summary should be well-structured and '
        'well-organized. The summary should not just be a heap of related information, but should build from sentence '
        'to sentence to a coherent body of information about a topic.\n\n'
        'Evaluation Steps:\n\n'
        '1. Read the transcript carefully and identify the main topic and key points.\n'
        '2. Read the summary and compare it to the transcript. Check if the summary covers the main topic and key '
        'points of the conversation, and if it presents them in a clear and logical order.\n'
        '3. Assign a score for coherence on a scale of 1 to 5, where 1 is the lowest and 5 is the highest based on the '
        'Evaluation Criteria.') + _TAIL,
    'consistency': _INTRO + (
        'Evaluation Criteria:\n\n'
        'Consistency (1-5) - the factual alignment between the summary and the summarized source. A factually '
        'consistent summary contains only statements that are entailed by the source document. Annotators were also '
        'asked to penalize summaries that contained hallucinated facts.\n\n'
        'Evaluation Steps:\n\n'
        '1. Read the transcript carefully and identify the main facts and details it presents.\n'
        '2. Read the summary and compare it to the transcript. Check if the summary contains any factual errors that '
        'are not supported by the transcript.\n'
        '3. Assign a score for consistency based on the Evaluation Criteria.') + _TAIL,
    'fluency': _INTRO + (
        'Evaluation Criteria:\n\n'
        'Fluency (1-5): the quality of the summary in terms of grammar, spelling, punctuation, word choice, and '
        'sentence structure.\n\n'
        '- 1: Poor. The summary has many errors that make it hard to understand or sound unnatural.\n'
        '- 3: Fair. The summary has some errors that affect the clarity or smoothness of the text, but the main points '
        'are still comprehensible.\n'
        '- 5: Good. The summary has few or no errors and is easy to read and follow.\n\n'
        'Evaluation Steps:\n\n'
        '1. Read the summary and judge its grammar, spelling, punctuation, word choice and sentence structure.\n'
        '2. Assign a score for fluency on a scale of 1 to 5 based on the Evaluation Criteria.') + _TAIL,
    'relevance': _INTRO + (
        'Evaluation Criteria:\n\n'
        'Relevance (1-5) - selection of important content from the source. The summary should include only important '
        'information from the source document. Annotators were instructed to penalize summaries which contained '
        'redundancies and excess information.\n\n'
        'Evaluation Steps:\n\n'
        '1. Read the summary and the transcript carefully.\n'
        '2. Compare the summary to the transcript and identify the main points of the conversation.\n'
        '3. Assess how well the summary covers the main points of the conversation, and how much irrelevant or '
        'redundant information it contains.\n'
        '4. Assign a relevance score from 1 to 5.') + _TAIL,
}


def model_dir(model, rev):
    d = os.path.join(HUB, 'models--' + model.replace('/', '--'), 'snapshots')
    if rev is None and os.path.isdir(d):
        revs = sorted(os.listdir(d))
        rev = revs[0] if len(revs) == 1 else None
    return os.path.join(d, rev or 'MISSING')


def write_unit_files(key, items, document_of):
    """Builder helper: write tasks/<key>/geval_prompt.json and geval_sources.jsonl (document_of(item) -> text)."""
    d = os.path.join(TASKS_DIR, key)
    json.dump(dict(method='G-Eval (Liu et al., 2023), SummEval dimensions, 1-5 scale, probability-weighted score; local '
                          'judge %s (revision %s), greedy, thinking off; see fsd_eval/metric_ext/geval.py'
                          % (JUDGE_MODEL, JUDGE_REV),
                   judge=dict(model=JUDGE_MODEL, revision=JUDGE_REV, decoding='greedy (do_sample=False), batch 1, '
                              'max_new_tokens 8, chat template user turn, enable_thinking=False'),
                   placeholders=['{document}', '{summary}', '{Dim}'], prompts=PROMPTS),
              open(os.path.join(d, 'geval_prompt.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    with open(os.path.join(d, 'geval_sources.jsonl'), 'w', encoding='utf-8') as fh:
        for it in items:
            fh.write(json.dumps(dict(eval_id=it['eval_id'], document=document_of(it)), ensure_ascii=False) + '\n')


def enabled():
    return os.environ.get(ENABLE_ENV, '').strip() in ('1', 'true', 'True') and not skip_models()


def _idle_gpus(host=None):
    """Idle GPU indices on this machine or on `host` (ssh), least memory used first; None if nvidia-smi fails."""
    pre = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', host] if host else []
    try:
        q = subprocess.run(pre + ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
        a = subprocess.run(pre + ['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if q.returncode != 0:
        return None
    busy = {l.strip() for l in a.stdout.splitlines() if l.strip()}
    idle = []
    for l in q.stdout.splitlines():
        p = [x.strip() for x in l.split(',')]
        try:
            idx, uuid, mem, util = int(p[0]), p[1], float(p[2]), float(p[3])
        except (ValueError, IndexError):
            continue
        if uuid not in busy and mem < 500 and util < 5:
            idle.append((mem, idx))
    return [i for _, i in sorted(idle)]


def _choose_device(n_gpus, host):
    """-> ('cuda', '0,1') / ('cpu', '') or (None, reason)."""
    want = os.environ.get(GPUS_ENV, 'auto').strip().lower() or 'auto'
    if want == 'cpu':
        return 'cpu', ''
    import time
    need = n_gpus if want == 'auto' else len([x for x in want.split(',') if x.strip()])
    for attempt in range(7):     # a judge run that just ended can take a few seconds to release its GPUs
        idle = _idle_gpus(host)
        if idle is None:
            return None, 'nvidia-smi failed on %s' % (host or 'this machine')
        ok = len(idle) >= need if want == 'auto' else all(int(x) in idle for x in want.split(',') if x.strip())
        if ok or attempt == 6:
            break
        time.sleep(10)
    if want == 'auto':
        if len(idle) < n_gpus:
            return None, 'only %d idle GPU(s) on %s, %d needed' % (len(idle), host or 'this machine', n_gpus)
        return 'cuda', ','.join(map(str, sorted(idle[:n_gpus])))
    asked = [int(x) for x in want.split(',') if x.strip()]
    busy = [g for g in asked if g not in idle]
    if busy:
        return None, 'requested GPU(s) %s busy on %s (never shared)' % (busy, host or 'this machine')
    return 'cuda', ','.join(map(str, asked))


def _run_worker(requests, mdir, max_new_tokens, device, gpus, host):
    """-> (list of result dicts, status). Results of a crashed run are returned as far as they got."""
    cfg = dict(model_dir=mdir, max_new_tokens=max_new_tokens, device=device, requests=requests)
    env = dict(HF_HOME=_cfg.hf_home(), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=gpus)
    if host:
        os.makedirs(STAGE, exist_ok=True)
        td = tempfile.mkdtemp(prefix='run_', dir=STAGE)
        py = os.environ.get(PY_ENV) or REMOTE_PY
    else:
        td = tempfile.mkdtemp(prefix='fsd_geval_')
        py = os.environ.get(PY_ENV) or LOCAL_PY
    try:
        inp, out = os.path.join(td, 'in.json'), os.path.join(td, 'out.jsonl')
        shutil.copy(WORKER, os.path.join(td, '_geval_worker.py'))
        json.dump(cfg, open(inp, 'w', encoding='utf-8'), ensure_ascii=False)
        if host:
            envs = ' '.join('%s=%s' % kv for kv in env.items())
            cmd = ['ssh', '-o', 'BatchMode=yes', host, 'cd %s && env %s %s _geval_worker.py in.json out.jsonl'
                   % (td, envs, py)]
            p = subprocess.run(cmd, capture_output=True, text=True)
        else:
            e = dict(os.environ)
            e.update(env)
            p = subprocess.run([py, os.path.join(td, '_geval_worker.py'), inp, out], env=e, capture_output=True,
                               text=True)
        res = []
        if os.path.exists(out):
            res = [json.loads(l) for l in open(out, encoding='utf-8') if l.strip()]
        if p.returncode != 0:
            msg = 'error: judge worker exited %d after %d of %d judgments: %s' % (
                p.returncode, len(res), len(requests), (p.stderr or '')[-800:])
            print('[geval] ' + msg, file=sys.stderr)
            return res, msg
        return res, 'ok'
    finally:
        shutil.rmtree(td, ignore_errors=True)


def judgment_score(rec):
    """-> (score, kind): the probability-weighted score at the first 1-5 digit token, else the greedy integer."""
    if rec.get('probs'):
        return sum((k + 1) * p for k, p in enumerate(rec['probs'])), 'weighted'
    m = re.search(r'\b([1-5])(?:\.\d+)?\b', rec.get('reply') or '')
    if m:
        return int(m.group(1)), 'greedy'
    return None, 'unparsed'


def _nan(status, model):
    out = {'geval_' + dm: float('nan') for dm in DIMS}
    out.update(geval_mean=float('nan'), geval_judge_model=model, geval_status=status)
    return out


@metric('geval')
def geval(items, results, judge_model=JUDGE_MODEL, revision=JUDGE_REV, max_new_tokens=8, n_gpus=2, **_):
    if os.environ.get(MODEL_ENV):
        judge_model, revision = os.environ[MODEL_ENV], os.environ.get(REV_ENV) or None
    if skip_models():
        return _nan('skipped (%s=1)' % SKIP_ENV, judge_model)
    if not enabled():
        return _nan('not run (needs run_eval --llm-judge)', judge_model)
    if not items:
        return _nan('no items', judge_model)
    mdir = model_dir(judge_model, revision)
    revision = os.path.basename(mdir)
    host = os.environ.get(HOST_ENV, '').strip() or None
    if not host and not os.path.isdir(mdir):
        return _nan('unavailable: judge snapshot not found at ' + mdir, judge_model)
    d = os.path.join(TASKS_DIR, items[0]['key'])
    prompts = json.load(open(os.path.join(d, 'geval_prompt.json'), encoding='utf-8'))['prompts']
    docs = {}
    with open(os.path.join(d, 'geval_sources.jsonl'), encoding='utf-8') as fh:
        for l in fh:
            x = json.loads(l)
            docs[x['eval_id']] = x['document']
    cache_f = os.environ.get(CACHE_ENV)
    cache = {}
    if cache_f and os.path.exists(cache_f):
        for l in open(cache_f, encoding='utf-8'):
            x = json.loads(l)
            if 'probs' in x or 'digit_step' in x:      # local-judge records only (the old API cache had {k, reply})
                cache[x['k']] = x
    plan, todo = [], {}
    for it, r in zip(items, results):
        summ = (r.get('parsed') or '').strip() if r['status'] != 'fail' else ''
        for dm in DIMS:
            if not summ:
                plan.append((dm, None))
                continue
            p = prompts[dm].replace('{document}', docs[it['eval_id']]).replace('{summary}', summ) \
                .replace('{Dim}', dm.capitalize())
            k = hashlib.md5(('%s|%s|%s|%s' % (judge_model, revision, dm, p)).encode()).hexdigest()
            plan.append((dm, k))
            if k not in cache and k not in todo:
                todo[k] = dict(k=k, prompt=p, dim=dm, eval_id=it['eval_id'])
    status = 'ok (all %d judgments cached)' % sum(k is not None for _, k in plan)
    if todo:
        device, gpus = _choose_device(n_gpus, host)
        if device is None:
            return _nan('not run: ' + gpus, judge_model)
        res, st = _run_worker([dict(k=v['k'], prompt=v['prompt']) for v in todo.values()], mdir, max_new_tokens,
                              device, gpus, host)
        cfh = open(cache_f, 'a', encoding='utf-8') if cache_f else None
        try:
            for rec in res:
                v = todo[rec['k']]
                rec = dict(rec, model=judge_model, revision=revision, dim=v['dim'], eval_id=v['eval_id'])
                cache[rec['k']] = rec
                if cfh:
                    cfh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        finally:
            if cfh:
                cfh.close()
        if st != 'ok':
            return _nan(st, judge_model)
        status = 'ok (%d judged on %s%s, %d cached)' % (len(res), host + ' ' if host else '',
                                                       'GPU ' + gpus if device == 'cuda' else 'CPU',
                                                       sum(k is not None for _, k in plan) - len(res))
    sums = {dm: [] for dm in DIMS}
    kinds = {'weighted': 0, 'greedy': 0, 'unparsed': 0}
    for dm, k in plan:
        if k is None:
            sums[dm].append(1)
            continue
        s, kind = judgment_score(cache[k])
        kinds[kind] += 1
        if s is not None:
            sums[dm].append(s)
    out = {'geval_' + dm: (sum(v) / len(v) if v else float('nan')) for dm, v in sums.items()}
    out['geval_mean'] = sum(out['geval_' + dm] for dm in DIMS) / len(DIMS)
    out['geval_n_judged'] = len(items)
    n_j = sum(kinds.values())
    out['geval_weighted_share'] = kinds['weighted'] / n_j if n_j else float('nan')
    out['geval_judge_unparsed'] = kinds['unparsed']
    out['geval_judge_model'] = '%s@%s' % (judge_model, revision[:8])
    out['geval_status'] = status
    print('[geval] %d items x %d dimensions, judge %s: %s' % (len(items), len(DIMS), judge_model, status), file=sys.stderr)
    return out
