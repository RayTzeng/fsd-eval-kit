"""FENSE for audio / music / speaking-style captioning (issues round 2, 2026-11-25, Lane 1). Model-based, by user
decision 2026-11-25.

fense(threads=8)
  FENSE (Zhou, Zhang, Wang & Wu, "Can audio captions be evaluated with image caption metrics?", ICASSP 2022), as
  implemented by aac-metrics 0.5.5 (`aac_metrics.functional.fense`, which reproduces the original fense code):
    sbert_sim  cosine similarity of the Sentence-BERT embeddings (paraphrase-TinyBERT-L6-v2) of the output and each
               reference, averaged over the item's references, then over items
    fer        fluency error rate: share of outputs the error checker (echecker_clotho_audiocaps_base) flags with
               probability > 0.9
    fense      per item sbert_sim * (1 - 0.9 * error), averaged over items (the headline; higher is better)
  References = item score.refs, else [gold] (same rule as the caption / caption_long aggregators), so AudioCaps uses
  its 5 human captions and the other units their one reference.
  Failures and empty outputs: a failed item (empty, refusal) or an empty parsed output gets sbert_sim 0, fer 1 and
  fense 0, without a model call. (Fed to the models, an empty string would get a small positive similarity, ~0.1-0.2,
  from the [CLS]/[SEP] embedding; the suite's rule is that an empty hypothesis scores nothing.)
  Full-length inputs (2026-11-25, issues round 2 follow-up; the same rule for all four captioning units):
  standard FENSE truncates, SBERT to its first 128 word pieces and the error checker to its first 64, so on the
  ~300-word JamendoQA descriptions it compared only the openings. Here:
    - SBERT runs with max_seq_length 512 (the BERT position limit); a text still over 512 word pieces is cut into
      sentence chunks of at most 512, whose normalised embeddings are mean-pooled (and re-normalised).
    - The error checker runs per sentence (split after . ! ? and at line breaks; a sentence over 64 word pieces is
      cut at word boundaries into windows of at most 64), and the text's error probability is the max over its
      pieces, so the penalty applies if any sentence is flagged at the standard 0.9 threshold. A text that fits in
      64 word pieces is checked whole.
    Identical to standard FENSE for captions under 128 / 64 word pieces.
  fense_std / sbert_sim_std / fer_std: standard truncated FENSE (aac_metrics.functional.fense, unchanged), kept as a
  secondary for comparability with published numbers.

fense_sectioned(threads=8)  (JamendoQA MusicCaptioning headline, 2026-11-25 follow-up 2)
  Section-wise FENSE: reference and output split into sections by rules (fense_sections.py; no model, no LLM), per
  reference section full-length SBERT cosine x per-section fluency penalty, missing section 0, mean over the
  reference's sections. Returns fense_sectioned / sbert_sim_sectioned / section_coverage / fer_sectioned plus every
  `fense` key, from one worker call (mode "sections").

Runtime
  - aac-metrics lives in its own venv (FSD_AAC_PYTHON, default <kit>/.venvs/fense made by setup.sh: torch 2.5.1,
    aac-metrics 0.5.5), because installing it into the main venv or the COMET venv would upgrade torch / torchmetrics. It is called through a
    subprocess running that venv's python on fsd_eval/metric_ext/_fense_worker.py (leading underscore: metrics.py
    never imports it).
  - Pinned checkpoints, offline: SBERT = sentence-transformers/paraphrase-TinyBERT-L6-v2 at revision SBERT_REV below
    (in the Hugging Face cache, $HF_HOME/hub; if TRANSFORMERS_CACHE is set, the BERT weights are looked up there);
    echecker = ~/.cache/torch/hub/fense_data/echecker_clotho_audiocaps_base.ckpt (aac-metrics checks its SHA-256;
    md5 cecb80558f126601b1d502e4d25de0f1). Always CPU, so the scores are deterministic (about 1 min per 1000 items).
  - FSD_EVAL_SKIP_MODEL_METRICS=1 skips it: fense / sbert_sim / fer are NaN and fense_status says why. If the venv or
    a checkpoint is missing, the same NaN + status (and a stderr line); the rule-based caption metrics are unaffected.
"""
import json
import os
import subprocess
import sys
import tempfile

from .comet import skip_models, SKIP_ENV, EVAL_DIR

from .. import config as _cfg

AAC_PY = _cfg.AAC_PY
SBERT_NAME = 'sentence-transformers/paraphrase-TinyBERT-L6-v2'
SBERT_REV = '68ed8e61dc7009b863c86c2ea2f748e864cd6b34'
# presence check of the pinned SBERT snapshot: under $TRANSFORMERS_CACHE if set (older cache layout), else $HF_HOME/hub
SBERT_DIR = os.path.join(os.environ.get('TRANSFORMERS_CACHE') or _cfg.hf_hub(),
                         'models--sentence-transformers--paraphrase-TinyBERT-L6-v2', 'snapshots', SBERT_REV)
ECHECKER = 'echecker_clotho_audiocaps_base'
ECHECKER_CKPT = os.path.expanduser('~/.cache/torch/hub/fense_data/%s.ckpt' % ECHECKER)

from ..metrics import metric, _hyps_refs  # noqa: E402


ITEM_KEYS = ('fense', 'sbert_sim', 'fer', 'fense_std', 'sbert_sim_std', 'fer_std')
SECTION_KEYS = ('fense_sectioned', 'sbert_sim_sectioned', 'section_coverage', 'fer_sectioned')
EMPTY = dict(fense=0.0, sbert_sim=0.0, fer=1.0, fense_std=0.0, sbert_sim_std=0.0, fer_std=1.0,
             fense_sectioned=0.0, sbert_sim_sectioned=0.0, section_coverage=0.0, fer_sectioned=1.0)


def _nan(status, keys=ITEM_KEYS):
    if not status.startswith('skipped'):
        print('[fense] ' + status, file=sys.stderr)
    out = {k: float('nan') for k in keys}
    out['fense_status'] = status
    return out


def fense_item_scores(cands, mult_refs, threads=8, sections=False):
    """-> ({k: [...] for k in ITEM_KEYS (+ SECTION_KEYS)} or None, status). Empty candidates score 0 / 1 / 0
    (every variant; section_coverage 0)."""
    if skip_models():
        return None, 'skipped (%s=1)' % SKIP_ENV
    for p, what in ((AAC_PY, 'aac venv'), (SBERT_DIR, 'SBERT snapshot'), (ECHECKER_CKPT, 'echecker checkpoint')):
        if not os.path.exists(p):
            return None, 'unavailable: %s not found at %s' % (what, p)
    n = len(cands)
    keys = ITEM_KEYS + (SECTION_KEYS if sections else ())
    out = {k: [EMPTY[k]] * n for k in keys}
    todo = [i for i, c in enumerate(cands) if c.strip()]
    if not todo:
        return out, 'ok (no non-empty outputs)'
    env = dict(os.environ)
    env.setdefault('HF_HOME', _cfg.hf_home())
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['CUDA_VISIBLE_DEVICES'] = ''
    with tempfile.TemporaryDirectory(prefix='fsd_fense_') as td:
        inp, res = os.path.join(td, 'in.json'), os.path.join(td, 'out.json')
        json.dump(dict(cands=[cands[i] for i in todo], mult_refs=[mult_refs[i] for i in todo]),
                  open(inp, 'w', encoding='utf-8'), ensure_ascii=False)
        cmd = [AAC_PY, '-m', 'fsd_eval.metric_ext._fense_worker', inp, res, SBERT_NAME, SBERT_REV, ECHECKER, str(int(threads))]
        if sections:
            cmd.append('sections')
        p = subprocess.run(cmd, cwd=EVAL_DIR, env=env, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(res):
            return None, 'error: FENSE worker exited %d: %s' % (p.returncode, (p.stderr or '')[-800:])
        got = json.load(open(res, encoding='utf-8'))
    for k in out:
        for j, i in enumerate(todo):
            out[k][i] = got[k][j]
    ch = got.get('_chunks', {})
    return out, ('ok (CPU, full-length FENSE + fense_std%s; %d of %d outputs scored by the models, %d empty; '
                 'SBERT %d chunks for %d texts, error checker %d pieces for %d outputs)'
                 % (' + section-wise' if sections else '', len(todo), n, n - len(todo), ch.get('sbert', -1), ch.get('sbert_texts', -1),
                    ch.get('echeck', -1), ch.get('echeck_texts', -1)))


@metric('fense')
def fense(items, results, threads=8, **_):
    hyps, refs = _hyps_refs(items, results)
    hyps = [h if r['status'] != 'fail' else '' for h, r in zip(hyps, results)]
    sc, status = fense_item_scores(hyps, refs, threads)
    if sc is None:
        return _nan(status)
    n = max(len(hyps), 1)
    out = {k: sum(v) / n for k, v in sc.items()}
    out['fense_status'] = status
    return out


@metric('fense_sectioned')
def fense_sectioned(items, results, threads=8, **_):
    """Section-wise FENSE (JamendoQA MusicCaptioning headline, 2026-11-25 follow-up; see _fense_worker.py and
    fense_sections.py): per item the mean over the reference's sections of full-length SBERT cosine x fluency penalty
    per section, a missing section scoring 0. Also returns section_coverage, sbert_sim_sectioned, fer_sectioned and
    every key of the `fense` aggregator (full-length and standard FENSE) from the same worker call."""
    hyps, refs = _hyps_refs(items, results)
    hyps = [h if r['status'] != 'fail' else '' for h, r in zip(hyps, results)]
    sc, status = fense_item_scores(hyps, refs, threads, sections=True)
    if sc is None:
        return _nan(status, SECTION_KEYS + ITEM_KEYS)
    n = max(len(hyps), 1)
    out = {k: sum(sc[k]) / n for k in SECTION_KEYS + ITEM_KEYS}
    out['fense_status'] = status
    return out


# ---- shared task_eval text for the captioning units (builders import these; issues round 2, 2026-11-25)
METRIC = dict(aggregator='fense')
HEADLINE = dict(name='fense', higher_is_better=True)
FULL = ('FENSE (Zhou et al. 2022) with full-length inputs: SBERT max length raised from 128 to 512, and the error '
        'checker applied per sentence; identical to standard FENSE for captions under 128/64 word pieces.')
TEXT = ('**FENSE** (headline; aac-metrics 0.5.5 models, run on CPU with pinned checkpoints), with full-length inputs: per '
        'item, the Sentence-BERT cosine similarity (paraphrase-TinyBERT-L6-v2, max_seq_length raised from 128 to 512; '
        'a text over 512 word pieces is embedded as sentence chunks of at most 512, mean-pooled) between the output '
        'and each reference, averaged over the references, multiplied by (1 - 0.9) = 0.1 when the fluency error checker '
        '(echecker_clotho_audiocaps_base) flags the output with probability > 0.9; the checker reads each sentence '
        'separately (at most 64 word pieces per piece) and the output\'s error probability is the max over its '
        'sentences (a text under 64 word pieces is checked whole); then averaged over items. Identical to standard '
        'FENSE for captions under 128 / 64 word pieces. `sbert_sim` (the similarity alone) and `fer` (share of outputs '
        'flagged as disfluent) are reported beside it, and `fense_std` / `sbert_sim_std` / `fer_std` are standard '
        'FENSE (SBERT truncated to 128 word pieces, the checker to 64), for comparability with published numbers. A '
        'failure (empty, refusal) or an empty output scores FENSE 0 and sbert_sim 0 and counts as a fluency error (in '
        'both variants). Secondaries, the SPIDEr family: ')
WHY = ('FENSE (Zhou et al., "Can audio captions be evaluated with image caption metrics?", ICASSP 2022) is the '
       'human-judgment-aligned captioning metric: on the AudioCaps-Eval and Clotho-Eval human pairwise judgments it '
       'agrees with annotators clearly more often than BLEU, METEOR, CIDEr, SPICE or SPIDEr, and DCASE 2024 Task 6 '
       '(automated audio captioning) ranks systems by it. It is model-based (Sentence-BERT + a BERT fluency checker) '
       'but deterministic with the pinned checkpoints, made the headline by user decision 2026-11-25. ' + FULL +
       ' Standard FENSE (`fense_std`) is kept as a secondary for comparison with published numbers. ')
NOTE = ('Headline changed 2026-11-25 (issues round 2, user decision): SPIDEr -> FENSE (metric_ext/fense.py, subprocess '
        'into the aac-metrics venv; CPU; SBERT revision 68ed8e61, echecker_clotho_audiocaps_base). The SPIDEr '
        'family is kept as secondaries. Items and questions are unchanged. With FSD_EVAL_SKIP_MODEL_METRICS=1 (the '
        'checks) FENSE is NaN and only the SPIDEr family is computed. '
        'FENSE full-length inputs (2026-11-25, follow-up, same rule for the four captioning units): SBERT max_seq_length '
        '128 -> 512 (sentence chunks of at most 512 word pieces, mean-pooled, beyond that) and the error checker run per '
        'sentence (max error probability over sentences, threshold 0.9); standard truncated FENSE kept as fense_std. '
        'Unchanged for captions under 128 / 64 word pieces.')
