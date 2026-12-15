"""Corpus-level metrics for the FullSpectrum eval suite (runs in the normal venv, not in Pyodide).

An aggregator is fn(items, results, **params) -> {metric_name: value, ...}
    items    the task's eval items (eval.jsonl rows) in order
    results  core.score_item() outputs, aligned with items
Failures follow the user's rule (2026-11-19): a failed item counts as wrong for accuracy / F1, as an empty
hypothesis for WER / BLEU / chrF / ROUGE / caption metrics, and is left out of MAE / RMSE / correlations
(the failure rate is always reported next to them by the runner).

Lanes add aggregators in fsd_eval/metric_ext/<lane>.py with @metric('name').
"""
import importlib
import math
from collections import Counter, defaultdict

METRICS = {}


def metric(name):
    def deco(fn):
        METRICS[name] = fn
        return fn
    return deco


def _ok(r):
    return r['status'] == 'correct'


# ---------------------------------------------------------------- right / wrong forms

@metric('accuracy')
def accuracy(items, results, **_):
    """Share of items scored correct; failures count as wrong."""
    return {'accuracy': sum(map(_ok, results)) / max(len(results), 1)}


def gold_class(item):
    """Class name of an item for per-class metrics: label form -> gold_label; MCQ -> gold option text;
    yes/no -> yes/no; otherwise score.gold_class (lanes may set it explicitly)."""
    sp = item['score']
    if 'gold_class' in sp:
        return sp['gold_class']
    if sp['form'] == 'label':
        return sp['gold_label']
    if sp['form'] == 'mcq_single':
        return sp['options']['ABCDEFGHIJ'.index(sp['gold_letter'])]
    if sp['form'] == 'yesno':
        return sp['gold_yesno']
    raise KeyError('item %s has no class for per-class metrics' % item.get('eval_id'))


def pred_class(item, r):
    sp = item['score']
    if r['status'] == 'fail':
        return None
    if sp['form'] == 'mcq_single':
        p = sp['options']['ABCDEFGHIJ'.index(r['parsed'])]
        return sp.get('class_of_option', {}).get(p, p)
    return r['parsed']


@metric('macro_f1')
def macro_f1(items, results, **_):
    """Macro-averaged F1 over the gold classes present (sklearn 'macro' on the gold label set);
    a failure is a prediction of no class. For MCQ items the class is the option text."""
    tp, fp, fn = Counter(), Counter(), Counter()
    classes = set()
    for it, r in zip(items, results):
        g, p = gold_class(it), pred_class(it, r)
        classes.add(g)
        if p == g:
            tp[g] += 1
        else:
            fn[g] += 1
            if p is not None:
                fp[p] += 1
    f = []
    for c in classes:
        d = 2 * tp[c] + fp[c] + fn[c]
        f.append(2 * tp[c] / d if d else 0.0)
    return {'macro_f1': sum(f) / max(len(f), 1)}


@metric('balanced_accuracy')
def balanced_accuracy(items, results, **_):
    """Unweighted average recall over gold classes (UA in emotion recognition)."""
    n, k = Counter(), Counter()
    for it, r in zip(items, results):
        g = gold_class(it)
        n[g] += 1
        k[g] += _ok(r)
    return {'balanced_accuracy': sum(k[c] / n[c] for c in n) / max(len(n), 1)}


@metric('binary_f1')
def binary_f1(items, results, positive='yes', **_):
    """F1 of the positive class for yes/no detection tasks (failure = predicted negative)."""
    tp = fp = fn = 0
    for it, r in zip(items, results):
        g = gold_class(it) == positive
        p = r['status'] != 'fail' and pred_class(it, r) == positive
        tp += g and p
        fp += (not g) and p
        fn += g and not p
    d = 2 * tp + fp + fn
    return {'f1_' + str(positive): 2 * tp / d if d else 0.0}


@metric('set_scores')
def set_scores(items, results, **_):
    """Multi-answer MCQ: exact-set accuracy plus mean per-item F1 (example-based F1); failures score 0."""
    ex = [1.0 if _ok(r) else 0.0 for r in results]
    f1 = [r['value'] if r['status'] != 'fail' and r['value'] is not None else 0.0 for r in results]
    n = max(len(results), 1)
    return {'exact_set_accuracy': sum(ex) / n, 'example_f1': sum(f1) / n}


# ---------------------------------------------------------------- numbers

def _pairs(items, results):
    g, p = [], []
    for it, r in zip(items, results):
        if r['status'] != 'fail' and r['parsed'] is not None:
            g.append(float(it['score']['gold_value']))
            p.append(float(r['parsed']))
    return g, p


@metric('regression')
def regression(items, results, **_):
    """MAE, RMSE, Pearson (LCC) and Spearman (SRCC) on parsed items only; also accuracy within the item's
    tolerance (failures = wrong) as 'within_tol'."""
    from scipy.stats import pearsonr, spearmanr
    g, p = _pairs(items, results)
    out = {'within_tol': sum(map(_ok, results)) / max(len(results), 1), 'n_parsed': len(g)}
    if g:
        e = [abs(a - b) for a, b in zip(g, p)]
        out['mae'] = sum(e) / len(e)
        out['rmse'] = math.sqrt(sum(x * x for x in e) / len(e))
        if len(set(g)) > 1 and len(set(p)) > 1:
            out['pcc'] = float(pearsonr(g, p)[0])
            out['srcc'] = float(spearmanr(g, p)[0])
        else:
            out['pcc'] = out['srcc'] = float('nan')
    return out


# ---------------------------------------------------------------- edit-distance text

@metric('error_rate')
def error_rate(items, results, name='wer', **_):
    """Corpus error rate = total (S+D+I) / total reference tokens (the standard 'corpus WER', not the mean of
    per-utterance rates). Failures were already scored as empty hypotheses by core."""
    E = sum(r['errors'] for r in results)
    N = sum(r['ref_len'] for r in results)
    S = sum(r['sub'] for r in results)
    D = sum(r['dele'] for r in results)
    I = sum(r['ins'] for r in results)
    return {name: E / max(N, 1), name + '_sub': S / max(N, 1), name + '_del': D / max(N, 1),
            name + '_ins': I / max(N, 1)}


@metric('error_rate_pc')
def error_rate_pc(items, results, name='pc_wer', **_):
    """Corpus case- and punctuation-sensitive error rate (PC-WER / PC-CER / PC-MER) from forms that report
    errors_pc / ref_len_pc (core text_edit with pc=True, and lane forms that follow the same fields). Failures were
    scored as empty hypotheses by the form."""
    E = sum(r.get('errors_pc', 0) for r in results)
    N = sum(r.get('ref_len_pc', 0) for r in results)
    out = {name: E / max(N, 1)}
    if all('sub_pc' in r for r in results):
        out[name + '_sub'] = sum(r['sub_pc'] for r in results) / max(N, 1)
        out[name + '_del'] = sum(r['dele_pc'] for r in results) / max(N, 1)
        out[name + '_ins'] = sum(r['ins_pc'] for r in results) / max(N, 1)
    return out


# ---------------------------------------------------------------- free-text generation

def _hyps_refs(items, results):
    hyps, refs = [], []
    for it, r in zip(items, results):
        hyps.append(r['parsed'] or '')
        rr = it['score'].get('refs') or [it['gold']]
        refs.append(rr)
    return hyps, refs


@metric('bleu_chrf')
def bleu_chrf(items, results, tokenize='13a', chrf_word_order=0, **_):
    """sacrebleu corpus BLEU (default 13a tokeniser; 'zh' for Chinese targets, 'ja-mecab' needs mecab) and
    chrF (chrF++ when chrf_word_order=2)."""
    import sacrebleu
    hyps, refs = _hyps_refs(items, results)
    k = max(len(r) for r in refs)
    streams = [[r[i] if i < len(r) else r[0] for r in refs] for i in range(k)]
    bleu = sacrebleu.corpus_bleu(hyps, streams, tokenize=tokenize)
    chrf = sacrebleu.corpus_chrf(hyps, streams, word_order=chrf_word_order)
    return {'bleu': bleu.score, 'chrf': chrf.score}


@metric('rouge')
def rouge(items, results, use_stemmer=True, **_):
    """Mean ROUGE-1/2/L F1 (rouge_score, Porter stemmer); multi-reference = best reference per item."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=use_stemmer)
    hyps, refs = _hyps_refs(items, results)
    tot = defaultdict(float)
    for h, rr in zip(hyps, refs):
        best = {}
        for ref in rr:
            s = sc.score(ref, h)
            for k, v in s.items():
                best[k] = max(best.get(k, 0.0), v.fmeasure)
        for k, v in best.items():
            tot[k] += v
    n = max(len(hyps), 1)
    return {k: v / n for k, v in tot.items()}


@metric('caption')
def caption(items, results, spice=True, **_):
    """COCO caption metrics via pycocoevalcap with PTB tokenisation: BLEU-1..4, METEOR, ROUGE-L, CIDEr-D,
    SPICE and SPIDEr = (CIDEr-D + SPICE) / 2 (DCASE / AudioCaps / Clotho protocol). Needs Java."""
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    hyps, refs = _hyps_refs(items, results)
    gts = {i: [{'caption': c} for c in rr] for i, rr in enumerate(refs)}
    res = {i: [{'caption': h if h.strip() else ' '}] for i, h in enumerate(hyps)}
    tok = PTBTokenizer()
    gts, res = tok.tokenize(gts), tok.tokenize(res)
    res = {k: (v if v and v[0].strip() else ['']) for k, v in res.items()}
    out = {}
    b, _ = Bleu(4).compute_score(gts, res)
    for i, v in enumerate(b):
        out['bleu_%d' % (i + 1)] = v
    out['meteor'] = Meteor().compute_score(gts, res)[0]
    out['rouge_l'] = Rouge().compute_score(gts, res)[0]
    out['cider_d'] = Cider().compute_score(gts, res)[0]
    if spice:
        from pycocoevalcap.spice.spice import Spice
        out['spice'] = Spice().compute_score(gts, res)[0]
        out['spider'] = (out['cider_d'] + out['spice']) / 2
    return out


# ---------------------------------------------------------------- lane extensions

import os as _os

for _f in sorted(_os.listdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'metric_ext'))):
    if _f.endswith('.py') and not _f.startswith('_'):
        importlib.import_module('fsd_eval.metric_ext.' + _f[:-3])


def compute(spec_metrics, items, results):
    """Run every aggregator listed in task_eval.json 'metrics' and merge their outputs."""
    out = {}
    for m in spec_metrics:
        fn = METRICS[m['aggregator']]
        out.update(fn(items, results, **(m.get('params') or {})))
    return out
