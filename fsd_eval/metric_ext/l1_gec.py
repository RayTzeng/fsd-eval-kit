"""Lane L1 GEC corpus metric.

errant_f05  ERRANT span-based correction F0.5 (errant_compare's default mode), the standard GEC metric (BEA-2019,
            Speak & Improve 2025 SGEC). For each item: source = score.source (the manual fluent transcript),
            reference = item gold (corrected text), hypothesis = the cleaned output (result['text'], '' on failure).
            All three are lower-cased with sentence punctuation removed (apostrophes and hyphens kept), matching
            the challenge's lower-case unpunctuated STM text, then parsed with errant (spaCy en_core_web_sm);
            edits are compared with errant.commands.compare_m2.compareEdits and TP/FP/FN summed over the set
            (computeFScore, beta 0.5). Returns errant_p, errant_r, errant_f05 and the tp/fp/fn counts.
"""
import re

from ..metrics import metric

_ANN = None
_PUNCT = re.compile(r"[^\w\s'\-]")


def _clean(s):
    s = _PUNCT.sub(' ', (s or '').lower().replace('’', "'"))
    return ' '.join(s.split())


def _edits(ann, orig, cor):
    out = {}
    for e in ann.annotate(orig, cor):
        out.setdefault((e.o_start, e.o_end, e.c_str), []).append(e.type)
    return out or {(-1, -1, '-NONE-'): ['noop']}


@metric('errant_f05')
def errant_f05(items, results, **_):
    global _ANN
    import errant
    from errant.commands.compare_m2 import compareEdits, computeFScore
    if _ANN is None:
        _ANN = errant.load('en')
    TP = FP = FN = 0
    for it, r in zip(items, results):
        src = _ANN.parse(_clean(it['score']['source']))
        ref = _ANN.parse(_clean(it['gold']))
        hyp = _ANN.parse(_clean(r.get('text') or '' if r['status'] != 'fail' else ''))
        tp, fp, fn, _ = compareEdits(_edits(_ANN, src, hyp), _edits(_ANN, src, ref))
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    p, rc, f = computeFScore(TP, FP, FN, 0.5)
    return {'errant_f05': f, 'errant_p': p, 'errant_r': rc, 'errant_tp': TP, 'errant_fp': FP, 'errant_fn': FN}
