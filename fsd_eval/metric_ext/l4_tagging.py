"""Lane L4 aggregators for closed multi-label tagging (mcq_multi items).

l4_option_f1: every option shown in an item is one binary present/absent decision (gold = option letter in
gold_letters, prediction = letter chosen). Options that were not shown are not decisions (unknown, not negative).
    option_micro_f1  sklearn binary F1 over all shown (item, option) decisions pooled;
    option_macro_f1  mean over labels (option texts) that are correct at least once of sklearn F1 computed on
                     that label's shown decisions (labels never correct have undefined F1 and are skipped);
    n_labels_macro   number of labels in the macro mean.
A failed item selects nothing (all its options predicted absent).
"""
from collections import defaultdict

from ..metrics import metric

LETTERS = 'ABCDEFGHIJ'


@metric('l4_option_f1')
def option_f1(items, results, **_):
    from sklearn.metrics import f1_score
    yt, yp = [], []
    per = defaultdict(lambda: ([], []))
    for it, r in zip(items, results):
        sp = it['score']
        g = set(sp['gold_letters'])
        p = set(r['parsed'] or []) if r['status'] != 'fail' else set()
        for i, o in enumerate(sp['options']):
            L = LETTERS[i]
            t, q = int(L in g), int(L in p)
            yt.append(t)
            yp.append(q)
            per[o][0].append(t)
            per[o][1].append(q)
    out = {'option_micro_f1': float(f1_score(yt, yp, zero_division=0)) if yt else 0.0}
    vals = [float(f1_score(t, q, zero_division=0)) for t, q in per.values() if any(t)]
    out['option_macro_f1'] = sum(vals) / len(vals) if vals else 0.0
    out['n_labels_macro'] = len(vals)
    return out
