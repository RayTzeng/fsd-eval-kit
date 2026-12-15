"""L3 affect metrics.

`weighted_f1`: support-weighted F1 over the gold classes (scikit-learn f1_score(average='weighted')),
the headline metric of the MELD / IEMOCAP conversational emotion literature (e.g. MELD, Poria et al. 2019;
DialogueRNN; COSMIC). Per-item classes come from metrics.gold_class / pred_class, so it works for
mcq_single (class = option text), label and yesno items. A failure is a prediction of a class outside
the gold set, i.e. a false negative for its gold class and no false positive anywhere.
"""
from ..metrics import gold_class, metric, pred_class

_FAIL = '\x00fail'


@metric('weighted_f1')
def weighted_f1(items, results, **_):
    from sklearn.metrics import f1_score
    y, yp = [], []
    for it, r in zip(items, results):
        y.append(gold_class(it))
        p = pred_class(it, r)
        yp.append(_FAIL if p is None else p)
    labels = sorted(set(y))
    return {'weighted_f1': float(f1_score(y, yp, labels=labels, average='weighted', zero_division=0))}


@metric('within1_accuracy')
def within1_accuracy(items, results, **_):
    """Share of ALL items whose number is within 1 scale point of the gold (number form with tol=1, so it is the
    share scored 'correct'); failures count as wrong. Per item['group'] as within1_accuracy_<group>."""
    from collections import Counter
    n, k = Counter(), Counter()
    for it, r in zip(items, results):
        for g in ('all', it.get('group')):
            if g is None:
                continue
            n[g] += 1
            k[g] += r['status'] == 'correct'
    out = {'within1_accuracy': k['all'] / max(n['all'], 1)}
    for g in sorted(x for x in n if x != 'all'):
        out['within1_accuracy_' + g] = k[g] / n[g]
    return out
