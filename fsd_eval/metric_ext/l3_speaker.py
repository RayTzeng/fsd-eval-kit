"""L3 speaker-attribute metrics.

`collapsed_accuracy(groups=..., name=...)`: accuracy and balanced accuracy after mapping each fine class to a
coarser decision, e.g. the 3-way spoofing-aware verification verdict (same / different / synthetic) collapsed to
the accept / reject decision of a spoofing-aware speaker verification system (SASV challenge 2022: accept only
target bona fide trials). groups = {coarse: [fine, ...]}. Classes come from metrics.gold_class / pred_class;
a failure counts as wrong. Keys: <name>_accuracy, <name>_balanced_accuracy.
"""
from collections import Counter

from ..metrics import gold_class, metric, pred_class


@metric('collapsed_accuracy')
def collapsed_accuracy(items, results, groups=None, name='collapsed', **_):
    to = {f: c for c, fs in (groups or {}).items() for f in fs}
    n, k, ok = Counter(), Counter(), 0
    for it, r in zip(items, results):
        g = to.get(gold_class(it))
        p = pred_class(it, r)
        hit = p is not None and to.get(p) == g
        ok += hit
        n[g] += 1
        k[g] += hit
    return {name + '_accuracy': ok / max(len(results), 1),
            name + '_balanced_accuracy': sum(k[c] / n[c] for c in n) / max(len(n), 1)}


@metric('subset_accuracy')
def subset_accuracy(items, results, field='subset', value=True, name='subset', **_):
    """Accuracy and balanced accuracy on the items whose item[field] == value (e.g. a class-balanced view of a
    naturally skewed test set). Keys: <name>_accuracy, <name>_balanced_accuracy, <name>_n."""
    n, k, ok, tot = Counter(), Counter(), 0, 0
    for it, r in zip(items, results):
        if it.get(field) != value:
            continue
        g = gold_class(it)
        hit = r['status'] == 'correct'
        tot += 1
        ok += hit
        n[g] += 1
        k[g] += hit
    return {name + '_accuracy': ok / tot if tot else float('nan'),
            name + '_balanced_accuracy': sum(k[c] / n[c] for c in n) / len(n) if n else float('nan'),
            name + '_n': tot}
