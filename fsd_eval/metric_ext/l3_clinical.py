"""L3 clinical metrics.

`label_set_f1`: per-label and macro / micro F1 for select-all MCQ items whose options stand for labels
(score.option_labels = raw label per option, aligned with score.options). Each item contributes its gold label
set and its chosen label set (a failure = empty set). Computed with scikit-learn's multilabel f1_score
(average=None / 'macro' / 'micro') over the label list in params.labels, the per-class F1 reported in the
SEP-28k / FluencyBank stuttering literature (Lea et al. 2021; Bayerl et al. 2022).
Keys: macro_f1_labels, micro_f1_labels, f1_<label> for each label.
"""
from ..metrics import metric

_L = 'ABCDEFGHIJ'


@metric('label_set_f1')
def label_set_f1(items, results, labels=(), **_):
    from sklearn.metrics import f1_score
    labels = list(labels)
    Y, P = [], []
    for it, r in zip(items, results):
        sp = it['score']
        ol = sp['option_labels']
        g = {ol[_L.index(x)] for x in sp['gold_letters']}
        p = set()
        if r['status'] != 'fail' and r['parsed']:
            p = {ol[_L.index(x)] for x in r['parsed']}
        Y.append([int(l in g) for l in labels])
        P.append([int(l in p) for l in labels])
    out = {'macro_f1_labels': float(f1_score(Y, P, average='macro', zero_division=0)),
           'micro_f1_labels': float(f1_score(Y, P, average='micro', zero_division=0))}
    for l, v in zip(labels, f1_score(Y, P, average=None, zero_division=0)):
        out['f1_' + l] = float(v)
    return out


@metric('accuracy_by_family')
def accuracy_by_family(items, results, field='family', **_):
    """Accuracy per question family (item[field]); failures count as wrong. Keys acc_<family>."""
    from collections import Counter
    n, k = Counter(), Counter()
    for it, r in zip(items, results):
        f = it.get(field, '?')
        n[f] += 1
        k[f] += r['status'] == 'correct'
    return {'acc_' + f: k[f] / n[f] for f in sorted(n)}
