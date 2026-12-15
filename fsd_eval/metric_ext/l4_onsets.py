"""Lane L4 aggregator for onset lists (form l4_onsets): onset F-measure with mir_eval matching.

l4_onset_f1(window=None)
  For every item and asked label, reference onsets = score.gold_onsets[label], estimates = parsed[label] (a failed
  item estimates nothing). Matches = mir_eval.util.match_events(ref, est, window) (maximum one-to-one matching
  within +-window; window = the item's score.window when not given). Counts are summed over items:
    onset_f1 / onset_precision / onset_recall   micro over all labels (headline)
    onset_f1_<label>                            micro per label
    onset_f1_macro                              mean of the per-label F1
"""
from collections import defaultdict

import numpy as np

from ..metrics import metric


def _f(tp, nr, ne):
    return 2.0 * tp / (nr + ne) if nr + ne else 0.0


@metric('l4_onset_f1')
def l4_onset_f1(items, results, window=None, **_):
    import mir_eval
    tp, nr, ne = defaultdict(int), defaultdict(int), defaultdict(int)
    for it, r in zip(items, results):
        sp = it['score']
        w = float(window if window is not None else sp.get('window', 0.05))
        for l in sp['labels']:
            ref = np.array(sorted(float(x) for x in sp['gold_onsets'].get(l, [])))
            est = np.array(sorted(float(x) for x in ((r.get('parsed') or {}).get(l, []) if r['status'] != 'fail' else [])))
            tp[l] += len(mir_eval.util.match_events(ref, est, w)) if len(ref) and len(est) else 0
            nr[l] += len(ref)
            ne[l] += len(est)
    T, R, E = sum(tp.values()), sum(nr.values()), sum(ne.values())
    out = {'onset_f1': _f(T, R, E), 'onset_precision': T / E if E else 0.0, 'onset_recall': T / R if R else 0.0}
    per = []
    for l in sorted(nr):
        out['onset_f1_' + l.replace(' ', '_')] = _f(tp[l], nr[l], ne[l])
        if nr[l]:
            per.append(out['onset_f1_' + l.replace(' ', '_')])
    out['onset_f1_macro'] = sum(per) / len(per) if per else 0.0
    return out
