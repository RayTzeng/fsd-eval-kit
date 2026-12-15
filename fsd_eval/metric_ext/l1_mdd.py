"""Lane L1 detection metric for select-all items.

detection_prf  micro precision / recall / F1 pooled over every option shown, treating each option as a binary
               detect decision (selected = detected). Reads the mcq_multi per-item counts tp / n_pred / n_gold;
               a failure detects nothing (tp 0, n_pred 0, its gold options count as misses). Used for word-level
               mispronunciation detection (L2-Arctic).
"""
from ..metrics import metric


@metric('detection_prf')
def detection_prf(items, results, **_):
    tp = npred = ngold = 0
    for it, r in zip(items, results):
        g = len(it['score'].get('gold_letters') or [])
        ngold += g
        if r['status'] == 'fail':
            continue
        if r.get('n_pred') is None:          # mcq_multi "None" answer path
            continue
        tp += r['tp']
        npred += r['n_pred']
    p = tp / npred if npred else 0.0
    rc = tp / ngold if ngold else 0.0
    f = 2 * p * rc / (p + rc) if p + rc else 0.0
    return {'detection_precision': p, 'detection_recall': rc, 'detection_f1': f}
