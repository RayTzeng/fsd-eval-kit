"""Lane L4 (group C) aggregator for form l4_c_change (change or no change, plus the change time).

l4_c_change -> change_precision / change_recall / change_f1 (sklearn binary scores, positive = "the clip changes";
a failure counts as the wrong decision: a miss on a change item, a false alarm on a no-change item),
time_mae (seconds, over change items answered with a time; distance to the [cut, b_start] span, 0 inside),
time_within_tol (share of change items whose answered time is inside the tolerance; failures and missing times
count as wrong), n_time (change items answered with a time).

With windows=[w1, w2, ...] (issues round 2, 2026-11-25) it also returns the boundary-detection scores of segmentation
evaluation, pooled over the eval set: each change item has one reference boundary (a span [cut, b_start] on silence
items: the reference point is the span point nearest the answered time), each answer that claims a change gives one
estimated boundary (a change claimed without a time is an estimate that matches nothing), "no change" gives none.
Matching is mir_eval.util.match_events(ref, est, window + 1e-9) per item (|t_ref - t_est| <= window, with the
form's 1e-9 float slack). A failure counts as the
wrong decision, as above: a missed boundary on a change item, a false boundary on a no-change item.
  boundary_f_<w>s, boundary_p_<w>s, boundary_r_<w>s   pooled F / precision / recall at +-w s
  accuracy_<w>s   share of items correct at tolerance w (no change on a no-change clip, or a time within w of the span)
"""
from ..metrics import metric


def _boundary(items, results, w):
    import numpy as np
    import mir_eval
    tp = n_ref = n_est = ok = 0
    for it, r in zip(items, results):
        sp = it['score']
        g = bool(sp['gold_change'])
        a, b = float(sp['cut']), float(sp['b_start'])
        if r['status'] == 'fail':
            est, claimed = None, not g
        else:
            est, claimed = r['parsed']['time'], bool(r['parsed']['change'])
        n_ref += g
        n_est += claimed
        hit = 0
        if g and claimed and est is not None:
            ref = min(max(float(est), a), b)
            hit = len(mir_eval.util.match_events(np.array([ref]), np.array([float(est)]), w + 1e-9))
        tp += hit
        ok += (not g and not claimed) or (g and hit == 1)
    p = tp / n_est if n_est else 0.0
    rc = tp / n_ref if n_ref else 0.0
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0), ok / max(len(items), 1)


@metric('l4_c_change')
def l4_c_change(items, results, windows=(), **_):
    from sklearn.metrics import f1_score, precision_score, recall_score
    yt, yp, errs, ok_t, n_change = [], [], [], 0, 0
    for it, r in zip(items, results):
        g = bool(it['score']['gold_change'])
        if r['status'] == 'fail':
            p = not g
        else:
            p = bool(r['parsed']['change'])
        yt.append(int(g))
        yp.append(int(p))
        if g:
            n_change += 1
            if r['status'] != 'fail' and r['parsed']['time'] is not None:
                errs.append(r['time_err'])
            ok_t += r['status'] == 'correct'
    out = {'change_precision': float(precision_score(yt, yp, zero_division=0)),
           'change_recall': float(recall_score(yt, yp, zero_division=0)),
           'change_f1': float(f1_score(yt, yp, zero_division=0)),
           'time_mae': sum(errs) / len(errs) if errs else float('nan'),
           'time_within_tol': ok_t / n_change if n_change else float('nan'),
           'n_time': len(errs)}
    for w in windows:
        p, rc, f, acc = _boundary(items, results, float(w))
        out['boundary_f_%gs' % w] = f
        out['boundary_p_%gs' % w] = p
        out['boundary_r_%gs' % w] = rc
        out['accuracy_%gs' % w] = acc
    return out
