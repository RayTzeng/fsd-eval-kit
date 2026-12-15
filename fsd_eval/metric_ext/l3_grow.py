"""L3 growth round 2 (2026-11-23) helper aggregator.

`l3_form_only(forms=[...], aggs=[...], params={agg: {...}})`: runs the named aggregators on the items whose
score form is in `forms` only, e.g. the correlation / MAE metrics of a rating unit on its `number` items when
closed comparison items (mcq_single) are pooled into the same within-1 accuracy headline. Returns the union of
the wrapped aggregators' keys.
"""
from ..metrics import METRICS, metric


@metric('l3_form_only')
def form_only(items, results, forms=(), aggs=(), params=None, **_):
    params = params or {}
    pairs = [(it, r) for it, r in zip(items, results) if it['score']['form'] in forms]
    its = [p[0] for p in pairs]
    rs = [p[1] for p in pairs]
    out = {}
    for a in aggs:
        out.update(METRICS[a](its, rs, **(params.get(a) or {})))
    return out
