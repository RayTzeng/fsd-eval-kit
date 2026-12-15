"""Lane L1 growth round 2 (2026-11-23): per-kind restriction of a built-in per-class aggregator.

l1_kind_only(kind=..., aggs=[...])  runs the named aggregators (e.g. macro_f1) over the items whose `kind` field
                                    equals `kind` only, keys suffixed `_<kind>`. For units that pool single-answer
                                    items (which have a gold class) with select-all items (which have none) in one
                                    accuracy headline. No form of its own, so no JS twin.
"""
from ..metrics import metric, METRICS


@metric('l1_kind_only')
def kind_only(items, results, kind=None, aggs=('macro_f1',), **_):
    its = [it for it in items if it.get('kind') == kind]
    rs = [r for it, r in zip(items, results) if it.get('kind') == kind]
    out = {}
    for a in aggs:
        for k, v in METRICS[a](its, rs).items():
            out['%s_%s' % (k, kind)] = v
    return out
