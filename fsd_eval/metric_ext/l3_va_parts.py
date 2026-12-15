"""SRCC headline for MUStARD++ ValenceAndArousalEstimation (user 2026-11-25: "Let's use SRCC as primary metric for this
task"). The headline `srcc_mean` itself comes from `group_correlations` (metric_ext/l5r2_affect.py): Spearman's rho
per dimension on the parsed rating items, failures left out, then the mean of the two. This aggregator reports what
sits beside it:

`va_parts`:
  - `failure_rate_rating` share of the number-form (rating) items that failed (no number, or one outside the
    scale), and `failure_rate_<group>` per item['group'] (valence / arousal). These items are left out of the
    correlations, so the failure rate is the other half of the rating score (as for the other SRCC-headline units).
  - `pair_accuracy` share of the mcq_single (two-remark comparison) items answered correctly, failures counted
    wrong; `pair_accuracy_<dim>` per dimension (item['group'] '<dim>_pair'), `pair_failure_rate`, `n_pair`.
"""
from collections import Counter

from ..metrics import metric


@metric('va_parts')
def va_parts(items, results, **_):
    nr, fr, npair, kpair, fpair = Counter(), Counter(), Counter(), Counter(), Counter()
    for it, r in zip(items, results):
        g = it.get('group') or 'all'
        form = it['score']['form']
        if form == 'number':
            for x in ('all', g):
                nr[x] += 1
                fr[x] += r['status'] == 'fail'
        elif form == 'mcq_single':
            d = g[:-len('_pair')] if g.endswith('_pair') else g
            for x in ('all', d):
                npair[x] += 1
                kpair[x] += r['status'] == 'correct'
                fpair[x] += r['status'] == 'fail'
    out = {}
    if nr['all']:
        out['failure_rate_rating'] = fr['all'] / nr['all']
        for g in sorted(x for x in nr if x != 'all'):
            out['failure_rate_' + g] = fr[g] / nr[g]
    if npair['all']:
        out['pair_accuracy'] = kpair['all'] / npair['all']
        out['pair_failure_rate'] = fpair['all'] / npair['all']
        out['n_pair'] = npair['all']
        for d in sorted(x for x in npair if x != 'all'):
            out['pair_accuracy_' + d] = kpair[d] / npair[d]
    return out
