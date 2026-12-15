"""Issues round 2 (2026-11-25), lane 5: correlation metrics for two-dimension rating units.

`group_correlations`: for number-form items carrying item['group'] (e.g. 'valence' / 'arousal'), over the parsed items
of each group (failures left out; the failure rate is printed beside them by the report):
  - `pcc_<group>`  Pearson's r (scipy.stats.pearsonr),
  - `srcc_<group>` Spearman's rho (scipy.stats.spearmanr),
  - `ccc_<group>`  Lin's concordance correlation coefficient (Lin 1989), the AVEC / MSP-Podcast standard for continuous
                   valence and arousal: 2 cov(x, y) / (var(x) + var(y) + (mean(x) - mean(y))^2), population moments (as
                   in the AVEC 2018 and MSP-Podcast SER challenge scoring scripts). Unlike r and rho it penalises a
                   constant offset or scale change, so a model that ranks right but uses the scale wrongly scores lower.
  - `n_corr_<group>` items used,
and the unweighted means over groups `pcc_mean`, `srcc_mean`, `ccc_mean`. A group with fewer than 2 items or a constant
gold or prediction gives NaN for r and rho; CCC stays defined there (a constant prediction has zero covariance, so CCC
is 0), and is NaN only when its denominator is 0.
"""
from collections import defaultdict

from ..metrics import metric


def ccc(a, b):
    n = len(a)
    if n < 2:
        return float('nan')
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a) / n
    vb = sum((y - mb) ** 2 for y in b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / n
    den = va + vb + (ma - mb) ** 2
    return 2 * cov / den if den > 0 else float('nan')


@metric('group_correlations')
def group_correlations(items, results, **_):
    from scipy.stats import pearsonr, spearmanr
    gs, ps = defaultdict(list), defaultdict(list)
    for it, r in zip(items, results):
        if it['score']['form'] != 'number' or r['status'] == 'fail' or r['parsed'] is None:
            continue
        g = it.get('group', 'all')
        gs[g].append(float(it['score']['gold_value']))
        ps[g].append(float(r['parsed']))
    out = {}
    acc = defaultdict(list)
    for g in sorted(gs):
        a, b = gs[g], ps[g]
        ok = len(a) > 1 and len(set(a)) > 1 and len(set(b)) > 1
        out['pcc_' + g] = float(pearsonr(a, b)[0]) if ok else float('nan')
        out['srcc_' + g] = float(spearmanr(a, b)[0]) if ok else float('nan')
        out['ccc_' + g] = ccc(a, b)
        out['n_corr_' + g] = len(a)
        for k in ('pcc', 'srcc', 'ccc'):
            acc[k].append(out['%s_%s' % (k, g)])
    for k in ('pcc', 'srcc', 'ccc'):
        v = acc[k]
        out[k + '_mean'] = sum(v) / len(v) if v else float('nan')
    return out
