"""L3 affect-group metrics (MELD / MUStARD++ / PodSarc eval units).

`affect_group_accuracy`: accuracy per item['group'] (e.g. shown vs felt emotion, valence vs arousal), keys
`accuracy_<group>` and `n_<group>`; failures count as wrong. Pure counting, no estimator involved.

`mean_group_srcc`: for number-form items carrying item['group'] (e.g. 'valence' / 'arousal'), Spearman's rho
(scipy.stats.spearmanr) per group over parsed items, plus their unweighted mean `srcc_mean`, and per-group
MAE / Pearson. Used where one task rates two dimensions: the headline is the mean of the per-dimension
correlations, as in dimensional emotion work that averages CCC/rho over valence and arousal (AVEC; MSP-Podcast
SER challenge reports per-dimension CCC and their mean).
"""
from collections import defaultdict

from ..metrics import metric


@metric('affect_group_accuracy')
def group_accuracy(items, results, **_):
    n, k = defaultdict(int), defaultdict(int)
    for it, r in zip(items, results):
        g = it.get('group', 'all')
        n[g] += 1
        k[g] += r['status'] == 'correct'
    out = {}
    for g in sorted(n):
        out['accuracy_' + g] = k[g] / n[g]
        out['n_' + g] = n[g]
    return out


@metric('mean_group_srcc')
def mean_group_srcc(items, results, **_):
    from scipy.stats import pearsonr, spearmanr
    gs, ps = defaultdict(list), defaultdict(list)
    for it, r in zip(items, results):
        if r['status'] == 'fail' or r['parsed'] is None:
            continue
        g = it.get('group', 'all')
        gs[g].append(float(it['score']['gold_value']))
        ps[g].append(float(r['parsed']))
    out, rhos = {}, []
    for g in sorted(gs):
        a, b = gs[g], ps[g]
        out['mae_' + g] = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
        if len(a) > 1 and len(set(a)) > 1 and len(set(b)) > 1:
            rho = float(spearmanr(a, b)[0])
            out['pcc_' + g] = float(pearsonr(a, b)[0])
        else:
            rho = float('nan')
            out['pcc_' + g] = float('nan')
        out['srcc_' + g] = rho
        rhos.append(rho)
    out['srcc_mean'] = sum(rhos) / len(rhos) if rhos else float('nan')
    return out


@metric('tagged_asr_parts')
def tagged_asr_parts(items, results, **_):
    """Beside the tagged WER headline (metrics.error_rate(name='tagged_wer') over the l3_tagged_asr counts): corpus
    WER of the words with the tags removed (`wer`) and corpus edit rate of the tag sequence alone (`tag_er`), both
    sum(errors) / sum(reference tokens); failures were scored by the form as empty hypotheses."""
    we = sum(r.get('w_errors', r.get('w_len', 0)) if r['status'] != 'fail' else r.get('w_len', 0) for r in results)
    wl = sum(r.get('w_len', 0) for r in results)
    te = sum(r.get('t_errors', r.get('t_len', 0)) if r['status'] != 'fail' else r.get('t_len', 0) for r in results)
    tl = sum(r.get('t_len', 0) for r in results)
    return {'wer': we / max(wl, 1), 'tag_er': te / max(tl, 1)}
