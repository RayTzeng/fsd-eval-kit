"""L3 quality metrics: the VoiceMOS Challenge protocol for MOS prediction.

`voicemos`: utterance-level and system-level MSE, LCC (Pearson), SRCC (Spearman) and KTAU (Kendall tau),
as in the VoiceMOS Challenge 2022/2023 scoring script (numpy MSE + scipy.stats pearsonr / spearmanr /
kendalltau). Inputs are `number`-form items; the per-item system id is read from item['system'].

- Utterance level: parsed predictions vs gold_value on parsed items only (failures left out, the runner
  prints the failure rate beside them).
- System level: per system, the mean prediction vs the mean gold over that system's parsed items in this
  eval set. (The official script compares with the system's MOS over the whole test set; with ~5 clips
  per system here, the two agree only approximately. Stated in each task README.)
Keys: utt_mse, utt_lcc, utt_srcc, utt_ktau, sys_mse, sys_lcc, sys_srcc, sys_ktau, n_systems.
"""
from collections import defaultdict

from ..metrics import metric


def _corr(g, p, pre):
    from scipy.stats import kendalltau, pearsonr, spearmanr
    out = {pre + 'mse': sum((a - b) ** 2 for a, b in zip(g, p)) / len(g) if g else float('nan')}
    if len(g) > 1 and len(set(g)) > 1 and len(set(p)) > 1:
        out[pre + 'lcc'] = float(pearsonr(g, p)[0])
        out[pre + 'srcc'] = float(spearmanr(g, p)[0])
        out[pre + 'ktau'] = float(kendalltau(g, p)[0])
    else:
        out[pre + 'lcc'] = out[pre + 'srcc'] = out[pre + 'ktau'] = float('nan')
    return out


@metric('voicemos')
def voicemos(items, results, **_):
    g, p = [], []
    sg, sp = defaultdict(list), defaultdict(list)
    for it, r in zip(items, results):
        if r['status'] == 'fail' or r['parsed'] is None:
            continue
        gv, pv = float(it['score']['gold_value']), float(r['parsed'])
        g.append(gv)
        p.append(pv)
        s = it.get('system')
        if s is not None:
            sg[s].append(gv)
            sp[s].append(pv)
    out = _corr(g, p, 'utt_')
    systems = sorted(sg)
    out.update(_corr([sum(sg[s]) / len(sg[s]) for s in systems], [sum(sp[s]) / len(sp[s]) for s in systems], 'sys_'))
    out['n_systems'] = len(systems)
    return out
