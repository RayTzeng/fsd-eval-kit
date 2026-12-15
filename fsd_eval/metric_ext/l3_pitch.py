"""L3 pitch metrics (issues round 2026-11-24, item 10): F0 estimation on the semitone scale.

`f0_pitch` (items scored with form l3_f0_st):
  - within_1st:  share of ALL items whose stated F0 is within 1 semitone of the gold (|12 log2(p/g)| <= 1;
                 the item's `correct` status; failures count as wrong). Headline.
  - mae_cents:   mean |1200 log2(p/g)| over parsed items (failures left out; the runner prints the failure rate).
  - within_20pct: share of ALL items within 20% of the gold in Hz, i.e. 1 - gross pitch error (GPE, Rabiner 1976)
                 on the utterance mean (failures wrong). Secondary.
  - mae / rmse (Hz), pcc, srcc, n_parsed: as the built-in `regression` (its within_tol is dropped, since the
                 item status is the semitone rule here).
"""
from ..metrics import metric, regression


@metric('f0_pitch')
def f0_pitch(items, results, **_):
    n = max(len(results), 1)
    out = {'within_1st': sum(r['status'] == 'correct' for r in results) / n}
    c = [float(r['value']) for r in results if r['status'] != 'fail' and r.get('value') is not None]
    if c:
        out['mae_cents'] = sum(c) / len(c)
    w = 0
    for it, r in zip(items, results):
        if r['status'] != 'fail' and r.get('parsed') is not None:
            g = float(it['score']['gold_value'])
            w += abs(float(r['parsed']) - g) <= 0.2 * abs(g) + 1e-9
    out['within_20pct'] = w / n
    reg = regression(items, results)
    reg.pop('within_tol', None)
    out.update(reg)
    return out
