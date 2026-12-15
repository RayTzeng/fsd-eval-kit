"""Multi-answer fix 2026-11-24 (group L3+L4, lanes/MULTIFIX.md): breakdown of an accuracy-headline set that pools
single-answer items with multi-answer (select-all) items.

l3l4_multi_breakdown
    accuracy_single     accuracy over the items that are not mcq_multi (failures wrong);
    accuracy_multi      exact-set accuracy over the mcq_multi items (a subset or a superset is wrong; failures wrong);
    example_f1_multi    mean per-item F1 of the chosen letter set over the mcq_multi items (failures 0);
    n_single, n_multi   item counts.
Per-class metrics on the single-answer items use the existing lane helper l4_single_class (multi items carry
kind = 'statements').
"""
from ..metrics import metric


@metric('l3l4_multi_breakdown')
def multi_breakdown(items, results, **_):
    s = [r for it, r in zip(items, results) if it['score']['form'] != 'mcq_multi']
    m = [r for it, r in zip(items, results) if it['score']['form'] == 'mcq_multi']
    nan = float('nan')
    return {'n_single': len(s), 'n_multi': len(m),
            'accuracy_single': sum(r['status'] == 'correct' for r in s) / len(s) if s else nan,
            'accuracy_multi': sum(r['status'] == 'correct' for r in m) / len(m) if m else nan,
            'example_f1_multi': sum((r['value'] or 0.0) if r['status'] != 'fail' else 0.0 for r in m) / len(m)
            if m else nan}
