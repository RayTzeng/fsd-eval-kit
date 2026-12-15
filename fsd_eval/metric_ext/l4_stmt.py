"""Lane L4 aggregators for single-label units that mix single-answer items with "which statements are true" items
(ROUND2.md B.1). Items carry kind = 'single' | 'statements' (fsd_eval/forms/_l4_stmtlib.py).

l4_stmt_breakdown
    accuracy_single         accuracy over the single-answer items (failures wrong);
    accuracy_statements     exact-set accuracy over the statements items (failures wrong);
    statements_example_f1   mean per-item F1 of the chosen statement set (failures 0);
    n_single, n_statements  item counts.
l4_single_class(which=['macro_f1', 'balanced_accuracy'])
    the built-in per-class metrics (metrics.macro_f1 / metrics.balanced_accuracy), computed over the single-answer
    items only (a statements item has no single predicted class); keys get the suffix '_single'.
"""
from ..metrics import metric, METRICS


def _split(items, results):
    s = [(it, r) for it, r in zip(items, results) if it.get('kind') != 'statements']
    m = [(it, r) for it, r in zip(items, results) if it.get('kind') == 'statements']
    return s, m


@metric('l4_stmt_breakdown')
def stmt_breakdown(items, results, **_):
    s, m = _split(items, results)
    out = {'n_single': len(s), 'n_statements': len(m)}
    out['accuracy_single'] = sum(r['status'] == 'correct' for _, r in s) / max(len(s), 1)
    out['accuracy_statements'] = sum(r['status'] == 'correct' for _, r in m) / max(len(m), 1)
    out['statements_example_f1'] = sum((r['value'] or 0.0) if r['status'] != 'fail' else 0.0
                                       for _, r in m) / max(len(m), 1)
    return out


@metric('l4_single_class')
def single_class(items, results, which=('macro_f1', 'balanced_accuracy'), **_):
    s, _m = _split(items, results)
    its = [it for it, _ in s]
    rs = [r for _, r in s]
    out = {}
    for w in which:
        for k, v in METRICS[w](its, rs).items():
            out[k + '_single'] = v
    return out
