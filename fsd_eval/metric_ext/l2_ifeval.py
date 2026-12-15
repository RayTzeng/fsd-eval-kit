"""Issues round 2 (2026-11-25, Lane 4): breakdown for sets that pool l2_ifeval items (closed answer + an
IFEval-style output-format instruction) with ordinary closed items.

ifeval_parts, over the l2_ifeval items only (failures count as wrong on every part):
    if_n                    number of l2_ifeval items
    if_answer_accuracy      the named option is the gold one, whatever the format
    if_prompt_strict        the format instruction is followed, whatever the answer (IFEval prompt-level strict
                            accuracy; one instruction per item, so prompt- and instruction-level coincide)
    if_both                 both right (the item's contribution to the headline accuracy)
    if_format_<fmt>         format-following rate per instruction type
"""
from collections import Counter

from ..metrics import metric


@metric('ifeval_parts')
def ifeval_parts(items, results, **_):
    n, ans, fmt, both = 0, 0, 0, 0
    fn, fk = Counter(), Counter()
    for it, r in zip(items, results):
        sp = it['score']
        if sp['form'] != 'l2_ifeval':
            continue
        n += 1
        p = r.get('parsed') if r['status'] != 'fail' else None
        a = bool(p) and p['letter'] == sp['gold_letter']
        f = bool(p) and p['format_ok']
        ans += a
        fmt += f
        both += r['status'] == 'correct'
        fn[sp['fmt']] += 1
        fk[sp['fmt']] += f
    nan = float('nan')
    out = {'if_n': n, 'if_answer_accuracy': ans / n if n else nan, 'if_prompt_strict': fmt / n if n else nan,
           'if_both': both / n if n else nan}
    for k in sorted(fn):
        out['if_format_' + k] = fk[k] / fn[k]
    return out
