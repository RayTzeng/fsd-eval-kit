"""L3 ordinal metrics for MCQ over an ordered label scale (age decade, severity level, intensity band).

`ordinal_mae`: mean absolute distance in scale steps between the chosen and the gold option, over parsed
items only (failures left out, as for MAE on numbers; the runner prints the failure rate beside it), plus
`within_one_step` = share of ALL items whose answer is at most one step from the gold (failures = wrong).
Each mcq_single item carries score.rank = {option text: step index on the scale}.
Why: ordinal classification is commonly reported with accuracy plus MAE over class indices (e.g. age-group
estimation, Gaudette & Japkowicz 2009 "Evaluation methods for ordinal classification"; dysarthria
severity and speaker-age papers report accuracy and +-1-class accuracy).
"""
from ..metrics import metric


@metric('ordinal_mae')
def ordinal_mae(items, results, **_):
    errs, near = [], 0
    for it, r in zip(items, results):
        sp = it['score']
        rank = sp['rank']
        g = rank[sp['options']['ABCDEFGHIJ'.index(sp['gold_letter'])]]
        if r['status'] == 'fail' or r['parsed'] is None:
            continue
        p = rank[sp['options']['ABCDEFGHIJ'.index(r['parsed'])]]
        errs.append(abs(p - g))
        near += abs(p - g) <= 1
    return {'ordinal_mae': sum(errs) / len(errs) if errs else float('nan'),
            'within_one_step': near / max(len(results), 1)}
