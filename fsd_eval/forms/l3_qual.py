"""L3 quality forms (lane L3, quality group).

`l3_num_pair`: two numeric ratings in one answer (e.g. overall quality and match to the prompt).
  params: gold_values [g1, g2]; names [n1, n2] (lower-case keywords that label each rating in the answer,
          e.g. ["quality", "match"]); lo / hi (valid range for both); tol (abs tolerance for 'correct').
  parse:  1. drop "/5", "/ 5", "out of 5" / "out of five" suffixes (so "3.5/5" is one number);
          2. labelled: for each name, the first number within 25 non-digit characters after the keyword
             (case-insensitive, whole word): "quality 3.5; match 3.7", "Match: 3.7, quality: 3.5";
          3. otherwise the first two numbers in order (the format line asks for n1 first, then n2).
          Numbers are ASCII digits with an optional sign and decimals.
  fail:   empty / refusal; fewer than two numbers; either number outside [lo, hi].
  result: parsed = [v1, v2]; value = mean absolute error of the two; 'correct' iff both are within tol.
"""
import re

from ..core import fail, is_refusal, nfkc, result, form

_NUM = r'[-+]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)'
_NUM_RE = re.compile(r'(?<![A-Za-z0-9_.])' + _NUM)
_OUTOF = re.compile(r'(?:/\s*|\bout of\s+)(?:5|five)(?:\.0+)?(?![0-9])', re.I)


def parse_pair(s, names):
    t = _OUTOF.sub(' ', nfkc(s))
    lab = []
    for n in names:
        m = re.search(r'\b' + re.escape(n) + r'\b[^0-9\n]{0,25}?(' + _NUM + r')', t, re.I)
        lab.append(float(m.group(1)) if m else None)
    if all(v is not None for v in lab):
        return lab, 'labelled'
    nums = [float(x) for x in _NUM_RE.findall(t)]
    if len(nums) >= 2:
        return nums[:2], 'order'
    return None, 'fewer than two numbers'


@form('l3_num_pair')
def _num_pair(sp, gold, pred):
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    vals, how = parse_pair(pred, sp['names'])
    if vals is None:
        return fail('fewer than two numbers found')
    lo, hi = sp.get('lo'), sp.get('hi')
    for n, v in zip(sp['names'], vals):
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            return fail('%s %g outside the valid range [%s, %s]' % (n, v, lo, hi))
    g = [float(x) for x in sp['gold_values']]
    errs = [abs(a - b) for a, b in zip(vals, g)]
    tol = float(sp.get('tol') or 0)
    ok = all(e <= tol + 1e-9 for e in errs)
    return result('correct' if ok else 'incorrect', parsed=vals, value=(errs[0] + errs[1]) / 2,
                  detail='%s: %s %g / %s %g, gold %g / %g (tol %g)' % (
                      how, sp['names'][0], vals[0], sp['names'][1], vals[1], g[0], g[1], tol))
