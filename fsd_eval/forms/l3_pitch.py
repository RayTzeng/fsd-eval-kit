"""L3 pitch forms (lane L3, issues round 2026-11-24, item 10).

`l3_f0_st`: one stated F0 in Hz, scored on the semitone scale.
  params: gold_value (Hz, > 0); st_tol (semitones, default 1.0); lo / hi (valid range in Hz; outside = failure).
  parse:  the first number in the answer (core.parse_number: digits, or spelled <= 99), as for `number`.
  fail:   empty / refusal; no number; a number outside [lo, hi]; a number <= 0.
  result: parsed = the stated Hz value; value = |1200 * log2(pred / gold)|, the absolute error in cents;
          'correct' iff the error is at most st_tol semitones (|12 * log2(pred / gold)| <= st_tol).
"""
import math

from ..core import fail, form, is_refusal, parse_number, result


@form('l3_f0_st')
def _f0_st(sp, gold, pred):
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    v = parse_number(pred)
    if v is None:
        return fail('no number found')
    if sp.get('lo') is not None and v < sp['lo'] or sp.get('hi') is not None and v > sp['hi']:
        return fail('number %g outside the valid range [%s, %s]' % (v, sp.get('lo'), sp.get('hi')))
    if v <= 0:
        return fail('frequency %g is not positive' % v)
    g = float(sp['gold_value'])
    cents = abs(1200.0 * math.log2(v / g))
    tol = 100.0 * float(sp.get('st_tol', 1.0))
    ok = cents <= tol + 1e-9
    return result('correct' if ok else 'incorrect', parsed=v, value=cents,
                  detail='said %g Hz, gold %g Hz (|err| %g cents, tol %g cents)' % (v, g, cents, tol))
