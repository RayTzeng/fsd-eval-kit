"""Lane L4 (group C) form: change-point answer "no change" or the time of a change.

form 'l4_c_change'
  params
    gold_change  true if the clip changes (e.g. from one type of place to another), else false
    cut, b_start the change time in seconds; on items with a short silence between the parts the change is the
                 span [cut, b_start] (cut = end of part 1, b_start = start of part 2; equal on butt-joined items)
    tol          tolerance in seconds around [cut, b_start] (default 1.0)
    duration     clip length in seconds: a time outside [0, duration] is a failure
  pinned output: the time of the change in seconds ("4.3"), or "no change".
  lenient parse (core.strip_wrappers first)
    - the first ASCII-digit number is the change time; "a-b" / "a to b" (a span) is read as its midpoint;
      digits are required (spelled numbers are not read, so "one type of place" is never a time);
    - with no number: a negative word (no / not / never / does not / doesn't / stays / same / unchanged / remains /
      throughout) means "no change"; otherwise a 'yes' / 'change' / 'switch' / 'moves' word means a change claimed
      without a time (scored wrong, not a failure);
  fail when: empty or refusal; no number and none of those words; a time outside [0, duration].
  correct when: gold no change and the answer says no change; or gold change and the time lies within
    [cut - tol, b_start + tol]. value = 1.0 / 0.0. parsed = {"change": bool, "time": float | None}.
  extras: time_err = distance of the answered time from [cut, b_start] (0 inside), on change answers with a time.
"""
import re

from ..core import form, result, fail, strip_wrappers, is_refusal

_NUM = r'(?<![0-9A-Za-z_.])([0-9]+(?:\.[0-9]+)?)'
_SPAN = re.compile(_NUM + r'\s*(?:s|sec|secs|seconds?)?\s*(?:-|–|—|\bto\b|\band\b)\s*([0-9]+(?:\.[0-9]+)?)')
_ONE = re.compile(_NUM)
_NEG = re.compile(r"\b(?:no|not|never|doesn't|does not|stays|same|unchanged|remains|throughout)\b", re.I)
_POS = re.compile(r'\b(?:yes|changes?|changed|switch(?:es)?|moves?)\b', re.I)


def parse_change(body):
    """-> ('time', t) | ('none', None) | ('notime', None) | (None, None)"""
    m = _SPAN.search(body)
    one = _ONE.search(body)
    if m and one and m.start() == one.start():
        a, b = float(m.group(1)), float(m.group(2))
        return 'time', round((a + b) / 2.0, 6)
    if one:
        return 'time', float(one.group(1))
    if _NEG.search(body):
        return 'none', None
    if _POS.search(body):
        return 'notime', None
    return None, None


@form('l4_c_change')
def _l4_c_change(sp, gold, pred):
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return fail('empty or refusal')
    kind, t = parse_change(body)
    if kind is None:
        return fail('no time and no change / no-change answer')
    dur = float(sp.get('duration', 1e9))
    if kind == 'time' and not 0 <= t <= dur:
        return fail('time %g s is outside the clip (0-%g s)' % (t, dur))
    g = bool(sp['gold_change'])
    tol = float(sp.get('tol', 1.0))
    a, b = float(sp['cut']), float(sp['b_start'])
    parsed = {'change': kind != 'none', 'time': t}
    extra = {}
    if kind == 'time':
        err = 0.0 if a <= t <= b else min(abs(t - a), abs(t - b))
        extra['time_err'] = round(err, 6)
    if not g:
        ok = kind == 'none'
        det = 'said %s, gold no change' % ('no change' if ok else ('a change at %g s' % t if t is not None else 'a change'))
    elif kind == 'time':
        ok = a - tol - 1e-9 <= t <= b + tol + 1e-9
        span = '%g s' % a if a == b else '%g-%g s' % (a, b)
        det = 'said a change at %g s, gold %s (tol %g s)' % (t, span, tol)
    else:
        ok = False
        det = 'said %s, gold a change at %g s' % ('no change' if kind == 'none' else 'a change without a time', a)
    return result('correct' if ok else 'incorrect', parsed=parsed, value=1.0 if ok else 0.0, detail=det, **extra)
