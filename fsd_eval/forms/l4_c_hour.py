"""Lane L4 (group C) form: a direction as a clock hour (12 straight ahead, 3 right, 6 behind, 9 left).

form 'l4_c_hour'
  params  gold_hour (int 1-12)
  pinned output: the hour as a number from 1 to 12 ("3", "3 o'clock").
  lenient parse (core.strip_wrappers first): the first ASCII-digit integer ("3", "3 o'clock", "3:00"); only when
    the output has no digit, the first spelled hour word one..twelve (whole word, any case).
  fail when: empty or refusal; no hour; an hour outside 1-12 (e.g. "0", "90 degrees").
  correct when the hour equals gold_hour. value = circular error in hours (0-6). extras: fb_ok (true when the hour
    is right after collapsing front-back mirror pairs: h and (6 - h) mod 12, 12 for 0, e.g. 1~5, 12~6, 3~3).
"""
import re

from ..core import form, result, fail, strip_wrappers, is_refusal

_INT = re.compile(r'(?<![0-9.])([0-9]+)(?![0-9]*\.[0-9])')
_WORDS = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
_WORD = re.compile(r'\b(' + '|'.join(_WORDS) + r')\b', re.I)


def mirror(h):
    m = (6 - h) % 12
    return 12 if m == 0 else m


def parse_hour(body):
    m = _INT.search(body)
    if m:
        return int(m.group(1))
    w = _WORD.search(body)
    if w:
        return _WORDS.index(w.group(1).lower()) + 1
    return None


@form('l4_c_hour')
def _l4_c_hour(sp, gold, pred):
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return fail('empty or refusal')
    h = parse_hour(body)
    if h is None:
        return fail('no clock hour found')
    if not 1 <= h <= 12:
        return fail('%d is not a clock hour (1-12)' % h)
    g = int(sp['gold_hour'])
    d = abs(h - g) % 12
    err = min(d, 12 - d)
    fb = h == g or mirror(h) == g
    ok = err == 0
    return result('correct' if ok else 'incorrect', parsed=h, value=float(err),
                  detail='said %d o\'clock, gold %d o\'clock (%d h off%s)' % (h, g, err, ', front-back mirror' if fb and not ok else ''),
                  fb_ok=fb)
