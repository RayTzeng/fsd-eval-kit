"""Instruction-following answers to a closed question, checked IFEval-style (issues round 2, 2026-11-25, Lane 4).
JS twin: fsd_eval/web/forms_l2_ifeval.js (keep line by line in step).

form l2_ifeval
  params  options       candidate answer texts, letter order (the question shows them as (A) ... lines)
          gold_letter   the letter of the right answer
          fmt           the output-format instruction, one of
                          upper, lower      the whole output in capital / small letters (it has letters of that case
                                            and none of the other; titlecase letters count as both)
                          brackets          [answer] on one line (not [[answer]])
                          angle             <<answer>> on one line
                          asterisk          *answer* on one line (single asterisks)
                          twice             answer | answer on one line (two equal halves)
                          prefix            ANSWER >> answer on one line
                          json_qa           one JSON object with exactly the keys "question" (the question copied
                                            exactly; runs of spaces count as one) and "answer"; a ```json fence is
                                            allowed, as in IFEval
                          restate_lines     two non-empty lines: the question copied exactly, then the answer
                          restate_labels    two non-empty lines: "Question: " + the question, "Answer: " + the answer
                          cite              two non-empty lines: the answer, then the passage sentence that holds it;
                                            the sentence passes when its token F1 against the reference sentence
                                            (english-normalised words) is at least min_f1
          question      the exact question text (json_qa, restate_*)
          sentence      the reference sentence (cite); min_f1 (default 0.6)
  parse   The output is only trimmed of surrounding whitespace (no preamble or quote stripping: that would hide a
          format error). The format check also gives the answer slot (the bracket content, the JSON "answer"
          value, the answer line...). When the format's frame is missing, the whole output is the slot.
          The slot names an option when (1) it equals one option text (case, punctuation and spacing ignored),
          else (2) it is a bare option letter ("B", "(B)", "B."), else (3) exactly one option text occurs in it as a
          whole phrase.
  result  correct    the named option is the gold one AND the format instruction is followed
          incorrect  a wrong option, or the right option in the wrong format
          fail       empty output, refusal, no option named, several options named, a letter that is not an option
          parsed = {"letter": L, "format_ok": bool}; value = 1.0 / 0.0 (both parts right).
"""
import json
import re
import unicodedata
from collections import Counter

from ..core import fail, form, is_refusal, norm_label, normalise_text, phrase_hits, result, squash

LETTERS = 'ABCDEFGHIJ'


def _cats(s):
    return {unicodedata.category(c) for c in s}


def case_ok(s, upper):
    c = _cats(s)
    if 'Lt' in c:
        return False
    return ('Lu' in c and 'Ll' not in c) if upper else ('Ll' in c and 'Lu' not in c)


def _lines(s):
    return [x.strip() for x in s.split('\n') if x.strip()]


def token_f1(a, b):
    ta = normalise_text(a, 'english').split()
    tb = normalise_text(b, 'english').split()
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    common = sum(min(v, cb[k]) for k, v in ca.items())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def _strip_fence(s):
    for p in ('```json', '```Json', '```JSON', '```'):
        if s.startswith(p):
            s = s[len(p):]
            break
    if s.endswith('```'):
        s = s[:-3]
    return s.strip()


def check_format(sp, s):
    """-> (format_ok, slot, why)."""
    f = sp['fmt']
    one = '\n' not in s
    if f in ('upper', 'lower'):
        ok = case_ok(s, f == 'upper')
        return ok, s, '' if ok else 'not all in %s letters' % ('capital' if f == 'upper' else 'small')
    frames = {'brackets': r'^\[(.*)\]$', 'angle': r'^<<(.*)>>$', 'asterisk': r'^\*(.*)\*$', 'prefix': r'^ANSWER >> (.*)$'}
    if f in frames:
        m = re.match(frames[f], s, re.S)
        if not m:
            return False, s, 'the %s frame is missing' % f
        slot = m.group(1).strip()
        ok = one and bool(slot)
        if f == 'brackets' and (s.startswith('[[') or s.endswith(']]')):
            ok = False
        if f == 'asterisk' and (s.startswith('**') or s.endswith('**')):
            ok = False
        return ok, slot, '' if ok else 'the %s frame is not exact' % f
    if f == 'twice':
        parts = s.split('|')
        if len(parts) != 2:
            return False, s, 'not two halves separated by |'
        a, b = parts[0].strip(), parts[1].strip()
        ok = one and bool(a) and a == b
        return ok, a, '' if ok else 'the two halves differ or span lines'
    if f == 'json_qa':
        t = _strip_fence(s)
        try:
            obj = json.loads(t)
        except ValueError:
            return False, s, 'not valid JSON'
        if not isinstance(obj, dict) or not isinstance(obj.get('answer'), str):
            return False, s, 'no "answer" string in a JSON object'
        q = obj.get('question')
        ok = sorted(obj) == ['answer', 'question'] and isinstance(q, str) and squash(q) == squash(sp['question'])
        return ok, obj['answer'], '' if ok else 'keys or copied question not exact'
    L = _lines(s)
    if f == 'restate_lines':
        if len(L) != 2:
            return False, (L[-1] if L else s), 'not exactly two lines'
        ok = squash(L[0]) == squash(sp['question'])
        return ok, L[1], '' if ok else 'the first line is not the question copied exactly'
    if f == 'restate_labels':
        if len(L) != 2 or not L[1].startswith('Answer:'):
            return False, (L[-1][7:].strip() if L and L[-1].startswith('Answer:') else s), 'not a Question:/Answer: pair'
        ok = squash(L[0]) == squash('Question: ' + sp['question'])
        return ok, L[1][7:].strip(), '' if ok else 'the Question: line is not the question copied exactly'
    if f == 'cite':
        if len(L) != 2:
            return False, (L[0] if L else s), 'not exactly two lines'
        f1 = token_f1(L[1], sp['sentence'])
        ok = f1 >= sp.get('min_f1', 0.6)
        return ok, L[0], 'sentence token F1 %.2f' % round(f1, 2)
    raise ValueError('unknown fmt %r' % f)


def name_option(slot, sp):
    """-> (letter or None, why)."""
    keys = [norm_label(o) for o in sp['options']]
    k = norm_label(slot)
    eq = [LETTERS[i] for i, x in enumerate(keys) if x and x == k]
    if len(eq) == 1:
        return eq[0], ''
    m = re.match(r'^\(?([A-J])\)?[.:]?$', slot.strip())
    if m:
        if m.group(1) in LETTERS[:len(keys)]:
            return m.group(1), ''
        return None, 'letter %s is not an option' % m.group(1)
    hit = set(phrase_hits(k, keys))
    found = [LETTERS[i] for i, x in enumerate(keys) if x in hit]
    if len(found) == 1:
        return found[0], ''
    if len(found) > 1:
        return None, 'names several options: ' + ', '.join(found)
    return None, 'names no option'


@form('l2_ifeval')
def _l2_ifeval(sp, gold, pred):
    s = pred.strip()
    if not s or is_refusal(s, gold):
        return fail('empty or refusal')
    fok, slot, why = check_format(sp, s)
    L, why2 = name_option(slot, sp)
    if L is None:
        return fail(why2)
    ok = L == sp['gold_letter'] and fok
    return result('correct' if ok else 'incorrect', parsed=dict(letter=L, format_ok=fok), value=1.0 if ok else 0.0,
                  detail='answer (%s), gold (%s); format %s%s' % (L, sp['gold_letter'], 'followed' if fok else
                                                                 'not followed', (': ' + why) if why else ''))
