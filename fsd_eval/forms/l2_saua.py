"""Lane L2, GLOBE SpeakerAttributeUnderstandingAndASR (2026-11-25): free-form speaker profile + transcript, as trained.
Pure Python (stdlib + regex); JS twin: fsd_eval/web/forms_l2_saua.js. Keep the two in step.

form `l2_saua_profile`; sp.kind selects the item type.

kind 'profile' -- the answer is one line per field, "Gender: ...", "Age: ...", "Accent: ...", "Transcript: ...".
  params: fields (the fields asked, in the question's order), gold_fields {field: canonical value}.
  parse:  NFKC, CR/LF -> LF, code fences dropped. A line is a field line when it starts (after spaces, '>', '#', '-',
          '*', '_') with gender | age | age group | accent | transcript, then optional '*'/'_' (markdown bold), then ':'.
          Fields may come in any order; the first occurrence of a field wins; lines that are not field lines are ignored,
          except that lines after a Transcript line are appended to the transcript. Other lines (a preamble) are ignored.
  values: gender: norm_label, a leading "a"/"an" dropped; male | man -> male, female | woman -> female.
          age: norm_label, a leading "aged" / "age", "in", "their/his/her/the" dropped; teens, twenties, thirties,
               forties (also "fourties", the Common Voice spelling), fifties, sixties, seventies, "eighty or older"
               (also "80 or older", "eighty or over", "eighties or older").
          accent: norm_label looked up in ACCENT_ALIAS: the training answers' display names plus the canonical
               labels they were rendered from (helpers.DISPLAY of the QA task), nothing else.
          transcript: the value with surrounding '*' and one pair of quotes removed.
  score:  each categorical field is right when its canonical value equals the gold; a missing field is wrong.
          The transcript is scored by PC-WER (core.pc_tokens, case and punctuation kept) and by WER (english
          normaliser), against gold_fields.transcript; a missing transcript is an empty hypothesis.
  status: 'correct' when every categorical field is right and the transcript (if asked) has 0 PC errors, else
          'incorrect'. value = item score: mean of [categorical accuracy, max(0, 1 - PC-WER)] over the parts asked.
  fail:   empty output, refusal (core.is_refusal, gold-aware), or no field line at all.

kind 'route' -- conditional instruction: the gold answer is either the transcript or one attribute value.
  params: branch ('transcript' | 'attr'), slot (gender | age | accent: the attribute the question would ask for),
          gold_value (canonical attribute value, branch 'attr'), ref (the transcript, always given).
  parse:  core.strip_wrappers (drops "Transcript:" / "Answer:" preambles and quotes), surrounding '*' removed; an
          optional leading "Gender:" / "Age:" / "Age group:" / "Accent:" / "Variety of English:" is dropped; if the
          rest resolves to a gender, age or accent value (rules above) the output is an attribute answer, otherwise
          it is a transcript.
  score:  branch 'attr': right when the output is an attribute answer of the asked slot with the gold value.
          branch 'transcript': PC-WER / WER of the output against ref; an attribute answer is the wrong branch
          (scored as an empty hypothesis, PC-WER 1). status 'correct' for a right attribute, or a transcript with 0 PC
          errors; else 'incorrect'. value = 1/0 (attr) or max(0, 1 - PC-WER) (transcript; 0 on the wrong branch).
  fail:   empty output or refusal.
extras (both kinds, read by metric_ext/l2_saua_slots.saua_composite): slots {field: 0|1}, branch_ok (route),
  errors_pc/ref_len_pc/errors/ref_len (only when a transcript is scored).
"""
import re

from ..core import (form, result, fail, nfkc, norm_label, strip_wrappers, is_refusal, pc_tokens, tokens,
                    normalise_text, edit_ops)

ACCENT_DISPLAY = {
    'india and south asia (india, pakistan, sri lanka)': 'South Asian English',
    'southern african (south africa, zimbabwe, namibia)': 'southern African English',
    'west indies and bermuda (bahamas, bermuda, jamaica, trinidad)': 'Caribbean English',
    'filipino': 'Philippine English', 'northern irish': 'Northern Irish English',
    'united states english': 'American English', 'england english': 'English English',
    'canadian english': 'Canadian English', 'australian english': 'Australian English',
    'new zealand english': 'New Zealand English', 'scottish english': 'Scottish English',
    'welsh english': 'Welsh English', 'irish english': 'Irish English',
    'singaporean english': 'Singaporean English', 'malaysian english': 'Malaysian English',
    'hong kong english': 'Hong Kong English', 'german english': 'German-accented English',
}
ACCENT_ALIAS = {}
for _raw, _disp in sorted(ACCENT_DISPLAY.items()):
    ACCENT_ALIAS[norm_label(_raw)] = _disp
    ACCENT_ALIAS[norm_label(_disp)] = _disp
GENDER = {'male': 'male', 'man': 'male', 'female': 'female', 'woman': 'female'}
AGE = {'teens': 'teens', 'twenties': 'twenties', 'thirties': 'thirties', 'forties': 'forties', 'fourties': 'forties',
       'fifties': 'fifties', 'sixties': 'sixties', 'seventies': 'seventies', 'eighty or older': 'eighty or older',
       '80 or older': 'eighty or older', 'eighty or over': 'eighty or older', 'eighties or older': 'eighty or older'}
_QUOTES = '"\'`“”‘’«»「」'
_KEY = re.compile(r'^[ \t>#*_-]*(gender|age group|age|accent|transcript)[ \t*_]*[:：][ \t]*([^\n]*)$', re.I)
_RKEY = re.compile(r'^(gender|age group|age|accent|variety of english)[ \t]*[:：][ \t]*([^\n]*)$', re.I)
_GPRE = re.compile(r'^(?:a|an) ')
_APRE = re.compile(r'^(?:aged |age )?(?:in )?(?:their |his |her |the )?')


def cat_value(slot, v):
    """Canonical value of a categorical field, or None."""
    k = norm_label(v.replace('*', ''))
    if slot == 'gender':
        return GENDER.get(_GPRE.sub('', k))
    if slot == 'age':
        return AGE.get(_APRE.sub('', k, count=1))
    return ACCENT_ALIAS.get(k)


def _unwrap(t):
    t = re.sub(r'^\*+|\*+$', '', t.strip()).strip()
    a = list(t)
    if len(a) >= 2 and a[0] in _QUOTES and a[-1] in _QUOTES:
        t = ''.join(a[1:-1]).strip()
    return t


def _wer(ref, hyp):
    pref, phyp = pc_tokens(ref), (pc_tokens(hyp) if hyp else [])
    pS, pD, pI = edit_ops(pref, phyp)
    nref = tokens(normalise_text(ref, 'english'), 'word')
    nhyp = tokens(normalise_text(hyp, 'english'), 'word') if hyp else []
    S, D, I = edit_ops(nref, nhyp)
    return dict(errors_pc=pS + pD + pI, ref_len_pc=len(pref), errors=S + D + I, ref_len=len(nref))


def _clean(pred):
    s = nfkc(pred).replace('\r\n', '\n').replace('\r', '\n').strip()
    return re.sub(r'^```[a-zA-Z]*\n?|\n?```$', '', s).strip()


def _profile(sp, gold, pred):
    s = _clean(pred)
    if not s or is_refusal(s, gold):
        return fail('empty or refusal')
    fields, cur = {}, None
    for ln in s.split('\n'):
        m = _KEY.match(ln)
        if m:
            k = m.group(1).lower()
            k = 'age' if k.startswith('age') else k
            if k in fields:
                cur = None
                continue
            fields[k] = m.group(2)
            cur = k
        elif cur == 'transcript' and ln.strip():
            fields['transcript'] = fields['transcript'] + ' ' + ln.strip()
    if not fields:
        return fail('no "Field: value" line found')
    gf = sp['gold_fields']
    attrs = [f for f in sp['fields'] if f != 'transcript']
    slots, parsed = {}, {}
    for f in attrs:
        v = cat_value(f, fields[f]) if f in fields else None
        parsed[f] = v
        slots[f] = 1 if v is not None and v == gf[f] else 0
    nok = sum(slots[f] for f in attrs)
    parts, extra = [], dict(slots=slots)
    if attrs:
        parts.append(nok / len(attrs))
    ok = nok == len(attrs)
    detail = '%d/%d attributes right' % (nok, len(attrs))
    if 'transcript' in sp['fields']:
        hyp = _unwrap(fields['transcript']) if 'transcript' in fields else ''
        parsed['transcript'] = hyp
        w = _wer(gf['transcript'], hyp)
        extra.update(w)
        prate = w['errors_pc'] / max(w['ref_len_pc'], 1)
        parts.append(max(0.0, 1.0 - prate))
        ok = ok and w['errors_pc'] == 0
        detail += '; transcript PC-WER %d/%d, WER %d/%d' % (w['errors_pc'], w['ref_len_pc'], w['errors'], w['ref_len'])
    value = sum(parts) / len(parts)
    return result('correct' if ok else 'incorrect', parsed=parsed, value=value, detail=detail, **extra)


def _route(sp, gold, pred):
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return fail('empty or refusal')
    b = re.sub(r'^\*+|\*+$', '', body).strip()
    m = _RKEY.match(b)
    v = m.group(2) if m else b
    att = None
    for slot in ('gender', 'age', 'accent'):
        c = cat_value(slot, v)
        if c is not None:
            att = (slot, c)
            break
    if sp['branch'] == 'attr':
        right = att is not None and att[0] == sp['slot'] and att[1] == sp['gold_value']
        extra = dict(slots={sp['slot']: 1 if right else 0}, branch_ok=1 if att is not None else 0)
        parsed = dict(branch='attr', slot=att[0], value=att[1]) if att else dict(branch='transcript', text=b)
        return result('correct' if right else 'incorrect', parsed=parsed, value=1.0 if right else 0.0,
                      detail='attribute %s' % ('right' if right else ('wrong' if att else 'missing: a transcript was given')),
                      **extra)
    if att is not None:
        w = _wer(sp['ref'], '')
        return result('incorrect', parsed=dict(branch='attr', slot=att[0], value=att[1]), value=0.0,
                      detail='wrong branch: an attribute instead of the transcript (PC-WER 1)', slots={}, branch_ok=0, **w)
    w = _wer(sp['ref'], b)
    prate = w['errors_pc'] / max(w['ref_len_pc'], 1)
    return result('correct' if w['errors_pc'] == 0 else 'incorrect', parsed=dict(branch='transcript', text=b),
                  value=max(0.0, 1.0 - prate), slots={}, branch_ok=1,
                  detail='transcript PC-WER %d/%d, WER %d/%d' % (w['errors_pc'], w['ref_len_pc'], w['errors'], w['ref_len']),
                  **w)


@form('l2_saua_profile')
def _l2_saua_profile(sp, gold, pred):
    return _profile(sp, gold, pred) if sp.get('kind') == 'profile' else _route(sp, gold, pred)
