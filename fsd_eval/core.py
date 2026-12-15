"""Per-item scoring core for the FullSpectrum eval suite.

Pure Python (stdlib + `regex`), so the same file runs on the atlas Evaluation page through Pyodide.
Corpus-level metrics (WER over a set, BLEU, SPIDEr, F-measures...) live in metrics.py; this module only
turns ONE model output into a parsed answer and a per-item verdict.

An eval item (one line of tasks/<key>/eval.jsonl) carries
    {"eval_id", "key", "question", "audio": [...], "gold": "<reference answer text>",
     "score": {"form": "<form name>", ...form parameters...}}

score_item(item, prediction) returns a dict:
    status   'correct' | 'incorrect' | 'fail' | 'scored'
             ('scored' = graded by a continuous per-item value, e.g. WER, rather than right/wrong)
    parsed   the extracted answer (letter, letter set, label, number, normalised text...) or None on fail
    value    per-item number when the form has one (WER, absolute error, F1...), else None
    detail   short human-readable reason, shown on the review page
plus any form-specific extras that metrics.py aggregators read (e.g. 'errors', 'ref_len').

Failure ('fail') means NOTHING usable could be extracted: empty output, refusal, no option letter,
a letter that is not an option, no number, a label outside the list. Lenient extraction is not a failure
(user decision 2026-11-19: one failure rate).
"""
import math
import re
import unicodedata

FORMS = {}


def form(name):
    """Register a form handler: fn(score_params, gold, prediction) -> result dict."""
    def deco(fn):
        FORMS[name] = fn
        return fn
    return deco


def result(status, parsed=None, value=None, detail='', **extra):
    d = dict(status=status, parsed=parsed, value=value, detail=detail)
    d.update(extra)
    return d


def fail(detail):
    return result('fail', detail=detail)


def score_item(item, prediction):
    sp = item['score']
    fn = FORMS.get(sp['form'])
    if fn is None:
        raise KeyError('unknown form %r' % sp['form'])
    if prediction is None:
        return fail('no prediction for this item')
    if not isinstance(prediction, str):
        prediction = str(prediction)
    return fn(sp, item.get('gold'), prediction)


# ---------------------------------------------------------------- text helpers

_WS = re.compile(r'\s+')
_QUOTES = '"\'`“”‘’«»「」'


def nfkc(s):
    return unicodedata.normalize('NFKC', s)


def squash(s):
    return _WS.sub(' ', s).strip()


def strip_punct(s):
    """Replace every Unicode punctuation/symbol char with a space (keeps letters, digits, marks)."""
    return ''.join(' ' if unicodedata.category(c)[0] in 'PS' else c for c in s)


def norm_label(s):
    """Case/punctuation/whitespace-insensitive key for label and option-text matching."""
    s = nfkc(s).lower().replace('&', ' and ')
    return squash(strip_punct(s))


_PREAMBLE = re.compile(
    r'^\s*(?:(?:sure|okay|ok|certainly|of course|absolutely|alright)\b[^\n:]{0,40}[.!,:]\s*)?'
    r'(?:(?:here(?:\'s| is| are| it is| they are| you go)|the (?:final )?(?:answer|transcript(?:ion)?|translation|caption|summary|output|lyrics)'
    r'(?: is| are| reads| go)?|(?:final )?answer|(?:[a-z]+ )?(?:transcript(?:ion)?|translation|caption|summary|lyrics)|output)\b[^\n:]{0,60}:\s*)',
    re.I)


def strip_wrappers(s):
    """Lenient clean-up shared by the free-text forms: drop one leading 'Sure, here is the X:' /
    'Answer:' preamble, surrounding quotes and code fences. Never touches the answer body."""
    s = nfkc(s).strip()
    s = re.sub(r'^```[a-zA-Z]*\n?|\n?```$', '', s).strip()
    m = _PREAMBLE.match(s)
    if m:
        s = s[m.end():].strip()   # a preamble with nothing after it leaves an empty answer (= failure)
    if len(s) >= 2 and s[0] in _QUOTES and s[-1] in _QUOTES:
        s = s[1:-1].strip()
    return s


_REFUSAL = re.compile(
    r'^\s*(?:i\'?m sorry|sorry|i (?:can(?:no|\')t|am unable|am not able|cannot)|unable to|as an ai)\b', re.I)


def is_refusal(s, gold=None):
    """A refusal opener ('Sorry', 'I can't', 'As an AI'...). When the item's reference itself starts with such an
    opener (real speech: 'I cannot allow the examination...'), nothing counts as a refusal on that item, so a correct
    output is never failed. Forms pass `gold` for this; without it only the opener is checked."""
    if gold is not None and _REFUSAL.match(str(gold)):
        return False
    return bool(_REFUSAL.match(s or ''))


# ---------------------------------------------------------------- multiple choice

LETTERS = 'ABCDEFGHIJ'


def _option_letters(sp):
    return LETTERS[:len(sp['options'])]


def _leading_letters(t):
    """Letters the output STARTS with: '(B)', 'B', 'B.', 'B)', 'B:', 'B - text', '(A), (C)', 'A, C and D'.
    A capital letter starting a normal word ('A dog barks') is not a letter answer."""
    m = re.match(r'^\s*((?:[\(\[]?\s*[A-Ja-j]\s*[\)\]]?(?:\s*(?:,|;|/|&|\band\b)\s*|\s+(?=[\(\[]?[A-Ja-j](?:[\)\]\.:,;]|\s|$))))*'
                 r'[\(\[]?\s*[A-Ja-j]\s*[\)\]]?)(?=$|[\s\.:,;!\-])', t)
    if not m:
        return []
    head = m.group(1)
    # a single bare letter followed by a lowercase word is an article ('A dog', 'a loud')
    rest = t[m.end():]
    if re.fullmatch(r'\s*[A-Ja-j]\s*', head) and re.match(r'\s+[a-z]', rest):
        return []
    if re.fullmatch(r'\s*[a-j]\s*', head) and rest.strip():
        return []
    letters = [c.upper() for c in re.findall(r'[A-Ja-j]', re.sub(r'\band\b', ' ', head))]
    # '(B) A man speaks' / 'B) a horn': a bare letter joined by a space (not a comma or 'and') and followed by a word
    # is the option text's article, not a second letter
    if (len(letters) > 1 and re.search(r'\s[A-Ja-j]\s*$', head) and not re.search(r'(?:,|;|/|&|\band)\s*[A-Ja-j]\s*$', head)
            and re.match(r'\s+[A-Za-z]', rest)):
        letters = letters[:-1]
    return letters


_LEADIN = re.compile(r'^(?:the\s+)?(?:correct\s+|right\s+|final\s+|best\s+)?(?:answers|answer|options|option|choices|choice|letters|letter)'
                     r'(?:\s+(?:is|are))?\s*[:\-]?\s*', re.I)


def _commit_text(s):
    """Drop a preamble ('Sure, here is the answer:') and a lead-in ('The answer is', 'Options:') so that the
    committed letters lead the text."""
    t = strip_wrappers(s)
    m = _LEADIN.match(t)
    if m and m.end() < len(t):
        t = t[m.end():]
    return t


def _find_letters(s, valid, multi=False):
    """Option letters the output commits to (lenient, house rule 1), in order of appearance.
    Single answer: a leading letter (or leading letter list) is the committed answer and later letters in an
    explanation are ignored; otherwise letters anywhere, bracketed '(B)' or after 'option' / 'answer is'.
    Multi answer: the leading letters plus every bracketed letter, so '(A) dog, (D) rain' gives A, D."""
    t = _commit_text(nfkc(s))
    if multi:
        # '(A) Without, (E) them, (C) a': when the answer marks its letters with brackets, only bracketed letters count,
        # so one-letter option texts ('a', 'I') are never read as extra letters
        br = []
        for m in re.finditer(r'[\(\[]\s*([A-Ja-j])\s*[\)\]]', t):
            if m.group(1).upper() not in br:
                br.append(m.group(1).upper())
        if br:
            return br
    lead = _leading_letters(t)
    out = []
    for L in lead:
        if L not in out:
            out.append(L)
    if lead and not multi:
        return out
    for m in re.finditer(r'[\(\[]\s*([A-Ja-j])\s*[\)\]]', t):
        if m.group(1).upper() not in out:
            out.append(m.group(1).upper())
    if not lead:
        for m in re.finditer(r'\b(?:option|options|answer(?:s)?(?: is| are)?|choice|letter)\s*[:\-]?\s*'
                             r'([A-J])(?![A-Za-z])', t, re.I):
            if m.group(1).upper() not in out:
                out.append(m.group(1).upper())
    if multi and not out:
        # a capital-letter list inside a sentence: 'The mispronounced words are A, E and G.'
        m = re.search(r'(?<![A-Za-z])([A-J](?:\s*(?:,|&|\band\b)\s*[A-J])+)(?![A-Za-z])', t)
        if m:
            for c in re.findall(r'[A-J]', re.sub(r'\band\b', ' ', m.group(1))):
                if c not in out:
                    out.append(c)
    return out


def phrase_hits(text_key, keys):
    """Which of `keys` (normalised phrases) occur in `text_key` as whole phrases, longest match first: a hit
    whose every occurrence lies inside an occurrence of a longer matched key does not count."""
    spans = {}
    for k in keys:
        if not k:
            continue
        for m in re.finditer(r'(?:^| )(' + re.escape(k) + r')(?= |$)', text_key):
            spans.setdefault(k, []).append((m.start(1), m.end(1)))
    keep = []
    for k, sk in spans.items():
        inside = all(any(k2 != k and len(k2) > len(k) and a2 <= a and b <= b2 for k2, s2 in spans.items() for a2, b2 in s2)
                     for a, b in sk)
        if not inside:
            keep.append(k)
    return keep


def _letters_by_text(s, sp):
    """Options whose text occurs in the output as a whole phrase (an option text that only occurs inside a
    longer matched option text does not count separately)."""
    keys = [norm_label(o) for o in sp['options']]
    hit = set(phrase_hits(norm_label(s), keys))
    return [LETTERS[i] for i, k in enumerate(keys) if k in hit]


_NONE_WORDS = ('none', 'none of these', 'none of them', 'none of the above', 'neither', 'neither of them')


@form('mcq_single')
def _mcq_single(sp, gold, pred):
    """One correct option. sp: options=[text,...] in letter order, gold=letter (also item gold text)."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    valid = _option_letters(sp)
    gl = sp['gold_letter']
    found = _find_letters(pred, valid)
    inval = [L for L in found if L not in valid]
    found = [L for L in found if L in valid]
    if not found:
        bytext = _letters_by_text(pred, sp)
        if len(bytext) == 1:
            found = bytext
        elif len(bytext) > 1:
            return fail('names several options by text: ' + ', '.join(bytext))
        elif norm_label(pred) in _NONE_WORDS and len([o for o in sp['options'] if norm_label(o) in _NONE_WORDS or norm_label(o).startswith('none ')]) == 1:
            found = [LETTERS[i] for i, o in enumerate(sp['options']) if norm_label(o) in _NONE_WORDS or norm_label(o).startswith('none ')]
        elif inval:
            return fail('letter %s is not an option (options %s-%s)' % (inval[0], valid[0], valid[-1]))
        else:
            return fail('no option letter or option text found')
    if len(found) > 1:
        return fail('commits to several letters: ' + ', '.join(found))
    L = found[0]
    ok = L == gl
    return result('correct' if ok else 'incorrect', parsed=L, value=1.0 if ok else 0.0,
                  detail='picked (%s), gold (%s)' % (L, gl))


@form('mcq_multi')
def _mcq_multi(sp, gold, pred):
    """Select-all / multi-answer MCQ. sp: options, gold_letters=[...]. Correct = exact set match;
    value = per-item F1 of the chosen set (aggregators may report either)."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    valid = _option_letters(sp)
    found = _find_letters(pred, valid, multi=True)
    inval = [L for L in found if L not in valid]
    found = [L for L in found if L in valid]
    if inval:
        return fail('letter %s is not an option' % inval[0])
    if not found:
        found = _letters_by_text(pred, sp)
    if not found:
        if inval:
            return fail('letter %s is not an option' % inval[0])
        if re.match(r'^\s*(none|no option|neither)\b', pred, re.I):
            found = []
            if sp.get('allow_none'):
                g = set(sp['gold_letters'])
                return result('correct' if not g else 'incorrect', parsed=[], value=1.0 if not g else 0.0,
                              detail='answered none')
        return fail('no option letters found')
    g, p = set(sp['gold_letters']), set(found)
    tp = len(g & p)
    f1 = 2 * tp / (len(g) + len(p)) if (g or p) else 1.0
    ok = g == p
    return result('correct' if ok else 'incorrect', parsed=sorted(p), value=f1,
                  detail='picked %s, gold %s' % (','.join(sorted(p)) or '-', ','.join(sorted(g))),
                  tp=tp, n_pred=len(p), n_gold=len(g))


# ---------------------------------------------------------------- yes / no

_YES = {'yes', 'yeah', 'yep', 'true', 'correct', 'affirmative'}
_NO = {'no', 'nope', 'false', 'incorrect', 'negative'}


@form('yesno')
def _yesno(sp, gold, pred):
    """sp: gold_yesno='yes'|'no'. The leading token decides (house rule 2); if the output does not start
    with yes/no, a single unambiguous standalone yes/no word anywhere is accepted."""
    t = norm_label(pred)
    if not t or is_refusal(pred, gold):
        return fail('empty or refusal')
    w = t.split()
    v = None
    if w[0] in ('yes', 'no'):
        v = w[0]
    else:
        ys = [x for x in w if x == 'yes']
        ns = [x for x in w if x == 'no']
        if ys and not ns:
            v = 'yes'
        elif ns and not ys:
            v = 'no'
    if v is None:
        return fail('no yes/no verdict')
    ok = v == sp['gold_yesno']
    return result('correct' if ok else 'incorrect', parsed=v, value=1.0 if ok else 0.0,
                  detail='said %s, gold %s' % (v, sp['gold_yesno']))


# ---------------------------------------------------------------- closed label list

@form('label')
def _label(sp, gold, pred):
    """Answer is one label from a list the question shows. sp: labels=[...], gold_label, synonyms={alias: label}
    (optional). Exact normalised match first; otherwise exactly one listed label (or alias) appearing as a
    whole phrase, longest match wins. Anything else is a failure (label outside the list)."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    labels = sp['labels']
    keymap = {norm_label(l): l for l in labels}
    for a, l in (sp.get('synonyms') or {}).items():
        keymap.setdefault(norm_label(a), l)
    t = norm_label(strip_wrappers(pred))
    lab = keymap.get(t)
    if lab is None:
        cand = sorted(set(keymap[k] for k in phrase_hits(t, list(keymap))))
        if len(cand) == 1:
            lab = cand[0]
        elif len(cand) > 1:
            return fail('names several labels: ' + '; '.join(cand))
        else:
            return fail('no label from the list')
    ok = lab == sp['gold_label']
    return result('correct' if ok else 'incorrect', parsed=lab, value=1.0 if ok else 0.0,
                  detail='said %s, gold %s' % (lab, sp['gold_label']))


# ---------------------------------------------------------------- numbers

_NUMWORDS = {w: i for i, w in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen '
    'sixteen seventeen eighteen nineteen twenty'.split())}
_TENS = {'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90}
_NUM_RE = re.compile(r'(?<![\w.])[-+−]?\d+(?:,\d{3})*(?:\.\d+)?|(?<![\w.])[-+−]?\.\d+')


def parse_number(s):
    """First number in the output: digits (1,234.5 / -3 / .5), or a spelled number up to ninety-nine."""
    t = nfkc(s)
    m = _NUM_RE.search(t)
    wm = re.search(r'\b(' + '|'.join(list(_NUMWORDS) + list(_TENS)) + r')(?:[\s-]+(one|two|three|four|five|six|'
                   r'seven|eight|nine))?\b', t, re.I)
    if m and (not wm or m.start() <= wm.start()):
        return float(m.group(0).replace(',', '').replace('−', '-'))
    if wm:
        a = wm.group(1).lower()
        v = _NUMWORDS.get(a, _TENS.get(a))
        if wm.group(2) and (a in _TENS or a == 'twenty'):
            v += _NUMWORDS[wm.group(2).lower()]
        return float(v)
    return None


@form('number')
def _number(sp, gold, pred):
    """sp: gold_value (float), tol (abs, default 0), rel_tol (optional), grid (optional: round the parsed value
    to this step before comparing), lo/hi (optional valid range: outside = failure).
    value = absolute error (aggregators compute MAE / RMSE / correlations from parsed values)."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    v = parse_number(pred)
    if v is None:
        return fail('no number found')
    if sp.get('lo') is not None and v < sp['lo'] or sp.get('hi') is not None and v > sp['hi']:
        return fail('number %g outside the valid range [%s, %s]' % (v, sp.get('lo'), sp.get('hi')))
    if sp.get('grid'):
        v = round(round(v / sp['grid']) * sp['grid'], 6)
    g = float(sp['gold_value'])
    err = abs(v - g)
    tol = max(float(sp.get('tol') or 0), float(sp.get('rel_tol') or 0) * abs(g))
    ok = err <= tol + 1e-9
    return result('correct' if ok else 'incorrect', parsed=v, value=err,
                  detail='said %g, gold %g (|err| %g, tol %g)' % (v, g, err, tol))


# ---------------------------------------------------------------- free text (ASR-style edit distance)

def edit_ops(ref, hyp):
    """Levenshtein alignment counts between token lists: (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    prev = [(j, 0, 0, j) for j in range(m + 1)]  # (cost, S, D, I)
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                best = prev[j - 1]
            else:
                c_s, c_d, c_i = prev[j - 1], prev[j], cur[j - 1]
                cands = [(c_s[0] + 1, c_s[1] + 1, c_s[2], c_s[3]),
                         (c_d[0] + 1, c_d[1], c_d[2] + 1, c_d[3]),
                         (c_i[0] + 1, c_i[1], c_i[2], c_i[3] + 1)]
                best = min(cands)
            cur.append(best)
        prev = cur
    _, S, D, I = prev[m]
    return S, D, I


_CJK = re.compile(r'[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]')


def tokens(s, unit):
    """unit 'word' = whitespace words; 'char' = every non-space character (CER); 'mixed' = CJK characters
    as single tokens plus non-CJK words (MER, used for code-switching)."""
    if unit == 'word':
        return s.split()
    if unit == 'char':
        return [c for c in s if not c.isspace()]
    out = []
    for w in s.split():
        buf = ''
        for c in w:
            if _CJK.match(c):
                if buf:
                    out.append(buf)
                    buf = ''
                out.append(c)
            else:
                buf += c
        if buf:
            out.append(buf)
    return out


def normalise_text(s, how):
    from . import textnorm
    if how == 'english':
        return textnorm.english(s)
    if how == 'basic':
        return textnorm.basic(s)
    if how == 'lower_punct':
        return squash(strip_punct(nfkc(s).lower()))
    if how == 'none':
        return squash(nfkc(s))
    raise KeyError('unknown normaliser %r' % how)


# ---------------------------------------------------------------- case- and punctuation-sensitive tokens (PC-WER)

import regex as _rx  # noqa: E402

_PC_WORD = _rx.compile(r"[\p{L}\p{N}\p{M}]+(?:['][\p{L}\p{N}\p{M}]+)*|[^\s\p{L}\p{N}\p{M}]")


def pc_tokens(s, unit='word'):
    """Tokens for PC-WER / PC-CER / PC-MER (user, 2026-11-23: punctuated ASR tasks are headlined by the case- and
    punctuation-sensitive rate). NFKC, curly apostrophe folded to ', whitespace squashed; no other normalisation.
    word: words (in-word apostrophes kept) and each punctuation mark as its own token, case kept (the LibriSpeech-PC
    WER_PC tokenisation). char: every non-space character, punctuation included. mixed: CJK characters one by one,
    other words as in 'word', punctuation marks as tokens."""
    s = squash(nfkc(s).replace('\u2019', "'"))
    if unit == 'char':
        return [c for c in s if not c.isspace()]
    toks = _PC_WORD.findall(s)
    if unit != 'mixed':
        return toks
    out = []
    for t in toks:
        buf = ''
        for c in t:
            if _CJK.match(c):
                if buf:
                    out.append(buf)
                    buf = ''
                out.append(c)
            else:
                buf += c
        if buf:
            out.append(buf)
    return out


@form('text_edit')
def _text_edit(sp, gold, pred):
    """Transcript-style output scored by edit distance (WER / CER / MER).
    sp: norm ('english' | 'basic' | 'lower_punct' | 'none'), unit ('word' | 'char' | 'mixed').
    value = per-item error rate; errors/ref_len feed the corpus-level rate in metrics.py.
    An empty output is a failure and is scored as an empty hypothesis (100% deletions)."""
    ref = tokens(normalise_text(gold, sp.get('norm', 'english')), sp.get('unit', 'word'))
    body = strip_wrappers(pred)
    if is_refusal(body, gold):
        body = ''   # a refusal is a failure, scored as an empty hypothesis (all deletions)
    hyp = tokens(normalise_text(body, sp.get('norm', 'english')), sp.get('unit', 'word')) if body else []
    S, D, I = edit_ops(ref, hyp)
    errs = S + D + I
    rate = errs / max(len(ref), 1)
    st = 'fail' if not body or is_refusal(body, gold) else 'scored'
    extra = dict(errors=errs if st != 'fail' else len(ref), ref_len=len(ref), sub=S, dele=D, ins=I)
    detail = '%s: %d sub, %d del, %d ins over %d ref tokens (%.1f%%)' % (
        'empty or refusal, scored as empty' if st == 'fail' else 'scored', S, D, I, len(ref), 100 * rate)
    if sp.get('pc'):
        # sp.pc = True: also count the case- and punctuation-sensitive rate (PC-WER), the headline of punctuated tasks
        pref = pc_tokens(strip_wrappers(gold), sp.get('unit', 'word'))   # symmetric with the output's clean-up
        phyp = pc_tokens(body, sp.get('unit', 'word')) if st != 'fail' else []
        pS, pD, pI = edit_ops(pref, phyp)
        extra.update(errors_pc=pS + pD + pI, ref_len_pc=len(pref), sub_pc=pS, dele_pc=pD, ins_pc=pI)
        prate = (pS + pD + pI) / max(len(pref), 1)
        detail = 'PC %.1f%% (%d sub, %d del, %d ins over %d tokens); normalised %.1f%%' % (
            100 * prate, pS, pD, pI, len(pref), 100 * rate) if st != 'fail' else detail
        return result(st, parsed=' '.join(phyp) if st != 'fail' else None, value=prate, detail=detail, **extra)
    return result(st, parsed=' '.join(hyp) if st != 'fail' else None, value=rate, detail=detail, **extra)


@form('text_free')
def _text_free(sp, gold, pred):
    """Free text scored only at corpus level (BLEU, chrF, ROUGE, CIDEr/SPICE...). Per item we only clean the
    output; empty = failure (scored as an empty hypothesis). sp.refs (optional) = extra references."""
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return result('fail', parsed='', value=None, detail='empty or refusal, scored as an empty hypothesis')
    return result('scored', parsed=body, value=None, detail='kept for the corpus-level metric')


# lane-owned form modules register themselves on import (fsd_eval/forms/<lane>.py)
from . import forms  # noqa: E402,F401
