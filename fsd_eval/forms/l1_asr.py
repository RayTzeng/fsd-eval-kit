"""Lane L1 group A per-item forms (ASR-type transcripts). Pure Python: stdlib + `regex` (runs in Pyodide).
JS twin: fsd_eval/web/forms_l1_asr.js.

l1_phones
    Phone-sequence output scored by phone error rate (PER).
    params: inventory 'arpabet' | 'ipa'.
    parse:  one "Sure, here is ..." preamble and quotes dropped (core.strip_wrappers). Word separators ("|", "/"),
            commas and other punctuation are ignored.
            arpabet: tokens are runs of ASCII letters (+ stress digit); case-folded to upper, stress digits removed
                     (39-phone set), the spoken-noise token SPN dropped.
            ipa:     NFKC; stress / length / tie marks (ˈ ˌ ː ˑ U+0361 U+035C) removed; a few spelling variants
                     folded to this inventory (ɝ ɚ -> ɜ˞, ə ɐ -> ʌ, g -> ɡ, r -> ɹ); each whitespace chunk is segmented
                     greedily, longest first, into the IPA_PHONES inventory (an unknown character is its own token);
                     tokens made only of punctuation / symbols are dropped.
    fail:   empty output or refusal (scored as an empty hypothesis).
    value:  per-item PER; errors / ref_len / sub / dele / ins feed metrics.error_rate.
    with_boundaries (optional bool; issue 9 of 2026-11-24, set when the question asks for "|" between words): every
            "|" is a token too, on both sides (runs of "|" count once; a leading or trailing "|" is dropped), so a
            missing, extra or misplaced word boundary is an edit like a phone.
    with_stress (optional bool, arpabet only; set when the question asks for stress digits): the stress digit stays
            part of the vowel ("AH0" and "AH1" differ, "AH" without a digit matches neither). The IPA references
            carry no stress marks, so IPA items never set it.

l1_tagged_words
    Transcript with some words marked, scored on (a) the word transcript and (b) the marks.
    params: scheme 'stress' (words wrapped in **...** are stressed; if the output has no "**" at all, single
            *...* marks are read instead) or 'disfluency' (a parenthesised filler "(uh)" is a hesitation token;
            words inside [...] are repeated / abandoned; a word written with a trailing hyphen "f-" is cut off).
    parse:  marks are read left to right; words are lower-cased with punctuation removed (core 'lower_punct'),
            each keeping the mark of the span it came from. A hesitation token is the word "(hes)".
    scoring: reference and output words are aligned by edit distance (ties: match / substitution, then deletion,
            then insertion). A marked reference word aligned to a marked output word is a true positive; a marked
            output word aligned to an unmarked or no reference word is a false positive; a marked reference word
            aligned to an unmarked or no output word is a false negative.
    fail:   empty output or refusal (no words, no marks).
    value:  per-item mark error = 1 - F1 of the marks (0 when neither side marks anything, so a perfect answer is 0);
            extras tp / fp / fn (metric_ext
            `tag_f1`) and errors / ref_len / sub / dele / ins over the plain words (metrics.error_rate = WER).
            scheme 'stress' (issue jrzh1ed12by6vh4vz8wb, 2026-11-25): value = 1 - the item's balanced tagged-word F1
            instead, the mean of the stressed-class and unstressed-class F1 below (a class absent from both sides has
            F1 1). The tp / fp / fn above stay as the position-based mark counts (a marked word aligned to a marked word
            counts even when the words differ).
    extras (every scheme): tp_m / tp_u = aligned word pairs with the SAME word and the same status (marked /
            unmarked), n_ref_m / n_ref_u / n_hyp_m / n_hyp_u = words of each status on each side (metric_ext
            `balanced_tagged_f1`); tag_errors / tag_ref_len = edit distance over tokens in which a marked word is
            '*word' (tagged WER: a right word with the wrong mark is one substitution).
    pc_secondary (optional bool): also return errors_pc / ref_len_pc / sub_pc / dele_pc / ins_pc, the case- and
            punctuation-sensitive word errors (core.pc_tokens) after the markup is removed from both sides (stress:
            every '*'; disfluency: '[' and ']', and the parentheses of a hesitation token, "(uh)" -> "uh"; the reference
            also goes through core.strip_wrappers, as the output does, so a quoted reference keeps 0 errors), for
            metrics.error_rate_pc (PC-WER, a secondary). status / parsed / value are unchanged.

l1_text_pc
    Transcript headlined by PC-WER (rule-rewritten transcripts, and punctuated transcripts whose reference is itself
    wrapped in quotes): core `text_edit` with pc=True forced (norm / unit from sp, default 'english' / 'word'), with
    the reference passed through core.strip_wrappers first, as the output is. Without that, a reference such as
    "'We are lost'" keeps its quotes while the output's are stripped, so even the exact reference scores above 0
    (core text_edit pc branch, 2026-11-23). value = per-item case- and punctuation-sensitive rate (core.pc_tokens,
    the LibriSpeech-PC WER_PC tokenisation); errors_pc / ref_len_pc / sub_pc / dele_pc / ins_pc feed
    metrics.error_rate_pc (headline), errors / ref_len / sub / dele / ins are the normalised counts
    (metrics.error_rate, secondary). fail: empty output or refusal (scored as an empty hypothesis).
"""
import unicodedata

import regex as re

from .. import core
from ..core import form, result

# ---------------------------------------------------------------- phones

ARPA39 = set('AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split())
IPA_PHONES = ['aɪ', 'aʊ', 'eɪ', 'oʊ', 'ɔɪ', 'dʒ', 'tʃ', 'ɜ˞', 'ʌ', 't', 'n', 'ɪ', 's', 'd', 'i', 'ɹ', 'l', 'ɛ', 'k', 'ð',
              'm', 'æ', 'w', 'u', 'z', 'ɑ', 'b', 'v', 'p', 'ɔ', 'f', 'h', 'ŋ', 'j', 'ɡ', 'ʃ', 'θ', 'ʊ', 'ʒ']
_IPA_SORTED = sorted(IPA_PHONES, key=lambda p: -len(p))
_IPA_DROP = re.compile('[ˈˌːˑ͜͡]')
_IPA_FOLD = [('ɝ', 'ɜ˞'), ('ɚ', 'ɜ˞'), ('ə', 'ʌ'), ('ɐ', 'ʌ'), ('g', 'ɡ'), ('r', 'ɹ')]


def _all_ps(tok):
    return all(unicodedata.category(c)[0] in 'PS' for c in tok)


def _bounds(toks):
    out = []
    for t in toks:
        if t == '|' and (not out or out[-1] == '|'):
            continue
        out.append(t)
    if out and out[-1] == '|':
        out.pop()
    return out


def phone_tokens(s, inventory, stress=False, bounds=False):
    if inventory == 'arpabet':
        out = []
        for t in re.findall(r'[A-Za-z]+[0-9]?|\|' if bounds else r'[A-Za-z]+[0-9]?', s):
            if t == '|':
                out.append(t)
                continue
            if not stress:
                t = re.sub(r'[0-9]$', '', t)
            t = t.upper()
            if re.sub(r'[0-9]$', '', t) != 'SPN':
                out.append(t)
        return _bounds(out) if bounds else out
    s = _IPA_DROP.sub('', core.nfkc(s))
    for a, b in _IPA_FOLD:
        s = s.replace(a, b)
    out = []
    for chunk in s.split():
        i = 0
        while i < len(chunk):
            for p in _IPA_SORTED:
                if chunk.startswith(p, i):
                    out.append(p)
                    i += len(p)
                    break
            else:
                out.append(chunk[i])
                i += 1
    out = [t for t in out if (bounds and t == '|') or not _all_ps(t)]
    return _bounds(out) if bounds else out


def phone_kind(sp):
    """'plain' | 'boundary' | 'stress' | 'both' from an l1_phones score dict."""
    b, st = bool(sp.get('with_boundaries')), bool(sp.get('with_stress'))
    return 'both' if b and st else 'boundary' if b else 'stress' if st else 'plain'


@form('l1_phones')
def _phones(sp, gold, pred):
    inv = sp.get('inventory', 'arpabet')
    st, bd = bool(sp.get('with_stress')), bool(sp.get('with_boundaries'))
    ref = phone_tokens(gold, inv, st, bd)
    body = core.strip_wrappers(pred)
    if core.is_refusal(body, gold):
        body = ''
    hyp = phone_tokens(body, inv, st, bd) if body else []
    S, D, I = core.edit_ops(ref, hyp)
    E = S + D + I
    rate = E / max(len(ref), 1)
    st = 'fail' if not body else 'scored'
    return result(st, parsed=' '.join(hyp) if st != 'fail' else None, value=rate,
                  detail='%s: %d sub, %d del, %d ins over %d ref phones (PER %.1f%%)' % (
                      'empty or refusal, scored as empty' if st == 'fail' else 'scored', S, D, I, len(ref), 100 * rate),
                  errors=E, ref_len=len(ref), sub=S, dele=D, ins=I)


# ---------------------------------------------------------------- marked words

_HES = re.compile(r'\(([^()\s]{1,12})\)')


def pc_markup_free(s, scheme):
    """The text with the task's markup removed, for the PC-WER secondary (punctuation and case kept)."""
    if scheme == 'stress':
        return s.replace('*', '')
    return _HES.sub(lambda m: m.group(1), s).replace('[', ' ').replace(']', ' ')


def pc_counts(gold_text, body, unit='word'):
    """PC extras (errors_pc, ref_len_pc, sub_pc, dele_pc, ins_pc); body '' = empty hypothesis."""
    ref = core.pc_tokens(gold_text, unit)
    hyp = core.pc_tokens(body, unit) if body else []
    S, D, I = core.edit_ops(ref, hyp)
    return dict(errors_pc=S + D + I, ref_len_pc=len(ref), sub_pc=S, dele_pc=D, ins_pc=I)


def _words(seg):
    return core.normalise_text(seg, 'lower_punct').split()


def tagged_words(s, scheme):
    """[(word, marked)] in order."""
    s = core.nfkc(s)
    out = []
    if scheme == 'stress':
        mark = '**' if '**' in s else '*'
        parts = s.split(mark)
        for i, seg in enumerate(parts):
            on = i % 2 == 1 and i < len(parts) - 1
            out += [(w, on) for w in _words(seg)]
        return out
    # disfluency
    depth = 0
    for tok in re.findall(r'\([^()\s]{1,12}\)|\[|\]|[^\s\[\]]+', s):
        if tok == '[':
            depth += 1
        elif tok == ']':
            depth = max(depth - 1, 0)
        elif tok.startswith('(') and tok.endswith(')'):
            out.append(('(hes)', True))
        else:
            cut = bool(re.search(r'[\p{L}\p{N}]-$', tok))
            for w in _words(tok):
                out.append((w, depth > 0 or cut))
    return out


def align(ref, hyp):
    """Edit-distance alignment of two token lists: [(i or None, j or None)]."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, path = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            path.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            path.append((i - 1, None))
            i -= 1
        else:
            path.append((None, j - 1))
            j -= 1
    path.reverse()
    return path


@form('l1_tagged_words')
def _tagged(sp, gold, pred):
    scheme = sp.get('scheme', 'stress')
    ref = tagged_words(gold, scheme)
    body = core.strip_wrappers(pred)
    if core.is_refusal(body, gold):
        body = ''
    hyp = tagged_words(body, scheme) if body else []
    rw, hw = [w for w, _ in ref], [w for w, _ in hyp]
    tp = fp = fn = 0
    for i, j in align(rw, hw):
        r = ref[i][1] if i is not None else False
        h = hyp[j][1] if j is not None else False
        tp += r and h
        fp += h and not r
        fn += r and not h
    f1 = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    S, D, I = core.edit_ops(rw, hw)
    st = 'fail' if not hw else 'scored'
    extra = {}
    if sp.get('pc_secondary'):
        extra = pc_counts(pc_markup_free(core.strip_wrappers(gold), scheme), pc_markup_free(body, scheme) if st != 'fail' else '')
    cls = class_counts(ref, hyp)
    tS, tD, tI = core.edit_ops(tagged_tokens(ref), tagged_tokens(hyp))
    value = 1.0 - f1
    det = '%s: marks %d right, %d extra, %d missed (F1 %.2f); words %d sub, %d del, %d ins over %d' % (
        'empty or refusal, scored as empty' if st == 'fail' else 'scored', tp, fp, fn, f1, S, D, I, len(rw))
    if scheme == 'stress':
        fm, fu = _f1(cls['tp_m'], cls['n_ref_m'], cls['n_hyp_m']), _f1(cls['tp_u'], cls['n_ref_u'], cls['n_hyp_u'])
        value = 1.0 - (fm + fu) / 2
        det = '%s: balanced tagged-word F1 %.3f (stressed %d of %d ref / %d out, F1 %.3f; unstressed %d of %d / %d, F1 %.3f); ' \
              'position marks %d right, %d extra, %d missed; words %d sub, %d del, %d ins over %d' % (
                  'empty or refusal, scored as empty' if st == 'fail' else 'scored', round(1.0 - value, 3), cls['tp_m'], cls['n_ref_m'],
                  cls['n_hyp_m'], round(fm, 3), cls['tp_u'], cls['n_ref_u'], cls['n_hyp_u'], round(fu, 3), tp, fp, fn, S, D, I, len(rw))
    return result(st, parsed=None if st == 'fail' else ' '.join(('[%s]' % w) if t else w for w, t in hyp), value=value,
                  detail=det, tp=tp, fp=fp, fn=fn, errors=S + D + I, ref_len=len(rw), sub=S, dele=D, ins=I,
                  tag_errors=tS + tD + tI, tag_ref_len=len(ref), **cls, **extra)


def _f1(tp, nr, nh):
    return 1.0 if nr + nh == 0 else 2 * tp / (nr + nh)


def class_counts(ref, hyp):
    """Balanced tagged-word counts (user spec 2026-11-25): words aligned by `align` on the words alone (marks ignored);
    an aligned pair is a hit of class 'm' (marked) or 'u' (unmarked) when the words are identical AND both sides
    carry that class. n_ref_* / n_hyp_* = words of each class on each side."""
    out = dict(tp_m=0, tp_u=0, n_ref_m=sum(1 for _, t in ref if t), n_hyp_m=sum(1 for _, t in hyp if t))
    out['n_ref_u'], out['n_hyp_u'] = len(ref) - out['n_ref_m'], len(hyp) - out['n_hyp_m']
    for i, j in align([w for w, _ in ref], [w for w, _ in hyp]):
        if i is not None and j is not None and ref[i][0] == hyp[j][0] and ref[i][1] == hyp[j][1]:
            out['tp_m' if ref[i][1] else 'tp_u'] += 1
    return out


def tagged_tokens(seq):
    """Tokens for tagged WER: a marked word is '*word', so a right word with the wrong mark is a substitution."""
    return [('*' + w) if t else w for w, t in seq]


# ---------------------------------------------------------------- case- and punctuation-sensitive WER

@form('l1_text_pc')
def _text_pc(sp, gold, pred):
    """Rule-rewritten transcript headlined by PC-WER (see the module docstring): core text_edit with pc=True."""
    return core.FORMS['text_edit'](dict(sp, pc=True), core.strip_wrappers(gold), pred)
