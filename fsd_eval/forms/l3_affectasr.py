"""L3 affect-group forms (MELD delivery-tagged / emotion-aware ASR). Pure Python (stdlib only);
JS twin: fsd_eval/web/forms_l3_affectasr.js.

form `l3_tagged_asr_tok` -- transcript with inline bracketed tags ("[anger] You did what? [neutral] Fine.").
  params: norm ('english' | 'basic' | 'lower_punct' | 'none', default 'english') for the words.
  parse:  core.strip_wrappers; every "[...]" (1-30 characters, no brackets or line break inside) is a tag token
          "<label>" (label = core.norm_label of its content; any bracket content counts, an unknown one is a wrong
          tag); the text between tags is normalised with `norm` and split into words. Line breaks are ignored.
  score:  three Levenshtein alignments: tagged (tag tokens and words in one sequence; the headline), words only
          (tags removed) and tags only. status 'scored', value = tagged error rate of the item.
  extras: errors/ref_len/sub/dele/ins (tagged; metrics.error_rate(name='tagged_wer') gives the corpus rate),
          w_errors/w_len (words), t_errors/t_len (tags).
  fail:   empty output or refusal: scored as an empty hypothesis (every reference token deleted).
  refusal: core.is_refusal(output, gold), so nothing counts as a refusal on an item whose reference itself opens
          like one ("I'm sorry I gotta cancel...").
  no_refusal_check (optional, both forms): set by the builder only when a NON-reference line of the item (another
          turn the model might transcribe instead) opens like a refusal, so transcribing that wrong line is scored
          as a wrong transcript rather than as a refusal (the gold-aware check cannot see those lines).

form `l3_emo_asr` -- emotion-dependent transcription. The item is right when the emotion-driven DECISION is right;
the words are scored as WER beside it. params: kind, norm (default 'english'), plus per kind:
  kind 'label':  labels [..], gold_label, key ('Emotion' | 'Sentiment'); gold = transcript + "\\n<key>: <label>".
                 parse: the LAST line of the form "<word>: <label>" whose word is emotion / sentiment / label
                 (case-insensitive, optional '*' bold marks) gives the label; that line is removed and the rest is the
                 transcript. decision right = the label equals gold_label (normalised). No such line = wrong.
  kind 'gate':   reply (the "no match" answer the question defines), match (bool), ref (transcript or "").
                 parse: the output is the reply when its norm_label equals the reply's or is "none"; otherwise it is a
                 transcript. decision right = (transcribed) == match. WER reference = ref when match, else empty.
  kind 'pick':   cands [turn texts], target (0-based). parse: transcript; it is assigned to the candidate with the
                 lowest word error rate, if that rate is <= 0.5 and lower than every other candidate's.
                 decision right = assigned == target. WER reference = cands[target].
  kind 'window': cands, targets (0-based list, may be empty), reply. parse: reply -> no turns; otherwise every
                 non-empty line is assigned as in 'pick' (unassigned lines make the decision wrong). decision right =
                 assigned set == targets and no line unassigned. WER reference = the target turns, in order.
  status 'correct' | 'incorrect' by the decision; value = the item's WER; extras errors/ref_len/sub/dele/ins (read
  by metrics.error_rate, corpus WER over all items: transcribing a non-matching line counts as insertions).
  fail:   empty output or refusal (decision wrong; every reference word deleted).
  pc (optional bool, user 2026-11-23): value = the item's PC-WER instead (core.pc_tokens on the same reference text and
  transcript: case kept, each punctuation mark a token); extras errors_pc/ref_len_pc/sub_pc/dele_pc/ins_pc feed
  metrics.error_rate_pc (headline); the normalised counts stay in errors/ref_len (secondary).
"""
import re

from ..core import form, is_refusal, norm_label, normalise_text, result, strip_wrappers, tokens, edit_ops, pc_tokens

_TAG = re.compile(r'\[([^\[\]\n]{1,30})\]')
_LABEL_LINE = re.compile(r'^[ \t]*\**[ \t]*(emotion|sentiment|label)[ \t]*\**[ \t]*[:：][ \t]*\**[ \t]*'
                         r'([A-Za-z]+)[ \t]*\**[ \t.]*$', re.I)


def _words(s, norm):
    s = s.strip()
    return tokens(normalise_text(s, norm), 'word') if s else []


def _body(pred, sp, gold):
    b = strip_wrappers(pred)
    return '' if (is_refusal(b, gold) and not sp.get('no_refusal_check')) else b


def _ph(i):
    """Placeholder word for the i-th tag (letters only, so the normaliser keeps it as one word)."""
    k, out = i, ''
    while True:
        out = 'abcdefghijklmnopqrstuvwxyz'[k % 26] + out
        k //= 26
        if not k:
            break
    return 'qqtag' + out + 'qq'


def tagged_tokens(s, norm):
    """Words and tag tokens in order. The text is normalised ONCE with each tag replaced by a placeholder word
    (normalising the pieces between tags separately leaves stray '.' tokens behind "...")."""
    labels, parts, pos = [], [], 0
    for m in _TAG.finditer(s):
        parts.append(s[pos:m.start()])
        parts.append(' %s ' % _ph(len(labels)))
        labels.append('<' + norm_label(m.group(1)) + '>')
        pos = m.end()
    parts.append(s[pos:])
    toks = _words(''.join(parts), norm)
    ph = {_ph(i): lab for i, lab in enumerate(labels)}
    return [ph.get(t, t) for t in toks]


def _ops(ref, hyp):
    S, D, I = edit_ops(ref, hyp)
    return S, D, I, S + D + I


@form('l3_tagged_asr_tok')
def _tagged_asr(sp, gold, pred):
    norm = sp.get('norm', 'english')
    ref = tagged_tokens(gold, norm)
    body = _body(pred, sp, gold)
    hyp = tagged_tokens(body, norm) if body else []
    S, D, I, E = _ops(ref, hyp)
    rw = [t for t in ref if not t.startswith('<')]
    hw = [t for t in hyp if not t.startswith('<')]
    rt = [t for t in ref if t.startswith('<')]
    ht = [t for t in hyp if t.startswith('<')]
    we = sum(_ops(rw, hw)[:3])
    tg = sum(_ops(rt, ht)[:3])
    rate = E / max(len(ref), 1)
    st = 'scored' if body else 'fail'
    return result(st, parsed=' '.join(hyp) if body else None, value=rate,
                  detail='%s: tagged %d errors / %d tokens (%.1f%%); words %d / %d; tags %d / %d' % (
                      'scored' if body else 'empty or refusal, scored as empty', E, len(ref), 100 * rate, we, len(rw),
                      tg, len(rt)),
                  errors=E, ref_len=len(ref), sub=S, dele=D, ins=I, w_errors=we, w_len=len(rw), t_errors=tg,
                  t_len=len(rt))


def _rate(ref, hyp):
    return sum(_ops(ref, hyp)[:3]) / max(len(ref), 1)


def _assign(line_toks, cands_toks):
    rates = [_rate(c, line_toks) for c in cands_toks]
    best = min(rates)
    if best > 0.5 or rates.count(best) > 1:
        return None
    return rates.index(best)


def _is_reply(body, reply):
    k = norm_label(body)
    return k == norm_label(reply) or k == 'none'


@form('l3_emo_asr')
def _emo_asr(sp, gold, pred):
    norm = sp.get('norm', 'english')
    kind = sp['kind']
    body = _body(pred, sp, gold)
    if kind == 'label':
        lines = gold.split('\n')
        ref_text = '\n'.join(lines[:-1])
    elif kind == 'gate':
        ref_text = sp['ref'] if sp['match'] else ''
    elif kind == 'pick':
        ref_text = sp['cands'][sp['target']]
    else:
        ref_text = '\n'.join(sp['cands'][i] for i in sp['targets'])
    ref = _words(ref_text, norm)
    pc = bool(sp.get('pc'))
    pref = pc_tokens(ref_text, 'word') if pc else []
    if not body:
        pcx = dict(errors_pc=len(pref), ref_len_pc=len(pref), sub_pc=0, dele_pc=len(pref), ins_pc=0) if pc else {}
        return result('fail', parsed=None, value=1.0 if (pref if pc else ref) else 0.0,
                      detail='empty or refusal, scored as empty',
                      errors=len(ref), ref_len=len(ref), sub=0, dele=len(ref), ins=0, **pcx)
    decision, ok, text = None, False, body
    if kind == 'label':
        lines = body.split('\n')
        hit = None
        for i in range(len(lines) - 1, -1, -1):
            m = _LABEL_LINE.match(lines[i])
            if m:
                hit = i
                decision = m.group(2).lower()
                break
        if hit is not None:
            text = '\n'.join(lines[:hit] + lines[hit + 1:])
        ok = decision is not None and norm_label(decision) == norm_label(sp['gold_label'])
    elif kind == 'gate':
        said = not _is_reply(body, sp['reply'])
        decision = 'transcribed' if said else 'reply'
        if not said:
            text = ''
        ok = said == bool(sp['match'])
    elif kind == 'pick':
        ct = [_words(c, norm) for c in sp['cands']]
        decision = _assign(_words(body, norm), ct)
        ok = decision == sp['target']
    else:
        ct = [_words(c, norm) for c in sp['cands']]
        if _is_reply(body, sp['reply']):
            decision, text = [], ''
            ok = not sp['targets']
        else:
            got, bad = [], 0
            for ln in body.split('\n'):
                lt = _words(ln, norm)
                if not lt:
                    continue
                a = _assign(lt, ct)
                if a is None:
                    bad += 1
                elif a not in got:
                    got.append(a)
            decision = sorted(got)
            ok = bad == 0 and decision == sorted(sp['targets'])
    hyp = _words(text, norm)
    S, D, I, E = _ops(ref, hyp)
    value = E / max(len(ref), 1) if ref else float(E)
    det = 'decision %s (%s); %d word errors over %d reference words' % ('right' if ok else 'wrong', decision, E, len(ref))
    pcx = {}
    if pc:
        pS, pD, pI, pE = _ops(pref, pc_tokens(text, 'word'))
        pcx = dict(errors_pc=pE, ref_len_pc=len(pref), sub_pc=pS, dele_pc=pD, ins_pc=pI)
        value = pE / max(len(pref), 1) if pref else float(pE)
        det = 'PC-WER %.1f%% (%d errors over %d tokens); ' % (100 * value, pE, len(pref)) + det
    return result('correct' if ok else 'incorrect', parsed=dict(decision=decision, transcript=' '.join(hyp)),
                  value=value, detail=det, errors=E, ref_len=len(ref), sub=S, dele=D, ins=I, **pcx)
