"""L3 (PSC group) forms. Pure Python (stdlib only); JS twin: fsd_eval/web/forms_l3_psc.js.

form `l3_word_values` -- one value per word of a given word list (word-level duration / loudness / pitch).
  params: gold_values [float per word, in order], tol (float), log (bool, optional: compare in semitones,
          err = |12 log2(pred / gold)|; pred <= 0 is a miss), unit (str, for the detail text only).
  parse:  strip one "Here is ...:" preamble / quotes (core.strip_wrappers); split into segments by line
          breaks when the output has any, else by commas / semicolons; from every segment take its LAST
          number (so "24: 0.35" -> 0.35, "can: 410 Hz" -> 410); segments without a number are skipped.
          Numbers are ASCII digits with an optional sign and decimals ("-21", "0.35", ".5").
  score:  values are paired with the gold words by position; a missing value is a miss, extra values are
          ignored. A word is a hit when err <= tol. status 'scored', value = miss share (0 = all words hit),
          extras n_ok, n_words, n_paired, abs_err (sum of errors over paired words with a valid value).
  fail:   empty output or refusal, or no number at all (scored as every word missed: value 1.0).
"""
import math
import re

from ..core import fail, form, is_refusal, result, strip_wrappers

_NUM = re.compile(r'(?<![0-9A-Za-z_.])[-+−]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)')


def word_values(pred):
    t = strip_wrappers(pred)
    segs = t.split('\n') if '\n' in t else re.split(r'[,;]', t)
    out = []
    for s in segs:
        m = _NUM.findall(s)
        if m:
            out.append(float(m[-1].replace('−', '-')))
    return out


@form('l3_word_values')
def _word_values(sp, gold, pred):
    g = [float(x) for x in sp['gold_values']]
    n = len(g)
    miss = dict(n_ok=0, n_words=n, n_paired=0, abs_err=0.0)
    if not pred.strip() or is_refusal(pred, gold):
        r = fail('empty or refusal, every word scored as a miss')
        r.update(value=1.0, **miss)
        return r
    vals = word_values(pred)
    if not vals:
        r = fail('no number found, every word scored as a miss')
        r.update(value=1.0, **miss)
        return r
    tol = float(sp['tol'])
    ok, paired, err_sum = 0, 0, 0.0
    for i in range(min(n, len(vals))):
        p = vals[i]
        if sp.get('log'):
            if p <= 0 or g[i] <= 0:
                continue
            e = abs(12.0 * math.log2(p / g[i]))
        else:
            e = abs(p - g[i])
        paired += 1
        err_sum += e
        if e <= tol + 1e-9:
            ok += 1
    v = 1.0 - ok / n if n else 0.0
    return result('scored', parsed=vals, value=v,
                  detail='%d of %d words within %g %s (%d values given)' % (ok, n, tol, sp.get('unit', ''), len(vals)),
                  n_ok=ok, n_words=n, n_paired=paired, abs_err=err_sum)


# ---------------------------------------------------------------- delivery- / emotion-tagged transcripts

_TAG = re.compile(r'\[([^\[\]\n]{1,40})\]')
_LAB = re.compile(r'^[ \t]*(?:\*\*)?recording[ \t]+[0-9]+[ \t]*(?:\*\*)?[ \t]*:[ \t]*', re.I | re.M)


def _ntag(s):
    return ' '.join(s.lower().split())


def _norm_tokens(s, norm):
    from ..core import normalise_text, tokens
    return tokens(normalise_text(s, norm), 'word') if s.strip() else []


def anchored_tags(s, norm):
    """(words, [(tag, anchor)]) where anchor = the number of words (normalised tokens) before the tag."""
    s = _LAB.sub('', s)
    words, tags, pos = [], [], 0
    for m in _TAG.finditer(s):
        words += _norm_tokens(s[pos:m.start()], norm)
        tags.append((_ntag(m.group(1)), len(words)))
        pos = m.end()
    words += _norm_tokens(s[pos:], norm)
    return words, tags


def _align(ref, hyp):
    """Word-level Levenshtein alignment [(i or None, j or None)] (same tie order as forms/l1_asr.align)."""
    from .l1_asr import align
    return align(ref, hyp)


def positioned_tag_counts(gold, body, norm):
    """Tag-recognition counts (issue p42d6b6y5skvwgrt2ve2, 2026-11-25): a tag is right when the output has the same
    tag at the same place. Each tag is anchored before a word (anchor = words before it). The output's words are
    aligned to the reference words (word-level Levenshtein); output anchor b maps to the span of reference anchors
    [lo, hi], lo = reference words consumed once output word b-1 is aligned (0 for b = 0), hi = reference words
    consumed before output word b is aligned (all of them for b = the end), so reference words the output dropped
    next to the tag do not move it. Output tags are matched in order, each to the first unmatched reference tag with
    the same name whose anchor lies in its span. Returns (tp, n_out_tags, n_ref_tags)."""
    rw, rt = anchored_tags(gold, norm)
    if not body:
        return 0, 0, len(rt)
    hw, ht = anchored_tags(body, norm)
    lo, hi, ci = [0] * (len(hw) + 1), [0] * (len(hw) + 1), 0
    for i, j in _align(rw, hw):
        if j is not None:
            hi[j] = ci
        if i is not None:
            ci += 1
        if j is not None:
            lo[j + 1] = ci
    hi[len(hw)] = len(rw)
    used, tp = [False] * len(rt), 0
    for t, b in ht:
        for k, (rtag, a) in enumerate(rt):
            if not used[k] and rtag == t and lo[b] <= a <= hi[b]:
                used[k] = True
                tp += 1
                break
    return tp, len(ht), len(rt)


def tagged_streams(s, norm):
    """(text tokens, tag list, tag-inclusive token stream) of a delivery-tagged transcript. 'Recording N:' line
    labels are removed first; a tag is any [..] of 1-40 characters on one line."""
    s = _LAB.sub('', s)
    tags = [_ntag(m.group(1)) for m in _TAG.finditer(s)]
    text = _norm_tokens(_TAG.sub(' ', s), norm)
    stream, pos = [], 0
    for m in _TAG.finditer(s):
        stream += _norm_tokens(s[pos:m.start()], norm)
        stream.append('[%s]' % _ntag(m.group(1)))
        pos = m.end()
    stream += _norm_tokens(s[pos:], norm)
    return text, tags, stream


def _refusal(body, gold):
    """core.is_refusal(body, gold) with the gold's 'Recording N:' labels and [tags] removed first, so a reference
    such as "[laughing] Sorry, I ..." still exempts a matching transcript (core only looks at the raw opener)."""
    return is_refusal(body, _TAG.sub(' ', _LAB.sub('', gold or '')).strip())


def _pc_part(sp, ref_text, hyp_text, scored):
    """PC-WER counts (user 2026-11-23: punctuated ASR is headlined by the case- and punctuation-sensitive rate) when
    sp.pc is set: core.pc_tokens on the reference / output text with tags and 'Recording N:' labels already removed.
    Returns (extras dict, rate) or ({}, None)."""
    if not sp.get('pc'):
        return {}, None
    from ..core import edit_ops, pc_tokens
    ref = pc_tokens(ref_text, 'word')
    hyp = pc_tokens(hyp_text, 'word') if scored else []
    S, D, I = edit_ops(ref, hyp)
    E = S + D + I
    return dict(errors_pc=E, ref_len_pc=len(ref), sub_pc=S, dele_pc=D, ins_pc=I), E / max(len(ref), 1)


def _pc_text(s):
    return _TAG.sub(' ', _LAB.sub('', s))


def _bag(p, g):
    from collections import Counter
    cp, cg = Counter(p), Counter(g)
    tp = sum(min(cp[k], cg[k]) for k in cg)
    return tp, len(p) - tp, len(g) - tp


@form('l3_tagged_asr')
def _tagged_asr(sp, gold, pred):
    """Delivery-tagged transcript ([tag] words ..., optionally one 'Recording N:' line per recording).
    params: norm (core normaliser, default 'english').
    parse:  core.strip_wrappers; 'Recording N:' line labels removed from output and reference; [..] tags read in
            order (lower-cased, whitespace squashed); words = the output with tags removed, normalised.
    score:  status 'scored'; value (since 2026-11-25, issue p42d6b6y5skvwgrt2ve2) = 1 - the item's balanced score, the
            mean of the positioned tag F1 (positioned_tag_counts: same tag at the same place, 1 when neither side has a
            tag) and the word accuracy max(0, 1 - PC-WER) (1 - WER without pc); extras ptag_tp / ptag_n_hyp / ptag_n_ref
            (metric_ext `delivery_balanced`). Before: value = per-item WER of the words (tags ignored); extras errors/ref_len/sub/dele/ins
            (read by metrics.error_rate), tag_tp/tag_fp/tag_fn (bag of tags), tw_errors/tw_ref_len (WER over the
            stream in which every tag is one token, at its position), tag_seq_ok (the tag sequence equals the gold's).
    pc:     optional bool. When set, the word part uses the per-item PC-WER of the words (tags and 'Recording N:' labels removed,
            core.pc_tokens: case kept, each punctuation mark a token) and extras errors_pc/ref_len_pc/sub_pc/dele_pc/
            ins_pc feed metrics.error_rate_pc (headline); the normalised counts stay in errors/ref_len (secondary).
    fail:   empty output or refusal (core.is_refusal, not applied when the reference itself opens like one):
            scored as an empty hypothesis (every word and tag missed)."""
    norm = sp.get('norm', 'english')
    from ..core import edit_ops
    rt, rtags, rs = tagged_streams(gold, norm)
    body = strip_wrappers(pred)
    if _refusal(body, gold):
        body = ''
    if body:
        ht, htags, hs = tagged_streams(body, norm)
    else:
        ht, htags, hs = [], [], []
    S, D, I = edit_ops(rt, ht)
    tS, tD, tI = edit_ops(rs, hs)
    tp, fp, fn = _bag(htags, rtags)
    errs = S + D + I
    st = 'scored' if body else 'fail'
    det = '%s: words %d sub, %d del, %d ins over %d; tags %d right, %d extra, %d missed' % (
        'scored' if body else 'empty or refusal, scored as empty', S, D, I, len(rt), tp, fp, fn)
    pcx, prate = _pc_part(sp, _pc_text(gold), _pc_text(body), bool(body))
    if prate is not None:
        det = 'PC-WER %.1f%% (%d errors over %d tokens); normalised %.1f%%; %s' % (
            100 * prate, pcx['errors_pc'], pcx['ref_len_pc'], 100 * errs / max(len(rt), 1), det)
    ptp, pnh, pnr = positioned_tag_counts(gold, body, norm)
    tf1 = 1.0 if pnh + pnr == 0 else 2 * ptp / (pnh + pnr)
    wacc = max(0.0, 1.0 - (prate if prate is not None else errs / max(len(rt), 1)))
    bal = (tf1 + wacc) / 2
    det = 'balanced %.3f (tags at the right place %d of %d ref / %d out, F1 %.3f; word accuracy %.3f); %s' % (
        round(bal, 3), ptp, pnr, pnh, round(tf1, 3), round(wacc, 3), det)
    return result(st, parsed=dict(text=' '.join(ht), tags=htags) if body else None,
                  value=1.0 - bal, detail=det,
                  errors=errs, ref_len=len(rt), sub=S, dele=D, ins=I, tag_tp=tp, tag_fp=fp, tag_fn=fn,
                  tw_errors=tS + tD + tI, tw_ref_len=len(rs), tag_seq_ok=bool(body) and htags == rtags,
                  ptag_tp=ptp, ptag_n_hyp=pnh, ptag_n_ref=pnr, **pcx)


_EMO_LINE = re.compile(r'(?:^|[ \t])(?:\*\*)?emotion(?:\*\*)?[ \t]*:[ \t]*([^\n]*)$', re.I | re.M)


@form('l3_cond_asr')
def _cond_asr(sp, gold, pred):
    """Emotion-conditioned transcription.
    params: mode 'cond' (transcribe only what matches a named emotion; the question defines a none reply) or
            'label' (transcribe one named take, then 'Emotion: <label>'); norm (default 'english');
            cond: none_reply (the literal the question asks for), gold_none (bool);
            label: labels (the label list the question shows), gold_label.
    parse:  core.strip_wrappers. cond: the output is the none reply when, normalised (core.norm_label), it equals
            the question's none reply or 'none'; then the hypothesis is empty. label: the last 'Emotion: x' (at a line start or after
            a space, running to the end of its line) gives the label (exact normalised label, else exactly one listed label as a whole phrase inside it);
            that line is removed and the rest is the transcript.
    score:  status 'scored'; value = per-item word errors / max(reference words, 1), where the reference is the
            gold transcript, or empty when the gold is the none reply (any words transcribed are insertions);
            extras errors/ref_len/sub/dele/ins (metrics.error_rate), decision_ok (cond: none vs some right),
            label_ok (label: label right).
    pc:     optional bool, as in l3_tagged_asr: value = per-item PC-WER of the same reference / hypothesis texts
            (reference empty for a none item), extras errors_pc/ref_len_pc/sub_pc/dele_pc/ins_pc.
    fail:   empty output or refusal (as l3_tagged_asr): scored as an empty hypothesis (decision / label wrong)."""
    from ..core import edit_ops, norm_label
    norm = sp.get('norm', 'english')
    mode = sp['mode']
    ref_text = '' if mode == 'cond' and sp.get('gold_none') else gold
    if mode == 'label':
        ref_text = _EMO_LINE.sub('', gold)
    ref = _norm_tokens(ref_text, norm)
    body = strip_wrappers(pred)
    if _refusal(body, gold):
        body = ''
    extra = {}
    hyp_text = body
    if mode == 'cond':
        nb = norm_label(body)
        is_none = bool(body) and nb in (norm_label(sp.get('none_reply') or ''), 'none')
        if is_none:
            hyp_text = ''
        extra['decision_ok'] = bool(body) and is_none == bool(sp.get('gold_none'))
        parsed = 'NONE' if is_none else None
    else:
        lab = None
        ms = list(_EMO_LINE.finditer(body))
        m = ms[-1] if ms else None
        if m:
            t = norm_label(m.group(1))
            keys = {norm_label(l): l for l in sp['labels']}
            lab = keys.get(t)
            if lab is None:
                hits = sorted({l for k, l in keys.items() if k and re.search(r'(?:^| )' + re.escape(k) + r'(?: |$)', t)})
                lab = hits[0] if len(hits) == 1 else None
            hyp_text = body[:m.start()] + body[m.end():]
        extra['label_ok'] = lab is not None and lab == sp['gold_label']
        parsed = lab
    hyp = _norm_tokens(hyp_text, norm) if body else []
    S, D, I = edit_ops(ref, hyp)
    errs = S + D + I
    st = 'scored' if body else 'fail'
    det = '%s: %d sub, %d del, %d ins over %d reference words%s' % (
        'scored' if body else 'empty or refusal, scored as empty', S, D, I, len(ref),
        ''.join('; %s %s' % (k, 'yes' if v else 'no') for k, v in sorted(extra.items())))
    pcx, prate = _pc_part(sp, ref_text, hyp_text, bool(body))
    if prate is not None:
        det = 'PC-WER %.1f%% (%d errors over %d tokens); normalised %.1f%%; %s' % (
            100 * prate, pcx['errors_pc'], pcx['ref_len_pc'], 100 * errs / max(len(ref), 1), det)
        extra.update(pcx)
    return result(st, parsed=dict(text=' '.join(hyp), choice=parsed) if body else None,
                  value=prate if prate is not None else errs / max(len(ref), 1), detail=det,
                  errors=errs, ref_len=len(ref), sub=S, dele=D, ins=I, **extra)
