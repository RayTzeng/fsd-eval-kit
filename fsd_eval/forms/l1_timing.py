"""Lane L1 time-aligned speech forms. Pure Python: stdlib + `regex` only (runs in Pyodide); JS twin in
fsd_eval/web/forms_l1_timing.js.

Shared parse: timed units
-------------------------
The output is cleaned with core.strip_wrappers, then every time pair is found:
    "[0.55-0.65]", "(0.55 - 0.65)", "0.55-0.65", "0.55 s - 0.65 s", "0.55 to 0.65", "[0.55, 0.65]", "0.55→0.65",
    "0.55 0.65" (whitespace only when both numbers have decimals). ASCII digits only (the output is NFKC'd).
Times-first or times-last is decided on the line of the first time pair: if nothing but bullets, numbering and
punctuation precedes it on that line, each unit's text is what follows its time pair up to the next time pair or
the end of the line ("[0.55-0.65] you", "1. [0.55-0.65] you", "[0.5-0.6] you; [0.6-0.8] know"); otherwise each
unit's text is what precedes its time pair, back to the previous time pair or the start of the line
("you [0.55-0.65]", "you: 0.55-0.65", "you 0.55 0.65"). Lines without a time pair are ignored.
Fallback (l1_word_timed and l1_utt_timed only; user decision 2026-12-04): when no time pair is found, words wrapped
in single time markers are read by wrapped_units ("[0.26]Embrace[0.68][0.7]Him,[0.86]", "[0.2]a[0.5]b[0.9]"); the
detail then ends with "(read as [t]word[t] time markers)". l1_span does not use it.
A failure is an empty output, a refusal, or an output with neither a time pair nor marker-wrapped words.

Forms
-----
l1_word_timed
    Word-timestamped transcript / forced alignment. params: ref = [[word, start, end], ...] (reference times in
    seconds, unrounded), tols = [0.05, 0.1].
    Units are compared by core.norm_label(text) (case and punctuation ignored); units whose key is empty are
    dropped on both sides. Reference and output unit sequences are aligned by Levenshtein distance (backtrace
    prefers match/substitution, then deletion, then insertion). For every exactly matched word pair, its start
    and its end are each a hit at tolerance t when |output - reference| <= t (+1e-9).
    value = 1 - (hits at tols[0]) / (2 * reference words): the boundary miss rate at 50 ms (0 = every reference
    boundary within 50 ms). extras: n_ref, n_hyp, hits (list per tol), n_matched, abs_err (sum of |error| over the
    matched boundaries), errors/ref_len/sub/dele/ins (word errors of the unit sequence), word_hits (list per tol).
    word_hits[t] = matched words whose start AND end are both within tols[t] (word-boundary hits).
    word_f1 (optional bool, issue 7 of 2026-11-24): the per-item value becomes the word-boundary F1 at tols[0],
    2 * word_hits[0] / (reference words + output words) (1 = perfect; 1.0 when both sides are empty); status
    'correct' when it is 1, else 'scored'. A failure has value 0.0. Everything else is unchanged.
l1_utt_timed
    Utterance-timestamped transcript. params: ref = [[start, end, text], ...], norm ('english'), tols = [0.05, 0.1, 0.2].
    Words: the segment texts are joined and scored like text_edit (normalised WER counts).
    Boundaries: reference starts are matched one-to-one to output starts (and ends to ends) within each tolerance,
    greedily by increasing distance (ties: earlier reference, then earlier output).
    value = 1 - boundary F1 at tols[0]. extras: hits (per tol), n_ref_b, n_hyp_b, errors/ref_len/sub/dele/ins;
    parsed = [[start, end, text], ...].
    tcp (optional number, the collar in seconds; issue 8 of 2026-11-24): the per-item value becomes the single-speaker
    tcpWER with that collar, an exact pure-Python port of meeteval's time-constrained WER for one speaker stream:
    each reference sentence and each output line is a segment, its words are the segment text through the same
    normaliser; segments are sorted by start (stable) and empty ones dropped; reference words get meeteval's
    'character_based' pseudo-word intervals (the segment split in proportion to word length in characters), output
    words 'character_based_points' (the centre of those intervals), widened by the collar on both sides; an output
    word may match or substitute a reference word only when the intervals overlap (a.start < b.end and a.end >
    b.start), otherwise it costs a deletion plus an insertion; Levenshtein distance with unit costs. An output
    segment whose end is before its start is treated as ending at its start. value = tcp errors / reference words
    (0 = perfect); extras tcp_errors, tcp_ref_len (metric_ext `utt_tcpwer` recomputes it with meeteval). A failure
    has value 1.0 (every reference word deleted).
    uawer (optional number, the tolerance in seconds; issue s6y23qw20otq06auegdp of 2026-11-25): the per-item value
    becomes the utterance-aligned WER (utt_aligned_errors): reference sentences matched one-to-one, in time order, to
    output lines whose start AND end are each within the tolerance; a matched pair is scored by word edit distance, an
    unmatched reference sentence counts all its words as deletions and an unmatched output line all its words as
    insertions; the matching minimises the total. value = errors / reference words; extras ua_errors, ua_ref_len,
    ua_sub, ua_del, ua_ins, ua_matched, n_ref_utt, n_hyp_utt (metric_ext `utt_aligned_wer`). Takes precedence over
    `tcp` for the value (the tcp extras are still returned). A failure has value 1.0.
l1_span
    One time span (answer localisation). params: ref_start, ref_end, iou_ok (0.5). parse: the first time pair as
    above, else the first two numbers in the output ("from 10.10 s to 11.20 s"). Reversed pairs are swapped.
    status correct when IoU >= iou_ok, else incorrect; value = IoU; extras: overlap, hyp_len, ref_len.
    fail: empty, refusal, fewer than two numbers.
"""
import regex as re

from .. import core
from ..core import form, result, fail

_N = r'([0-9]+(?:\.[0-9]+)?)'
_ND = r'([0-9]+\.[0-9]+)'
_U = r'(?:[ \t]*(?:seconds|secs|sec|s)\b)?'
_TP = re.compile(r'[\[\(]?[ \t]*(?:' + _N + _U + r'[ \t]*(?:-|–|—|~|→|->|to|,)[ \t]*' + _N + _U +
                 r'|' + _ND + r'[ \t]+' + _ND + r')[ \t]*[\]\)]?')
_LEADER = re.compile(r'^[\s\-\*•\.\)\(0-9#:]*$')


def timed_units(text):
    """[(start, end, unit_text)] in output order, or None when no time pair is found."""
    ms = list(_TP.finditer(text))
    if not ms:
        return None
    m0 = ms[0]
    ls = text.rfind('\n', 0, m0.start()) + 1
    first = bool(_LEADER.match(text[ls:m0.start()]))
    out = []
    for i, m in enumerate(ms):
        a = float(m.group(1) if m.group(1) is not None else m.group(3))
        b = float(m.group(2) if m.group(2) is not None else m.group(4))
        if first:
            stop = ms[i + 1].start() if i + 1 < len(ms) else len(text)
            nl = text.find('\n', m.end())
            if 0 <= nl < stop:
                stop = nl
            u = text[m.end():stop]
        else:
            lo = ms[i - 1].end() if i else 0
            nl = text.rfind('\n', 0, m.start()) + 1
            u = text[max(lo, nl):m.start()]
        out.append((a, b, u))
    return out


_MK = re.compile(r'\[[ \t]*([0-9]+(?:\.[0-9]+)?)[ \t]*\]')
_ALNUM = re.compile(r'[\p{L}\p{N}\p{M}]')


def wrapped_units(text):
    """Fallback for outputs with no time pair (user decision 2026-12-04, MOSS-Audio): words wrapped in single time
    markers, "[0.26]Embrace[0.68][0.7]Him,[0.86]". A marker is "[t]" with t in seconds (integer or any number of
    decimals, spaces/tabs allowed inside the brackets). Markers are grouped: consecutive markers separated only by text
    without a letter, digit or mark (nothing, spaces, newlines, "-", ",", ...) form one group. Each unit is the text
    between two neighbouring groups; its start is the LAST marker of the group before it and its end the FIRST marker
    of the group after it, so "[s]w[e][s']w'[e']" (end and start markers side by side) and "[a]w[b]w'[c]" (one shared
    marker between words) both read naturally. Text before the first marker and text after the last marker (no end
    time, e.g. a truncated output) is dropped. Accepted only when the output is marker-wrapped: at least one group
    between two units holds two or more markers, or the output ends with a marker (the last unit is closed); a
    start-only list ("[0.0] word\\n[0.2] word") is not accepted. -> [(start, end, unit_text)] or None."""
    ms = list(_MK.finditer(text))
    if len(ms) < 2:
        return None
    groups, texts = [[float(ms[0].group(1))]], []
    for p, m in zip(ms, ms[1:]):
        gap = text[p.end():m.start()]
        if _ALNUM.search(gap):
            texts.append(gap)
            groups.append([float(m.group(1))])
        else:
            groups[-1].append(float(m.group(1)))
    if not texts:
        return None
    closed = not _ALNUM.search(text[ms[-1].end():])
    if not closed and not any(len(g) >= 2 for g in groups[1:-1]):
        return None
    return [(groups[i][-1], groups[i + 1][0], u) for i, u in enumerate(texts)]


_WRAP_NOTE = ' (read as [t]word[t] time markers)'


def _align(ref, hyp):
    """Levenshtein alignment of two key lists: (S, D, I, [(ref_i, hyp_j) exact matches])."""
    n, m = len(ref), len(hyp)
    C = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        C[i][0] = i
    for j in range(m + 1):
        C[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = C[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
            C[i][j] = min(d, C[i - 1][j] + 1, C[i][j - 1] + 1)
    i, j, S, D, I, pairs = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and C[i][j] == C[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                pairs.append((i - 1, j - 1))
            else:
                S += 1
            i, j = i - 1, j - 1
        elif i > 0 and C[i][j] == C[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    pairs.reverse()
    return S, D, I, pairs


_GOLD_TS = re.compile(r'\[\s*[0-9]+(?:\.[0-9]+)?\s*-\s*[0-9]+(?:\.[0-9]+)?\s*\]')


def _empty_body(pred, gold=None):
    """(body, failed). The gold-aware refusal check sees the gold's words with its '[a-b]' time stamps removed."""
    body = core.strip_wrappers(pred)
    spoken = None if gold is None else ' '.join(_GOLD_TS.sub(' ', gold).split())
    return body, (not body or core.is_refusal(body, spoken))


@form('l1_word_timed')
def _word_timed(sp, gold, pred):
    tols = sp.get('tols') or [0.05, 0.1]
    ref = [(core.norm_label(w), float(s), float(e)) for w, s, e in sp['ref']]
    ref = [r for r in ref if r[0]]
    n = len(ref)
    body, bad = _empty_body(pred, gold)
    units = None if bad else timed_units(body)
    wrapped = False
    if units is None and not bad:
        units = wrapped_units(body)
        wrapped = units is not None
    f1mode = bool(sp.get('word_f1'))
    if units is None:
        return result('fail', value=0.0 if f1mode else 1.0, detail=('empty or refusal' if bad else 'no time pair found') +
                      ': scored as no words (all %d reference words missed)' % n,
                      n_ref=n, n_hyp=0, hits=[0] * len(tols), word_hits=[0] * len(tols), n_matched=0, abs_err=0.0,
                      errors=n, ref_len=n, sub=0, dele=n, ins=0)
    hyp = [(core.norm_label(u), a, b) for a, b, u in units]
    hyp = [h for h in hyp if h[0]]
    S, D, I, pairs = _align([r[0] for r in ref], [h[0] for h in hyp])
    hits = [0] * len(tols)
    whits = [0] * len(tols)
    err = 0.0
    for i, j in pairs:
        ds = []
        for k in (1, 2):
            d = abs(hyp[j][k] - ref[i][k])
            err += d
            ds.append(d)
            for t, tol in enumerate(tols):
                if d <= tol + 1e-9:
                    hits[t] += 1
        for t, tol in enumerate(tols):
            if max(ds) <= tol + 1e-9:
                whits[t] += 1
    parsed = [[h[0], h[1], h[2]] for h in hyp]
    extra = dict(n_ref=n, n_hyp=len(hyp), hits=hits, word_hits=whits, n_matched=len(pairs), abs_err=err,
                 errors=S + D + I, ref_len=n, sub=S, dele=D, ins=I)
    if f1mode:
        f1 = 2 * whits[0] / (n + len(hyp)) if n + len(hyp) else 1.0
        det = 'word-boundary F1 %.3f at %g s: %d of %d reference / %d output words matched with start and end within %g s (%s); word errors %d sub, %d del, %d ins' % (
            f1, tols[0], whits[0], n, len(hyp), tols[0],
            ', '.join('%d within %g s' % (h, t) for h, t in zip(whits[1:], tols[1:])) or '-', S, D, I)
        if wrapped:
            det += _WRAP_NOTE
        return result('correct' if f1 == 1.0 else 'scored', parsed=parsed, value=f1, detail=det, **extra)
    miss = 1.0 - hits[0] / (2 * n) if n else 0.0
    det = 'scored: %d of %d reference boundaries within %g s (%s); %d/%d words matched; word errors %d sub, %d del, %d ins' % (
        hits[0], 2 * n, tols[0], ', '.join('%d within %g s' % (h, t) for h, t in zip(hits[1:], tols[1:])) or '-',
        len(pairs), n, S, D, I)
    if wrapped:
        det += _WRAP_NOTE
    return result('scored', parsed=parsed, value=miss, detail=det, **extra)


def _greedy_match(r, h, tol):
    cand = []
    for i, a in enumerate(r):
        for j, b in enumerate(h):
            d = abs(a - b)
            if d <= tol + 1e-9:
                cand.append((d, i, j))
    cand.sort()
    ur, uh, k = set(), set(), 0
    for d, i, j in cand:
        if i not in ur and j not in uh:
            ur.add(i)
            uh.add(j)
            k += 1
    return k


@form('l1_utt_timed')
def _utt_timed(sp, gold, pred):
    tols = sp.get('tols') or [0.05, 0.1, 0.2]
    norm = sp.get('norm', 'english')
    ref = [(float(s), float(e), t) for s, e, t in sp['ref']]
    rtok = core.tokens(core.normalise_text(' '.join(t for _, _, t in ref), norm), 'word')
    body, bad = _empty_body(pred, gold)
    units = None if bad else timed_units(body)
    wrapped = False
    if units is None and not bad:
        units = wrapped_units(body)
        wrapped = units is not None
    nrb = 2 * len(ref)
    collar = sp.get('tcp')
    tref = tcp_words([(a, b, core.tokens(core.normalise_text(t, norm), 'word')) for a, b, t in ref], False) \
        if collar is not None else []
    ua_tol = sp.get('uawer')
    if units is None:
        extra = dict(tcp_errors=len(tref), tcp_ref_len=len(tref)) if collar is not None else {}
        if ua_tol is not None:
            extra.update(ua_errors=len(rtok), ua_ref_len=len(rtok), ua_sub=0, ua_del=len(rtok), ua_ins=0, ua_matched=0,
                         n_ref_utt=len(ref), n_hyp_utt=0)
        return result('fail', value=1.0, detail=('empty or refusal' if bad else 'no time pair found') +
                      ': scored as empty (no boundaries, all %d reference words deleted)' % len(rtok),
                      hits=[0] * len(tols), n_ref_b=nrb, n_hyp_b=0, errors=len(rtok), ref_len=len(rtok),
                      sub=0, dele=len(rtok), ins=0, **extra)
    units = [(a, b, core.squash(u.strip(' \t;|:-'))) for a, b, u in units]
    htok = core.tokens(core.normalise_text(' '.join(u for _, _, u in units), norm), 'word')
    S, D, I = core.edit_ops(rtok, htok)
    hits = []
    for tol in tols:
        k = _greedy_match([r[0] for r in ref], [u[0] for u in units], tol)
        k += _greedy_match([r[1] for r in ref], [u[1] for u in units], tol)
        hits.append(k)
    nhb = 2 * len(units)
    f1 = 2 * hits[0] / (nrb + nhb) if nrb + nhb else 1.0
    det = 'scored: boundary F1 %.3f at %g s (%d of %d reference / %d output boundaries matched); words %d sub, %d del, %d ins over %d' % (
        f1, tols[0], hits[0], nrb, nhb, S, D, I, len(rtok))
    value, extra = 1.0 - f1, {}
    if collar is not None:
        thyp = tcp_words([(a, max(a, b), core.tokens(core.normalise_text(u, norm), 'word')) for a, b, u in units], True)
        te = tcp_distance(tref, thyp, float(collar))
        value = te / max(len(tref), 1)
        extra = dict(tcp_errors=te, tcp_ref_len=len(tref))
        det = 'tcpWER %.1f%% (%d errors over %d reference words, collar %g s); %s' % (
            100 * value, te, len(tref), float(collar), det[len('scored: '):])
    if ua_tol is not None:
        rsg = [(a, b, core.tokens(core.normalise_text(t, norm), 'word')) for a, b, t in ref]
        hsg = [(a, b, core.tokens(core.normalise_text(u, norm), 'word')) for a, b, u in units]
        ua = utt_aligned_errors(rsg, hsg, float(ua_tol))
        extra.update(ua)
        value = ua['ua_errors'] / max(ua['ua_ref_len'], 1)
        det = 'utterance-aligned WER %.1f%% (%d of %d reference utterances matched within %g s at both ends; %d sub, %d del, ' \
              '%d ins over %d words); %s' % (100 * value, ua['ua_matched'], len(ref), float(ua_tol), ua['ua_sub'], ua['ua_del'],
                                            ua['ua_ins'], ua['ua_ref_len'], det if collar is not None else det[len('scored: '):])
    if wrapped:
        det += _WRAP_NOTE
    return result('scored', parsed=[[a, b, u] for a, b, u in units], value=value, detail=det,
                  hits=hits, n_ref_b=nrb, n_hyp_b=nhb, errors=S + D + I, ref_len=len(rtok), sub=S, dele=D, ins=I, **extra)


def utt_aligned_errors(ref, hyp, tol):
    """Utterance-aligned WER counts (issue s6y23qw20otq06auegdp, 2026-11-25). ref / hyp = [(start, end, tokens)];
    both sorted by start (stable). Reference utterances are matched one-to-one, in order, to output utterances; a pair
    may match only when |start difference| <= tol and |end difference| <= tol (+1e-9). A matched pair costs the word
    edit distance of its two texts; an unmatched reference utterance costs all its words as deletions, an unmatched
    output utterance all its words as insertions. The matching minimises the total (dynamic programming; backtrace
    prefers a match, then an unmatched reference utterance, then an unmatched output utterance)."""
    R = sorted(ref, key=lambda x: x[0])
    H = sorted(hyp, key=lambda x: x[0])
    n, m = len(R), len(H)
    INF = float('inf')
    C = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        C[i][0] = C[i - 1][0] + len(R[i - 1][2])
    for j in range(1, m + 1):
        C[0][j] = C[0][j - 1] + len(H[j - 1][2])
    ops = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            v = min(C[i - 1][j] + len(R[i - 1][2]), C[i][j - 1] + len(H[j - 1][2]))
            r, h = R[i - 1], H[j - 1]
            if abs(r[0] - h[0]) <= tol + 1e-9 and abs(r[1] - h[1]) <= tol + 1e-9:
                o = core.edit_ops(r[2], h[2])
                ops[(i, j)] = o
                v = min(v, C[i - 1][j - 1] + sum(o))
            C[i][j] = v
    i, j, S, D, I, k = n, m, 0, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and (i, j) in ops and C[i][j] == C[i - 1][j - 1] + sum(ops[(i, j)]):
            s_, d_, n_ = ops[(i, j)]
            S, D, I, k = S + s_, D + d_, I + n_, k + 1
            i, j = i - 1, j - 1
        elif i > 0 and C[i][j] == C[i - 1][j] + len(R[i - 1][2]):
            D += len(R[i - 1][2])
            i -= 1
        else:
            I += len(H[j - 1][2])
            j -= 1
    return dict(ua_errors=S + D + I, ua_ref_len=sum(len(r[2]) for r in R), ua_sub=S, ua_del=D, ua_ins=I, ua_matched=k,
                n_ref_utt=n, n_hyp_utt=m)


def tcp_words(segs, points):
    """[(word, start, end)] with meeteval pseudo-word timing: segments sorted by start (stable), empty ones dropped;
    'character_based' intervals (points=False) or 'character_based_points' (points=True)."""
    out = []
    for a, b, toks in sorted([s for s in segs if s[2]], key=lambda s: s[0]):
        if len(toks) == 1:
            iv = [(a, b)]
        else:
            cl = (b - a) / sum(len(w) for w in toks)
            iv, c = [], 0
            for w in toks:
                iv.append((a + cl * c, a + cl * (c + len(w))))
                c += len(w)
        for w, (s, e) in zip(toks, iv):
            if points:
                s = e = (s + e) / 2
            out.append((w, s, e))
    return out


def tcp_distance(ref, hyp, collar):
    """Time-constrained Levenshtein distance (meeteval): hyp intervals widened by the collar; a diagonal step (match
    or substitution) only where the intervals overlap."""
    H = [(w, s - collar, e + collar) for w, s, e in hyp]
    prev = list(range(len(H) + 1))
    for i, (rw, rs, re_) in enumerate(ref, 1):
        cur = [i]
        for j, (hw, hs, he) in enumerate(H, 1):
            v = min(cur[j - 1] + 1, prev[j] + 1)
            if rs < he and re_ > hs:
                v = min(v, prev[j - 1] + (0 if rw == hw else 1))
            cur.append(v)
        prev = cur
    return prev[-1]


_NUM = re.compile(r'(?<![0-9.])[0-9]+(?:\.[0-9]+)?')


@form('l1_span')
def _span(sp, gold, pred):
    body, bad = _empty_body(pred, gold)
    if bad:
        return fail('empty or refusal')
    units = timed_units(body)
    if units:
        a, b = units[0][0], units[0][1]
    else:
        nums = _NUM.findall(body)
        if len(nums) < 2:
            return fail('fewer than two numbers: no time span')
        a, b = float(nums[0]), float(nums[1])
    if b < a:
        a, b = b, a
    rs, re_ = float(sp['ref_start']), float(sp['ref_end'])
    ov = max(0.0, min(b, re_) - max(a, rs))
    un = (b - a) + (re_ - rs) - ov
    iou = ov / un if un > 0 else 0.0
    ok = iou >= float(sp.get('iou_ok', 0.5)) - 1e-9
    return result('correct' if ok else 'incorrect', parsed=[a, b], value=iou,
                  detail='said %g-%g s, gold %g-%g s (IoU %.3f)' % (a, b, rs, re_, iou),
                  overlap=ov, hyp_len=b - a, ref_len=re_ - rs)
