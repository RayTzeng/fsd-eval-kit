"""Lane L2 (speaker, conversation, retrieval) per-item forms. Pure Python: stdlib + `regex`-free `re` only.

Forms
-----
l2_pick
    Pick one of N audio inputs ("which recording ...?"). The question's format line asks for the number of the
    recording written like "audio 2".
    params: n (number of candidate recordings), gold (1-based index of the right recording, or 0 = none of
            them, only when allow_none), allow_none (bool, optional).
    parse:  after core.strip_wrappers, every reference to a recording is collected in text order:
              "audio 2" / "recording 2" / "clip 2" / "candidate 2" / "track 2" / "number 2" / "#2" / "audio_2"
              (also "<audio_2>"), the ordinals first..tenth followed by recording / clip / audio / one /
              candidate / track / take / sample (e.g. "the second recording", "the third one"), and a bare
              number when it is the whole answer ("2", "2.").
            The FIRST reference is the committed answer when the output starts with it (after an optional
            "The answer is" / "Answer:"); otherwise all references must agree on one recording.
            With allow_none, an output that names no recording and starts with none / neither / no recording /
            no clip / no match / none of them is the answer "none" (0).
    fail:   empty or refusal (core.is_refusal, gold-aware); no recording named; several different recordings named without a leading one;
            a recording number outside 1..n (e.g. "audio 5" of 3).
    value:  1.0 correct / 0.0 incorrect.

l2_turns
    Who-spoke-when output (speaker diarization) or the target speaker's talk intervals (target-speaker
    diarization, `single` mode), scored by diarization error rate.
    params: gold_turns [[speaker, start, end], ...] in seconds (speaker = any string; empty list = nobody
            talks / the target never talks), duration (evaluated length in seconds = the UEM [0, duration]),
            single (bool: one speaker; speaker labels in the output are ignored), collar (seconds, default
            0.25, per-item value only).
    pinned output (format line): one turn per line, "[start-end] Speaker N" (multi) or "[start-end]" (single),
            times in seconds; "none" when nobody / the target never talks.
    parse:  one preamble/quotes/code fence dropped (core.strip_wrappers). The text is split into lines and
            ';' pieces. A speaker label ("Speaker 2", "Spk 2", "S2", "SPEAKER_02", "speaker B") in a piece sets
            the current speaker; every span in the piece goes to it, pieces without a label continue the
            previous speaker (so "Speaker 1: 0.0-5.0, 6.2-7.6" works). Spans: two numbers joined by '-', '–',
            '—', '~', 'to' or 'until', each optionally followed by s/sec/seconds, optionally bracketed. Spans
            with end <= start are ignored and spans are clipped to [0, duration]. In multi mode spans before
            any label belong to an unlabelled speaker "?". A piece with no span that says none / nobody / no one
            / never / does not speak / not present / no speech is an explicit empty answer.
    fail:   empty or refusal; no span and no explicit empty answer. Scored by the corpus metric as an empty
            hypothesis (all reference speech missed).
    value:  per-item DER on a 10 ms frame grid (md-eval rules: frames within `collar` of a reference
            boundary are not scored, overlapping speech is scored, the speaker mapping maximises matched time;
            an item with no reference speech scores 0 when nothing is predicted, else 1). The corpus DER in
            task_eval.json is computed by meeteval's md-eval (metric_ext/l2_speaker.py `der`).
    extras: ref_time, miss, fa, conf (frame seconds), n_ref_spk, n_hyp_spk; parsed = [[speaker, start, end]...].

l2_ttrans
    Timed speaker-attributed transcript ("[start-end] Speaker N: text" lines; diarization + ASR). Per item it is
    scored by cpWER through lane L1's `l1_spk_transcript` form (the times are removed and every line becomes
    "Speaker N: text", for gold and output alike), so the per-item value and the errors / ref_len extras are exactly
    L1's cpWER. The parsed timed segments are kept (extra `segments`) for the corpus tcpWER (metric_ext/l2_speaker.py
    `tcpwer`, meeteval time-constrained cpWER).
    params: L1's norm / unit / pre (passed through), gold_segments [[speaker, start, end, text], ...].
    parse:  core.strip_wrappers, then line by line: an optional leading span ("[0.00-3.20]", "0.0-3.2 s", "(0.0 to
            3.2)"), then an optional speaker label ("Speaker 1", "Spk 1", "speaker A", with optional brackets or
            bold marks), an optional span after the label ("Speaker 1 [0.00-3.20]:"), a ':' / '：' and the words.
            Spans inside the words are words, not times. A line without a label continues the previous speaker
            (text before any label belongs to an unlabelled speaker); a line without a span takes the previous
            line's end time as its start and end (0 for the first line).
            2026-11-25 (user: "The metric fails if the output is not correctly place on different lines"): a line is
            first split at every turn header inside it (split_turns: a speaker label + ':' together with a time span,
            in either order, optionally bold; a ' | ' / ';' just before it is dropped); a label or a span alone never
            splits. A line with neither a span nor an accepted label is appended to the previous turn's words.
    fail:   empty output or a refusal (L1's rule, gold-aware: no refusal when the reference's first words start like one;
            scored as an empty hypothesis). Text without any label or time is
            scored as one unlabelled speaker (lenient, as in L1).
    tcp_collar: (optional number, seconds; 2026-11-25, issue c2bto08mliha66auezt5 "the time interval has no impact")
            the per-item value becomes the tcpWER at that collar (PC-tcpWER when pc is set): tcp_cp_errors, an exact
            port of meeteval's time-constrained cpWER (checked against meeteval by metric_ext `pc_tcpwer` /
            `tcpwer`, key ..._pyform_agree); extras tcp_errors / tcp_ref_len. Without it the value is L1's cpWER.
            Parsing runs after l1_speech.clean_lines (zero-width characters, CR / Unicode line separators, leading
            list bullets and numbers), and a leading '**' / '__' before the time span is dropped.
    pc:     (optional, bool; user 2026-11-23) passed through to l1_spk_transcript, so the per-item value becomes the
            PC-cpWER (case- and punctuation-sensitive tokens; the times and speaker labels are removed first and never
            scored) with errors_pc/... and parsed_pc extras; the corpus PC-tcpWER is metric_ext/l2_speaker.py
            `pc_tcpwer`.
"""
import re

from .. import core
from ..core import form, result, fail, strip_wrappers, is_refusal

# ---------------------------------------------------------------- l2_pick

_ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth']
_PICK = re.compile(
    r'(?:<?\b(?:audio|recording|clip|candidate|track|number)[\s_#]*([0-9]{1,2})\b>?|#([0-9]{1,2})\b|'
    r'\b(' + '|'.join(_ORD) + r')\s+(?:recording|clip|audio|one|candidate|track|take|sample)s?\b)', re.I)
_LEAD = re.compile(r'^\s*(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*|it\s+is\s+|it\'s\s+)?[\(\[\*"]*\s*(?:the\s+)?', re.I)
_NONE_PICK = re.compile(r'^\s*(?:none|neither|no\s+(?:recording|clip|audio|candidate|match|one)|nothing)\b', re.I)


def picks(text):
    """[(index, start offset)] of every recording reference in the text, in order."""
    out = []
    for m in _PICK.finditer(text):
        if m.group(1) or m.group(2):
            out.append((int(m.group(1) or m.group(2)), m.start()))
        else:
            out.append((_ORD.index(m.group(3).lower()) + 1, m.start()))
    return out


@form('l2_pick')
def _pick(sp, gold, pred):
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return fail('empty or refusal')
    n, g = int(sp['n']), int(sp['gold'])
    m = re.fullmatch(r'\s*[\(\[]?\s*([0-9]{1,2})\s*[\)\]]?\s*\.?\s*', body)
    if m:
        ps = [(int(m.group(1)), 0)]
    else:
        ps = picks(body)
    if not ps:
        if sp.get('allow_none') and _NONE_PICK.match(body):
            ok = g == 0
            return result('correct' if ok else 'incorrect', parsed=0, value=1.0 if ok else 0.0,
                          detail='answered none of them, gold %s' % ('none' if g == 0 else 'audio %d' % g))
        return fail('no recording named')
    lead = _LEAD.match(body)
    if ps[0][1] <= (lead.end() if lead else 0):
        k = ps[0][0]
    else:
        ks = sorted(set(p[0] for p in ps))
        if len(ks) > 1:
            return fail('names several recordings: ' + ', '.join('audio %d' % x for x in ks))
        k = ks[0]
    if not 1 <= k <= n:
        return fail('audio %d is not one of the %d recordings' % (k, n))
    ok = k == g
    return result('correct' if ok else 'incorrect', parsed=k, value=1.0 if ok else 0.0,
                  detail='picked audio %d, gold %s' % (k, 'none' if g == 0 else 'audio %d' % g))


# ---------------------------------------------------------------- l2_turns

_NUM = r'([0-9]+(?:\.[0-9]+)?)'
_UNIT = r'(?:\s*(?:s|sec|secs|seconds?)\b)?'
_SPAN = re.compile(_NUM + _UNIT + r'\s*(?:-|–|—|~|\bto\b|\buntil\b)\s*' + _NUM + _UNIT, re.I)
_SPK = re.compile(r'\b(?:speaker|spkr|spk|talker|person)[\s_\-#]*([0-9]{1,3}|[A-Za-z](?![A-Za-z]))\b|\bS[_\-#]?([0-9]{1,3})\b',
                  re.I)
_EMPTY = re.compile(r"\b(?:none|nobody|no one|never|does not speak|doesn't speak|not present|no speech|"
                    r"does not talk|doesn't talk|not talking|absent)\b", re.I)
FRAME = 100  # frames per second


def _key(tok):
    return str(int(tok)) if tok.isdigit() else tok.upper()


def parse_turns(text, single, duration):
    """-> (turns [[spk, on, off], ...] sorted, explicit_empty bool)."""
    turns, cur, empty = [], ('T' if single else '?'), False
    for ln in text.split('\n'):
        for p in ln.split(';'):
            if not p.strip():
                continue
            rest = p
            if not single:
                m = _SPK.search(p)
                if m:
                    cur = _key(m.group(1) or m.group(2))
                    rest = p[:m.start()] + ' ' + p[m.end():]
            found = False
            for s in _SPAN.finditer(rest):
                a, b = float(s.group(1)), min(float(s.group(2)), float(duration))
                if b > a:
                    turns.append([cur, a, b])
                    found = True
            if not found and _EMPTY.search(p):
                empty = True
    turns.sort(key=lambda t: (t[1], t[2], t[0]))
    return turns, empty


def _frames(turns, nf):
    """{speaker: set of active frame indices} for turns, frame i = [i/100, (i+1)/100)."""
    out = {}
    for spk, a, b in turns:
        s = out.setdefault(spk, set())
        for i in range(max(0, int(round(a * FRAME))), min(nf, int(round(b * FRAME)))):
            s.add(i)
    return out


def hungarian_max(w):
    """Assignment maximising total weight on a rectangular matrix (rows x cols). Returns {row: col}."""
    nr = len(w)
    nc = len(w[0]) if nr else 0
    n = max(nr, nc)
    if n == 0:
        return {}
    big = max([0] + [x for row in w for x in row])
    cost = [[(big - w[i][j]) if i < nr and j < nc else big for j in range(n)] for i in range(n)]
    INF = float('inf')
    u, v, p, way = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    c = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if c < minv[j]:
                        minv[j], way[j] = c, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = {}
    for j in range(1, n + 1):
        i = p[j] - 1
        if i < nr and j - 1 < nc and w[i][j - 1] > 0:
            out[i] = j - 1
    return out


def frame_der(ref_turns, hyp_turns, duration, collar):
    """(miss, fa, conf, ref_time) in seconds on the 10 ms grid, md-eval rules."""
    nf = int(round(float(duration) * FRAME))
    ref, hyp = _frames(ref_turns, nf), _frames(hyp_turns, nf)
    c = int(round(collar * FRAME))
    noscore = set()
    if c > 0:
        for _, a, b in ref_turns:
            for t in (int(round(a * FRAME)), int(round(b * FRAME))):
                for i in range(t - c, t + c):
                    noscore.add(i)
    rk, hk = sorted(ref), sorted(hyp)
    w = [[len([i for i in ref[r] & hyp[h] if i not in noscore]) for h in hk] for r in rk]
    mp = hungarian_max(w)
    pairs = [(rk[i], hk[j]) for i, j in mp.items()]
    miss = fa = conf = rt = 0
    for i in range(nf):
        if i in noscore:
            continue
        nr = sum(1 for r in rk if i in ref[r])
        nh = sum(1 for h in hk if i in hyp[h])
        if not nr and not nh:
            continue
        nc = sum(1 for r, h in pairs if i in ref[r] and i in hyp[h])
        rt += nr
        miss += max(0, nr - nh)
        fa += max(0, nh - nr)
        conf += min(nr, nh) - nc
    return miss / FRAME, fa / FRAME, conf / FRAME, rt / FRAME


@form('l2_turns')
def _turns(sp, gold, pred):
    single = bool(sp.get('single'))
    dur = float(sp['duration'])
    ref = [[str(t[0]), float(t[1]), float(t[2])] for t in sp['gold_turns']]
    body = strip_wrappers(pred)
    failed = not body or is_refusal(body, gold)
    hyp, empty = ([], False) if failed else parse_turns(body, single, dur)
    if not failed and not hyp and not empty:
        failed = True
    if failed:
        hyp = []
    miss, fa, conf, rt = frame_der(ref, hyp, dur, float(sp.get('collar', 0.25)))
    if rt > 0:
        der = (miss + fa + conf) / rt
    else:
        der = 0.0 if fa == 0 else 1.0
    nh = len(set(t[0] for t in hyp))
    det = '%s: DER %.1f%% (miss %.2f s, false alarm %.2f s, confusion %.2f s over %.2f s of speech); %d ref / %d hyp speakers' % (
        'no turns found, scored as empty' if failed else 'scored', 100 * der, miss, fa, conf, rt,
        len(set(t[0] for t in ref)), nh)
    return result('fail' if failed else 'scored', parsed=None if failed else hyp, value=der, detail=det,
                  ref_time=rt, miss=miss, fa=fa, conf=conf, n_ref_spk=len(set(t[0] for t in ref)), n_hyp_spk=nh)


# ---------------------------------------------------------------- l2_ttrans

_TSPAN = r'[\(\[]?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|secs|seconds)?\s*(?:-|–|—|~|to)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|secs|seconds)?\s*[\)\]]?'
_T_LEAD = re.compile(r'^' + _TSPAN + r'\s*[:,\-–]?\s*', re.I)
_T_LABEL = re.compile(r'^[\*_\[\(]*\s*(?:speaker|spkr|spk)\s*[\s_\-#]?\s*([0-9]{1,3}|[A-Za-z](?![A-Za-z]))\s*[\*_\]\)]*\s*', re.I)
_T_AFTER = re.compile(r'^' + _TSPAN + r'\s*', re.I)
_T_COLON = re.compile(r'^[\*_]*\s*[:：]\s*[\*_]*\s*')


_T_PRE = re.compile(r'^[\*_]+(?=\s*[\(\[]?\s*[0-9])')

# A turn header inside a line (issue 2026-11-25, "fails if the output is not correctly placed on different lines"):
# a speaker label with its ':' AND a time span, either "[start-end] Speaker N:" or "Speaker N [start-end]:" /
# "Speaker N (start-end):", optionally in bold. A label or a span alone never splits a line, so "speaker" or a number
# range in the words cannot start a turn.
_T_LBL = r'[\*_\[\(]*\s*(?:speaker|spkr|spk)\s*[\s_\-#]?\s*(?:[0-9]{1,3}|[A-Za-z](?![A-Za-z]))\s*[\*_\]\)]*\s*'
_T_CLN = r'[\*_]*\s*[:：]'
_T_MID = re.compile(r'(?:\*\*|__)?(?:(?:(?=[\(\[])|(?<![0-9.]))' + _TSPAN + r'\s*[:,\-–]?\s*' + _T_LBL + r'(?:' + _TSPAN + r'\s*)?' + _T_CLN +
                    r'|(?<![A-Za-z0-9])' + _T_LBL + _TSPAN + r'\s*' + _T_CLN + r')', re.I)
_T_SEP = re.compile(r'[\s|;；]+$')


def split_turns(ln):
    """One line -> the pieces that each start at a turn header (_T_MID) found after the line start; a ' | ' / ';'
    separator before a header is dropped."""
    cuts = [m.start() for m in _T_MID.finditer(ln) if m.start() > 0]
    if not cuts:
        return [ln]
    out, p = [], 0
    for c in cuts:
        out.append(_T_SEP.sub('', ln[p:c]))
        p = c
    out.append(ln[p:])
    return out


def parse_ttrans(text):
    """-> [[speaker, start, end, words], ...] in output order (speaker '?' before any label). Several turns on one line
    are split at their headers (split_turns); a line with neither a time span nor an accepted speaker label continues
    the previous turn (its words are appended to it, 2026-11-25)."""
    from .l1_speech import clean_lines
    segs, cur, last = [], '?', 0.0
    for ln in [p for x in clean_lines(text).split('\n') for p in split_turns(x.strip())]:
        L = _T_PRE.sub('', ln.strip())
        if not L:
            continue
        a = b = None
        head = False
        m = _T_LEAD.match(L)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            L = L[m.end():]
        m = _T_LABEL.match(L)
        if m:
            rest = L[m.end():]
            if a is None:
                m2 = _T_AFTER.match(rest)
                if m2:
                    a, b = float(m2.group(1)), float(m2.group(2))
                    rest = rest[m2.end():]
            m3 = _T_COLON.match(rest)
            if m3 or not rest.strip():
                cur = _key(m.group(1))
                L = rest[m3.end():] if m3 else ''
                head = True
        if a is None and not head and segs:
            segs[-1][3] = (segs[-1][3] + ' ' + L.strip()).strip()
            continue
        if a is None:
            a = b = last
        last = b
        segs.append([cur, a, b, L.strip()])
    return segs


def _ttrans_text(segs):
    return '\n'.join(('Speaker %s: %s' % (s, w)) if s != '?' else w for s, a, b, w in segs)


@form('l2_ttrans')
def _ttrans(sp, gold, pred):
    gs = [[str(g[0]), float(g[1]), float(g[2]), g[3]] for g in sp['gold_segments']]
    body = strip_wrappers(pred)
    failed = not body or is_refusal(body, gs[0][3] if gs else gold)   # gold-aware: the reference's first words
    segs = [] if failed else parse_ttrans(body)
    htxt = _ttrans_text(segs) if not failed else pred
    if not failed and is_refusal(htxt) and segs and segs[0][0] == '?' and '0' not in {x[0] for x in segs}:
        # gold-aware refusal: the reference starts like a refusal ("Sorry I didn't get..."), but L1's check sees the
        # "Speaker 1:" label of its gold text; unlabelled lines are handed over as one reserved label (same stream).
        htxt = _ttrans_text([['0' if x[0] == '?' else x[0]] + x[1:] for x in segs])
    r = core.FORMS['l1_spk_transcript'](sp, _ttrans_text(gs), htxt)
    r['segments'] = segs if r['status'] != 'fail' else []
    r['n_timed'] = sum(1 for s in segs if s[2] > s[1])
    r['detail'] += '; %d timed lines' % r['n_timed']
    if sp.get('tcp_collar') is not None:
        c = float(sp['tcp_collar'])
        te, tn = tcp_cp_errors(gs, r['segments'], sp, c, bool(sp.get('pc')))
        r['tcp_errors'], r['tcp_ref_len'] = te, tn
        r['value'] = te / max(tn, 1)
        r['detail'] = '%stcpWER %.1f%% (%d errors over %d reference tokens, collar %g s); %s' % (
            'PC ' if sp.get('pc') else '', 100 * r['value'], te, tn, c, r['detail'])
    return r


def _tcp_tokens(w, sp, pc):
    from .l1_speech import _pre
    if pc:
        return core.pc_tokens(_pre(w, sp.get('pre') or []), sp.get('unit', 'word'))
    return core.tokens(core.normalise_text(_pre(w, sp.get('pre') or []), sp.get('norm', 'english')), sp.get('unit', 'word'))


def tcp_cp_errors(ref_segs, hyp_segs, sp, collar, pc):
    """Per-item tcpWER counts (issue c2bto08mliha66auezt5 (b), 2026-11-25), a pure-Python port of meeteval's
    time_constrained_minimum_permutation_word_error_rate as used by metric_ext `tcpwer` / `pc_tcpwer`: segments
    [speaker, start, end, words] are tokenised as there (PC tokens or normalised words, after the `pre` clean-ups),
    empty ones dropped, an output end before its start set to the start; per speaker, the segments are sorted by start
    and their words get meeteval pseudo-word times (reference: character_based intervals, output:
    character_based_points); reference and output speakers are paired one-to-one (Hungarian) to minimise the summed
    time-constrained edit distance (forms/l1_timing.tcp_distance, output words widened by the collar); an unpaired
    speaker counts all its words. Returns (errors, reference tokens)."""
    from .l1_timing import tcp_words, tcp_distance
    from .l1_speech import hungarian

    def streams(segs, hyp):
        out = {}
        for s, a, b, w in segs:
            toks = _tcp_tokens(w, sp, pc)
            if toks:
                out.setdefault(str(s), []).append((float(a), max(float(a), float(b)) if hyp else float(b), toks))
        return {k: tcp_words(v, hyp) for k, v in out.items()}
    R, H = streams(ref_segs, False), streams(hyp_segs, True)
    rk, hk = sorted(R), sorted(H)
    n = max(len(rk), len(hk), 1)
    rl = [R[k] for k in rk] + [[]] * (n - len(rk))
    hl = [H[k] for k in hk] + [[]] * (n - len(hk))
    cost = [[tcp_distance(a, b, collar) for b in hl] for a in rl]
    col = hungarian(cost)
    return sum(cost[i][j] for i, j in enumerate(col)), sum(len(x) for x in rl)
