"""L5 music forms (lane L5, 2026-11-19). Pure Python (stdlib only) so the file runs in Pyodide.

Forms
-----
`l5_key`  -- a musical key name scored with the MIREX weighted key score.
    params: gold_key (canonical 'Bb minor' style, ASCII, key-signature spelling).
    parse:  one wrapper preamble is stripped (core.strip_wrappers). A key is a tonic letter A-G, an optional
            accidental (#, b, Unicode sharp/flat, the words 'sharp'/'flat', '-sharp'/'-flat') and a mode
            ('major'/'minor', 'maj'/'min', or 'm' written right after the tonic: 'Am', 'C#m', 'Bbm').
            Case-insensitive mode; the tonic letter must be upper case unless the whole cleaned output is the
            key phrase ('a minor' alone is read as A minor, 'it is in a minor key' is not).
            Enharmonic spellings are the same key (EVAL_SCORING_NOTES rule 6): 'A# minor' = 'Bb minor'.
            If the output STARTS with a key, that key is the answer (later keys are explanation); otherwise
            exactly one distinct key (up to enharmonics) must occur anywhere.
    fail:   empty or refusal; no key with a mode ('Bb' alone has no mode); several different keys and none
            leading.
    verdict: 'correct' when the key and mode match (MIREX score 1.0), else 'incorrect'.
            value = MIREX weighted score, identical to mir_eval.key.weighted_score: 1.0 same key, 0.5 estimate
            a perfect fifth ABOVE the reference in the same mode, 0.3 relative major/minor, 0.2 parallel
            major/minor, 0 otherwise.

`l5_event_times`  -- a list of event times (beats, downbeats, onsets...) scored by F-measure within a window.
    params: ref (list of reference times in seconds from the start of the loaded audio, unrounded),
            window (seconds, default 0.07), kind (free label for aggregators, e.g. 'beat' / 'downbeat').
    parse:  wrapper stripped; list enumerators ('1. ', '2) ' at line start, before a number) and labels such as 'Beat 3:' or
            'Bar 2 -' are removed; 'm:ss.xx' is read as minutes and seconds; a number followed by 'ms' is
            milliseconds; every other non-negative number is a time in seconds. Times are sorted
            (duplicates kept: each counts as a separate estimate).
    fail:   empty or refusal; no number at all.
    verdict: value = F-measure of the maximum one-to-one matching with |ref - est| <= window (the same rule as
            mir_eval.util.match_events / mir_eval.beat.f_measure; sorted 1-D windows make the greedy
            two-pointer matching maximum). 'correct' when F = 1, otherwise 'scored' with value F.
"""
import re

from ..core import form, result, fail, strip_wrappers, is_refusal, nfkc

# ---------------------------------------------------------------- keys

_SEMI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_KEY_RE = re.compile(
    r'(?<![A-Za-z#])([A-Ga-g])\s*(#|b|-?\s*sharp|-?\s*flat)?'
    r'(?:\s*-?\s*(major|minor|maj|min)\b|(m)(?![a-z]))',
    re.I)


def key_pc(tonic, acc):
    pc = _SEMI[tonic.upper()]
    a = (acc or '').lower().replace('-', '').replace(' ', '')
    if a in ('#', 'sharp'):
        pc += 1
    elif a in ('b', 'flat'):
        pc -= 1
    return pc % 12


def _norm_key_text(s):
    s = nfkc(s).replace('♭', 'b').replace('♯', '#')
    return s


def find_keys(s):
    """[(start, pitch_class, mode, upper_tonic)] for every key phrase in s."""
    out = []
    for m in _KEY_RE.finditer(s):
        tonic, acc, mode, mm = m.group(1), m.group(2), m.group(3), m.group(4)
        # 'b' right after a letter is ambiguous only for the letter itself (e.g. 'Bb'); keep regex reading.
        if mm:
            if acc and acc.lower() not in ('#', 'b'):
                continue
            mode = 'minor'
        else:
            mode = 'major' if mode.lower().startswith('maj') else 'minor'
        out.append((m.start(), key_pc(tonic, acc), mode, tonic.isupper(), m.end()))
    return out


def parse_key(pred):
    """(pitch_class, mode) or (None, reason)."""
    body = _norm_key_text(strip_wrappers(pred))
    body = body.strip().rstrip('.!').strip()
    ks = find_keys(body)
    if not ks:
        return None, 'no key with a mode found'
    whole = len(ks) == 1 and ks[0][0] == 0 and ks[0][4] == len(body)
    ks_ok = [k for k in ks if k[3] or whole]
    if not ks_ok:
        return None, 'no key with a capital tonic letter found'
    lead = ks_ok[0]
    if re.fullmatch(r'[\s"\'*(\[]*(?:(?:the )?key(?: is)?|it(?:\'s| is)(?: in)?|in)?[\s:]*', body[:lead[0]], re.I):
        return (lead[1], lead[2]), None
    distinct = sorted(set((k[1], k[2]) for k in ks_ok))
    if len(distinct) == 1:
        return distinct[0], None
    return None, 'names several different keys'


# house key-signature spelling (GiantStepKeys decision: Gb major / Eb minor for the six-accidental tie)
_PC_NAME = {'major': ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'],
            'minor': ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B']}


def key_string(pc, mode):
    """Canonical, mir_eval-readable key string ('Bb minor', 'F# minor', 'Db major')."""
    return '%s %s' % (_PC_NAME[mode][pc], mode)


def mirex_weight(ref, est):
    """mir_eval.key.weighted_score on (pc, mode) tuples."""
    (rk, rm), (ek, em) = ref, est
    if rk == ek and rm == em:
        return 1.0
    if em == rm and (ek - rk) % 12 == 7:
        return 0.5
    if em != rm and rm == 'major' and (ek - rk) % 12 == 9:
        return 0.3
    if em != rm and rm == 'minor' and (ek - rk) % 12 == 3:
        return 0.3
    if em != rm and rk == ek:
        return 0.2
    return 0.0


_REL = {1.0: 'exact', 0.5: 'fifth', 0.3: 'relative', 0.2: 'parallel', 0.0: 'other'}


@form('l5_key')
def _l5_key(sp, gold, pred):
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    est, why = parse_key(pred)
    if est is None:
        return fail(why)
    g = find_keys(_norm_key_text(sp['gold_key']))[0]
    ref = (g[1], g[2])
    w = mirex_weight(ref, est)
    return result('correct' if w == 1.0 else 'incorrect', parsed=key_string(*est), value=w,
                  detail='said %s, gold %s (%s, MIREX %.1f)' % (key_string(*est), sp['gold_key'], _REL[w], w),
                  relation=_REL[w])


# ---------------------------------------------------------------- event-time lists

# ASCII digits only ([0-9], not Unicode \d) so the JS twin reads exactly the same numbers
_ENUM = re.compile(r'(?:^|(?<=\n))[ \t]*(?:[-*\u2022][ \t]*)?[0-9]{1,3}[.)][ \t]+(?=[0-9]|\.[0-9])')
_LABEL = re.compile(r'\b(?:beats?|downbeats?|bars?|onsets?|notes?|events?|chords?)[ \t]*(?:no\.?[ \t]*|#[ \t]*)?'
                    r'[0-9]{1,3}[ \t]*[:=\-\u2013)]', re.I)
_MMSS = re.compile(r'(?<![\w.])([0-9]{1,2}):([0-9]{2}(?:\.[0-9]+)?)(?![\w.])')
_NUM = re.compile(r'(?<![\w.])([0-9]+(?:\.[0-9]+)?|\.[0-9]+)([ \t]*ms\b)?', re.I)


def parse_times(pred):
    body = strip_wrappers(pred)
    body = _ENUM.sub(' ', body)
    body = _LABEL.sub(' ', body)
    times = []

    def mmss(m):
        times.append(int(m.group(1)) * 60 + float(m.group(2)))
        return ' '
    body = _MMSS.sub(mmss, body)
    for m in _NUM.finditer(body):
        v = float(m.group(1))
        if m.group(2):
            v /= 1000.0
        times.append(v)
    return sorted(times)


def match_count(ref, est, window):
    """Size of the maximum matching of sorted ref/est with |r - e| <= window (greedy is optimal in 1-D)."""
    # hit test written exactly as mir_eval.util._fast_hit_windows evaluates it (est - w <= ref <= est + w), so
    # float edge cases such as 1.24 - 1.17 = 0.07000000000000006 resolve the same way
    i = j = n = 0
    while i < len(ref) and j < len(est):
        if est[j] - window <= ref[i] <= est[j] + window:
            n += 1
            i += 1
            j += 1
        elif est[j] < ref[i]:
            j += 1
        else:
            i += 1
    return n


def f_measure(ref, est, window):
    if not ref or not est:
        return 0.0
    n = match_count(ref, est, window)
    p, r = n / len(est), n / len(ref)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


@form('l5_event_times')
def _l5_event_times(sp, gold, pred):
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    est = parse_times(pred)
    if not est:
        return fail('no times found')
    ref = sorted(float(x) for x in sp['ref'])
    w = float(sp.get('window', 0.07))
    f = f_measure(ref, est, w)
    n = match_count(ref, est, w)
    return result('correct' if f == 1.0 else 'scored', parsed=est, value=f,
                  detail='%d of %d times matched within %g s (%d reference); F = %.3f' % (n, len(est), w, len(ref), f),
                  n_match=n, n_est=len(est), n_ref=len(ref))


# ---------------------------------------------------------------- note names (shared by the note forms)
# A note token is a letter A-G (either case), an optional accidental (#, b, Unicode sharp/flat) and an octave
# number (-1..9). MIDI = 12 * (octave + 1) + pitch class (C4 = 60). Times and note tokens never overlap because a
# time is a number not preceded by a word character.
_NOTE = re.compile(r'(?<![A-Za-z])([A-Ga-g])(#|b|♯|♭)?(-1|[0-9])(?![0-9])')


def note_midi(letter, acc, octv):
    pc = _SEMI[letter.upper()]
    if acc in ('#', '♯'):
        pc += 1
    elif acc in ('b', '♭'):
        pc -= 1
    return 12 * (int(octv) + 1) + pc


def find_notes(s):
    return [note_midi(m.group(1), m.group(2), m.group(3)) for m in _NOTE.finditer(s)]


_SHARP_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def midi_name(m):
    """House spelling: sharps, scientific octave (C4 = 60)."""
    return '%s%d' % (_SHARP_NAMES[m % 12], m // 12 - 1)


# ---------------------------------------------------------------- untimed note sequences / note sets

_PLUS = re.compile(r'^\s*\+\s*$')


def find_note_groups(s):
    """Note tokens in reading order, with notes joined by '+' (a chord, 'E2+B2+E3') kept as one group:
    [[midi, ...], ...] (a group is sorted low to high)."""
    out, prev = [], None
    for m in _NOTE.finditer(s):
        v = note_midi(m.group(1), m.group(2), m.group(3))
        if prev is not None and out and _PLUS.match(s[prev:m.start()]):
            out[-1].append(v)
        else:
            out.append([v])
        prev = m.end()
    return [sorted(g) for g in out]


def _gkey(g, pc=False):
    return '+'.join(str(x) for x in sorted(set(y % 12 for y in g)) if pc) if pc else '+'.join(str(x) for x in g)


@form('l5_note_seq')
def _l5_note_seq(sp, gold, pred):
    """A note sequence in order, no times (melody notes; a chord is one event written 'E2+B2+E3').
    sp: ref_midi = [midi or [midi, ...], ...].
    parse: every note token (letter, optional #/b, octave) in reading order; tokens joined by '+' form one chord event;
    enharmonics are the same note (Db4 = C#4). fail: empty or refusal; no note token.
    value = note error rate of this item = Levenshtein(ref, est) / len(ref) over events (an event matches only when its
    MIDI set is identical) ('scored'); extras errors / ref_len (corpus NER), pc_errors (octave-agnostic: events compared
    as pitch-class sets)."""
    from ..core import edit_ops
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    est = find_note_groups(strip_wrappers(pred))
    if not est:
        return fail('no note names found')
    ref = [sorted(int(y) for y in x) if isinstance(x, list) else [int(x)] for x in sp['ref_midi']]
    S, D, I = edit_ops([_gkey(g) for g in ref], [_gkey(g) for g in est])
    pS, pD, pI = edit_ops([_gkey(g, True) for g in ref], [_gkey(g, True) for g in est])
    e = S + D + I
    return result('scored', parsed=['+'.join(midi_name(x) for x in g) for g in est], value=e / max(len(ref), 1),
                  detail='%d sub, %d del, %d ins over %d reference notes' % (S, D, I, len(ref)),
                  errors=e, ref_len=len(ref), pc_errors=pS + pD + pI)


@form('l5_note_set')
def _l5_note_set(sp, gold, pred):
    """The set of notes sounding together (a chord of isolated notes). sp: ref_midi = [int, ...].
    parse: every note token; duplicates collapse; enharmonics are the same note. fail: empty or refusal; no note.
    verdict: 'correct' only for the exact set; value = F1 of the note sets (set_scores reads both)."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    est = sorted(set(find_notes(strip_wrappers(pred))))
    if not est:
        return fail('no note names found')
    ref = sorted(set(int(x) for x in sp['ref_midi']))
    tp = len(set(ref) & set(est))
    f1 = 2 * tp / (len(ref) + len(est))
    ok = est == ref
    return result('correct' if ok else 'incorrect', parsed=[midi_name(x) for x in est], value=f1,
                  detail='%d of %d named notes are in the %d-note reference set' % (tp, len(est), len(ref)),
                  tp=tp, n_pred=len(est), n_gold=len(ref))


# ---------------------------------------------------------------- timed lists (notes, chords, sections)
# A timed answer is split into chunks at newlines, ';' and ' / '. A chunk's time range is the first
# '<t1> - <t2>' (optional 's', '[ ]', 'to' or an en dash) whose numbers are not preceded by a word character;
# the rest of the chunk is its label. Chunks without a range are skipped.
_CHUNK_SPLIT = re.compile(r'\n|;| / ')
_T = r'(?<![\w.])([0-9]+(?:\.[0-9]+)?)'
_RANGE = re.compile(r'\[?[ \t]*' + _T + r'[ \t]*(?:s|sec|seconds)?[ \t]*(?:-|–|—|to)[ \t]*' + _T +
                    r'[ \t]*(?:s|sec|seconds)?\b[ \t]*\]?', re.I)
_START = re.compile(r'\[[ \t]*' + _T + r'[ \t]*(?:s|sec|seconds)?[ \t]*\]|' + _T + r'[ \t]*(?:s|sec|seconds)\b', re.I)


def timed_chunks(pred):
    """[(start, end, label_text)] in answer order, one per chunk that holds a time range."""
    out = []
    for ch in _CHUNK_SPLIT.split(strip_wrappers(pred)):
        m = _RANGE.search(ch)
        if m:
            out.append((float(m.group(1)), float(m.group(2)), (ch[:m.start()] + ' ' + ch[m.end():]).strip()))
    return out


def section_marks(pred):
    """Section list read anywhere in the text: every time range '<a>-<b>' (or, when there is none, every
    start time written '[t]' / '[t s]' / 't s'); the label of a mark is the text up to the next mark.
    Returns [(start, end_or_None, label_text)]."""
    body = strip_wrappers(pred)
    ms = list(_RANGE.finditer(body))
    rng = bool(ms)
    if not rng:
        ms = list(_START.finditer(body))
    out = []
    for i, m in enumerate(ms):
        nxt = ms[i + 1].start() if i + 1 < len(ms) else len(body)
        lab = body[m.end():nxt].strip(' \t\n,;:/-').strip()
        if rng:
            out.append((float(m.group(1)), float(m.group(2)), lab))
        else:
            out.append((float(m.group(1) if m.group(1) is not None else m.group(2)), None, lab))
    return out


def _rint4(x):
    """numpy.around(x, 4) as mir_eval.transcription applies it to onset distances."""
    return round(x * 10000) / 10000


def note_match_count(ref, est, tol):
    """Maximum matching of notes (onset, midi) with |onset difference| (rounded to 1e-4) <= tol and the same MIDI
    pitch (mir_eval's 50-cent pitch tolerance on equal-tempered notes = same MIDI number). Per pitch this is a
    1-D window matching, so the greedy two-pointer pass is maximum."""
    n = 0
    for p in set(m for _, m in ref):
        r = sorted(o for o, m in ref if m == p)
        e = sorted(o for o, m in est if m == p)
        i = j = 0
        while i < len(r) and j < len(e):
            if _rint4(abs(r[i] - e[j])) <= tol:
                n += 1
                i += 1
                j += 1
            elif e[j] < r[i]:
                j += 1
            else:
                i += 1
    return n


@form('l5_timed_notes')
def _l5_timed_notes(sp, gold, pred):
    """Timed note list: one note (or chord 'C3+E3+G3') per chunk with its start-end time.
    sp: ref = [[onset, offset, midi], ...], onset_tol (default 0.05).
    parse: chunks as in timed_chunks; every note token in a chunk is a note on that chunk's interval
    (a chord gives several notes). fail: empty or refusal; no chunk with both a time range and a note.
    value = onset-only note F-measure (mir_eval.transcription with offset_ratio=None): a reference note is hit by
    an estimated note with the same pitch and an onset within onset_tol. 'correct' when F = 1, else 'scored'."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    est = []
    for a, b, lab in timed_chunks(pred):
        for m in find_notes(lab):
            est.append((a, b, m))
    if not est:
        return fail('no timed notes found')
    ref = [(float(o), float(f), int(m)) for o, f, m in sp['ref']]
    tol = float(sp.get('onset_tol', 0.05))
    n = note_match_count([(o, m) for o, _, m in ref], [(o, m) for o, _, m in est], tol)
    p, r = n / len(est), n / len(ref)
    f = 0.0 if n == 0 else 2 * p * r / (p + r)
    parsed = [[a, b, midi_name(m)] for a, b, m in est]
    return result('correct' if f == 1.0 else 'scored', parsed=parsed, value=f,
                  detail='%d of %d notes match (onset within %g s, same pitch); %d reference notes; F = %.3f' % (
                      n, len(est), tol, len(ref), f), n_match=n, n_est=len(est), n_ref=len(ref))


# ---------------------------------------------------------------- chords
# Chord labels map to mir_eval chord syntax. Root: A-G (upper case) with #/b/sharp/flat. Quality words or
# symbols, longest first. 'N' / 'no chord' / 'N.C.' / 'none' / 'silence' = no chord. Anything else = 'X'
# (unknown: wrong against every reference, as in mir_eval).
# (pattern, quality, case-insensitive?) in match order; single-letter symbols (M, m, M7, m7) are case-sensitive
_Q_WORDS = [
    (r'major\s*seventh|major\s*7(?:th)?|maj\s*7|\u03947|\u0394', 'maj7', True),
    (r'M7', 'maj7', False),
    (r'minor\s*seventh|minor\s*7(?:th)?|min\s*7|-7', 'min7', True),
    (r'm7', 'min7', False),
    (r'half[\s-]*diminished(?:\s*seventh)?|m7b5|hdim7?|\u00f8', 'hdim7', True),
    (r'diminished\s*seventh|dim\s*7|\u00b07', 'dim7', True),
    (r'dominant\s*seventh|dominant\s*7(?:th)?|dom\s*7|seventh|7', '7', True),
    (r'diminished|dim|\u00b0', 'dim', True),
    (r'augmented|aug|\+', 'aug', True),
    (r'sus\s*4|suspended\s*fourth|sus', 'sus4', True),
    (r'sus\s*2|suspended\s*second', 'sus2', True),
    (r'minor|min|-', 'min', True),
    (r'm', 'min', False),
    (r'major|maj', 'maj', True),
    (r'M', 'maj', False),
]
_Q_RE = [(re.compile(r'^(?:' + p + r')(?![A-Za-z0-9])', re.I if ci else 0), q) for p, q, ci in _Q_WORDS]
_NOCHORD = re.compile(r'^\W*(?:n|n\.?\s*c\.?|no[\s-]*chord|none|silence|silent|nothing)\W*$', re.I)
_QUAL_BITS = {'maj': (0, 4, 7), 'min': (0, 3, 7), '7': (0, 4, 7, 10), 'maj7': (0, 4, 7, 11), 'min7': (0, 3, 7, 10),
              'dim': (0, 3, 6), 'aug': (0, 4, 8), 'sus2': (0, 2, 7), 'sus4': (0, 5, 7), 'dim7': (0, 3, 6, 9),
              'hdim7': (0, 3, 6, 10)}
_ROOT_NAME = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']


def _strip_q(s):
    return s.strip().strip('()[]:,.').strip()


def parse_chord(label):
    """mir_eval chord string ('C:maj', 'Bb:min7', 'N', 'X') for one label text."""
    t = nfkc(label).replace('♭', 'b').replace('♯', '#')
    t = re.sub(r'\((?:unchecked|approx\.?|maybe)\)', ' ', t, flags=re.I).strip()
    t = _strip_q(t)
    if not t or _NOCHORD.match(t):
        return 'N'
    m = re.match(r'^(?:chord\s*:?\s*)?([A-G])[ \t]*(#|b|-?[ \t]*sharp|-?[ \t]*flat)?', t, re.I)
    if not m or not m.group(1).isupper():
        return 'X'
    acc = (m.group(2) or '').lower().replace('-', '').replace(' ', '').replace('\t', '')
    pc = _SEMI[m.group(1)] + (1 if acc in ('#', 'sharp') else -1 if acc in ('b', 'flat') else 0)
    rest = t[m.end():].strip().lstrip(':').strip()
    rest = re.sub(r'(?i)\bchord\b', '', rest).strip()
    if not rest:
        q = 'maj'
    else:
        q = None
        for rx_, name in _Q_RE:
            mm = rx_.match(rest)
            if mm:
                tail = rest[mm.end():].strip()
                if tail and not re.fullmatch(r'(?i)(?:chord|triad)?\W*', tail):
                    q = None
                    break
                q = name
                break
        if q is None:
            return 'X'
    return '%s:%s' % (_ROOT_NAME[pc % 12], q)


def chord_bits(lab):
    """(root, semitone tuple of 12 ints) as mir_eval.chord.encode gives it (X = -1 everywhere, N = zeros)."""
    if lab == 'X':
        return -1, (-1,) * 12
    if lab == 'N':
        return -1, (0,) * 12
    r, q = lab.split(':')
    bits = [0] * 12
    for i in _QUAL_BITS[q]:
        bits[i] = 1
    return _ROOT_NAME.index(r), tuple(bits)


_MAJ8 = (1, 0, 0, 0, 1, 0, 0, 1)
_MIN8 = (1, 0, 0, 1, 0, 0, 0, 1)


def majmin_cmp(ref, est):
    rr, rs = chord_bits(ref)
    er, es = chord_bits(est)
    sc = 1.0 if (rr == er and rs[:8] == es[:8]) else 0.0
    is_none = rr < 0 and all(x == 0 for x in rs)
    if not (rs[:8] == _MAJ8 or rs[:8] == _MIN8 or is_none):
        return -1.0
    return sc


def est_partition(segs, t0, t1):
    """Estimated (start, end, label) list -> contiguous partition of [t0, t1]: sort by start, clip, cut overlaps
    at the next start, fill gaps with 'N' (mir_eval.util.adjust_intervals pads with N the same way)."""
    segs = sorted((max(a, t0), min(b, t1), l) for a, b, l in segs)
    segs = [(a, b, l) for a, b, l in segs if b > a]
    out, cur = [], t0
    for i, (a, b, l) in enumerate(segs):
        if i + 1 < len(segs):
            b = min(b, segs[i + 1][0])
        if a < cur:
            a = cur
        if b <= a:
            continue
        if a > cur:
            out.append((cur, a, 'N'))
        out.append((a, b, l))
        cur = b
    if cur < t1:
        out.append((cur, t1, 'N'))
    return out


def merged_pieces(ref, est):
    """Union-of-boundaries pieces [(dur, ref_label, est_label)] of two partitions of the same span."""
    bounds = sorted(set([a for a, _, _ in ref] + [b for _, b, _ in ref] + [a for a, _, _ in est] + [b for _, b, _ in est]))
    out = []
    i = j = 0
    for a, b in zip(bounds, bounds[1:]):
        while ref[i][1] <= a:
            i += 1
        while est[j][1] <= a:
            j += 1
        out.append((b - a, ref[i][2], est[j][2]))
    return out


@form('l5_chords')
def _l5_chords(sp, gold, pred):
    """Timed chord list over the clip. sp: ref = [[start, end, mir_eval_label], ...] (contiguous, 'X' = not
    scored: unclear or unverified stretches), span = [t0, t1].
    parse: chunks with a time range (timed_chunks); the chunk's text is the chord label (parse_chord: names
    'C major', 'A minor seventh', 'G dominant seventh', symbols 'Am7', 'G7', 'Cmaj7', 'F#m', 'N' / 'no chord').
    An unreadable label is 'X' (scored wrong). The estimate is clipped to the span, overlaps are cut, gaps = N.
    fail: empty or refusal; no chunk with a time range.
    value = majmin weighted chord symbol recall of this item (mir_eval.chord.majmin + weighted_accuracy);
    extras valid_dur / correct_dur feed the corpus-level (duration-weighted) WCSR. 'correct' when value = 1."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    ch = timed_chunks(pred)
    if not ch:
        return fail('no timed chords found')
    t0, t1 = float(sp['span'][0]), float(sp['span'][1])
    est = est_partition([(a, b, parse_chord(l)) for a, b, l in ch], t0, t1)
    ref = [(float(a), float(b), l) for a, b, l in sp['ref']]
    vd = cd = 0.0
    for d, rl, el in merged_pieces(ref, est):
        c = majmin_cmp(rl, el)
        if c >= 0:
            vd += d
            cd += c * d
    v = cd / vd if vd > 0 else 0.0
    return result('correct' if v == 1.0 else 'scored', parsed=[[a, b, l] for a, b, l in est], value=v,
                  detail='majmin overlap %.2f of %.2f s scored (%.1f%%)' % (cd, vd, 100 * v),
                  valid_dur=vd, correct_dur=cd)


# ---------------------------------------------------------------- music structure (section boundaries)

@form('l5_sections')
def _l5_sections(sp, gold, pred):
    """Section list of a song: 'start-end label' per section (or '[start] label', start times only).
    sp: ref_bounds = sorted boundary times (every section start plus the end of the last section), window (0.5).
    parse: section_marks (time ranges anywhere in the text; else bracketed or 's'-suffixed start times);
    estimated boundaries = every start and end time,
    sorted, duplicates removed. fail: empty or refusal; no chunk with a time.
    value = boundary hit-rate F-measure at +-window with the first and last boundary trimmed, as
    mir_eval.segment.detection(..., trim=True) computes it. 'correct' when F = 1, else 'scored'."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    ch = section_marks(pred)
    if not ch:
        return fail('no section times found')
    eb = sorted(set([a for a, _, _ in ch] + [b for _, b, _ in ch if b is not None]))
    rb = sorted(set(float(x) for x in sp['ref_bounds']))
    w = float(sp.get('window', 0.5))
    r_t, e_t = rb[1:-1], eb[1:-1]
    if not r_t or not e_t:
        f = 0.0
        n = 0
    else:
        n = match_count(r_t, e_t, w)
        p, r = n / len(e_t), n / len(r_t)
        f = 0.0 if p == 0 and r == 0 else 2 * p * r / (p + r)
    return result('correct' if f == 1.0 else 'scored', parsed=[[a, b, l] for a, b, l in ch], value=f,
                  detail='%d of %d inner boundaries within %g s of the %d reference ones; F = %.3f' % (
                      n, len(e_t), w, len(r_t), f), n_match=n, n_est=len(e_t), n_ref=len(r_t))


# ---------------------------------------------------------------- one note (pitch naming)

@form('l5_note')
def _l5_note(sp, gold, pred):
    """One pitch name with octave. sp: ref_midi (int).
    parse: note tokens (letter, optional #/b, octave; enharmonics equal). If the output STARTS with a note (after an
    optional 'The note is' / 'It is' / 'Pitch:' lead-in) that note is the answer; otherwise exactly one distinct note
    must occur. fail: empty or refusal; no note; several different notes and none leading.
    verdict: correct when the MIDI number matches; value 1/0; extras pc_ok (same pitch class) and octave_off."""
    if not pred.strip() or is_refusal(pred, gold):
        return fail('empty or refusal')
    body = strip_wrappers(pred)
    ms = list(_NOTE.finditer(body))
    if not ms:
        return fail('no note name found')
    vals = [note_midi(m.group(1), m.group(2), m.group(3)) for m in ms]
    if re.fullmatch(r'[\s"\'*(\[]*(?:(?:the )?(?:note|pitch)(?: is)?|it(?:\'s| is)|pitch|note)?[\s:]*', body[:ms[0].start()], re.I):
        est = vals[0]
    elif len(set(vals)) == 1:
        est = vals[0]
    else:
        return fail('names several different notes')
    ref = int(sp['ref_midi'])
    ok = est == ref
    return result('correct' if ok else 'incorrect', parsed=midi_name(est), value=1.0 if ok else 0.0,
                  detail='said %s, gold %s' % (midi_name(est), midi_name(ref)),
                  pc_ok=(est - ref) % 12 == 0, semitones_off=est - ref)
