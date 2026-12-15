"""Lane L4 form for timestamped event output (sound event detection / localisation).

form 'l4_events'
  params
    labels        the sound labels the question asks about, in question order (closed vocabulary; every one is
                  shown in the question). One label = single-class mode: lines without a label belong to it.
    gold_events   [[label, onset, offset], ...] in seconds (one merged list per label; may be empty = none).
    duration      evaluated length of the audio in seconds (segment-based metrics).
    onset_collar  per-item matching collar on onsets, seconds (default 0.2)
    offset_pct    offset collar = max(onset_collar, offset_pct * reference length) (default 0.2)
  pinned output (the question's format line):  one line per label,
        Label: 1.20-3.45, 5.00-6.10        or        Label: none
    (single-class mode: "1.20-3.45, 5.00-6.10" or "none")
  lenient parse
    - one 'Here is...:' preamble, quotes and code fences are stripped (core.strip_wrappers);
    - the text is split into lines and ';'-pieces; a piece naming one listed label (case / punctuation
      insensitive, whole phrase, longest match) starts that label's block, and pieces without a label continue
      the current block (so "Dog:\\n1.0-2.0\\n3.0-4.0" works);
    - spans: two numbers joined by '-', '–', '—', 'to', '~' or 'until', each optionally followed by s / sec /
      seconds, optionally in brackets ("[1.20-3.45]", "1.2 s to 3.45 s"); the shipped training form
      "[1.20-3.45] Label" is accepted too;
    - a block with no span and a 'none' / 'no' / 'not present' / 'absent' / 'not heard' / 'does not occur' /
      'does not play' / 'not playing' / 'never' word is an explicit "none" for that label;
    - spans with offset < onset are ignored; labels the question did not list are ignored.
  fail when: empty or refusal; no listed label gets a span or an explicit none.
    A failure is scored by the corpus metrics as an empty estimate (every reference event missed).
  result: status 'scored'; parsed = [[label, onset, offset], ...] sorted; value = 1 - per-item event F1
    (0 = every reference event matched with no extra event; 1 = nothing matched); extras item_f1, n_ref, n_est,
    n_match, answered (labels with a span or an explicit none).
  Per-item matching: one-to-one maximum matching (as sed_eval's 'optimal' event matching) of estimated to reference
  events of the same label, with |onset diff| <= onset_collar and |offset diff| <= max(onset_collar,
  offset_pct * reference length). Corpus metrics are computed by sed_eval itself (metric_ext/l4_sed.py).
"""
import re

from ..core import form, result, fail, strip_wrappers, is_refusal, norm_label

_NUM = r'([0-9]+(?:\.[0-9]+)?)'   # ASCII digits only (kept simple for the JS twin)
_UNIT = r'(?:\s*(?:s|sec|secs|seconds?)\b)?'
_SPAN = re.compile(_NUM + _UNIT + r'\s*(?:-|–|—|~|\bto\b|\buntil\b)\s*' + _NUM + _UNIT, re.I)
_NONE = re.compile(r"\b(?:none|no|not present|absent|not heard|does not occur|doesn't occur|does not play|doesn't play|not playing|never|n/a)\b", re.I)


def _labels_in(piece, keys):
    """listed labels named in the piece as whole phrases; a label whose key is inside a longer matched key
    (as whole words) does not count."""
    t = ' ' + norm_label(piece) + ' '
    hits = [(k, l) for k, l in keys if k and (' ' + k + ' ') in t]
    return [l for k, l in hits if not any(k != k2 and (' ' + k + ' ') in (' ' + k2 + ' ') for k2, _ in hits)]


def parse_events(text, labels):
    """-> (spans {label: [(on, off), ...]}, answered set of labels)."""
    keys = [(norm_label(l), l) for l in labels]
    single = labels[0] if len(labels) == 1 else None
    spans = {l: [] for l in labels}
    answered = set()
    cur = single
    pieces = [p for ln in text.split('\n') for p in ln.split(';')]
    for p in pieces:
        if not p.strip():
            continue
        named = _labels_in(p, keys)
        if len(named) == 1:
            cur = named[0]
        elif len(named) > 1:
            cur = None       # ambiguous piece: skip it and wait for the next label
            continue
        if cur is None:
            continue
        found = False
        for m in _SPAN.finditer(p):
            a, b = float(m.group(1)), float(m.group(2))
            if b >= a:
                spans[cur].append((a, b))
                found = True
        if found:
            answered.add(cur)
        elif _NONE.search(p):
            answered.add(cur)
    return spans, answered


def _max_match(ref, est, onset_collar, offset_pct):
    """size of a maximum one-to-one matching between ref and est spans (Kuhn's augmenting paths)."""
    adj = []
    for (ro, rf) in ref:
        off_c = max(onset_collar, offset_pct * (rf - ro))
        adj.append([j for j, (eo, ef) in enumerate(est)
                    if abs(eo - ro) <= onset_collar + 1e-9 and abs(ef - rf) <= off_c + 1e-9])
    owner = [-1] * len(est)

    def aug(i, seen):
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if owner[j] < 0 or aug(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(1 for i in range(len(ref)) if aug(i, set()))


def item_scores(gold_events, est_spans, labels, onset_collar=0.2, offset_pct=0.2):
    ref = {l: [] for l in labels}
    for l, a, b in gold_events:
        ref.setdefault(l, []).append((float(a), float(b)))
    n_ref = sum(len(v) for v in ref.values())
    n_est = sum(len(v) for v in est_spans.values())
    n_match = sum(_max_match(ref.get(l, []), est_spans.get(l, []), onset_collar, offset_pct) for l in labels)
    f1 = 1.0 if n_ref + n_est == 0 else 2.0 * n_match / (n_ref + n_est)
    return f1, n_ref, n_est, n_match


@form('l4_events')
def _l4_events(sp, gold, pred):
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return fail('empty or refusal')
    labels = sp['labels']
    spans, answered = parse_events(body, labels)
    if not answered:
        return fail('no time span or "none" found for any listed sound')
    f1, n_ref, n_est, n_match = item_scores(sp['gold_events'], spans, labels, sp.get('onset_collar', 0.2),
                                            sp.get('offset_pct', 0.2))
    parsed = sorted([l, a, b] for l in labels for a, b in spans[l])
    missing = [l for l in labels if l not in answered]
    det = '%d reference / %d output events, %d matched: event F1 %.3f' % (n_ref, n_est, n_match, f1)
    if missing:
        det += '; no answer for %s (counted as none)' % ', '.join(missing)
    return result('scored', parsed=parsed, value=round(1.0 - f1, 6), detail=det, item_f1=f1, n_ref=n_ref,
                  n_est=n_est, n_match=n_match, answered=sorted(answered))


# ---------------------------------------------------------------- single interval (first onset .. last offset)

@form('l4_interval')
def _l4_interval(sp, gold, pred):
    """One interval per item, or none (e.g. "when does the first sound start and the last one end").
    params: label (name of the sound, single-class parse), gold_span [onset, offset] or None (no sound), tol (s).
    Parse: as l4_events with one label; the answer interval is the hull of every parsed span (first onset, last
    offset), or "none". Fail: as l4_events.
    correct: gold None and the answer is none; or both are intervals and |onset err| <= tol and |offset err| <= tol.
    value: max(|onset err|, |offset err|) when both are intervals, else 0 (correct) / None (sound-vs-none mismatch).
    parsed: [onset, offset] or [] for none."""
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return fail('empty or refusal')
    lab = sp['label']
    spans, answered = parse_events(body, [lab])
    if not answered:
        return fail('no time span or "none" found')
    s = spans[lab]
    g = sp.get('gold_span')
    tol = float(sp.get('tol', 0.25))
    if not s:
        if g is None:
            return result('correct', parsed=[], value=0.0, detail='said no sound, gold no sound')
        return result('incorrect', parsed=[], value=None, detail='said no sound, gold %.2f-%.2f' % (g[0], g[1]))
    a, b = min(x for x, _ in s), max(y for _, y in s)
    if g is None:
        return result('incorrect', parsed=[a, b], value=None, detail='gave %.2f-%.2f, gold no sound' % (a, b))
    e1, e2 = abs(a - g[0]), abs(b - g[1])
    ok = e1 <= tol + 1e-9 and e2 <= tol + 1e-9
    return result('correct' if ok else 'incorrect', parsed=[a, b], value=round(max(e1, e2), 6),
                  detail='gave %.2f-%.2f, gold %.2f-%.2f (onset err %.2f, offset err %.2f, tol %.2f)' % (
                      a, b, g[0], g[1], e1, e2, tol), onset_err=round(e1, 6), offset_err=round(e2, 6))


# ---------------------------------------------------------------- onset lists (drum hits, note onsets)

_TIME = re.compile(r'(?<![0-9.])([0-9]+(?:\.[0-9]+)?)(?![0-9])')


def parse_onsets(text, labels, synonyms=None):
    """-> (times {label: [t, ...]}, answered set). Pieces = lines, ';' and ',' pieces; a piece naming one listed
    label (or one of its synonyms) switches the current label; every number in the piece is an onset of the
    current label; a piece with no number and a none-word is an explicit none."""
    keys = [(norm_label(l), l) for l in labels]
    for a, l in (synonyms or {}).items():
        keys.append((norm_label(a), l))
    single = labels[0] if len(labels) == 1 else None
    times = {l: [] for l in labels}
    answered = set()
    cur = single
    pieces = [p for ln in text.split('\n') for q in ln.split(';') for p in q.split(',')]
    for p in pieces:
        if not p.strip():
            continue
        named = sorted(set(_labels_in(p, keys)))
        if len(named) == 1:
            cur = named[0]
        elif len(named) > 1:
            cur = None
            continue
        if cur is None or cur not in times:   # a synonym of a label this item does not ask about: its numbers
            continue                          # belong to that label and are ignored (2026-11-26, model runs)
        ts = [float(m.group(1)) for m in _TIME.finditer(p)]
        if ts:
            times[cur] += ts
            answered.add(cur)
        elif _NONE.search(p):
            answered.add(cur)
    return times, answered


def _match_points(ref, est, window):
    adj = [[j for j, e in enumerate(est) if abs(e - r) <= window + 1e-9] for r in ref]
    owner = [-1] * len(est)

    def aug(i, seen):
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if owner[j] < 0 or aug(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(1 for i in range(len(ref)) if aug(i, set()))


@form('l4_onsets')
def _l4_onsets(sp, gold, pred):
    """Onset lists per label ("kick drum: 0.30, 0.80" / "snare drum: none").
    params: labels (asked, in question order), synonyms {alias: label} (optional), gold_onsets {label: [t, ...]}
    (reference times, seconds), window (matching tolerance, default 0.05 s).
    Parse (lenient): see parse_onsets; the training timeline form "0.30 kick, 0.30 snare" also works.
    Fail: empty / refusal / no listed label gets a time or an explicit none.
    value = 1 - per-item onset F1 (maximum one-to-one matching per label within +-window, as mir_eval
    util.match_events); parsed = {label: sorted times}."""
    body = strip_wrappers(pred)
    if not body or is_refusal(body, gold):
        return fail('empty or refusal')
    labels = sp['labels']
    times, answered = parse_onsets(body, labels, sp.get('synonyms'))
    if not answered:
        return fail('no hit time or "none" found for any listed sound')
    w = float(sp.get('window', 0.05))
    n_ref = n_est = n_match = 0
    for l in labels:
        ref = [float(x) for x in sp['gold_onsets'].get(l, [])]
        est = times[l]
        n_ref += len(ref)
        n_est += len(est)
        n_match += _match_points(ref, est, w)
    f1 = 1.0 if n_ref + n_est == 0 else 2.0 * n_match / (n_ref + n_est)
    missing = [l for l in labels if l not in answered]
    det = '%d reference / %d output onsets, %d matched within %.3f s: onset F1 %.3f' % (n_ref, n_est, n_match, w, f1)
    if missing:
        det += '; no answer for %s (counted as none)' % ', '.join(missing)
    return result('scored', parsed={l: sorted(times[l]) for l in labels}, value=round(1.0 - f1, 6), detail=det,
                  item_f1=f1, n_ref=n_ref, n_est=n_est, n_match=n_match, answered=sorted(answered))
