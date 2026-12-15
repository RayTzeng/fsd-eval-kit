"""meeteval refuses cpWER/tcpWER inputs with more than 20 speakers ("Are you sure?"). Model outputs sometimes invent
dozens of speaker labels (2026-11-25 model runs: 34 and 39 hypothesis speakers against 3-4 reference speakers). Before
scoring, the hypothesis speakers beyond the limit are merged, smallest first by word count, into one overflow
speaker, so every hypothesis word still counts. Items affected are counted by the callers (`*_spk_capped`)."""

LIMIT = 20
OVERFLOW = '__overflow__'


def cap_dict(hyp, limit=LIMIT):
    """{speaker: text} -> same with at most `limit` speakers; returns (dict, capped?)."""
    if len(hyp) <= limit:
        return hyp, False
    order = sorted(hyp, key=lambda s: (-len(str(hyp[s]).split()), str(s)))
    keep, rest = order[:limit - 1], order[limit - 1:]
    out = {s: hyp[s] for s in keep}
    out[OVERFLOW] = ' '.join(str(hyp[s]) for s in rest)
    return out, True


def cap_segments(segs, limit=LIMIT):
    """[(speaker, start, end, words), ...] -> same with at most `limit` distinct speakers; returns (list, capped?)."""
    cnt = {}
    for s, a, b, w in segs:
        cnt[s] = cnt.get(s, 0) + len(str(w).split())
    if len(cnt) <= limit:
        return segs, False
    keep = set(sorted(cnt, key=lambda s: (-cnt[s], str(s)))[:limit - 1])
    return [(s if s in keep else OVERFLOW, a, b, w) for s, a, b, w in segs], True
