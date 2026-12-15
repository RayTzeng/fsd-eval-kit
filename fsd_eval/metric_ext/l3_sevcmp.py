"""L3 clinical build helper (no metrics): dysarthria severity comparison eval items for EasyCall and UASpeech.

Every test row carries the per-recording severity levels (`levels`, `level_idx`) and the word, so each item's
gold is recomputed from those, never read from the training answer. The row's family decides the question
type, which keeps the task's designed balance (ties, 0/1/2 counts, no-dysarthria pairs):
  cmp     (rows of family which / same): which speaker is rated more (or less) severe, or the same level;
          3 options: speaker 1, speaker 2, "same level".
  nodys   which speaker has no dysarthria (2 options).
  status  how many of the two speakers have dysarthria (3 options in scale order 0 / 1 / 2, ascending or descending
          per item by md5 hash: round-2 ordinal ruling).
  order3  order three speakers by severity (all 6 orderings as options), least-to-most or most-to-least.
  stmts   select-all over 3-4 statements built here from the levels (dysarthria / no dysarthria / more severe
          than / same level), 1 to n-1 true (mcq_multi, exact set counts for accuracy).
Audio tags appear once each, in a binding lead ("First recording: <audio_1>. ..." or "Recording 1: <audio_1>. ..."),
later mentions are plain text (memory qa-audio-tag-placeholder-rule). Speakers are always referred to as
"the speaker in <recording>". 2026-11-26 tag fix: a stmts row with 3 recordings gets a 3-recording binding (was 2
tags for 3 audios), and a joined row (one concatenated audio entry holding both speakers) gets cfg['joined']
single-recording templates ("the first / second speaker") instead of two-recording tagged ones.
"""
import itertools

from .. import build
from . import l3_buildlib as B

ORD = ['first', 'second', 'third']


def refs(style, n):
    if style == 'ord':
        return ['the %s recording' % ORD[i] for i in range(n)]
    return ['recording %d' % (i + 1) for i in range(n)]


def binding(style, variant, n):
    if style == 'ord':
        if variant == 0:
            return ' '.join('%s recording: <audio_%d>.' % (ORD[i].capitalize(), i + 1) for i in range(n))
        return 'You will hear %s.' % (', then '.join('<audio_%d>' % (i + 1) for i in range(n)))
    if variant == 0:
        return ' '.join('Recording %d: <audio_%d>.' % (i + 1, i + 1) for i in range(n))
    return 'Here are %s recordings: %s.' % ('two' if n == 2 else 'three',
                                           ', '.join('recording %d is <audio_%d>' % (i + 1, i + 1) for i in range(n)))


def build_unit(key, cfg):
    """cfg: context (list of str with {word}), scale_def (list of str, '' allowed unless must_name),
    inl (inline scale phrase list), asks {family: [ask strings with {r1} {r2} {r3} {cmp} {inl}]},
    fam_of(row) -> family, te (metric texts), lang (word description)."""
    rows = build.load_test_rows(key)
    chosen, size = build.select(key, rows)
    rng = B.item_rng(key)
    templates, by_fam = [], {}
    by_n = {}       # (fam, n) -> parallel list: same wording as by_fam[fam], binding for n recordings (2026-11-26)
    for fam, asks in cfg['asks'].items():
        n = 3 if fam == 'order3' else 2
        fmts = B.FMT_MULTI if fam == 'stmts' else B.FMT_SINGLE
        i = 0
        for style, var in (('ord', 0), ('ord', 1), ('num', 0), ('num', 1)):
            for ctx, ask, f in itertools.product(cfg['context'], asks, fmts):
                for sd in cfg['scale_def']:
                    t = dict(template_id='sevcmp_%s_%s%d_%03d' % (fam, style, var, i), family=fam, style=style,
                             question_template=' '.join(x for x in (binding(style, var, n), ctx, sd, ask) if x)
                             + '\n{options}\n' + f)
                    templates.append(t)
                    by_fam.setdefault(fam, []).append(t)
                    if fam == 'stmts':   # stmts rows may hold 3 recordings: same wording, 3-recording binding
                        by_n.setdefault((fam, 3), []).append(dict(
                            template_id='sevcmp_stmts3_%s%d_%03d' % (style, var, i), family=fam, style=style,
                            question_template=' '.join(x for x in (binding(style, var, 3), ctx, sd, ask) if x)
                            + '\n{options}\n' + f))
                    i += 1
    # joined rows (one audio entry = two speakers concatenated with a pause; 2026-11-26): own single-recording
    # templates, cfg['joined'] = {binding: [...], context: [...], asks: {fam: [...]}}; speakers are "the first /
    # second speaker". Picked by hash so the shared rng stream (and every other item) is unchanged.
    by_joined = {}
    jc = cfg.get('joined')
    if jc:
        for fam, asks in jc['asks'].items():
            fmts = B.FMT_MULTI if fam == 'stmts' else B.FMT_SINGLE
            for i, (bd, ctx, ask, f, sd) in enumerate(itertools.product(jc['binding'], jc['context'], asks, fmts,
                                                                       cfg['scale_def'])):
                by_joined.setdefault(fam, []).append(dict(
                    template_id='sevcmp_%s_joined_%03d' % (fam, i), family=fam, style='joined',
                    question_template=' '.join(x for x in (bd, ctx, sd, ask) if x) + '\n{options}\n' + f))
    used_extra = set()
    items = []
    for n_, r in enumerate(chosen):
        m = r['metadata']
        fam = cfg['fam_of'](m)
        lv = m['level_idx']
        ti = rng.randrange(len(by_fam[fam]))
        t = by_fam[fam][ti]
        joined = len(build.audio_of(r)) == 1 and len(lv) > 1
        if joined:
            if fam not in by_joined or len(lv) != 2:
                raise SystemExit('%s row %s: joined audio with %d speakers, family %s has no joined templates'
                                 % (key, r['_idx'], len(lv), fam))
            t = by_joined[fam][int(build.h(key, 'joined', n_), 16) % len(by_joined[fam])]
            used_extra.add(t['template_id'])
        elif len(build.audio_of(r)) != len(lv):
            raise SystemExit('%s row %s: %d audio entries for %d speakers' % (key, r['_idx'],
                                                                             len(build.audio_of(r)), len(lv)))
        elif fam == 'stmts' and len(lv) == 3:
            t = by_n[(fam, 3)][ti]
            used_extra.add(t['template_id'])
        if joined:
            R = ['the first speaker', 'the second speaker']
            sp_ = list(R)
        else:
            R = refs(t['style'], len(lv))
            sp_ = ['the speaker in ' + x for x in R]
        spk = [B.cap(x) for x in sp_]
        inl = rng.choice(cfg['inl'])
        slots = dict(word=m.get('word_q') or m['word'], inl=inl, r1=R[0], r2=R[1], r3=R[2] if len(R) > 2 else '')
        if fam == 'cmp':
            more = rng.random() < 0.5
            slots['cmp'] = 'more' if more else 'less'
            same = 'Both speakers are rated at the same level'
            texts = B.shuffled(rng, spk + [same])
            if lv[0] == lv[1]:
                g = same
            else:
                hi = 0 if lv[0] > lv[1] else 1
                g = spk[hi] if more else spk[1 - hi]
            gold, sp = B.mcq_single(texts, g)
        elif fam == 'nodys':
            texts = B.shuffled(rng, spk)
            g = spk[lv.index(0)]
            gold, sp = B.mcq_single(texts, g)
        elif fam == 'status':
            texts = ['Neither speaker has dysarthria', 'Exactly one of the speakers has dysarthria',
                     'Both speakers have dysarthria']
            g = texts[sum(x > 0 for x in lv)]
            if int(build.h(key, 'flip', n_), 16) % 2:   # round 2: scale order with a random flip (own hash, no rng use)
                texts = texts[::-1]
            gold, sp = B.mcq_single(texts, g)
        elif fam == 'order3':
            assert not joined
            asc = rng.random() < 0.5
            slots['cmp'] = 'least to most' if asc else 'most to least'
            perms = list(itertools.permutations(range(3)))
            rng.shuffle(perms)
            name = lambda p: ', then '.join(R[i] for i in p).capitalize()
            texts = [name(p) for p in perms]
            order = tuple(sorted(range(3), key=lambda i: lv[i] if asc else -lv[i]))
            gold, sp = B.mcq_single(texts, name(order))
        else:  # stmts
            nrec = len(lv)
            cand = []
            for i in range(nrec):
                cand.append(('dys%d' % i, '%s has dysarthria.' % spk[i], lv[i] > 0))
                cand.append(('dys%d' % i, '%s has no dysarthria.' % spk[i], lv[i] == 0))
            for i, j in itertools.permutations(range(nrec), 2):
                cand.append(('cmp%d%d' % tuple(sorted((i, j))), '%s is rated more severe%s than %s.' % (
                    spk[i], inl, sp_[j]), lv[i] > lv[j]))
            for i, j in itertools.combinations(range(nrec), 2):
                cand.append(('cmp%d%d' % (i, j), ('The two speakers are rated at the same level%s.' % inl) if joined
                             else 'The speakers in %s and %s are rated at the same level%s.' % (R[i], R[j], inl),
                             lv[i] == lv[j]))
            k = rng.choice([3, 3, 4]) if nrec == 3 else 3
            while True:
                pick, keys = [], set()
                for c in B.shuffled(rng, cand):
                    if c[0] not in keys:
                        pick.append(c)
                        keys.add(c[0])
                    if len(pick) == k:
                        break
                nt = sum(c[2] for c in pick)
                if 1 <= nt <= len(pick) - 1:
                    break
            texts = [c[1] for c in pick]
            gold, sp = B.mcq_multi(texts, [c[1] for c in pick if c[2]])
        q = B.render(t, texts, **{a: b for a, b in slots.items()})
        items.append(build.make_item(key, n_, q, build.audio_of(r), gold, sp, t['template_id'], r['_idx'],
                                     family=fam, levels=m['levels']))
    te = dict(forms=['mcq_single', 'mcq_multi'], size=size)
    te.update(cfg['te'])
    extra = [t for t in itertools.chain(*by_n.values(), *by_joined.values()) if t['template_id'] in used_extra]
    build.write_task(key, items, te, templates + extra)
    return items
