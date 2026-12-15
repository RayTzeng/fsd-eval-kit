"""L3 quality-group corpus metrics and shared builder helpers (lane L3, quality group).

Aggregators
- `pair_ratings` (items in form l3_num_pair): for each of the two ratings, the VoiceMOS / AudioMOS 2025
  track-1 protocol at utterance and system level (MSE, LCC, SRCC, KTAU; system id = item['system']),
  keys '<name>_utt_srcc' etc., plus the headline `mean_utt_srcc` = mean of the two utterance-level SRCCs
  (AudioMOS 2025 track 1 scores the musical-impression and text-alignment predictions separately; one
  unit answers both, so the headline averages them) and `both_within_tol` (failures = wrong).
  Failures (unparsable or out-of-range answers) are left out of the correlations.
- `aspect_srcc` (items in form number, each with item['aspect']): utterance-level regression metrics per
  aspect ('<aspect>_srcc', '<aspect>_pcc', '<aspect>_mae', '<aspect>_n') and the headline
  `mean_aspect_srcc` = unweighted mean over aspects (QualiSpeech reports per-aspect correlations; a pooled
  SRCC would mostly reward telling aspects apart).

The builder helpers below (no metrics) are used by tasks/<quality key>/build_eval.py only.
"""
from collections import defaultdict

from ..metrics import metric
from .l3_quality import _corr


@metric('pair_ratings')
def pair_ratings(items, results, **_):
    names = items[0]['score']['names'] if items else ['a', 'b']
    out = {}
    srccs = []
    for d, n in enumerate(names):
        g, p, sg, spp = [], [], defaultdict(list), defaultdict(list)
        for it, r in zip(items, results):
            if r['status'] == 'fail' or r['parsed'] is None:
                continue
            gv, pv = float(it['score']['gold_values'][d]), float(r['parsed'][d])
            g.append(gv)
            p.append(pv)
            s = it.get('system')
            if s is not None:
                sg[s].append(gv)
                spp[s].append(pv)
        o = _corr(g, p, n + '_utt_')
        systems = sorted(sg)
        o.update(_corr([sum(sg[s]) / len(sg[s]) for s in systems], [sum(spp[s]) / len(spp[s]) for s in systems],
                       n + '_sys_'))
        o[n + '_mae'] = sum(abs(a - b) for a, b in zip(g, p)) / len(g) if g else float('nan')
        out.update(o)
        srccs.append(o[n + '_utt_srcc'])
    out['mean_utt_srcc'] = sum(srccs) / len(srccs)
    out['both_within_tol'] = sum(r['status'] == 'correct' for r in results) / max(len(results), 1)
    out['n_parsed'] = sum(r['status'] != 'fail' for r in results)
    return out


@metric('aspect_srcc')
def aspect_srcc(items, results, **_):
    from scipy.stats import pearsonr, spearmanr
    by = defaultdict(lambda: ([], []))
    for it, r in zip(items, results):
        if r['status'] == 'fail' or r['parsed'] is None:
            continue
        g, p = by[it['aspect']]
        g.append(float(it['score']['gold_value']))
        p.append(float(r['parsed']))
    out, s = {}, []
    for a in sorted({it['aspect'] for it in items}):
        g, p = by[a]
        out[a + '_n'] = len(g)
        out[a + '_mae'] = sum(abs(x - y) for x, y in zip(g, p)) / len(g) if g else float('nan')
        if len(g) > 1 and len(set(g)) > 1 and len(set(p)) > 1:
            out[a + '_srcc'] = float(spearmanr(g, p)[0])
            out[a + '_pcc'] = float(pearsonr(g, p)[0])
        else:
            out[a + '_srcc'] = out[a + '_pcc'] = float('nan')
        s.append(out[a + '_srcc'])
    out['mean_aspect_srcc'] = sum(s) / len(s) if s else float('nan')
    out['within_tol'] = sum(r['status'] == 'correct' for r in results) / max(len(results), 1)
    return out


# ---------------------------------------------------------------- builder helpers (comparison units)

ORD = ['first', 'second', 'third', 'fourth']
NUMW = {2: 'two', 3: 'three', 4: 'four'}


def ref_styles(noun):
    """Three multi-audio reference styles (memory multi-audio-template-conventions / audio-tag rule).
    Each returns (preamble(n) -> str, option_text(k) -> str)."""
    nouns = noun + 's'
    return {
        'ord': (lambda n: 'You will hear %s %s, one after another.' % (NUMW[n], nouns),
                lambda k: 'the %s %s' % (ORD[k], noun)),
        'tag': (lambda n: 'The %s are %s.' % (nouns, ', '.join('<audio_%d>' % (k + 1) for k in range(n - 1)) +
                                              ' and <audio_%d>' % n),
                lambda k: 'audio %d' % (k + 1)),
        'role': (lambda n: '(' + ', '.join('%s %d = <audio_%d>' % (noun, k + 1, k + 1) for k in range(n)) + ')',
                 lambda k: '%s %d' % (noun, k + 1)),
    }


def extreme(vals, hi, margin):
    """Index of the unique max (hi) / min value if it is >= margin from every other value, else None."""
    order = sorted(range(len(vals)), key=lambda i: -vals[i] if hi else vals[i])
    b = order[0]
    if all(abs(vals[b] - vals[i]) >= margin - 1e-9 for i in order[1:]):
        return b
    return None


FMT_SINGLE = ['Answer with the letter of the correct option.', 'Reply with the option letter only.',
              'Respond with just the letter.', 'Give only the letter of your choice.',
              'Answer with a single letter.']


def comparison_templates(prefix, noun, defs, hi_asks, lo_asks, prompt_slots=None):
    """Templates for 'which of these N recordings is rated highest / lowest' items.
    defs: list of (tag, sentence or '') rating definitions; hi_asks / lo_asks: questions with {WHICH}
    ('Which of the two recordings' / 'Which of the three recordings'); pair items get a {TIE} slot for the
    'about the same' sentence. prompt_slots: list of (tag, before, after) with
    {PROMPT} placeholders, or None. Slots left in the text: {PRE} {SUF} {WHICH} {TIE} {PROMPT}."""
    out = []
    ps = prompt_slots or [('', '', '')]
    for kind in ('pair', 'set'):
        n = 0
        for style in ('ord', 'tag', 'role'):
            for dtag, d in defs:
                for pol, asks in (('hi', hi_asks), ('lo', lo_asks)):
                    for ai, a in enumerate(asks[kind] if isinstance(asks, dict) else asks):
                        for fi, f in enumerate(FMT_SINGLE):
                            ptag, pb, pa = ps[(n // len(FMT_SINGLE) + fi) % len(ps)]
                            parts = []
                            if style != 'role':
                                parts.append('{PRE}')
                            if pb:
                                parts.append(pb)
                            if d:
                                parts.append(d)
                            parts.append(a)
                            if kind == 'pair':
                                parts.append('{TIE}')
                            if style == 'role':
                                parts.append('{SUF}')
                            if pa:
                                parts.append(pa)
                            q = ' '.join(parts) + '\n{options}\n' + f
                            out.append(dict(template_id='%s_%s_%s_%s_%s_%03d' % (prefix, kind, style, pol, dtag or 'x', n),
                                            question_template=q, kind=kind, style=style, polarity=pol,
                                            definition=dtag, prompt_style=ptag))
                            n += 1
    return out


def comparison_items(key, rows, ratings, margin, tie_tol, noun, templates, tie_text, tie_line, prompt_of=None,
                     extra_of=None, eligible_extra=None, mode_of=None):
    """Select rows and build items. ratings(row) -> list of floats in audio order. Pair items show the two
    recordings plus tie_text ('about the same'): gold = the higher / lower one when the gap >= margin, the tie
    option when the gap <= tie_tol, otherwise the row is ineligible. 3-4-recording items ask for the best or
    worst recording, which must be >= margin from every other one. Polarity hi / lo = md5(key|row)."""
    import json as _json
    import random as _random
    from .. import build as _build

    def plan(r):
        v = ratings(r)
        pol = 'hi' if int(_build.h(key, 'pol', _build.clip_key(r)), 16) % 2 else 'lo'
        if len(v) == 2:
            gap = abs(v[0] - v[1])
            if tie_tol is not None and gap <= tie_tol + 1e-9:
                return pol, 'tie'
            if gap >= margin - 1e-9:
                return pol, extreme(v, pol == 'hi', margin)
            return None
        b = extreme(v, pol == 'hi', margin)
        return (pol, b) if b is not None else None

    def ok(r):
        if eligible_extra is not None and not eligible_extra(r):
            return False
        return plan(r) is not None

    chosen, size = _build.select(key, rows, eligible=ok)
    rng = _random.Random(_build.h(key, 'items'))
    styles = ref_styles(noun)
    by = defaultdict(list)
    for t in templates:
        by[(t['kind'], t['polarity'], t.get('mode', ''))].append(t)
    items = []
    for i, r in enumerate(chosen):
        pol, b = plan(r)
        n = len(ratings(r))
        kind = 'pair' if n == 2 else 'set'
        t = rng.choice(by[(kind, pol, mode_of(r) if mode_of else '')])
        pre, opt = styles[t['style']]
        clip_opts = [opt(k) for k in range(n)]
        order = list(range(n))
        rng.shuffle(order)
        texts = [clip_opts[k] for k in order]
        if kind == 'pair':
            texts.append(tie_text)
        gold = tie_text if b == 'tie' else clip_opts[b]
        q = t['question_template']
        which = 'Which of the %s %ss' % (NUMW[n], noun)
        q = q.replace('{PRE}', pre(n)).replace('{SUF}', pre(n)).replace('{WHICH}', which)
        q = q.replace('{TIE}', tie_line)
        if prompt_of is not None:
            q = prompt_of(r, q, t)
        assert not any(x in q for x in ('{PRE}', '{SUF}', '{WHICH}', '{TIE}', '{PROMPT}')), q
        q = q.replace('{options}', '\n'.join('(%s) %s' % ('ABCDEFGHIJ'[j], x) for j, x in enumerate(texts)))
        L = 'ABCDEFGHIJ'[texts.index(gold)]
        extra = dict(n_audios=n, ratings=ratings(r), polarity=pol, tie=b == 'tie')
        if extra_of:
            extra.update(extra_of(r))
        items.append(_build.make_item(key, i, q, _build.audio_of(r), '(%s) %s' % (L, gold),
                                      dict(form='mcq_single', options=texts, gold_letter=L),
                                      t['template_id'], r['_idx'], **extra))
    return items, size


def lit(x):
    """metadata list fields are stored as Python-literal strings: "[1.5, 2.875]"."""
    import ast
    return ast.literal_eval(x) if isinstance(x, str) else x


def mcq_cases(items, refusal='Sorry, I cannot compare audio recordings.'):
    """Standard single-answer MCQ cases from real items: the asked format, lenient variants, wrong answers
    and failures. Returns tuples for l3_buildlib.write_cases."""
    L = 'ABCDEFGHIJ'
    a = items[0]
    b = next(it for it in items[1:] if len(it['score']['options']) >= 3)
    out = []
    for it, tag in ((a, 'first item'), (b, 'another item')):
        sp = it['score']
        g = sp['gold_letter']
        gt = sp['options'][L.index(g)]
        w = next(x for x in L[:len(sp['options'])] if x != g)
        wt = sp['options'][L.index(w)]
        out += [(it['eval_id'], g, 'correct', 'bare letter, as the format line asks (%s)' % tag),
                (it['eval_id'], '(%s) %s' % (g, gt), 'correct', 'letter with its option text (lenient)'),
                (it['eval_id'], w, 'incorrect', 'another valid option (%s)' % wt),
                (it['eval_id'], '(%s) %s' % (w, wt), 'incorrect', 'wrong option with its text')]
    sp = a['score']
    g = sp['gold_letter']
    gt = sp['options'][L.index(g)]
    nL = L[len(sp['options'])]
    out += [(a['eval_id'], 'The answer is %s.' % g, 'correct', 'letter inside a short sentence (lenient)'),
            (a['eval_id'], gt, 'correct', 'option text alone, unique among the options (lenient)'),
            (b['eval_id'], b['score']['options'][L.index(b['score']['gold_letter'])].upper(), 'correct',
             'option text in capitals (case-insensitive)'),
            (a['eval_id'], '', 'fail', 'empty output'),
            (a['eval_id'], nL, 'fail', 'a letter that is not an option (%s)' % nL),
            (a['eval_id'], 'A or B', 'fail', 'commits to two letters'),
            (a['eval_id'], 'I cannot tell them apart.', 'fail', 'no letter and no option text'),
            (a['eval_id'], refusal, 'fail', 'refusal')]
    return out


FMT_NUM = ['Answer with a single number between 1 and 5; decimals are allowed.',
           'Reply with only the number, from 1 to 5, using up to two decimals.',
           'Give just the rating as a number between 1.0 and 5.0.',
           'Respond with one number in the range 1-5 and nothing else.',
           'Write only the numeric rating (1 to 5, decimals allowed).']


def number_templates(prefix, leads, asks, formats=FMT_NUM):
    """leads x asks x formats; asks are (tag, text) with optional {PROMPT}/{PROMPTQ} slots."""
    import itertools
    out = []
    for i, (l, (tag, a), f) in enumerate(itertools.product(leads, asks, formats)):
        if l and tag.startswith('bb'):
            l = l.strip() + '\n'
        out.append(dict(template_id='%s_%s_%03d' % (prefix, tag, i), question_template=(l + a).strip() + '\n' + f,
                        definition=tag))
    return out


def fill_prompt(p, q):
    pq = '"%s"%s' % (p, '' if p[-1:] in '.!?' else '.')
    return q.replace('{PROMPTQ}', pq).replace('{PROMPT}', p).replace('\n ', '\n').replace(' \n', '\n')


def number_items(key, rows, gold_of, templates, system_of=None, fill=None, lo=1, hi=5, tol=0.5,
                 gold_text=None, extra_of=None, eligible=None):
    import random as _random
    from .. import build as _build
    chosen, size = _build.select(key, rows, eligible=eligible or (lambda r: gold_of(r) is not None))
    rng = _random.Random(_build.h(key, 'items'))
    items = []
    for n, r in enumerate(chosen):
        g = float(gold_of(r))
        t = templates[rng.randrange(len(templates))]
        q = t['question_template']
        if fill:
            q = fill(r, q, t)
        assert '{PROMPT' not in q, q
        extra = {}
        if system_of:
            extra['system'] = system_of(r)
        if extra_of:
            extra.update(extra_of(r))
        gt = gold_text(g) if gold_text else ('%.1f' % g)
        items.append(_build.make_item(key, n, q, _build.audio_of(r), gt,
                                      dict(form='number', gold_value=g, tol=tol, lo=lo, hi=hi),
                                      t['template_id'], r['_idx'], **extra))
    return items, size


def number_cases(items, scale_word='rating'):
    a, b = items[0], items[1]
    ga, gb = a['score']['gold_value'], b['score']['gold_value']
    tol = a['score']['tol']
    hi_wrong = round(min(ga + tol + 0.6, 5.0), 1) if ga + tol + 0.6 <= 5 else round(max(ga - tol - 0.6, 1.0), 1)
    return [
        (a['eval_id'], a['gold'], 'correct', 'the gold rating, as the format line asks'),
        ((a['eval_id'], '%g' % round(ga + tol * 0.8, 2) if ga + tol * 0.8 <= 5 else '%g' % round(ga - tol * 0.8, 2),
          'correct', 'within the %g tolerance: counted correct for within_tol' % tol) if tol else
         (a['eval_id'], '%.1f' % ga, 'correct', 'the same whole number written with a decimal')),
        (a['eval_id'], 'About %.1f out of 5.' % ga, 'correct', 'number inside a sentence; "out of 5" ignored'),
        (b['eval_id'], 'The %s is %.2f.' % (scale_word, gb), 'correct', 'number after a short lead-in'),
        (a['eval_id'], '%g' % hi_wrong, 'incorrect', 'more than %g from the gold: counted wrong for within_tol, '
                                                     'still used for the correlations' % tol),
        (b['eval_id'], '1' if gb >= 2.6 else '5', 'incorrect', 'the opposite end of the scale'),
        (b['eval_id'], '%g' % (round(gb + 1.0, 1) if gb <= 4 else round(gb - 1.0, 1)), 'incorrect', 'one point off'),
        (a['eval_id'], '', 'fail', 'empty output'),
        (a['eval_id'], '7', 'fail', 'a number above the 1-5 scale'),
        (a['eval_id'], '0.5', 'fail', 'a number below the 1-5 scale'),
        (a['eval_id'], 'It is fairly good.', 'fail', 'no number at all'),
        (a['eval_id'], "I'm sorry, I can't rate audio.", 'fail', 'refusal')]
