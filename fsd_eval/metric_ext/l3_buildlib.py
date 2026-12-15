"""L3 build helpers shared by tasks/<L3 key>/build_eval.py (no metrics registered here).

Lives in metric_ext only because L3 may write there; it is never imported by the Pyodide page.
Usage in a builder:
    sys.path.insert(0, '<path to fsd-eval-kit>')
    from fsd_eval import build
    from fsd_eval.metric_ext import l3_buildlib as B
"""
import itertools
import json
import os
import random

from .. import build

LETTERS = 'ABCDEFGHIJ'
STATUS = build.EVAL + 'lanes/L3_STATUS.md'

FMT_SINGLE = ['Answer with the letter of the correct option.', 'Reply with the option letter only.',
              'Respond with just the letter.', 'Give only the letter of your choice.',
              'Answer with a single letter.']
FMT_MULTI = ['Reply with the letters of all correct options, separated by commas.',
             'Give every correct letter, separated by commas.',
             'Answer with all the letters that apply, separated by commas.',
             'List the letters of every true option, comma-separated.']


def cap(s):
    return s[:1].upper() + s[1:]


def compose(prefix, leads, asks, formats, extra=None, options=True):
    """Templates = leads x asks x formats. question_template has '{options}' before the format line when
    options=True. `asks` items may be str or (tag, str); the tag goes into template_id and field 'kind'."""
    out = []
    for i, (l, a, f) in enumerate(itertools.product(leads, asks, formats)):
        tag, a = a if isinstance(a, tuple) else ('', a)
        q = l + a + ('\n{options}\n' if options else '\n') + f
        t = dict(template_id='%s%s_%03d' % (prefix, ('_' + tag) if tag else '', i), question_template=q)
        if tag:
            t['kind'] = tag
        if extra:
            t.update(extra)
        out.append(t)
    return out


def options_block(texts):
    return '\n'.join('(%s) %s' % (LETTERS[i], x) for i, x in enumerate(texts))


def render(template, texts=None, **slots):
    q = template['question_template']
    if texts is not None:
        q = q.replace('{options}', options_block(texts))
    for k, v in slots.items():
        q = q.replace('{' + k + '}', str(v))
    assert '{' not in q, q
    return q


def mcq_single(texts, gold_text, **extra):
    L = LETTERS[texts.index(gold_text)]
    sp = dict(form='mcq_single', options=list(texts), gold_letter=L)
    sp.update(extra)
    return '(%s) %s' % (L, gold_text), sp


def mcq_multi(texts, gold_texts, **extra):
    gl = sorted(LETTERS[texts.index(g)] for g in gold_texts)
    sp = dict(form='mcq_multi', options=list(texts), gold_letters=gl)
    sp.update(extra)
    return ', '.join('(%s) %s' % (L, texts[LETTERS.index(L)]) for L in gl), sp


def shuffled(rng, xs):
    xs = list(xs)
    rng.shuffle(xs)
    return xs


def draw_distractors(rng, pool, k, weights=None):
    """k distinct items from pool, weighted (prior-proportional distractors, rule 8)."""
    pool = list(pool)
    if k >= len(pool):
        return shuffled(rng, pool)
    out = []
    while len(out) < k:
        c = rng.choices(pool, weights=[weights[x] for x in pool] if weights else None)[0]
        if c not in out:
            out.append(c)
    return out


def item_rng(key):
    return random.Random(build.h(key, 'items'))


def write_cases(key, cases):
    """cases: list of (eval_id or int index, prediction, expect, note[, expect_value])."""
    d = build.EVAL + 'tasks/' + key + '/'
    with open(d + 'cases.jsonl', 'w', encoding='utf-8') as f:
        for c in cases:
            e = c[0] if isinstance(c[0], str) else '%s__%05d' % (key, c[0])
            row = dict(eval_id=e, prediction=c[1], expect=c[2], note=c[3])
            if len(c) > 4:
                row['expect_value'] = c[4]
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def status_line(key, form, headline, n, templates, cases_ok, parity_ok, note=''):
    """Append one unit line to lanes/L3_STATUS.md (replaces an earlier line for the same key)."""
    line = '| %s | %s | %s | %s | %s | %s | %s | %s |' % (key, form, headline, n, templates,
                                                         'OK' if cases_ok else 'FAIL',
                                                         'OK' if parity_ok else ('n/a' if parity_ok is None else 'FAIL'),
                                                         note)
    import fcntl
    with open(STATUS + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        L = open(STATUS).read().split('\n') if os.path.exists(STATUS) else []
        L = [x for x in L if not x.startswith('| %s |' % key)]
        while L and not L[-1].strip():
            L.pop()
        L.append(line)
        open(STATUS, 'w').write('\n'.join(L).rstrip('\n') + '\n')
        fcntl.flock(lk, fcntl.LOCK_UN)


def comparison_items_dense(key, rows, ratings, margin, tie_tol, noun, templates, tie_text, tie_line, prompt_of=None,
                           extra_of=None, eligible_extra=None, mode_of=None):
    """Grow 2026-11-23 (lanes/GROW.md): l3_qual.comparison_items plus the other distinct question on 3-4-clip sets.

    Step 1 is exactly comparison_items: select() one row per clip set with its md5 polarity (hi = best, lo = worst),
    rendered with the same RNG stream, so these items keep their ids and text.
    Step 2 (Part A, all distinct questions): on a selected 3-4-clip set whose other extreme is also >= margin from
    every other clip, the other polarity is asked too (best and worst are different questions; on a pair the other
    polarity is the complement of the same comparison, so pairs get one question).
    Step 3 (Part B, rows filtered out that a fixed rule scores after all): a 3-4-clip set whose md5 extreme is not
    decisive but whose other extreme is gets that question (same form, gold and margin rule).
    Items are added in that order until 1000 items or 10 h of distinct audio. Returns (items, size)."""
    from . import l3_qual as Q

    def md5pol(r):
        return 'hi' if int(build.h(key, 'pol', build.clip_key(r)), 16) % 2 else 'lo'

    def plan(r, pol):
        v = ratings(r)
        if len(v) == 2:
            gap = abs(v[0] - v[1])
            if tie_tol is not None and gap <= tie_tol + 1e-9:
                return pol, 'tie'
            if gap >= margin - 1e-9:
                return pol, Q.extreme(v, pol == 'hi', margin)
            return None
        b = Q.extreme(v, pol == 'hi', margin)
        return (pol, b) if b is not None else None

    def other(p):
        return 'lo' if p == 'hi' else 'hi'

    def ok(r):
        if eligible_extra is not None and not eligible_extra(r):
            return False
        return plan(r, md5pol(r)) is not None

    base, size = build.select(key, rows, eligible=ok)
    todo = [(r, plan(r, md5pol(r))) for r in base]
    bud = build.AudioBudget()
    bud.add(bud.cost(base)[1])
    n_a = n_b = 0
    for r in base:   # Part A: the other extreme on selected sets
        if len(todo) >= build.MAX_N:
            break
        if len(ratings(r)) > 2:
            p = plan(r, other(md5pol(r)))
            if p is not None:
                todo.append((r, p))
                n_a += 1
    clips = {}
    for r in rows:
        if eligible_extra is not None and not eligible_extra(r):
            continue
        clips.setdefault(build.clip_key(r), []).append(r)
    rec = 0
    for c in sorted(clips, key=lambda c: build.h(key, c)):   # Part B: sets decisive only on the other extreme
        if len(todo) >= build.MAX_N:
            break
        r = sorted(clips[c], key=lambda r: build.h(key, 'row', r['_idx']))[0]
        if len(ratings(r)) <= 2 or ok(r):
            continue
        p = plan(r, other(md5pol(r)))
        if p is None:
            continue
        d, new = bud.cost([r])
        if bud.secs + d > build.MAX_H * 3600:
            continue
        todo.append((r, p))
        bud.add(new)
        n_b += 1
    rec = sum(1 for c, rs in clips.items() if len(ratings(rs[0])) > 2 and not ok(rs[0])
              and plan(rs[0], other(md5pol(rs[0]))) is not None)

    rng = random.Random(build.h(key, 'items'))
    styles = Q.ref_styles(noun)
    by = {}
    for t in templates:
        by.setdefault((t['kind'], t['polarity'], t.get('mode', '')), []).append(t)
    items = []
    for i, (r, (pol, b)) in enumerate(todo):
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
        which = 'Which of the %s %ss' % (Q.NUMW[n], noun)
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
        items.append(build.make_item(key, i, q, build.audio_of(r), '(%s) %s' % (L, gold),
                                     dict(form='mcq_single', options=texts, gold_letter=L),
                                     t['template_id'], r['_idx'], **extra))
    size = dict(size)
    size.update(n_items=len(items), n_clips=len({build.clip_key(r) for r, _ in todo}),
                hours=round(bud.secs / 3600, 3),
                stop_reason=('cap_1000_alldistinct' if len(items) >= build.MAX_N else 'test_exhausted_alldistinct'),
                one_per_clip_items=len(base), added_other_extreme=n_a, added_recovered_sets=n_b,
                recoverable_sets=rec, per_clip_cap=None,
                distinct_questions_per_clip=round((len(base) + sum(
                    1 for r in base if len(ratings(r)) > 2 and plan(r, other(md5pol(r))) is not None) + rec)
                    / max(len(base) + rec, 1), 2))
    return items, size
