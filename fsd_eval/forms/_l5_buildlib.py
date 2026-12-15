"""Builder helpers shared by lane L5's tasks/<key>/build_eval.py scripts (NOT a form module: the leading underscore
keeps fsd_eval.forms from auto-importing it, and nothing here is used for scoring).

Everything is deterministic: pass an rng seeded from build.h(KEY, ...).
"""
import itertools
import json
import random

from .. import build

LET = 'ABCDEFGHIJ'


def compose(prefix, leads, asks, formats, extra=None, sep=' '):
    """Templates = lead x ask x format. The format line goes on its own line after the question (and after the
    option block for MCQ: put '{options}' in the ask or let mcq_question add it). Returns list of dicts."""
    out = []
    for i, (l, a, f) in enumerate(itertools.product(leads, asks, formats)):
        q = (l + a).strip()
        t = dict(template_id='%s_%03d' % (prefix, i), question_template=q + '\n' + f)
        if extra:
            t.update(extra)
        out.append(t)
    return out


def options_block(texts, style=0):
    """Option lines. style 0: '(A) text' one per line (the house default)."""
    return '\n'.join('(%s) %s' % (LET[i], t) for i, t in enumerate(texts))


def mcq_question(template_q, texts):
    """Insert the option block before the format line (the last line), or at '{options}' if present."""
    block = options_block(texts)
    if '{options}' in template_q:
        return template_q.replace('{options}', block)
    head, _, fmt = template_q.rpartition('\n')
    return head + '\n' + block + '\n' + fmt


def draw_distinct(rng, pool, weights, k, exclude=()):
    """k distinct values from pool (weighted, without replacement), skipping `exclude`."""
    cand = [(p, w) for p, w in zip(pool, weights) if p not in exclude and w > 0]
    out = []
    while len(out) < k and cand:
        tot = sum(w for _, w in cand)
        x = rng.random() * tot
        acc = 0.0
        for i, (p, w) in enumerate(cand):
            acc += w
            if x <= acc:
                out.append(p)
                cand.pop(i)
                break
        else:
            out.append(cand.pop()[0])
    return out


def mcq_single_item(key, n, row, template, texts, gold_text, **extra):
    """texts: option texts in display order (already shuffled); gold_text must be one of them."""
    L = LET[texts.index(gold_text)]
    q = mcq_question(template['question_template'], texts)
    score = dict(form='mcq_single', options=list(texts), gold_letter=L)
    score.update(extra.pop('score_extra', {}))
    return build.make_item(key, n, q, build.audio_of(row), '(%s) %s' % (L, gold_text), score,
                           template['template_id'], row['_idx'], **extra)


def mcq_multi_item(key, n, row, template, texts, gold_texts, allow_none=False, **extra):
    Ls = [LET[i] for i, t in enumerate(texts) if t in set(gold_texts)]
    q = mcq_question(template['question_template'], texts)
    score = dict(form='mcq_multi', options=list(texts), gold_letters=Ls)
    if allow_none:
        score['allow_none'] = True
    gold = ', '.join('(%s)' % L for L in Ls) if Ls else 'None of them'
    return build.make_item(key, n, q, build.audio_of(row), gold, score, template['template_id'], row['_idx'], **extra)


def shuffled(rng, xs):
    xs = list(xs)
    rng.shuffle(xs)
    return xs


def te_mcq(metric_text, why_metric, size, notes, macro=True, extra_metrics=()):
    m = [dict(aggregator='accuracy')]
    if macro:
        m.append(dict(aggregator='macro_f1'))
    m += list(extra_metrics)
    return dict(forms=['mcq_single'], headline=dict(name='accuracy', higher_is_better=True), metrics=m,
                metric_text=metric_text, why_metric=why_metric, size=size, notes=notes)


# ---------------------------------------------------------------- cases

def write_cases(key, cases):
    """cases: list of (eval_id_suffix_or_item, prediction, expect, note[, expect_value])."""
    path = build.EVAL + 'tasks/%s/cases.jsonl' % key
    with open(path, 'w', encoding='utf-8') as fh:
        for c in cases:
            it, p, x, note = c[:4]
            eid = it['eval_id'] if isinstance(it, dict) else '%s__%s' % (key, it)
            d = dict(eval_id=eid, prediction=p, expect=x, note=note)
            if len(c) > 4 and c[4] is not None:
                d['expect_value'] = c[4]
            fh.write(json.dumps(d, ensure_ascii=False) + '\n')


def standard_mcq_cases(items, k_items=3):
    """Generic single-answer MCQ cases from real items: exact letter, bracketed, letter+text, option text alone,
    sentence, wrong letter, wrong option text, empty, refusal, letter outside the options, two letters.
    Pick items with >= 3 options where possible. Returns the list for write_cases."""
    its = [it for it in items if len(it['score']['options']) >= 3][:k_items] or items[:k_items]
    out = []
    a = its[0]
    sp = a['score']
    g = sp['gold_letter']
    gt = sp['options'][LET.index(g)]
    w = [L for L in LET[:len(sp['options'])] if L != g][0]
    wt = sp['options'][LET.index(w)]
    out += [(a, g, 'correct', 'bare letter, as the format line asks'),
            (a, '(%s)' % g, 'correct', 'bracketed letter'),
            (a, '(%s) %s' % (g, gt), 'correct', 'letter with its option text (lenient)'),
            (a, gt, 'correct', 'option text alone, unique among the options (lenient)'),
            (a, 'The answer is %s.' % g, 'correct', 'letter inside a short sentence (lenient)'),
            (a, w, 'incorrect', 'a wrong option letter'),
            (a, wt, 'incorrect', 'a wrong option given by its text'),
            (a, '', 'fail', 'empty output'),
            (a, "I'm sorry, I can't listen to audio.", 'fail', 'refusal'),
            (a, 'J' if len(sp['options']) < 10 else 'K', 'fail', 'a letter that is not one of the options'),
            (a, '%s and %s' % (g, w), 'fail', 'commits to two letters')]
    for b in its[1:]:
        sp = b['score']
        g = sp['gold_letter']
        w = [L for L in LET[:len(sp['options'])] if L != g][-1]
        out += [(b, '%s. %s' % (g, sp['options'][LET.index(g)]), 'correct', 'letter, period and option text'),
                (b, '(%s)' % w, 'incorrect', 'a wrong bracketed letter')]
    return out


def standard_multi_cases(items):
    """Generic multi-answer MCQ cases: exact set, set as option texts, subset, superset, empty, refusal,
    out-of-range letter."""
    its = [it for it in items if len(it['score']['gold_letters']) >= 2 and
           len(it['score']['options']) > len(it['score']['gold_letters'])][:2]
    if not its:
        its = [it for it in items if len(it['score']['options']) > len(it['score']['gold_letters'])][:2]
    a = its[0]
    sp = a['score']
    gl = sp['gold_letters']
    wl = [L for L in LET[:len(sp['options'])] if L not in gl]
    out = [(a, ', '.join(gl), 'correct', 'exact set of letters, comma-separated, as the format line asks'),
           (a, ' and '.join('(%s)' % L for L in gl), 'correct', 'bracketed letters joined with "and" (lenient)'),
           (a, '; '.join(sp['options'][LET.index(L)] for L in gl), 'correct', 'the option texts instead of letters (lenient)'),
           (a, ', '.join(sorted(gl + wl[:1])), 'incorrect', 'all correct letters plus one wrong one (superset)'),
           (a, wl[0], 'incorrect', 'only a wrong letter'),
           (a, '', 'fail', 'empty output'),
           (a, 'Sorry, I cannot do that.', 'fail', 'refusal'),
           (a, 'J' if len(sp['options']) < 10 else 'K', 'fail', 'a letter that is not one of the options')]
    if len(gl) >= 2:
        out.append((a, gl[0], 'incorrect', 'only part of the correct set (subset): wrong for exact-set accuracy, partial F1'))
    if len(its) > 1:
        b = its[1]
        out.append((b, ','.join(b['score']['gold_letters']), 'correct', 'letters with no spaces'))
    return out


def standard_yesno_cases(items):
    y = [it for it in items if it['score']['gold_yesno'] == 'yes'][:1]
    n = [it for it in items if it['score']['gold_yesno'] == 'no'][:1]
    out = []
    for it in y + n:
        g = it['score']['gold_yesno']
        o = 'no' if g == 'yes' else 'yes'
        out += [(it, g.capitalize() + '.', 'correct', 'the verdict word, as asked'),
                (it, '%s, I think so.' % g.capitalize() if g == 'yes' else 'No, it does not.', 'correct',
                 'verdict followed by a short reason (leading token decides)'),
                (it, o, 'incorrect', 'the opposite verdict')]
    a = (y + n)[0]
    out += [(a, '', 'fail', 'empty output'), (a, "I'm sorry, I can't tell.", 'fail', 'refusal'),
            (a, 'It is hard to say.', 'fail', 'no yes/no verdict')]
    return out


def write_readme(key, form_text, caveats=()):
    """README.md from task_eval.json: form, metric, why, gold/eligibility notes, size, caveats."""
    te = build.load_task_eval(key)
    s = te['size']
    lines = ['# %s / %s: eval set (draft, lane L5)' % (te['dataset'], te['task']), '',
             '- **Form:** ' + form_text + ' %d templates written, %d used.' % (te['templates_total'], te['templates_used']),
             '- **Headline:** `%s` (%s is better).' % (te['headline']['name'], 'higher' if te['headline']['higher_is_better'] else 'lower'),
             '- **Metric:** ' + te['metric_text'],
             '- **Why:** ' + te['why_metric'],
             '- **Size:** %d items on %d clips, %.2f h of audio (stop: %s; %d eligible of %d test rows).' % (
                 s['n_items'], s['n_clips'], s['hours'], s['stop_reason'], s['eligible_rows'], s['test_rows'])]
    for n in te.get('notes') or []:
        lines.append('- ' + n)
    for c in caveats:
        lines.append('- **Caveat:** ' + c)
    for w in te.get('warnings') or []:
        lines.append('- **Builder warning:** ' + w)
    open(build.EVAL + 'tasks/%s/README.md' % key, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


MCQ_FORMATS = ['Answer with the letter of the correct option.', 'Reply with the option letter only.',
               'Respond with just the letter of your choice.', 'Give only the letter of the correct answer.',
               'Answer with a single letter.']
MULTI_FORMATS = ['Reply with the letters of all correct options, separated by commas.',
                 'Answer with every correct letter, separated by commas.',
                 'Give the letters of all options that apply, comma-separated.',
                 'List the letters of all the correct options, separated by commas.',
                 'Respond with all applicable option letters, separated by commas.']


def single_label_task(key, label_of, leads, asks, formats=MCQ_FORMATS, display=None, related=None, options_ok=None,
                      kmin=2, kmax=10, eligible=None, metric_text=None, why_metric='', notes=(), readme_form=None,
                      caveats=(), macro=True, extra_metrics=(), prefix='mcq', weights='prior', group_of=None, group_share=0.5,
                      statements=None, qkey=None, qdef=None, extra=None):
    """Generic single-answer MCQ unit. label_of(row) -> canonical label (None = not eligible); display(label) -> option
    text; related: {label: [labels never offered as wrong options for it]} (applied both ways); options_ok(labels)
    -> bool vetoes an option set (resampled). group_of(row) -> a group key (e.g. the exercise type): on group_share of
    the items the wrong options come only from labels seen with that group in the selected set (fallback: all).
    Distractors come from the labels present in the selected set, weighted
    by their prior there (rule 8). Writes eval.jsonl, task_eval.json, cases.jsonl and README.md."""
    display = display or (lambda l: l)
    related = related or {}
    rows = build.load_test_rows(key)
    elig = (lambda r: label_of(r) is not None and (eligible is None or eligible(r)))
    if qkey is None:
        chosen, size = build.select(key, rows, eligible=elig)
    else:     # all-distinct fill (GROW 2026-11-23)
        chosen, size = build.select_dense(key, rows, eligible=elig, qkey=qkey)
        notes = list(notes) + [dense_note(size, qdef or 'the clip\'s label')]
    from collections import Counter
    prior = Counter(label_of(r) for r in chosen)
    labels = sorted(prior)
    by_group = {}
    if group_of:
        for r in chosen:
            by_group.setdefault(group_of(r), set()).add(label_of(r))
    T = compose(prefix, leads, asks, formats)
    rng = random.Random(build.h(key, 'items'))
    items = []
    for n, r in enumerate(chosen):
        g = label_of(r)
        bad = set(related.get(g, [])) | {l for l in labels if g in related.get(l, [])}
        pool = [l for l in labels if l != g and l not in bad]
        if group_of and rng.random() < group_share:
            gp = [l for l in pool if l in by_group[group_of(r)]]
            if gp:
                pool = gp
        for _ in range(200):
            k = rng.randint(kmin, max(kmin, min(kmax, len(pool) + 1)))
            wr = draw_distinct(rng, pool, [prior[l] if weights == 'prior' else 1 for l in pool], k - 1)
            opts = shuffled(rng, wr + [g])
            if options_ok is None or options_ok(opts):
                break
        else:
            raise SystemExit('%s: no valid option set for %r' % (key, g))
        t = T[rng.randrange(len(T))]
        items.append(mcq_single_item(key, n, r, t, [display(o) for o in opts], display(g)))
    metric_text = metric_text or ('**Accuracy** over all items (a failure counts as wrong); **macro-F1** over the gold '
                                  'classes beside it. Options per item: %d-%d.' % (kmin, kmax))
    readme_form = readme_form or ('single-answer multiple choice (`mcq_single`), %d-%d options drawn from the task\'s '
                                  'label space in proportion to the label prior.' % (kmin, kmax))
    if statements:
        return finish_with_statements(key, items, chosen, T, statements, leads, metric_text, why_metric, size, notes,
                                      macro, extra_metrics, readme_form, caveats, extra=extra)
    assert extra is None, 'extra is wired for statements units only'
    te = te_mcq(metric_text, why_metric, size, list(notes), macro=macro, extra_metrics=extra_metrics)
    build.write_task(key, items, te, T)
    write_cases(key, standard_mcq_cases(items))
    write_readme(key, readme_form, caveats)
    return items


def finish_with_statements(key, items, chosen, T, statements, leads, metric_text, why_metric, size, notes, macro,
                           extra_metrics, readme_form, caveats, extra=None):
    """statements = dict(cands_of=row -> [(text, truth, slot)], subject=..., cue='', source='...', leads=optional).
    Replaces ~15% of the single-answer items by statements items and writes the unit. extra(chosen) -> dict for
    extra_family_items (growth round 2): a new family appended after the statements step, pooled in the accuracy, with
    accuracy_by_family beside it (base items get family=ex['base_family'])."""
    ST = statements_templates(statements.get('leads', leads), statements['subject'], statements.get('cue', ''))
    items, info = apply_statements(key, items, chosen, statements['cands_of'], ST)
    n_base = len(items)
    XT, xcases, ex = [], [], None
    if extra is not None:
        ex = extra(chosen)
        for it in items:
            it['family'] = ex['base_family']
        xi, XT, size, xcases = extra_family_items(key, chosen, size, ex, len(items))
        items = items + xi
        metric_text = metric_text + ' ' + ex['metric_text']
        notes = list(notes) + [ex['note']]
        readme_form = readme_form + ' ' + ex['readme']
    bal = any(m.get('aggregator') == 'balanced_accuracy' for m in extra_metrics)
    other = [m for m in extra_metrics if m.get('aggregator') not in ('balanced_accuracy', 'macro_f1')]
    te = dict(forms=['mcq_single', 'mcq_multi'], headline=dict(name='accuracy', higher_is_better=True),
              metrics=[dict(aggregator='accuracy'),
                       dict(aggregator='l5_label_breakdown', params=dict(macro=bool(macro), balanced=bal))] + other
                      + ([dict(aggregator='accuracy_by_family', params=dict(field='family'))] if ex else []),
              metric_text=metric_text + (' %s of the items (%d here) are "which statements are true" items '
                                         '(`mcq_multi`), correct only for the exact set of true statements; they count '
                                         'in the accuracy headline. Beside it: accuracy on the single-answer and on the '
                                         'statements items separately%s computed over the single-answer items only.' % (
                                             info['word'], info['n_statements'],
                                             (', and ' + ' and '.join(x for x, y in (('macro-F1', macro),
                                                                                      ('balanced accuracy', bal)) if y))
                                             if (macro or bal) else '')),
              why_metric=why_metric, size=size, notes=list(notes) + [statements_note(info, statements['source'], n_base)])
    build.write_task(key, items, te, T + ST + XT)
    single = [it for it in items[:n_base] if it['score']['form'] == 'mcq_single']
    write_cases(key, standard_mcq_cases(single) + statements_cases(items[:n_base]) + xcases)
    write_readme(key, readme_form + ' %s of the items instead ask which of 3-6 statements about the clip\'s '
                 'label are true (`mcq_multi`, exact set; source: %s).' % (info['word'], statements['source']), caveats)
    return items


def load_task_module(task_dir, name='prepare_items'):
    """Import a task's own item-preparation module read-only (its main() is guarded), so the eval reuses the task's
    exact definitely-wrong option logic (safe negatives, related-tag exclusion, never-offered values)."""
    import importlib.util
    import sys as _sys
    path = task_dir.rstrip('/') + '/%s.py' % name
    modname = 'l5task_' + h(path)[:10]
    if modname in _sys.modules:
        return _sys.modules[modname]
    old = list(_sys.path)
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    _sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    _sys.path[:] = old
    return mod


def h(*parts):
    return build.h(*parts)


def calibrated_sel(chosen, ctx_of, sampler, make_cal, seed, rounds=12, hard=True):
    """Run the task's select-all sampler over the chosen rows with the task's Calib logic (draw weights tuned so each
    offered value is correct in its (lo, hi] band; values breaking P(correct | shown) in (0, 0.9] withheld), as the
    task's build_split does. Returns {row index: sampler output or None}."""
    cal = make_cal()
    def one_pass(s, record=False):
        rng = random.Random(s)
        out = {}
        for i, r in enumerate(chosen):
            ctx = ctx_of(r)
            it = sampler(rng, ctx, cal) if ctx is not None else None
            if record:
                out[i] = it
        return out
    for k in range(rounds):
        cal.reset()
        one_pass(seed + 1000 + k)
        cal.update()
        if hard and k >= rounds - 4:
            cal.enforce()
    for _ in range(6):
        cal.reset()
        one_pass(seed + 7)
        if not hard or not cal.enforce():
            break
    cal.reset()
    return one_pass(seed + 7, record=True), cal


def tag_select_task(key, chosen_eligible, ctx_of, sampler, make_cal, display, leads, asks, formats=MULTI_FORMATS,
                    why_metric='', notes=(), readme_form=None, caveats=(), prefix='sel', seed=None, qkey=None, refill=False):
    """Multi-answer select-all unit built with the TASK's own select-all sampler and calibration (definitely-wrong
    options = the task's safe negatives). chosen_eligible: callable(row) -> bool for build.select. qkey: what a row asks,
    for build.select_dense (dense fill, 2026-11-21); None keeps build.select."""
    rows = build.load_test_rows(key)
    seed = seed if seed is not None else int(h(key, 'sel')[:6], 16)
    # pre-pass: calibrate over one row per eligible clip and keep only clips the sampler can serve, so the size rule
    # fills the set with answerable clips instead of skipping many after selection
    first = {}
    for r in rows:
        if chosen_eligible(r):
            first.setdefault(build.clip_key(r), r)
    pre = list(first.values())
    pgot, _ = calibrated_sel(pre, ctx_of, sampler, make_cal, seed + 17)
    servable = {build.clip_key(pre[i]) for i, it in pgot.items() if it}
    # refill (GROW 2026-11-23): clips the final calibration cannot serve are dropped from eligibility and the selection
    # is redone, so they no longer take a place (or audio budget) without giving an item; repeated until none is left
    dropped = set()
    for _round in range(10):
        chosen, size = build.select_dense(key, rows, eligible=lambda r: chosen_eligible(r) and build.clip_key(r) in servable
                                          and build.clip_key(r) not in dropped, qkey=qkey)
        got, cal = calibrated_sel(chosen, ctx_of, sampler, make_cal, seed)
        bad = {build.clip_key(r) for i, r in enumerate(chosen) if not got.get(i)}
        if not bad or not refill:
            break
        dropped |= bad
    T = compose(prefix, leads, asks, formats)
    rng = random.Random(h(key, 'items'))
    items, skipped = [], 0
    for i, r in enumerate(chosen):
        it = got.get(i)
        if not it:
            skipped += 1
            continue
        t = T[rng.randrange(len(T))]
        texts = [display(o) for o in it['options']]
        gold = [display(o) for o in it['correct']]
        items.append(mcq_multi_item(key, len(items), r, t, texts, gold))
    size = dict(size)
    size['n_items'] = len(items)
    size['skipped_no_option_set'] = skipped
    notes = list(notes)
    if skipped:
        # growth round 2 (2026-11-23): clips that gave no item load no audio; count only the served clips' audio
        served = [r for i, r in enumerate(chosen) if got.get(i)]
        b = build.AudioBudget()
        b.add(b.cost(served)[1])
        size['selected_clips'] = len(chosen)
        size['n_clips'] = len({build.clip_key(r) for r in served})
        size['hours'] = round(b.secs / 3600, 3)
    if dropped:
        size['refill_dropped_clips'] = len(dropped)
        size['n_clips'] = len({build.clip_key(r) for i, r in enumerate(chosen) if got.get(i)})
        notes.append('Refill (2026-11-23): %d clips for which the final calibration found no valid option set were dropped '
                     'and the selection redone, so every selected clip gives an item.' % len(dropped))
    if skipped:
        notes.append('%d selected clips got no item: the task\'s sampler found no valid option set for them under the '
                     'final calibration.' % skipped)
    notes.append('Eligible clips are limited to those the task\'s select-all sampler can serve (a calibration pre-pass '
                 'over every eligible clip): %d of %d clips.' % (len(servable), len(pre)))
    if cal.withheld:
        notes.append('Values never offered as options here, because they would be correct more than 90%% (or 0%%) of the '
                     'times shown (task calibration rule): %s.' % ', '.join(sorted(display(v) for v in cal.withheld)))
    te = dict(forms=['mcq_multi'], headline=dict(name='example_f1', higher_is_better=True),
              metrics=[dict(aggregator='set_scores')],
              metric_text='**Example-based F1**: per item, F1 between the chosen and the correct option sets, averaged over '
                          'items (a failure scores 0). **Exact-set accuracy** (all correct options and nothing else) is '
                          'reported beside it. Each item shows 4-5 options with 1-3 correct.',
              why_metric=why_metric, size=size, notes=notes)
    build.write_task(key, items, te, T)
    write_cases(key, standard_multi_cases(items))
    write_readme(key, readme_form or 'multi-answer multiple choice (`mcq_multi`, select all that apply): 4-5 options, 1-3 '
                 'correct; wrong options are the task\'s safe negatives (definitely absent for this track).', caveats)
    return items


NUM_WORD = {2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}
ORD_WORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth', 6: 'sixth', 7: 'seventh', 8: 'eighth'}


def tags_list(n):
    """'<audio_1>, <audio_2> and <audio_3>' (each tag once per question)."""
    t = ['<audio_%d>' % (i + 1) for i in range(n)]
    return t[0] if n == 1 else ', '.join(t[:-1]) + ' and ' + t[-1]


def zero_cost_fill(key, rows, chosen, size, eligible, qkey=None, group=None):
    """GROW 2026-11-23: when 10 h binds, select()/select_dense stop at the first clip that would pass 10 h, so eligible
    clips whose audio is ALREADY loaded by chosen items (cost 0 s, infinite questions per second) are never tried. This
    post-pass appends them: eligible rows in md5(key|clip) order (rows of a clip in md5 row order), skipping any
    (group, qkey) already asked, adding only rows that load no new audio, until 1000. Returns (chosen, size)."""
    if not str(size.get('stop_reason', '')).startswith('cap_10h') or len(chosen) >= build.MAX_N:
        return chosen, size
    group = group or build.clip_key
    qkey = qkey or (lambda r: None)
    bud = build.AudioBudget()
    bud.add(bud.cost(chosen)[1])
    have = {(group(r), qkey(r)) for r in chosen}
    used = {r['_idx'] for r in chosen}
    pool = [r for r in rows if r['_idx'] not in used and eligible(r)]
    pool.sort(key=lambda r: (build.h(key, build.clip_key(r)), build.h(key, 'row', r['_idx'])))
    out = list(chosen)
    for r in pool:
        if len(out) >= build.MAX_N:
            break
        g = (group(r), qkey(r))
        if g in have:
            continue
        d, new = bud.cost([r])
        if d > 0:
            continue
        out.append(r)
        have.add(g)
    if len(out) == len(chosen):
        return chosen, size
    size = dict(size)
    size['zero_cost_added'] = len(out) - len(chosen)
    size['n_items'] = len(out)
    size['n_clips'] = len({build.clip_key(r) for r in out})
    return out, size


def zero_cost_note(size):
    return ('Zero-cost fill (2026-11-23): %d items added on eligible clips whose audio is already loaded by other items '
            '(no new audio, so the 10 h total is unchanged).' % size['zero_cost_added'])


def dense_note(size, qdef):
    """task_eval note for the all-distinct fill (GROW 2026-11-23)."""
    if size.get('dense'):
        return 'All-distinct fill (2026-11-23): %s; distinct question = %s.' % (size['dense'], qdef)
    return ('All-distinct fill (2026-11-23): %d items from %d test rows on %d clips (one question per clip gave %d); '
            'a clip contributes each distinct question its test rows ask once, no per-clip cap; distinct question = %s.'
            % (size['n_items'], size['eligible_rows'], size['n_clips'], size['one_per_clip_items'], qdef))


def plan_target(p):
    """What a plan asks (its target, not its wording): p['target'] when the plan sets it, else (kind, gold)."""
    if 'target' in p:
        return p['target']
    return (p['kind'], p.get('gold'), tuple(p.get('golds') or ()))


def steer_plans(key, rows, ok, plan, target=plan_target, tries=12, alt_plan=None):
    """All-distinct fill (GROW 2026-11-23) for units whose eval question is drawn from clip metadata, not from the row's
    wording. Within a clip, rows are taken in select()'s row order (md5 of key|row|_idx); the first row keeps its plan
    (so the one-per-clip base items do not change), and each later row is re-planned with fresh seeds until it asks a
    target no earlier row of the clip asks (kept as it was when no such target exists; select_dense then counts it once).
    Eligibility never changes: only rows that already had a plan are re-planned. alt_plan(row, rng) -> plan or None:
    the unit's verified other question for a later row (tried first; e.g. the opposite extreme confirmed in metadata)."""
    by_clip = {}
    for r in rows:
        if r['_idx'] in ok:
            by_clip.setdefault(build.clip_key(r), []).append(r)
    steered = 0
    for rs in by_clip.values():
        rs.sort(key=lambda r: build.h(key, 'row', r['_idx']))
        seen = {target(ok[rs[0]['_idx']])}
        for r in rs[1:]:
            p = ok[r['_idx']]
            if target(p) in seen and alt_plan is not None:
                q = alt_plan(r, random.Random(h(key, 'plan', r['_idx'], 'other')))
                if q is not None and target(q) not in seen:
                    ok[r['_idx']] = p = q
                    steered += 1
            if target(p) in seen:
                for j in range(tries):
                    q = plan(r, random.Random(h(key, 'plan', r['_idx'], 'alt', j)))
                    if q is not None and target(q) not in seen:
                        ok[r['_idx']] = p = q
                        steered += 1
                        break
            seen.add(target(p))
    return steered


def take_extra(key, chosen, size, extra_pairs):
    """Growth round 2 (2026-11-23): append extra items after the selected ones. extra_pairs: list of (row, plan) in
    priority order; a row is a real test row, or a pseudo row built from test-split material outside test.jsonl.gz
    ('_idx' None, metadata.audio_load set; plan['source'] is merged into the item's source). Items are added until 1000,
    skipping any whose new audio would pass 10 h (each distinct piece counted once). Returns (pairs, size)."""
    bud = build.AudioBudget()
    bud.add(bud.cost(chosen)[1])
    out = []
    for r, p in extra_pairs:
        if len(chosen) + len(out) >= build.MAX_N:
            break
        d, new = bud.cost([r])
        if bud.secs + d > build.MAX_H * 3600:
            continue
        out.append((r, p))
        bud.add(new)
    if not out:
        return out, size
    size = dict(size)
    allr = list(chosen) + [r for r, _ in out]
    size.update(n_items=len(allr), n_clips=len({build.clip_key(r) for r in allr}), hours=round(bud.secs / 3600, 3),
                base_items=len(chosen), extra_items=len(out), extra_candidates=len(extra_pairs),
                stop_reason=('cap_1000' if len(allr) >= build.MAX_N else str(size.get('stop_reason'))) + '_extra')
    return out, size


def _finish_extra_item(it, p):
    if p.get('source'):
        it['source'].update(p['source'])
    if 'family' in p:
        it['family'] = p['family']
    return it


def extra_family_items(key, chosen, size, ex, n0):
    """Growth round 2 (2026-11-23): a new question family appended after a unit's items. ex = dict(pairs=[(row, plan)],
    kinds={kind: (leads, asks, formats)}, family=<name>); plans as in mixed_task (yes=<bool> for yes/no, or
    options/gold, or options/golds). Returns (items, templates, size, cases)."""
    pairs, size = take_extra(key, chosen, size, ex['pairs'])
    T, byk = [], {}
    for kname, (leads, asks, fmts) in ex['kinds'].items():
        byk[kname] = compose(kname, leads, asks, fmts)
        T += byk[kname]
    rng = random.Random(h(key, 'extra_items'))
    items = []
    for j, (r, p) in enumerate(pairs):
        n = n0 + j
        t = dict(byk[p['kind']][rng.randrange(len(byk[p['kind']]))])
        q = t['question_template']
        for k, v in (p.get('fill') or {}).items():
            q = q.replace('{%s}' % k, str(v))
        t['question_template'] = q
        if 'yes' in p:
            g = 'yes' if p['yes'] else 'no'
            it = build.make_item(key, n, q, build.audio_of(r), g.capitalize(), dict(form='yesno', gold_yesno=g),
                                 t['template_id'], r['_idx'])
        else:
            opts = list(p['options'])
            if not p.get('keep_order'):
                rng.shuffle(opts)
            it = (mcq_multi_item(key, n, r, t, opts, p['golds']) if 'golds' in p
                  else mcq_single_item(key, n, r, t, opts, p['gold']))
        p = dict(p)
        p.setdefault('family', ex['family'])
        items.append(_finish_extra_item(it, p))
    yn = [i for i in items if i['score']['form'] == 'yesno']
    mc = [i for i in items if i['score']['form'] == 'mcq_single']
    cases = (standard_yesno_cases(yn) if yn else []) + (standard_mcq_cases(mc, 2) if mc else [])
    return items, T, size, cases


def plan_mcq_task(key, plan, kinds, formats=MCQ_FORMATS, eligible=None, why_metric='', notes=(), metric_text=None,
                  readme_form=None, caveats=(), extra_metrics=(), macro=False, shuffle_options=True, statements=None,
                  dense=False, target=plan_target, alt_plan=None, extra=None, family_metric=None):
    """Generic closed unit. plan(row, rng) -> None (row not usable) or dict(kind=<template kind>, options=[texts],
    gold=<text> (single) or golds=[texts] (multi), fill={placeholder: value}, keep_order=bool). kinds = {kind: (leads,
    asks)}; templates = lead x ask x format per kind. Rows whose plan is None are not eligible (a deterministic
    pre-pass with its own rng decides eligibility, so selection never depends on the item rng).
    dense=True (GROW 2026-11-23): later rows of a clip are steered to targets the clip has not asked yet (steer_plans)
    and selection is build.select_dense with qkey = target(plan)."""
    rows = build.load_test_rows(key)
    ok = {}
    for r in rows:
        if eligible is not None and not eligible(r):
            continue
        p = plan(r, random.Random(h(key, 'plan', r['_idx'])))
        if p is not None:
            ok[r['_idx']] = p
    if dense:
        steer_plans(key, rows, ok, plan, target, alt_plan=alt_plan)
        chosen, size = build.select_dense(key, rows, eligible=lambda r: r['_idx'] in ok,
                                          qkey=lambda r: target(ok[r['_idx']]))
        notes = list(notes) + [dense_note(size, dense if isinstance(dense, str) else 'the target the eval question asks')]
    else:
        chosen, size = build.select(key, rows, eligible=lambda r: r['_idx'] in ok)
    T, byk = [], {}
    for kname, (leads, asks) in kinds.items():
        ts = compose('%s' % kname, leads, asks, formats if not isinstance(formats, dict) else formats[kname])
        for t in ts:
            t['kind'] = kname
        byk[kname] = ts
        T += ts
    seq = [(r, ok[r['_idx']]) for r in chosen]
    if extra is not None:     # growth round 2 (2026-11-23): extra items after the selected ones
        ext, size = take_extra(key, chosen, size, extra(chosen, ok))
        seq += ext
    rng = random.Random(h(key, 'items'))
    items = []
    multi = False
    for n, (r, p) in enumerate(seq):
        opts = list(p['options'])
        if shuffle_options and not p.get('keep_order'):
            rng.shuffle(opts)
        t = dict(byk[p['kind']][rng.randrange(len(byk[p['kind']]))])
        q = t['question_template']
        for k, v in (p.get('fill') or {}).items():
            q = q.replace('{%s}' % k, str(v))
        t['question_template'] = q
        if 'golds' in p:
            multi = True
            items.append(_finish_extra_item(mcq_multi_item(key, n, r, t, opts, p['golds']), p))
        else:
            items.append(_finish_extra_item(mcq_single_item(key, n, r, t, opts, p['gold']), p))
    if family_metric:
        extra_metrics = list(extra_metrics) + [dict(aggregator='accuracy_by_family', params=dict(field='family'))]
    if statements and not multi:
        return finish_with_statements(key, items, chosen, T, statements, statements['leads'],
                                      metric_text or '**Accuracy** over all items; a failure counts as wrong.', why_metric,
                                      size, notes, macro, extra_metrics, readme_form or 'single-answer multiple choice '
                                      '(`mcq_single`).', caveats)
    if multi:
        te = dict(forms=['mcq_multi'], headline=dict(name='example_f1', higher_is_better=True),
                  metrics=[dict(aggregator='set_scores')], metric_text=metric_text or '', why_metric=why_metric,
                  size=size, notes=list(notes))
        cases = standard_multi_cases(items)
    else:
        te = te_mcq(metric_text or '**Accuracy** over all items; a failure counts as wrong.', why_metric, size, list(notes),
                    macro=macro, extra_metrics=extra_metrics)
        cases = standard_mcq_cases(items)
    build.write_task(key, items, te, T)
    write_cases(key, cases)
    write_readme(key, readme_form or 'single-answer multiple choice (`mcq_single`).', caveats)
    return items


def extreme_plan(vals, rng, names, distinct, equal=None, equal_text=None, fill=None):
    """Plan an extreme question ('hi' = largest, 'lo' = smallest; kinds 'hi2'/'lo2' for pairs) over values.
    distinct(i, j) -> the two values differ by the task's margin; equal(i, j) -> provably equal. Pairs always offer
    equal_text (so the wording never depends on the answer); larger sets ask only extremes that beat every other
    value by the margin. Returns a plan dict or None."""
    n = len(vals)
    dirs = ['hi', 'lo']
    rng.shuffle(dirs)
    fill = dict(fill or {})
    for d in dirs:
        if n == 2:
            extra = [equal_text] if equal_text else []
            if equal is not None and equal(0, 1):
                return dict(kind=d + '2', options=list(names) + extra, gold=equal_text, fill=fill, target=('pair',))
            if distinct(0, 1):
                i = max(range(2), key=lambda k: vals[k]) if d == 'hi' else min(range(2), key=lambda k: vals[k])
                return dict(kind=d + '2', options=list(names) + extra, gold=names[i], fill=fill, target=('pair',))
            return None
        i = max(range(n), key=lambda k: vals[k]) if d == 'hi' else min(range(n), key=lambda k: vals[k])
        if all(distinct(i, j) for j in range(n) if j != i):
            return dict(kind=d, options=list(names), gold=names[i], fill=fill, target=(d, names[i]))
    return None


def mixed_task(key, plan, kinds, eligible=None, why_metric='', notes=(), metric_text='', readme_form='', caveats=(),
               qkey=None, qdef=None, zero_cost=False, extra=None, family_metric=False):
    """Closed unit mixing yes/no and single-answer MCQ items under one accuracy. plan(row, rng) -> None or
    dict(kind, fill) plus either yes=<bool> (yes/no item) or options/gold (MCQ item). kinds = {kind: (leads, asks,
    formats)}. qkey(row): what the row asks, for build.select_dense (dense fill, 2026-11-21); None keeps build.select."""
    rows = build.load_test_rows(key)
    ok = {}
    for r in rows:
        if eligible is not None and not eligible(r):
            continue
        p = plan(r, random.Random(h(key, 'plan', r['_idx'])))
        if p is not None:
            ok[r['_idx']] = p
    chosen, size = build.select_dense(key, rows, eligible=lambda r: r['_idx'] in ok, qkey=qkey)
    if qkey is not None and qdef:
        notes = list(notes) + [dense_note(size, qdef)]
    if zero_cost:
        chosen, size = zero_cost_fill(key, rows, chosen, size, lambda r: r['_idx'] in ok, qkey)
        if size.get('zero_cost_added'):
            notes = list(notes) + [zero_cost_note(size)]
    T, byk = [], {}
    for kname, (leads, asks, fmts) in kinds.items():
        byk[kname] = compose(kname, leads, asks, fmts)
        T += byk[kname]
    seq = [(r, ok[r['_idx']]) for r in chosen]
    if extra is not None:     # growth round 2 (2026-11-23): extra items after the selected ones
        ext, size = take_extra(key, chosen, size, extra(chosen, ok))
        seq += ext
    rng = random.Random(h(key, 'items'))
    items = []
    for n, (r, p) in enumerate(seq):
        t = dict(byk[p['kind']][rng.randrange(len(byk[p['kind']]))])
        q = t['question_template']
        for k, v in (p.get('fill') or {}).items():
            q = q.replace('{%s}' % k, str(v))
        t['question_template'] = q
        if 'yes' in p:
            g = 'yes' if p['yes'] else 'no'
            items.append(_finish_extra_item(build.make_item(key, n, q, build.audio_of(r), g.capitalize(),
                                                            dict(form='yesno', gold_yesno=g), t['template_id'], r['_idx']), p))
        elif 'golds' in p:     # multi-answer item (exact set counts as correct in the accuracy; GROW 2026-11-23)
            opts = list(p['options'])
            if not p.get('keep_order'):
                rng.shuffle(opts)
            items.append(_finish_extra_item(mcq_multi_item(key, n, r, t, opts, p['golds']), p))
        else:
            opts = list(p['options'])
            if not p.get('keep_order'):
                rng.shuffle(opts)
            items.append(_finish_extra_item(mcq_single_item(key, n, r, t, opts, p['gold']), p))
    forms = sorted({i['score']['form'] for i in items})
    mets = [dict(aggregator='accuracy')]
    if family_metric:
        mets.append(dict(aggregator='accuracy_by_family', params=dict(field='family')))
    te = dict(forms=forms, headline=dict(name='accuracy', higher_is_better=True), metrics=mets,
              metric_text=metric_text, why_metric=why_metric, size=size, notes=list(notes))
    build.write_task(key, items, te, T)
    yn = [i for i in items if i['score']['form'] == 'yesno']
    mc = [i for i in items if i['score']['form'] == 'mcq_single']
    mm = [i for i in items if i['score']['form'] == 'mcq_multi']
    write_cases(key, (standard_yesno_cases(yn) if yn else []) + (standard_mcq_cases(mc, 2) if mc else [])
                + (standard_multi_cases(mm) if mm else []))
    write_readme(key, readme_form, caveats)
    return items


YN_FORMATS = ['Answer yes or no.', 'Reply with yes or no.', 'Answer with yes or no only.', 'Respond yes or no.',
              'Give a one-word answer: yes or no.']


# ---------------------------------------------------------------- statements share (round 2, ROUND2.md B.1)

STMT_SHARE = 15
STMT_FORMATS = ['Reply with the letters of all true statements, separated by commas.',
                'Answer with the letters of every true statement, separated by commas.',
                'Give the letters of all statements that are true, comma-separated.',
                'List the letters of all the true statements, separated by commas.']
STMT_ASKS = ['Which of the following statements about {S} are true?',
             'Read the statements below about {S}. Which of them are true?',
             'Which of these statements correctly describe {S}?',
             'Some of these statements about {S} are true and some are false. Which ones are true?',
             'Select every statement that is true of {S}.',
             'Decide which statements about {S} hold, and pick all the true ones.']
STMT_TARGET, STMT_LO, STMT_HI = 0.40, 0.30, 0.50


def is_statements_item(eval_id, share=STMT_SHARE):
    """The user's deterministic pick: int(md5(eval_id)) % 100 < 15."""
    import hashlib
    return int(hashlib.md5(eval_id.encode()).hexdigest(), 16) % 100 < share


STMT_SMALL = 200   # follow-up 2026-11-20 (orchestrator): units under 200 items take exactly round(15% n) by md5 rank


def statements_pick(eval_ids, share=STMT_SHARE):
    """(indices of the statements items, rule text, share word, md5 rank order or None). n >= STMT_SMALL: md5 % 100 <
    share. Smaller units: exactly round(share% * n) items (at least 1), the lowest int(md5(eval_id)) first; an item
    whose label cannot fill a valid statements set is skipped for the next one in md5 order (apply_statements)."""
    import hashlib
    n = len(eval_ids)
    if n >= STMT_SMALL:
        return ([i for i, e in enumerate(eval_ids) if is_statements_item(e, share)],
                'eval_id md5 %% 100 < %d' % share, 'About %d%%' % share, None)
    m = max(1, int(share * n / 100.0 + 0.5))
    rank = sorted(range(n), key=lambda i: int(hashlib.md5(eval_ids[i].encode()).hexdigest(), 16))
    return (sorted(rank[:m]), 'exactly round(%d%% of %d) = %d items, lowest eval_id md5 first, small unit' % (share, n, m),
            'Exactly %d%%' % share, rank)


def bank_cands(bank, label_of):
    """Candidates from a label_semantics `_statements` bank: (text, truth, slot) for every statement that is T or F
    (never U) for the row's label. One slot per text."""
    def f(row):
        g = label_of(row)
        out = []
        for s in bank:
            v = s['truth'][g]
            if v in ('T', 'F'):
                out.append((s['text'], v == 'T', s['text']))
        return out
    return f


def _stmt_dev(n, k):
    p = (k + STMT_TARGET * 4.0) / (n + 4.0)
    return n * (p - STMT_TARGET) ** 2


def draw_statements(key, cand_lists, kmin=3, kmax=6, rounds=8):
    """Greedy calibrated draw (the mcqstmt kit's rule): per item, 32 random valid draws (k statements, 1..k-1 true, at most
    one per slot) and keep the one that least moves the per-text P(true | shown) away from 0.40. Texts whose final share
    is 0 or above 0.9 (shown >= 4 times) are banned and the whole set redrawn. Returns (draws, stats, banned):
    draws[i] = [(text, truth), ...] in random order or None."""
    banned = set()
    for _ in range(rounds):
        rng = random.Random(h(key, 'stmts', len(banned)))
        n, k = {}, {}
        draws = []
        for cands in cand_lists:
            cs = [c for c in cands if c[0] not in banned]
            slots = {}
            for t, v, s in cs:
                slots.setdefault(s, []).append((t, v))
            slot_keys = sorted(slots)
            best = None
            for _try in range(32):
                hi = min(kmax, len(slot_keys))
                if hi < kmin:
                    break
                kk = rng.randint(kmin, hi)
                pick = rng.sample(slot_keys, kk)
                chosen = [rng.choice(slots[s]) for s in pick]
                nt = sum(v for _, v in chosen)
                if not 1 <= nt <= kk - 1:
                    continue
                cost = 0.0
                for t, v in chosen:
                    a, b = n.get(t, 0), k.get(t, 0)
                    cost += _stmt_dev(a + 1, b + v) - _stmt_dev(a, b)
                cost += abs(nt / kk - STMT_TARGET) * 0.5
                if best is None or cost < best[0]:
                    best = (cost, chosen)
            if best is None:
                draws.append(None)
                continue
            ch = list(best[1])
            rng.shuffle(ch)
            for t, v in ch:
                n[t] = n.get(t, 0) + 1
                k[t] = k.get(t, 0) + v
            draws.append(ch)
        bad = {t for t in n if n[t] >= 4 and (k[t] == 0 or k[t] / n[t] > 0.9)}
        if not bad:
            break
        banned |= bad
    stats = {t: (n[t], k[t]) for t in n}
    return draws, stats, banned


def statements_templates(leads, subject, cue=''):
    asks = [a.replace('{S}', subject) + cue for a in STMT_ASKS]
    ts = compose('stm', leads, asks, STMT_FORMATS)
    for t in ts:
        t['kind'] = 'statements'
    return ts


def apply_statements(key, items, chosen, cands_of, templates):
    """Replace the single-answer item of every picked eval_id by a 'which statements are true' mcq_multi item on the same
    clip (same eval_id and row). The other items are left untouched. Returns (items, info)."""
    pick, rule, word, rank = statements_pick([it['eval_id'] for it in items])
    draws, stats, banned = draw_statements(key, [cands_of(chosen[i]) for i in pick])
    skipped = []
    while rank is not None and any(d is None for d in draws):
        # small unit: exact count, so an item that cannot be drawn gives its place to the next one in md5 order
        skipped += [i for i, d in zip(pick, draws) if d is None]
        rest = [i for i in rank if i not in skipped]
        if len(rest) < len(pick):
            break
        pick = sorted(rest[:len(pick)])
        draws, stats, banned = draw_statements(key, [cands_of(chosen[i]) for i in pick])
    if skipped:
        rule += '; %d items whose label has no valid statements set skipped for the next in md5 order' % len(set(skipped))
    rng = random.Random(h(key, 'stmt_items'))
    out = list(items)
    n_done = 0
    for i, d in zip(pick, draws):
        t = templates[rng.randrange(len(templates))]
        if d is None:
            continue
        texts = [x for x, _ in d]
        gold = [x for x, v in d if v]
        out[i] = mcq_multi_item(key, i, chosen[i], t, texts, gold)
        n_done += 1
    shown = sorted(stats.items(), key=lambda kv: -kv[1][0])
    rates = [k / n for n, k in stats.values() if n >= 5]
    info = dict(n_statements=n_done, n_picked=len(pick), n_texts=len(stats), banned=sorted(banned), rule=rule, word=word,
                in_band=sum(STMT_LO <= r <= STMT_HI for r in rates), n_rated=len(rates),
                overall_true=sum(k for _, k in stats.values()) / max(1, sum(n for n, _ in stats.values())), shown=shown)
    return out, info


def statements_note(info, source, n_items):
    return ('Statements share (round 2, user decision): %d of %d items (%s) ask "which statements are '
            'true" (`mcq_multi`, 3-6 statements, at least one true and one false) instead of the single-answer question, '
            'on the same clip. Statements come from %s and are true or false for the clip\'s gold label only (statements '
            'that depend on unrecorded detail are never shown). %d distinct statements shown; %.0f%% of shown statements '
            'are true; %d of the %d statements shown at least 5 times are true in 30-50%% of their showings (greedy '
            'calibration toward 40%%)%s. Scored as exact-set correct inside the accuracy headline.' % (
                info['n_statements'], n_items, info['rule'], source, info['n_texts'], 100 * info['overall_true'], info['in_band'],
                info['n_rated'], ('; banned for imbalance: ' + '; '.join(info['banned'])) if info['banned'] else ''))


def statements_cases(items):
    st = [it for it in items if it['score']['form'] == 'mcq_multi']
    if not st:
        return []
    a = next((it for it in st if len(it['score']['gold_letters']) >= 2), st[0])
    sp = a['score']
    gl = sp['gold_letters']
    wl = [L for L in LET[:len(sp['options'])] if L not in gl]
    out = [(a, ', '.join(gl), 'correct', 'statements item: the exact set of true statements, as the format line asks'),
           (a, ' and '.join('(%s)' % L for L in gl), 'correct', 'statements item: bracketed letters joined with "and"'),
           (a, ', '.join(sorted(gl + wl[:1])), 'incorrect', 'statements item: the true letters plus a false one'),
           (a, 'J', 'fail', 'statements item: a letter that is not one of the statements'),
           (a, '', 'fail', 'statements item: empty output')]
    if len(gl) >= 2:
        out.insert(2, (a, gl[0], 'incorrect', 'statements item: only part of the true set (wrong for accuracy, partial F1)'))
    b = next((it for it in st if it is not a), None)
    if b is not None:
        out.append((b, ','.join(b['score']['gold_letters']), 'correct', 'statements item: letters with no spaces'))
    return out


def refresh_readme(key):
    """Rewrite README.md from the current task_eval.json, keeping the form text and caveats of the existing README
    (for builders that write their README once by hand in write_readme's layout; GROW 2026-11-23)."""
    import os
    import re
    p = build.EVAL + 'tasks/%s/README.md' % key
    if not os.path.exists(p):
        return
    txt = open(p, encoding='utf-8').read()
    m = re.search(r'^- \*\*Form:\*\* (.*?) \d+ templates written, \d+ used\.$', txt, re.M)
    if not m:
        return
    caveats = re.findall(r'^- \*\*Caveat:\*\* (.*)$', txt, re.M)
    write_readme(key, m.group(1), caveats)
