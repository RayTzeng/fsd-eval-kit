"""L3 clinical sub-lane build helper (no metrics registered): one generic builder for single-label
clip-level MCQ units (binary detection, nominal type, ordinal severity) used by the EasyCall, UASpeech and
SEP28K build_eval.py scripts.

Options always show the full label set (orchestrator decision 3, label spaces <= 10).
- nominal / binary: option order shuffled per item, with the gold position drawn from a shuffled balanced
  list (so gold letters are spread evenly, not just at random);
- ordinal: options in scale order, ascending or descending at random per item (letters still vary per
  item; a shuffled severity ladder reads badly), and score.rank gives each option's step for ordinal_mae.
Round 2 (2026-11-19): optional `stmts` = dict(bank=[(text, {label: T|F|U})], asks=[...], leads=optional, note=str)
adds the ~15% "which statements are true" share (fsd_eval.metric_ext.l3_stmts): the statements item replaces the
clip's single item (the single item is still drawn first, so the other items keep their round-1 form); per-class
metrics move to the single-answer items (l3_single_only) and l3_stmt_breakdown splits the accuracy.
"""
import random

from .. import build
from . import l3_buildlib as B
from . import l3_stmts as ST

STMT_TEXT = (' About 15% of items are "which statements are true" items (correct = exactly the set of true '
             'letters), counted inside the same accuracy; `accuracy_single` / `accuracy_statements` split it, and the '
             'per-class metrics are computed on the single-answer items only.')


def with_statements(te, items, bank_note):
    """Adapt a single-answer task_eval dict to a unit with statements items."""
    te = dict(te)
    te['forms'] = sorted(set(te.get('forms', ['mcq_single'])) | {'mcq_multi'})
    mets = te['metrics']
    inner = [m for m in mets if m['aggregator'] != 'accuracy']
    new = [dict(aggregator='accuracy'), dict(aggregator='l3_stmt_breakdown')]
    if inner:
        new.append(dict(aggregator='l3_single_only', params=dict(
            aggs=[m['aggregator'] for m in inner],
            params={m['aggregator']: m['params'] for m in inner if m.get('params')})))
    te['metrics'] = new
    key = items[0]['key'] if items else ''
    te['metric_text'] = te['metric_text'] + STMT_TEXT.replace(' About 15%', ' ' + ST.share_word(key))
    te['notes'] = list(te.get('notes', [])) + ['Statements: ' + bank_note + ' ' + ST.summary(items)]
    return te


def build_label_unit(key, label_of, order, display, leads, asks, formats, te, ordinal=False, eligible=None,
                     prefix='mcq', stmts=None):
    """label_of(row) -> raw label (or None = ineligible); order = raw labels (scale order when ordinal);
    display = {raw: option text}; te = dict(metrics, headline, metric_text, why_metric, notes)."""
    rows = build.load_test_rows(key)
    elig = (lambda r: label_of(r) in display and (eligible is None or eligible(r)))
    chosen, size = build.select(key, rows, eligible=elig)
    T = B.compose(prefix, leads, asks, formats)
    rng = B.item_rng(key)
    items = []
    k = len(order)
    pos = [i % k for i in range(len(chosen))]
    rng.shuffle(pos)
    TS = []
    if stmts:
        if 'share' in stmts:   # follow-up 2026-11-20: binary units 5%, small units exact by md5 rank
            ST.configure(key, len(chosen), share=stmts['share'])
        TS = ST.templates(prefix, stmts.get('leads', leads), stmts['asks'])
        D = ST.Drawer(stmts['bank'], [label_of(r) for r in chosen])
        srng = random.Random(build.h(key, 'stmts'))
    for n, r in enumerate(chosen):
        g = label_of(r)
        if ordinal:
            opts = list(order) if rng.random() < 0.5 else list(reversed(order))
        else:
            rest = B.shuffled(rng, [o for o in order if o != g])
            opts = rest[:pos[n]] + [g] + rest[pos[n]:]
        texts = [display[o] for o in opts]
        t = T[rng.randrange(len(T))]
        extra = dict(gold_class=display[g])
        if ordinal:
            extra['rank'] = {display[o]: i for i, o in enumerate(order)}
        gold, sp = B.mcq_single(texts, display[g], **extra)
        if stmts and ST.picked('%s__%05d' % (key, n)):
            items.append(ST.make_item(key, n, r, srng, D, g, TS, gold_class=display[g]))
            continue
        items.append(build.make_item(key, n, B.render(t, texts), build.audio_of(r), gold, sp, t['template_id'],
                                     r['_idx']))
    d = dict(forms=['mcq_single'], size=size)
    d.update(te)
    if stmts:
        d = with_statements(d, items, stmts.get('note', 'built from the label.'))
    build.write_task(key, items, d, T + TS)
    return items


def std_mcq_cases(key, items, extra=()):
    """Standard mcq_single cases on real items: exact / lenient corrects, near-miss incorrects, >=5 fails.
    Uses the first item and the first item with a different gold class."""
    from ..core import LETTERS
    all_items = items
    items = [it for it in items if it.get('family') != ST.FAMILY]
    a = items[0]
    b = next(it for it in items if it['score'].get('gold_class') != a['score'].get('gold_class'))
    C = []
    for it in (a, b):
        sp = it['score']
        L = sp['gold_letter']
        txt = sp['options'][LETTERS.index(L)]
        wL = next(x for x in LETTERS[:len(sp['options'])] if x != L)
        wtxt = sp['options'][LETTERS.index(wL)]
        C += [(it['eval_id'], L, 'correct', 'bare letter, as the format line asks'),
              (it['eval_id'], '(%s) %s' % (L, txt), 'correct', 'letter with its option text (lenient)'),
              (it['eval_id'], wL, 'incorrect', 'another valid option (%s)' % wtxt),
              (it['eval_id'], '(%s) %s' % (wL, wtxt), 'incorrect', 'wrong option with its text')]
    sp = a['score']
    L = sp['gold_letter']
    txt = sp['options'][LETTERS.index(L)]
    n = len(sp['options'])
    C += [(a['eval_id'], txt, 'correct', 'option text alone, unique among the options (lenient)'),
          (a['eval_id'], 'The answer is %s.' % L, 'correct', 'letter inside a short sentence (lenient)'),
          (a['eval_id'], '', 'fail', 'empty output'),
          (a['eval_id'], LETTERS[n] if n < 10 else 'K', 'fail', 'a letter that is not an option'),
          (a['eval_id'], 'A or B', 'fail', 'commits to two letters'),
          (a['eval_id'], 'It is hard to say from such a short clip.', 'fail', 'no letter and no option text'),
          (a['eval_id'], "I'm sorry, I can't assess speech disorders.", 'fail', 'refusal')]
    if len(items) < len(all_items):
        C += ST.cases(all_items)
    C += list(extra)
    B.write_cases(key, C)


def write_readme(key, form_desc, extra=()):
    """README.md from task_eval.json: form, metric, why, gold/eligibility/caveat notes, size."""
    te = build.load_task_eval(key)
    s = te['size']
    L = ['# %s / %s: eval set' % (te['dataset'], te['task']), '',
         '- **Form:** ' + form_desc,
         '- **Metric:** headline **%s**. %s' % (te['headline']['name'], te['metric_text']),
         '- **Why:** ' + te['why_metric'],
         '- **Size:** %d items on %d clips, %.2f h (%s); %d eligible rows of %d test rows.' % (
             s['n_items'], s['n_clips'], s['hours'], s['stop_reason'], s['eligible_rows'], s['test_rows']),
         '- **Templates:** %s written, %s used.' % (te['templates_total'], te['templates_used']),
         '- **Gold, filters and caveats:**']
    L += ['  - ' + n for n in te.get('notes', [])] + ['  - ' + x for x in extra]
    open(build.EVAL + 'tasks/' + key + '/README.md', 'w').write('\n'.join(L) + '\n')
