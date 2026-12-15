"""L3 round 2: the "which statements are true" share on single-label identification units (ROUND2.md B.1).

Builder side (no form of its own: items use core `mcq_multi`, exact set = correct):
    from fsd_eval.metric_ext import l3_stmts as ST
    bank = ST.bank_from_semantics(path) + ST.identity_bank(...)    # list of (text, {label: T|F|U})
    D = ST.Drawer(bank, labels_of_chosen_rows)                      # calibrated weights (target 0.4 true)
    if ST.picked(eval_id): item = ST.make_item(key, n, row, rng, D, gold_label, ST_templates, gold_class=...)

- Which items: int(md5(eval_id)) % 100 < 15 (about 15%); the statements item replaces that clip's single item.
- Items: 3-6 statements, 1-4 true and at least one false (statements.draw from the shared qa-common helper),
  every statement T or F for the clip's gold label (U statements are never offered for that label).
- Calibration: statements.calibrate fits per-text weights on the label distribution of the selected clips so
  each text is true about 40% of the times it is shown (house rule 12: 30-50%).

Aggregators registered here:
- `l3_single_only(aggs=[...], params={...})`: runs per-class aggregators (macro_f1, balanced_accuracy,
  binary_f1, weighted_f1, ordinal_mae) on the single-answer items only (item['family'] != 'statements'),
  because a statements item has no predicted class.
- `l3_stmt_breakdown`: accuracy on the single-answer items and on the statements items (exact set), with
  their counts. A breakdown of the headline accuracy, not a different metric.
"""
import hashlib
import json
import os
import sys

from ..metrics import METRICS, metric

QA_COMMON = os.environ.get('FSD_QA_COMMON') or os.path.expanduser('~/.claude/skills/qa-common')   # builders only (statements.py)
SHARE = 15
N_OPTIONS = (3, 6)
K_WEIGHTS = {1: 0.3, 2: 0.4, 3: 0.25, 4: 0.05}
TARGET = 0.42
FAMILY = 'statements'

FMT_STMT = ['Reply with the letters of all true statements, separated by commas.',
            'Give the letters of every true statement, separated by commas.',
            'List the letters of all the statements that are true, separated by commas.',
            'Answer with the letters of the true statements only, comma-separated.']


def _S():
    if QA_COMMON not in sys.path:
        sys.path.insert(0, QA_COMMON)
    import statements
    return statements


# Follow-up 2026-11-20 (orchestrator rulings): binary-label units use a 5% share; units under 200 items take exactly
# round(share% * n) items (at least 1) by ascending md5(eval_id) rank. A builder calls configure(key, n, ...) once it
# knows its item count; keys never configured keep the default md5 % 100 < 15 rule.
_RULES = {}   # key -> dict(share, exact, ids)


def _md5(eid):
    return int(hashlib.md5(eid.encode()).hexdigest(), 16)


def configure(key, n, share=SHARE, small=200):
    """Set the statements pick rule for a unit with n items: md5 % 100 < share, or (n < small) exactly
    round(share% * n) items, at least 1, lowest md5(eval_id) first."""
    ids = ['%s__%05d' % (key, i) for i in range(n)]
    if n < small:
        m = max(1, int(share * n / 100.0 + 0.5))
        pick = set(sorted(ids, key=_md5)[:m])
    else:
        pick = set(e for e in ids if _md5(e) % 100 < share)
    _RULES[key] = dict(share=share, exact=n < small, ids=pick, n=n)


def rule_text(key):
    """'md5(eval_id) % 100 < 15' or 'exactly round(5% of n) by md5 rank'."""
    r = _RULES.get(key)
    if r is None:
        return 'md5(eval_id) %% 100 < %d' % SHARE
    if r['exact']:
        return 'exactly round(%d%% of %d) = %d items by ascending md5(eval_id) rank, small unit' % (
            r['share'], r['n'], len(r['ids']))
    return 'md5(eval_id) %% 100 < %d' % r['share']


def share_word(key):
    """'About 15%' / 'About 5%' / 'Exactly 15%' for metric texts."""
    r = _RULES.get(key)
    if r is None:
        return 'About %d%%' % SHARE
    return '%s %d%%' % ('Exactly' if r['exact'] else 'About', r['share'])


def picked(eval_id, share=SHARE):
    key = eval_id.rsplit('__', 1)[0]
    r = _RULES.get(key)
    if r is not None:
        return eval_id in r['ids']
    return _md5(eval_id) % 100 < share


# ---------------------------------------------------------------- banks (list of (text, {label: T|F|U}))

def bank_from_semantics(path, key='_statements', labels=None):
    d = json.load(open(path))
    out = []
    for s in d[key]:
        tr = dict(s['truth'])
        if labels is not None:
            tr = {l: tr.get(l, 'U') for l in labels}
        out.append((s['text'], tr))
    return out


def identity_bank(labels, pos, neg=None):
    """One 'is X' statement per label (T for X, F for every other label) and optionally one 'is not X'.
    pos / neg: label -> text (callables)."""
    out = [(pos(l), {m: 'T' if m == l else 'F' for m in labels}) for l in labels]
    if neg is not None:
        out += [(neg(l), {m: 'F' if m == l else 'T' for m in labels}) for l in labels]
    return out


def binary_bank(pos_label, neg_label, pos_texts, neg_texts):
    """Paraphrases of each side of a binary label: pos_texts are T for pos_label, neg_texts T for neg_label."""
    return ([(t, {pos_label: 'T', neg_label: 'F'}) for t in pos_texts] +
            [(t, {pos_label: 'F', neg_label: 'T'}) for t in neg_texts])


def ordinal_bank(order, at_least, below):
    """Threshold statements on an ordered scale: at_least(i) is T for ranks >= i, below(i) T for ranks < i
    (i = 1 .. len(order) - 1). Returns texts with truth per label in `order`."""
    out = []
    for i in range(1, len(order)):
        if at_least is not None:
            out.append((at_least(i), {l: 'T' if j >= i else 'F' for j, l in enumerate(order)}))
        if below is not None:
            out.append((below(i), {l: 'T' if j < i else 'F' for j, l in enumerate(order)}))
    return out


class Drawer:
    def __init__(self, bank, gold_labels, n_options=N_OPTIONS, k_weights=K_WEIGHTS, target=TARGET, seed=0):
        S = _S()
        self.S = S
        self.bank = S.Bank(bank)
        f = S.check_bank(self.bank)
        errs = [m for m in getattr(f, 'errors', [])]
        if errs:
            raise SystemExit('statement bank errors: %s' % errs[:5])
        from collections import Counter
        counts = Counter(gold_labels)
        self.patterns = S.bank_patterns(self.bank, counts)
        self.n_options, self.k_weights = tuple(n_options), dict(k_weights)
        self.w, self.findings = S.calibrate(self.patterns, self.n_options, self.k_weights, target=target, seed=seed)
        self.labels = set(counts)

    def can(self, label):
        tr, fa = self.bank.pools(label)
        return self.S.can_fill(len(tr), len(fa), self.n_options, self.k_weights)

    def draw(self, rng, label):
        tr, fa = self.bank.pools(label)
        d = self.S.draw(rng, tr, fa, self.w, self.n_options, self.k_weights)
        if d is None:
            raise ValueError('cannot draw statements for %r' % label)
        return d['options'], d['gold_options']


def templates(prefix, leads, asks, formats=FMT_STMT):
    """Statements templates: lead + ask + options + format. asks name the audio subject, e.g. 'Which of these
    statements about the speaker's accent are true?'."""
    import itertools
    out = []
    for i, (l, a, f) in enumerate(itertools.product(leads, asks, formats)):
        out.append(dict(template_id='%s_stmts_%03d' % (prefix, i), question_template=l + a + '\n{options}\n' + f,
                        kind=FAMILY))
    return out


def make_item(key, n, row, rng, drawer, label, T, gold_class=None, **extra):
    from .. import build
    from . import l3_buildlib as B
    opts, golds = drawer.draw(rng, label)
    t = T[rng.randrange(len(T))]
    sp_extra = {}
    if gold_class is not None:
        sp_extra['gold_class'] = gold_class
    gold, sp = B.mcq_multi(opts, golds, **sp_extra)
    return build.make_item(key, n, B.render(t, opts), build.audio_of(row), gold, sp, t['template_id'], row['_idx'],
                           family=FAMILY, **extra)


def realised_rates(items):
    """{statement text: (times shown, share true)} over the statements items."""
    from collections import Counter
    shown, true = Counter(), Counter()
    for it in items:
        if it.get('family') != FAMILY:
            continue
        sp = it['score']
        for i, o in enumerate(sp['options']):
            shown[o] += 1
            true[o] += 'ABCDEFGHIJ'[i] in sp['gold_letters']
    return {o: (shown[o], true[o] / shown[o]) for o in shown}


def summary(items):
    """One line for notes: count, option range, realised true share."""
    st = [it for it in items if it.get('family') == FAMILY]
    if not st:
        return 'no statements items'
    n_opt = [len(it['score']['options']) for it in st]
    n_true = [len(it['score']['gold_letters']) for it in st]
    rates = realised_rates(items)
    shown = sum(v[0] for v in rates.values())
    tot = sum(v[0] * v[1] for v in rates.values())
    frequent = [v[1] for v in rates.values() if v[0] >= 10]
    rng_txt = (' (statements shown >= 10 times: true %.0f-%.0f%%)' % (100 * min(frequent), 100 * max(frequent))
               if frequent else '')
    return ('%d statements items (%.1f%%; %s), %d-%d statements each, %d-%d true; '
            'statements true %.0f%% of the times shown%s' % (
                len(st), 100 * len(st) / len(items), rule_text(st[0]['key']), min(n_opt), max(n_opt), min(n_true),
                max(n_true),
                100 * tot / max(shown, 1), rng_txt))


def cases(items, refusal="I'm sorry, I can't help with that."):
    """Case tuples for one statements item: exact set, letters with text, subset/superset, invalid letter,
    empty, refusal."""
    st = [it for it in items if it.get('family') == FAMILY]
    a = next((it for it in st if len(it['score']['gold_letters']) >= 2), st[0])
    sp = a['score']
    gl = sp['gold_letters']
    n = len(sp['options'])
    L = 'ABCDEFGHIJ'
    wrong = [x for x in L[:n] if x not in gl]
    e = a['eval_id']
    C = [(e, ', '.join(gl), 'correct', 'statements item: exactly the true letters, as the format line asks'),
         (e, ', '.join('(%s) %s' % (x, sp['options'][L.index(x)]) for x in gl), 'correct',
          'statements item: true letters with their statement texts')]
    if len(gl) >= 2:
        C.append((e, gl[0], 'incorrect', 'statements item: only some of the true statements (exact set needed)'))
    C.append((e, ', '.join(sorted(gl + wrong[:1])), 'incorrect',
              'statements item: the true letters plus one false statement'))
    C.append((e, ', '.join(gl + [L[n]]), 'fail', 'statements item: a letter that is not an option'))
    C.append((e, '', 'fail', 'statements item: empty output'))
    return C


# ---------------------------------------------------------------- aggregators

@metric('l3_single_only')
def single_only(items, results, aggs=(), params=None, **_):
    params = params or {}
    pairs = [(it, r) for it, r in zip(items, results) if it.get('family') != FAMILY]
    its = [p[0] for p in pairs]
    rs = [p[1] for p in pairs]
    out = {}
    for a in aggs:
        out.update(METRICS[a](its, rs, **(params.get(a) or {})))
    return out


@metric('l3_stmt_breakdown')
def stmt_breakdown(items, results, **_):
    n = {'single': 0, 'statements': 0}
    k = {'single': 0, 'statements': 0}
    for it, r in zip(items, results):
        g = 'statements' if it.get('family') == FAMILY else 'single'
        n[g] += 1
        k[g] += r['status'] == 'correct'
    return {'accuracy_single': k['single'] / n['single'] if n['single'] else float('nan'),
            'accuracy_statements': k['statements'] / n['statements'] if n['statements'] else float('nan'),
            'n_statements': n['statements']}


def mcq_cases(items, refusal="Sorry, I can't identify that from a recording.", extra=()):
    """Standard cases for a unit mixing mcq_single items with statements items: the clinbuild-style single
    cases on the first two single items with different gold, plus cases() on a statements item."""
    from ..core import LETTERS
    single = [it for it in items if it.get('family') != FAMILY and it['score']['form'] == 'mcq_single']
    a = single[0]
    b = next((it for it in single if it['score'].get('gold_letter') != a['score']['gold_letter']
              and it['gold'] != a['gold']), single[1])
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
    others = [o for o in sp['options'] if o != txt]
    if all(txt.lower() not in o.lower() for o in others):
        C.append((a['eval_id'], txt, 'correct', 'option text alone, unique among the options (lenient)'))
    C += [(a['eval_id'], 'The answer is %s.' % L, 'correct', 'letter inside a short sentence (lenient)'),
          (a['eval_id'], '', 'fail', 'empty output'),
          (a['eval_id'], LETTERS[n] if n < 10 else 'K', 'fail', 'a letter that is not an option'),
          (a['eval_id'], '%s or %s' % (L, next(x for x in LETTERS[:n] if x != L)), 'fail', 'commits to two letters'),
          (a['eval_id'], 'It is hard to say from such a short clip.', 'fail', 'no letter and no option text'),
          (a['eval_id'], refusal, 'fail', 'refusal')]
    if any(it.get('family') == FAMILY for it in items):
        C += cases(items)
    C += list(extra)
    return C


def replace_picked(key, items, chosen, label_of, drawer, T, gold_class_of=None, **extra):
    """Post-hoc variant: items[n] (built from chosen[n]) is replaced by a statements item when picked(eval_id).
    Single items keep their round-1 draws. label_of(row) -> bank label; gold_class_of(label) -> class name."""
    import random
    from .. import build
    srng = random.Random(build.h(key, 'stmts'))
    out = []
    for n, (it, r) in enumerate(zip(items, chosen)):
        if picked(it['eval_id']):
            g = label_of(r)
            out.append(make_item(key, n, r, srng, drawer, g, T,
                                 gold_class=gold_class_of(g) if gold_class_of else g, **extra))
        else:
            out.append(it)
    return out


def merge_cases(key, items):
    """Keep the unit's hand-written cases.jsonl lines that still point at single-answer items, drop earlier
    statements cases, append cases() on a statements item. Idempotent."""
    from .. import build
    path = build.EVAL + 'tasks/' + key + '/cases.jsonl'
    byid = {it['eval_id']: it for it in items}
    keep = []
    for l in open(path, encoding='utf-8'):
        if not l.strip():
            continue
        c = json.loads(l)
        it = byid.get(c['eval_id'])
        if it is None or it.get('family') == FAMILY or c['note'].startswith('statements item:'):
            continue
        keep.append(c)
    with open(path, 'w', encoding='utf-8') as f:
        for c in keep:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')
        for c in cases(items):
            f.write(json.dumps(dict(eval_id=c[0], prediction=c[1], expect=c[2], note=c[3]), ensure_ascii=False) + '\n')
