"""L1 round 2: the "which statements are true" share on single-label identification units (ROUND2.md B.1).

Builder side (items use the core `mcq_multi` form, exact set = correct; no form of its own, so no JS twin):

    from fsd_eval.metric_ext import l1_stmts as ST
    D = ST.Drawer(ST.bank_from_semantics(path), gold_labels_of_chosen_rows)     # or Drawer.from_patterns(...)
    T_st = ST.templates('lid', LEADS_ST, ASKS_ST)
    for n, row in enumerate(chosen):
        single = <build the single-answer item as before, consuming the main rng as before>
        if ST.picked(KEY, n) and D.can(label):
            item = ST.make_item(KEY, n, row, st_rng, D, label, T_st)   # replaces the single item of this clip
        ...

- Which items: int(md5(eval_id)) % 100 < 15 (about 15%); one item per clip, the statements item replaces that clip's
  single-answer item. The single item is still drawn (and dropped), so the other clips' items do not move.
- Items: 3-6 statements, 1-4 true and at least one false (qa-common statements.draw), every statement T or F for
  the clip's gold label (U statements are never offered for that label).
- Calibration: qa-common statements.calibrate fits per-text weights on the gold labels of the selected clips, so
  each text is true about 40% of the times it is shown (house rule 12: 30-50%). Each item then keeps the best of 12
  calibrated draws for the running per-statement true share, because ~150 items drift from the expectation.

Aggregators:
- `l1_stmt_breakdown`: accuracy on single-answer items and on statements items (exact set), the statements items'
  mean per-item F1, and the counts. A breakdown of the headline accuracy.
- `l1_single_only(aggs=[...])`: per-class aggregators (macro_f1, balanced_accuracy...) over the single-answer
  items only, keys suffixed `_single` (a statements item has no single predicted class).
"""
import hashlib
import json
import os
import sys
from collections import Counter

from ..metrics import METRICS, metric

QA_COMMON = os.environ.get('FSD_QA_COMMON') or os.path.expanduser('~/.claude/skills/qa-common')   # builders only (statements.py)
SHARE = 15
N_OPTIONS = (3, 6)
K_WEIGHTS = {1: 0.3, 2: 0.4, 3: 0.25, 4: 0.05}
TARGET = 0.4
TRIES = 12          # balanced draw: best of 12 calibrated draws
PSEUDO = 3.0        # pseudo-count (at the target share) for the running balance
KIND = 'statements'
LETTERS = 'ABCDEFGHIJ'

FMT_STMT = ['Reply with the letters of all true statements, separated by commas.',
            'Give the letters of every true statement, separated by commas.',
            'List the letters of all the statements that are true, separated by commas.',
            'Answer with the letters of the true statements only, comma-separated.']


def _S():
    if QA_COMMON not in sys.path:
        sys.path.insert(0, QA_COMMON)
    import statements
    return statements


def picked(key, n, share=SHARE):
    eid = '%s__%05d' % (key, n)
    return int(hashlib.md5(eid.encode()).hexdigest(), 16) % 100 < share


def bank_from_semantics(path, key='_statements', labels=None):
    """[(text, {label: T|F|U})] from a label_semantics.json bank."""
    out = []
    for s in json.load(open(path))[key]:
        tr = dict(s['truth'])
        if labels is not None:
            tr = {l: tr.get(l, 'U') for l in labels}
        out.append((s['text'], tr))
    return out


class Drawer:
    """Calibrated statement draws. `bank` = [(text, {label: T|F|U})]; `gold_labels` = the gold label of every
    selected clip (the calibration distribution)."""

    def __init__(self, bank, gold_labels, n_options=N_OPTIONS, k_weights=K_WEIGHTS, target=TARGET, seed=0):
        S = self.S = _S()
        self.target = target
        self.bank = S.Bank(bank)
        if self.bank.duplicates:
            raise SystemExit('duplicate statements: %s' % self.bank.duplicates[:3])
        self.n_options, self.k_weights = tuple(n_options), dict(k_weights)
        counts = Counter(gold_labels)
        self.w, self.findings = S.calibrate(S.bank_patterns(self.bank, counts), self.n_options, self.k_weights,
                                            target=target, seed=seed)
        self._pools = self.bank.pools

    @classmethod
    def from_patterns(cls, patterns, n_options=N_OPTIONS, k_weights=K_WEIGHTS, target=TARGET, seed=0):
        """Per-clip pools instead of a label bank: patterns = {pool_key: (true texts, false texts, weight)}."""
        self = cls.__new__(cls)
        S = self.S = _S()
        self.target = target
        self.n_options, self.k_weights = tuple(n_options), dict(k_weights)
        self.w, self.findings = S.calibrate([tuple(v) for v in patterns.values()], self.n_options, self.k_weights,
                                            target=target, seed=seed)
        self._pools = lambda k: (list(patterns[k][0]), list(patterns[k][1]))
        return self

    def pools(self, label):
        tr, fa = self._pools(label)
        return ([t for t in tr if self.w.wt(t) > 0], [t for t in fa if self.w.wf(t) > 0])

    def can(self, label):
        tr, fa = self.pools(label)
        return self.S.can_fill(len(tr), len(fa), self.n_options, self.k_weights)

    def draw(self, rng, label, tries=TRIES):
        """`tries` calibrated draws; keep the one that moves the running per-statement true share (over the items
        built so far) closest to the target. Small eval sets drift from the calibrated expectation otherwise."""
        if not hasattr(self, 'shown'):
            self.shown, self.true = Counter(), Counter()
        tr, fa = self._pools(label)
        best = None
        for _ in range(tries):
            d = self.S.draw(rng, tr, fa, self.w, self.n_options, self.k_weights)
            if d is None:
                raise ValueError('cannot draw statements for %r' % (label,))
            gs = set(d['gold_options'])
            cost = 0.0
            for o in d['options']:
                s, t = self.shown[o] + PSEUDO, self.true[o] + PSEUDO * self.target
                cost += ((t + (o in gs)) / (s + 1) - self.target) ** 2 - (t / s - self.target) ** 2
            cost /= len(d['options'])      # per statement, so the draw size is not biased
            if best is None or cost < best[0] - 1e-12:
                best = (cost, d)
        d = best[1]
        for o in d['options']:
            self.shown[o] += 1
            self.true[o] += o in d['gold_options']
        return d['options'], d['gold_options']


def templates(prefix, leads, asks, formats=FMT_STMT):
    """lead + ask + options + format line. `asks` name the subject of the statements (e.g. 'Which of these
    statements about the language spoken in this recording are true?')."""
    import itertools
    return [dict(template_id='%s_stmts_%03d' % (prefix, i), question_template=l + a + '\n{options}\n' + f, kind=KIND)
            for i, (l, a, f) in enumerate(itertools.product(leads, asks, formats))]


def mcq_multi(texts, gold_texts, **extra):
    gl = sorted(LETTERS[texts.index(g)] for g in gold_texts)
    sp = dict(form='mcq_multi', options=list(texts), gold_letters=gl)
    sp.update(extra)
    return ', '.join('(%s) %s' % (L, texts[LETTERS.index(L)]) for L in gl), sp


def make_item(key, n, row, rng, drawer, label, T, **extra):
    from .. import build
    opts, golds = drawer.draw(rng, label)
    t = T[rng.randrange(len(T))]
    gold, sp = mcq_multi(opts, golds)
    q = t['question_template'].replace('{options}', '\n'.join('(%s) %s' % (LETTERS[i], o) for i, o in enumerate(opts)))
    return build.make_item(key, n, q, build.audio_of(row), gold, sp, t['template_id'], row['_idx'], kind=KIND, **extra)


def realised_rates(items):
    """{statement text: (times shown, share true)} over the statements items."""
    shown, true = Counter(), Counter()
    for it in items:
        if it.get('kind') != KIND:
            continue
        sp = it['score']
        for i, o in enumerate(sp['options']):
            shown[o] += 1
            true[o] += LETTERS[i] in sp['gold_letters']
    return {o: (shown[o], true[o] / shown[o]) for o in shown}


def summary(items):
    """One line for notes: count, share, option range, realised true share."""
    st = [it for it in items if it.get('kind') == KIND]
    if not st:
        return 'no statements items'
    n_opt = [len(it['score']['options']) for it in st]
    n_true = [len(it['score']['gold_letters']) for it in st]
    rates = realised_rates(items)
    shown = sum(v[0] for v in rates.values())
    tot = sum(v[0] * v[1] for v in rates.values())
    freq = [v[1] for v in rates.values() if v[0] >= 10]
    extra = (' (statements shown >= 10 times: true %.0f-%.0f%% of the time)' % (100 * min(freq), 100 * max(freq))
             if freq else '')
    return ('%d "which statements are true" items (%.1f%%; md5(eval_id) %% 100 < %d, one per clip, replacing that '
            'clip\'s single-answer item), %d-%d statements each, %d-%d true; %d distinct statements, true %.0f%% of '
            'the times shown overall%s' % (len(st), 100 * len(st) / len(items), SHARE, min(n_opt), max(n_opt),
                                           min(n_true), max(n_true), len(rates), 100 * tot / max(shown, 1), extra))


def cases(items):
    """Case dicts for one statements item: exact set, letters with text, subset, superset, invalid letter, empty."""
    st = [it for it in items if it.get('kind') == KIND]
    a = next((it for it in st if len(it['score']['gold_letters']) >= 2), st[0])
    sp = a['score']
    gl = sp['gold_letters']
    n = len(sp['options'])
    wrong = [x for x in LETTERS[:n] if x not in gl]
    e = a['eval_id']
    C = [(e, ', '.join(gl), 'correct', 'statements item: exactly the true letters, as the format line asks'),
         (e, '\n'.join('(%s) %s' % (x, sp['options'][LETTERS.index(x)]) for x in gl), 'correct',
          'statements item: the true letters with their statement texts, one per line')]
    if len(gl) >= 2:
        C.append((e, gl[0], 'incorrect', 'statements item: only some of the true statements (the exact set is needed)'))
    C.append((e, ', '.join(sorted(gl + wrong[:1])), 'incorrect',
              'statements item: the true letters plus one false statement'))
    C.append((e, ', '.join(gl + [LETTERS[n]]), 'fail', 'statements item: a letter that is not an option'))
    C.append((e, '', 'fail', 'statements item: empty output'))
    return [dict(eval_id=e_, prediction=p, expect=x, note=nt) for e_, p, x, nt in C]


# ---------------------------------------------------------------- aggregators

def _split(items, results):
    s = [(it, r) for it, r in zip(items, results) if it.get('kind') != KIND]
    m = [(it, r) for it, r in zip(items, results) if it.get('kind') == KIND]
    return s, m


@metric('l1_stmt_breakdown')
def stmt_breakdown(items, results, **_):
    s, m = _split(items, results)
    return {'accuracy_single': sum(r['status'] == 'correct' for _, r in s) / max(len(s), 1),
            'accuracy_statements': sum(r['status'] == 'correct' for _, r in m) / max(len(m), 1),
            'statements_example_f1': sum((r.get('value') or 0.0) if r['status'] != 'fail' else 0.0
                                         for _, r in m) / max(len(m), 1),
            'n_single': len(s), 'n_statements': len(m)}


@metric('l1_single_only')
def single_only(items, results, aggs=('macro_f1',), **_):
    s, _m = _split(items, results)
    its, rs = [p[0] for p in s], [p[1] for p in s]
    out = {}
    for a in aggs:
        for k, v in METRICS[a](its, rs).items():
            out[k + '_single'] = v
    return out
