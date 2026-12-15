"""Lane L4 builder helper (not a form; the leading underscore keeps it out of the form auto-import).

"Which statements are true" items for single-label identification units (ROUND2.md B.1, user decision 2026-11-19).

- Which items: `is_stmt(key, n)`, i.e. int(md5(eval_id)) % 100 < 15, one item per clip (the statements item replaces
  that clip's single-answer item).
- Bank: [(text, {label: 'T'|'F'|'U'})], the task's own statements bank (label_semantics `_statements`, or a bank
  written from the task's label definitions). A statement that is U for the clip's label is never offered.
- Draw (`Drawer.draw`): 3-6 statements, at least 1 true and at least 1 false (never all true). Greedy calibration per
  statement text: true picks prefer texts whose running P(true | shown) is lowest, false picks those whose rate is
  highest (smoothed with a 0.4 prior), so every text drifts toward the 30-50% band (house rule 12).
- Item: form mcq_multi, options shuffled, gold "(A), (C)" (letters in order), extra item fields kind='statements' and
  stmt_label; single-answer items get kind='single' (metric_ext/l4_stmt.py breaks accuracy down by kind).
"""
import hashlib
import random
from collections import Counter

LETTERS = 'ABCDEFGHIJ'
SHARE = 15

FORMATS = ['Reply with the letters of all true statements, separated by commas.',
           'Answer with the letters of every true statement, separated by commas.',
           'Give the letters of all the true statements, separated by commas.',
           'List the letters of the true statements only, separated by commas.']
SELECT = ['Select all that apply.', 'One or more of them may be true.', 'More than one may be true.', '']


def is_stmt(key, n, share=SHARE):
    eid = '%s__%05d' % (key, n)
    return int(hashlib.md5(eid.encode()).hexdigest(), 16) % 100 < share


def stmt_templates(prefix, leads, asks):
    """templates = lead x ask x select-cue x format line; every ask must name the audio and say 'statements'."""
    out = []
    i = 0
    for l in leads:
        for a in asks:
            for s in SELECT:
                for f in FORMATS:
                    q = l + a + (' ' + s if s else '') + '\n{options}\n' + f
                    out.append(dict(template_id='%s_stmt_%03d' % (prefix, i), kind='statements', question_template=q))
                    i += 1
    return out


class Drawer:
    def __init__(self, bank, target=0.4, n_range=(3, 6), slack=0.08):
        self.slack = slack
        self.bank = [(t, dict(tr)) for t, tr in bank]
        self.target = target
        self.n_range = n_range
        self.shown, self.true = Counter(), Counter()

    def rate(self, t):
        return (self.true[t] + 2 * self.target) / (self.shown[t] + 2)

    def candidates(self, label):
        T = [t for t, tr in self.bank if tr.get(label) == 'T']
        F = [t for t, tr in self.bank if tr.get(label) == 'F']
        return T, F

    def can(self, label):
        T, F = self.candidates(label)
        return len(T) >= 1 and len(F) >= 1 and len(T) + len(F) >= self.n_range[0]

    def draw(self, label, rng):
        """-> (texts in shown order, set of true texts) or None when the bank cannot make an item for this label."""
        T, F = self.candidates(label)
        if not self.can(label):
            return None
        lo = self.n_range[0]
        n = rng.randint(lo, min(self.n_range[1], len(T) + len(F)))
        k = int(round(n * self.target + rng.uniform(-0.6, 0.6)))
        # shrink the true / false side to the texts that still need that truth (running rate below / above target)
        kt = sum(self.rate(t) < self.target + self.slack for t in T)
        kf = sum(self.rate(t) > self.target - self.slack for t in F)
        k = max(1, min(k, n - 1, len(T), max(kt, 1)))
        nf = max(1, min(n - k, len(F), max(kf, 1)))
        while k + nf < lo:
            if nf < len(F):
                nf += 1
            elif k < len(T):
                k += 1
            else:
                return None
        n = k + nf
        jt = {t: rng.random() * 0.12 for t in T + F}
        ts = sorted(T, key=lambda t: self.rate(t) + jt[t])[:k]
        fs = sorted(F, key=lambda t: -self.rate(t) - jt[t])[:n - k]
        for t in ts:
            self.shown[t] += 1
            self.true[t] += 1
        for t in fs:
            self.shown[t] += 1
        opts = ts + fs
        rng.shuffle(opts)
        return opts, set(ts)

    def report(self, min_shown=10):
        """per-text calibration lines for the task notes"""
        rs = [(t, self.true[t], self.shown[t]) for t in self.shown]
        tot_t = sum(x[1] for x in rs)
        tot_s = sum(x[2] for x in rs)
        big = [x for x in rs if x[2] >= min_shown]
        out = 'statements: %d texts shown, overall P(true | shown) %.2f' % (len(rs), tot_t / max(tot_s, 1))
        if big:
            lo = min(x[1] / x[2] for x in big)
            hi = max(x[1] / x[2] for x in big)
            inb = sum(0.3 - 1e-9 <= x[1] / x[2] <= 0.5 + 1e-9 for x in big)
            out += '; texts shown >= %d times: %d, P(true) range %.2f-%.2f, %d inside 0.30-0.50' % (
                min_shown, len(big), lo, hi, inb)
        return out


def make_stmt_item(build, key, n, template, opts, true_set, audio, src_idx, label, **extra):
    """render the template with lettered options; returns the eval item."""
    gl = [LETTERS[i] for i, o in enumerate(opts) if o in true_set]
    q = template['question_template'].replace(
        '{options}', '\n'.join('(%s) %s' % (LETTERS[i], o) for i, o in enumerate(opts)))
    gold = ', '.join('(%s)' % L for L in gl)
    return build.make_item(key, n, q, audio, gold, dict(form='mcq_multi', options=list(opts), gold_letters=gl),
                           template['template_id'], src_idx, kind='statements', stmt_label=label, **extra)


def rng_for(build, key, idx):
    return random.Random(build.h(key, 'stmt', idx))


STMT_METRIC_TEXT = (' About 15% of the items (chosen by md5 of the eval id) are "which statements are true" items about '
                    'the clip\'s label (3-6 statements, at least one true, never all true); they count inside the same '
                    'accuracy as exact-set correct. `l4_stmt_breakdown` reports accuracy on the single-answer and the '
                    'statements items separately, and per-class metrics are computed over the single-answer items only.')
