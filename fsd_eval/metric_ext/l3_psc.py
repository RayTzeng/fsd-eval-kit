"""L3 (PSC group) metrics.

`group_accuracy(field='family')`: accuracy within each value of item[field] (e.g. the probe family of a
mixed-form comparison task), reported as acc_<value>, plus `group_macro_accuracy` = unweighted mean over
the groups. Failures count as wrong. A breakdown of the headline accuracy, not a different metric.
"""
from collections import Counter

from ..metrics import metric


@metric('group_accuracy')
def group_accuracy(items, results, field='family', **_):
    n, k = Counter(), Counter()
    for it, r in zip(items, results):
        g = str(it.get(field))
        n[g] += 1
        k[g] += r['status'] == 'correct'
    out = {'acc_%s' % g: k[g] / n[g] for g in sorted(n)}
    out['group_macro_accuracy'] = sum(k[g] / n[g] for g in n) / max(len(n), 1)
    return out


@metric('word_values')
def word_values(items, results, **_):
    """Word-level value lists (form l3_word_values): word_accuracy = words within tolerance / all gold words
    (micro over the set; a failed item contributes all its words as misses); item_accuracy = mean per-item
    hit share; mae = mean absolute error over paired words of parsed items (unit of the task: s, dB or
    semitones); coverage = share of gold words that received a value (parsed items)."""
    ok = n = paired = 0
    err = 0.0
    per = []
    for it, r in zip(items, results):
        nw = r.get('n_words', len(it['score']['gold_values']))
        k = r.get('n_ok', 0) or 0
        ok += k
        n += nw
        per.append(k / nw if nw else 0.0)
        if r['status'] != 'fail':
            paired += r.get('n_paired', 0) or 0
            err += r.get('abs_err', 0.0) or 0.0
    return {'word_accuracy': ok / max(n, 1), 'item_accuracy': sum(per) / max(len(per), 1),
            'mae': err / paired if paired else float('nan'), 'coverage': paired / max(n, 1)}


@metric('tag_scores')
def tag_scores(items, results, **_):
    """Delivery tags of l3_tagged_asr items: micro precision / recall / F1 over the bag of tags per item (failures:
    every gold tag missed), tag-inclusive WER (each tag one token at its position, corpus rate), and the share of
    items whose tag sequence equals the gold sequence."""
    tp = sum(r.get('tag_tp', 0) for r in results)
    fp = sum(r.get('tag_fp', 0) for r in results)
    fn = sum(r.get('tag_fn', 0) for r in results)
    te = sum(r.get('tw_errors', 0) for r in results)
    tn = sum(r.get('tw_ref_len', 0) for r in results)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {'tag_precision': p, 'tag_recall': rc, 'tag_f1': 2 * p * rc / (p + rc) if p + rc else 0.0,
            'tag_inclusive_wer': te / max(tn, 1),
            'tag_sequence_accuracy': sum(bool(r.get('tag_seq_ok')) for r in results) / max(len(results), 1)}


@metric('cond_scores')
def cond_scores(items, results, **_):
    """l3_cond_asr items: decision accuracy on 'cond' items (none vs transcribe right; failures wrong) and label
    accuracy on 'label' items (failures wrong)."""
    d = [bool(r.get('decision_ok')) for it, r in zip(items, results) if it['score'].get('mode') == 'cond']
    lab = [bool(r.get('label_ok')) for it, r in zip(items, results) if it['score'].get('mode') == 'label']
    out = {}
    if d:
        out['decision_accuracy'] = sum(d) / len(d)
    if lab:
        out['label_accuracy'] = sum(lab) / len(lab)
    return out


def family_cases(items, field='family', refusal="I'm sorry, I can't analyse this recording."):
    """Builder helper (round 2): cases generated from the items, so a rebuild that shifts eval_ids keeps them valid.
    Per value of item[field]: mcq_single = gold letter / gold option text alone (only when it parses to the gold) /
    another option with its text; mcq_multi = exact gold letters / gold letters plus one wrong option; yesno = right
    and wrong verdict. Fails on the first single-answer item: empty, out-of-range letter, refusal, no letter, two
    letters; plus 'Maybe.' on a yes/no item. Every case is checked against core before it is returned."""
    from ..core import LETTERS, score_item
    C, seen = [], set()
    for it in items:
        f = str(it.get(field))
        if f in seen:
            continue
        seen.add(f)
        sp, e = it['score'], it['eval_id']
        if sp['form'] == 'mcq_single':
            L = sp['gold_letter']
            n = len(sp['options'])
            txt = sp['options'][LETTERS.index(L)]
            wL = next(x for x in LETTERS[:n] if x != L)
            C.append((e, L, 'correct', '%s probe: the gold letter alone, as asked' % f))
            if score_item(it, txt)['status'] == 'correct':
                C.append((e, txt, 'correct', '%s probe: the gold option text alone' % f))
            C.append((e, '(%s) %s' % (wL, sp['options'][LETTERS.index(wL)]), 'incorrect',
                      '%s probe: another option with its text' % f))
        elif sp['form'] == 'mcq_multi':
            gl = sp['gold_letters']
            n = len(sp['options'])
            C.append((e, ', '.join(gl), 'correct', '%s select-all: exactly the gold letters' % f))
            wrong = [x for x in LETTERS[:n] if x not in gl]
            if wrong:
                C.append((e, ', '.join(sorted(gl + wrong[:1])), 'incorrect',
                          '%s select-all: the gold letters plus one wrong option (exact set fails)' % f))
            if len(gl) >= 2:
                C.append((e, gl[0], 'incorrect', '%s select-all: only one of the gold letters' % f))
        elif sp['form'] == 'yesno':
            y = sp['gold_yesno']
            C.append((e, 'Yes.' if y == 'yes' else 'No.', 'correct', '%s yes/no probe: the right verdict' % f))
            C.append((e, 'no' if y == 'yes' else 'yes', 'incorrect', '%s yes/no probe: the wrong verdict' % f))
            C.append((e, 'Maybe.', 'fail', '%s yes/no probe with no verdict' % f))
    a = next(it for it in items if it['score']['form'] == 'mcq_single')
    n = len(a['score']['options'])
    e = a['eval_id']
    C += [(e, '', 'fail', 'empty output'),
          (e, LETTERS[n] if n < 10 else 'K', 'fail', 'a letter that is not an option'),
          (e, refusal, 'fail', 'refusal'),
          (e, 'It is hard to say from this audio.', 'fail', 'no letter and no option text'),
          (e, 'A or B', 'fail', 'commits to two letters on a single-answer item')]
    by = {it['eval_id']: it for it in items}
    for c in C:
        st = score_item(by[c[0]], c[1])['status']
        assert st == c[2], (c, st)
    return C


@metric('delivery_balanced')
def delivery_balanced(items, results, word='pc_wer', **_):
    """Balanced delivery-tagged ASR score (issue p42d6b6y5skvwgrt2ve2, 2026-11-25), higher is better: the unweighted mean
    of (a) positioned tag F1 = 2 tp / (output tags + reference tags) summed over the set, where a tag is right only when
    the output has the same tag at the same place (form l3_tagged_asr, positioned_tag_counts), and (b) word accuracy =
    max(0, 1 - corpus PC-WER) (word='pc_wer'; 'wer' uses the normalised WER). Both parts are reported
    (positioned_tag_f1 / _precision / _recall, word_accuracy). Failures are empty outputs: no tags, every word deleted."""
    tp = sum(r['ptag_tp'] for r in results)
    nh = sum(r['ptag_n_hyp'] for r in results)
    nr = sum(r['ptag_n_ref'] for r in results)
    f1 = 2 * tp / (nh + nr) if nh + nr else 1.0
    if word == 'pc_wer':
        rate = sum(r.get('errors_pc', 0) for r in results) / max(sum(r.get('ref_len_pc', 0) for r in results), 1)
    else:
        rate = sum(r['errors'] for r in results) / max(sum(r['ref_len'] for r in results), 1)
    acc = max(0.0, 1.0 - rate)
    return {'delivery_balanced_score': (f1 + acc) / 2, 'positioned_tag_f1': f1, 'positioned_tag_precision': tp / max(nh, 1),
            'positioned_tag_recall': tp / max(nr, 1), 'word_accuracy': acc}
