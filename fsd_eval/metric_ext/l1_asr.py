"""Lane L1 group A (ASR-type transcripts) corpus metrics.

balanced_tagged_f1  (l1_tagged_words) balanced tagged-word F1 (headline of the stressed-speech ASR tasks) + secondaries.

per_kinds           (l1_phones) corpus PER per question kind: plain / +boundary / +stress / +both (see the function).

error_rate_groups   corpus error rate per group (item score field `group`, e.g. a language or language
                    region) plus the unweighted mean over groups. params: name (metric prefix, e.g. 'cer'),
                    prefix_groups (bool, default True: also return '<name>_<group>' per group), pc (bool, default
                    False: read the case- and punctuation-sensitive errors_pc / ref_len_pc instead, e.g. name
                    'pc_cer'). Reads the errors / ref_len counts that text_edit-style forms return.
"""
from collections import defaultdict

from ..metrics import metric


@metric('error_rate_groups')
def error_rate_groups(items, results, name='wer', prefix_groups=True, pc=False, **_):
    E, N = defaultdict(int), defaultdict(int)
    ke, kn = ('errors_pc', 'ref_len_pc') if pc else ('errors', 'ref_len')
    for it, r in zip(items, results):
        g = it['score'].get('group', '?')
        E[g] += r[ke]
        N[g] += r[kn]
    rates = {g: E[g] / max(N[g], 1) for g in N}
    out = {name + '_group_macro': sum(rates.values()) / max(len(rates), 1), 'n_groups': len(rates)}
    if prefix_groups:
        for g, v in sorted(rates.items()):
            out['%s_%s' % (name, g.replace(' ', '_'))] = v
    return out


@metric('tag_f1')
def tag_f1(items, results, name='mark', **_):
    """Micro precision / recall / F1 of word marks (stress, disfluency) from the l1_tagged_words form's tp / fp / fn.
    A failure contributes its missed reference marks as false negatives."""
    tp = sum(r['tp'] for r in results)
    fp = sum(r['fp'] for r in results)
    fn = sum(r['fn'] for r in results)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    return {name + '_f1': f, name + '_precision': p, name + '_recall': rc}


@metric('per_kinds')
def per_kinds(items, results, name='per', **_):
    """Corpus PER per question kind of the l1_phones form (issue 9 of 2026-11-24): plain (no stress, no boundaries),
    boundary ("|" tokens scored), stress (stress digits kept), both; each kind's own total errors over its own
    reference tokens, plus the item count per kind. Kinds absent from the set are left out."""
    from ..forms.l1_asr import phone_kind
    E, N, C = defaultdict(int), defaultdict(int), defaultdict(int)
    for it, r in zip(items, results):
        k = phone_kind(it['score'])
        E[k] += r['errors']
        N[k] += r['ref_len']
        C[k] += 1
    out = {}
    for k in ('plain', 'boundary', 'stress', 'both'):
        if C[k]:
            out['%s_%s' % (name, k)] = E[k] / max(N[k], 1)
            out['n_%s' % k] = C[k]
    return out


@metric('balanced_tagged_f1')
def balanced_tagged_f1(items, results, **_):
    """Balanced tagged-word F1 of the l1_tagged_words form (user spec, issue jrzh1ed12by6vh4vz8wb, 2026-11-25).
    Per item, words are aligned by word-level Levenshtein distance after normalisation (marks ignored); an aligned pair
    is a hit of its class when the words are identical and both sides have the same emphasis status. Per class
    (emphasised / non-emphasised), hits, output words and reference words of that class are summed over the set
    (micro); P = hits / output words, R = hits / reference words, F1 = 2 hits / (output + reference words). Headline
    `balanced_tagged_word_f1` = the unweighted mean of the two class F1s. Secondaries: strict stress F1 / P / R (the
    emphasised class, so a substituted word earns nothing), non-emphasised word F1 / P / R, position-based stress F1 /
    P / R (a marked output word aligned to a marked reference word, whatever the words; = `tag_f1`), tagged WER (a
    marked word is one token '*word', so a right word with a wrong mark is a substitution) and the failure rate.
    Failures are empty predictions: every reference word a deletion and every reference mark missed."""
    def f1(tp, nr, nh):
        return 1.0 if nr + nh == 0 else 2 * tp / (nr + nh)
    T = {k: sum(r[k] for r in results) for k in ('tp_m', 'tp_u', 'n_ref_m', 'n_ref_u', 'n_hyp_m', 'n_hyp_u', 'tp', 'fp', 'fn')}
    fm, fu = f1(T['tp_m'], T['n_ref_m'], T['n_hyp_m']), f1(T['tp_u'], T['n_ref_u'], T['n_hyp_u'])
    ptp, pfp, pfn = T['tp'], T['fp'], T['fn']
    return {'balanced_tagged_word_f1': (fm + fu) / 2,
            'stress_f1': fm, 'stress_precision': T['tp_m'] / max(T['n_hyp_m'], 1), 'stress_recall': T['tp_m'] / max(T['n_ref_m'], 1),
            'nonstress_word_f1': fu, 'nonstress_word_precision': T['tp_u'] / max(T['n_hyp_u'], 1),
            'nonstress_word_recall': T['tp_u'] / max(T['n_ref_u'], 1),
            'position_stress_f1': 2 * ptp / (2 * ptp + pfp + pfn) if ptp + pfp + pfn else 1.0,
            'position_stress_precision': ptp / max(ptp + pfp, 1), 'position_stress_recall': ptp / max(ptp + pfn, 1),
            'tagged_wer': sum(r['tag_errors'] for r in results) / max(sum(r['tag_ref_len'] for r in results), 1),
            'failure_rate': sum(r['status'] == 'fail' for r in results) / max(len(results), 1)}
