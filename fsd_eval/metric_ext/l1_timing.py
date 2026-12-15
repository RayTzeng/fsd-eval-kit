"""Lane L1 corpus metrics for time-aligned speech.

word_timing   (form l1_word_timed) word-boundary accuracy: share of reference word boundaries (start and end of
              every reference word) whose word is matched in the output and lies within the tolerance
              (boundary_acc_050 / boundary_acc_100); mean absolute boundary error in ms over matched words; the
              word error rate of the unit sequence. Failures count as all boundaries missed and all words deleted.
utt_timing    (form l1_utt_timed) utterance-boundary precision / recall / F1 at 50 / 100 / 200 ms, from
              mir_eval.util.match_events (maximum one-to-one matching of reference and output starts, and of ends,
              within the window), summed over items; plus corpus WER of the words. `pyform_agree` = share of items
              where the form's greedy count equals mir_eval's matching (should be 1.0).
word_boundary_f1  (form l1_word_timed, issue 7 of 2026-11-24) word-boundary precision / recall / F1 at each tolerance:
              a word hit is an output word matched one-to-one to a reference word (edit-distance alignment of the
              normalised words, as in the form) whose start and end are both within the tolerance; summed over the
              set, P = hits / output words, R = hits / reference words, F1 = 2 hits / (reference + output words).
              Failures add their reference words and no output words. Keys word_boundary_{f1,precision,recall}_050 /
              _100.
utt_tcpwer    (form l1_utt_timed with score.tcp, issue 8 of 2026-11-24) single-speaker tcpWER from meeteval
              (time_constrained_minimum_permutation_word_error_rate, one speaker stream, each reference sentence and
              each output line a segment, words through the unit normaliser, default pseudo-word timing
              character_based / character_based_points, collar = score.tcp); item counts summed
              (combine_error_rates). Keys tcpwer (+ _sub/_del/_ins) and tcp_pyform_agree (share of items whose
              per-item pure-Python count equals meeteval's; should be 1.0). Failures are empty hypotheses.
span_overlap  (form l1_span) AOS = mean IoU of output and reference span, FF1 = mean frame-level F1 (precision =
              overlap / output length, recall = overlap / reference length), and the share with IoU >= 0.5.
              Failures score 0 on all three (NMSQA / DUAL protocol).
"""
from ..metrics import metric


@metric('word_timing')
def word_timing(items, results, **_):
    nb = sum(2 * r['n_ref'] for r in results)
    out = {}
    tols = (items[0]['score'].get('tols') if items else None) or [0.05, 0.1]
    for t, tol in enumerate(tols):
        out['boundary_acc_%03d' % round(tol * 1000)] = sum(r['hits'][t] for r in results) / max(nb, 1)
    nm = sum(r['n_matched'] for r in results)
    out['mean_abs_boundary_err_ms'] = 1000 * sum(r['abs_err'] for r in results) / max(2 * nm, 1)
    out['matched_word_share'] = nm / max(sum(r['n_ref'] for r in results), 1)
    out['wer'] = sum(r['errors'] for r in results) / max(sum(r['ref_len'] for r in results), 1)
    return out


@metric('utt_timing')
def utt_timing(items, results, **_):
    import numpy as np
    from mir_eval.util import match_events
    tols = (items[0]['score'].get('tols') if items else None) or [0.05, 0.1, 0.2]
    hit = [0] * len(tols)
    nr = nh = agree = 0
    for it, r in zip(items, results):
        ref = it['score']['ref']
        hyp = r['parsed'] if r['status'] != 'fail' and r['parsed'] else []
        rs, re_ = np.array([x[0] for x in ref], float), np.array([x[1] for x in ref], float)
        hs, he = np.array([x[0] for x in hyp], float), np.array([x[1] for x in hyp], float)
        nr += 2 * len(ref)
        nh += 2 * len(hyp)
        same = True
        for t, tol in enumerate(tols):
            k = len(match_events(rs, hs, tol + 1e-9)) + len(match_events(re_, he, tol + 1e-9))
            hit[t] += k
            same = same and k == r['hits'][t]
        agree += same
    out = {}
    for t, tol in enumerate(tols):
        p, rc = hit[t] / max(nh, 1), hit[t] / max(nr, 1)
        ms = round(tol * 1000)
        out['boundary_f1_%03d' % ms] = 2 * hit[t] / max(nr + nh, 1)
        out['boundary_precision_%03d' % ms] = p
        out['boundary_recall_%03d' % ms] = rc
    out['wer'] = sum(r['errors'] for r in results) / max(sum(r['ref_len'] for r in results), 1)
    out['pyform_agree'] = agree / max(len(items), 1)
    return out


@metric('span_overlap')
def span_overlap(items, results, **_):
    iou, ff1, ok = [], [], []
    for r in results:
        if r['status'] == 'fail':
            iou.append(0.0), ff1.append(0.0), ok.append(0.0)
            continue
        ov, hl, rl = r['overlap'], r['hyp_len'], r['ref_len']
        p = ov / hl if hl > 0 else 0.0
        rc = ov / rl if rl > 0 else 0.0
        iou.append(r['value'])
        ff1.append(2 * p * rc / (p + rc) if p + rc > 0 else 0.0)
        ok.append(1.0 if r['status'] == 'correct' else 0.0)
    n = max(len(results), 1)
    return {'aos': sum(iou) / n, 'ff1': sum(ff1) / n, 'acc_iou50': sum(ok) / n}


@metric('kind_accuracy')
def kind_accuracy(items, results, **_):
    """Accuracy per question kind (item field `kind`), for tasks that mix several closed question kinds."""
    n, k = {}, {}
    for it, r in zip(items, results):
        c = it.get('kind', '-')
        n[c] = n.get(c, 0) + 1
        k[c] = k.get(c, 0) + (r['status'] == 'correct')
    return {'accuracy_' + c: k[c] / n[c] for c in sorted(n)}


@metric('word_boundary_f1')
def word_boundary_f1(items, results, **_):
    tols = (items[0]['score'].get('tols') if items else None) or [0.05, 0.1]
    nr = sum(r['n_ref'] for r in results)
    nh = sum(r['n_hyp'] for r in results)
    out = {}
    for t, tol in enumerate(tols):
        h = sum(r['word_hits'][t] for r in results)
        ms = '%03d' % round(tol * 1000)
        out['word_boundary_f1_' + ms] = 2 * h / max(nr + nh, 1)
        out['word_boundary_precision_' + ms] = h / max(nh, 1)
        out['word_boundary_recall_' + ms] = h / max(nr, 1)
    return out


@metric('utt_tcpwer')
def utt_tcpwer(items, results, **_):
    import contextlib, io as _io, logging
    from meeteval.io import SegLST
    from meeteval.wer import combine_error_rates
    from meeteval.wer.wer.time_constrained import time_constrained_minimum_permutation_word_error_rate as tcp
    from .. import core
    rates, agree = [], 0
    with contextlib.redirect_stdout(_io.StringIO()), contextlib.redirect_stderr(_io.StringIO()):
        logging.disable(logging.WARNING)
        try:
            for it, r in zip(items, results):
                sp = it['score']
                norm = sp.get('norm', 'english')
                seg = lambda a, b, t: dict(session_id='x', speaker='A', start_time=float(a), end_time=float(b),
                                           words=' '.join(core.tokens(core.normalise_text(t, norm), 'word')))
                R = [seg(a, b, t) for a, b, t in sp['ref']]
                H = [seg(a, max(a, b), t) for a, b, t in (r.get('parsed') or [])] if r['status'] != 'fail' else []
                R, H = [x for x in R if x['words']], [x for x in H if x['words']]
                e = tcp(SegLST(R), SegLST(H), collar=float(sp['tcp']))
                rates.append(e)
                agree += e.errors == r.get('tcp_errors')
        finally:
            logging.disable(logging.NOTSET)
    c = combine_error_rates(*rates)
    L = max(c.length, 1)
    return {'tcpwer': float(c.error_rate), 'tcpwer_sub': c.substitutions / L, 'tcpwer_del': c.deletions / L,
            'tcpwer_ins': c.insertions / L, 'tcp_pyform_agree': agree / max(len(items), 1)}


@metric('utt_aligned_wer')
def utt_aligned_wer(items, results, **_):
    """Utterance-aligned WER (form l1_utt_timed with score.uawer; issue s6y23qw20otq06auegdp, 2026-11-25): per item,
    reference sentences are matched one-to-one, in time order, to output lines whose start and end are each within
    the tolerance (0.2 s); matched pairs are scored by word edit distance, an unmatched reference sentence counts all
    its words as deletions and an unmatched output line all its words as insertions (minimum total). Corpus rate =
    summed errors / summed reference words; keys utt_aligned_wer (+ _sub/_del/_ins) and utt_match_recall / _precision
    (matched sentences / reference sentences, / output lines). Failures: every reference word deleted."""
    L = max(sum(r['ua_ref_len'] for r in results), 1)
    k = sum(r['ua_matched'] for r in results)
    return {'utt_aligned_wer': sum(r['ua_errors'] for r in results) / L,
            'utt_aligned_wer_sub': sum(r['ua_sub'] for r in results) / L,
            'utt_aligned_wer_del': sum(r['ua_del'] for r in results) / L,
            'utt_aligned_wer_ins': sum(r['ua_ins'] for r in results) / L,
            'utt_match_recall': k / max(sum(r['n_ref_utt'] for r in results), 1),
            'utt_match_precision': k / max(sum(r['n_hyp_utt'] for r in results), 1)}
