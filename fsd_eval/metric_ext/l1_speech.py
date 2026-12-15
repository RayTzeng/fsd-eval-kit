"""Lane L1 (speech content) corpus metrics.

cpwer      concatenated minimum-permutation WER (CHiME-6 / meeteval) over items scored with the
           `l1_spk_transcript` form. Per item, the reference and hypothesis are the per-speaker
           normalised token streams (the form's parse); meeteval's cp_word_error_rate pairs speakers and
           the item error counts are summed over the set (meeteval combine_error_rates). Failures are empty
           hypotheses. Also returns the missed / false-alarm speaker rates and the share of
           items with the right speaker count. `pyform_agree` = share of items where the per-item pure-Python
           cpWER count equals meeteval's (should be 1.0).
pc_cpwer   (user 2026-11-23, punctuated targets) the same meeteval cpWER on case- and punctuation-sensitive token
           streams: per speaker core.pc_tokens(_pre(text)) (labels removed, so their colon is not scored), joined by
           spaces; hypothesis streams = the form's parsed_pc (items scored with pc=True). For l2_ttrans items the gold
           streams come from score.gold_segments. Returns pc_cpwer (+ _sub/_del/_ins) and pc_pyform_agree (share of
           items whose per-item PC count equals meeteval's; should be 1.0). params: name (key, default 'pc_cpwer').
sa_presence  share of voice samples (l1_sa_transcript) whose presence the output gets right.
wer_pc     corpus case- and punctuation-sensitive WER (LibriSpeech-PC style) from the `l1_asr_pc` form.
"""
import contextlib
import io
import logging

from ..metrics import metric


def _quiet():
    logging.getLogger('meeteval').setLevel(logging.ERROR)
    return contextlib.redirect_stdout(io.StringIO())


@metric('cpwer')
def cpwer(items, results, **_):
    from meeteval.wer import cp_word_error_rate, combine_error_rates
    from ..forms.l1_speech import speaker_streams
    from ._spk_cap import cap_dict
    cps, agree, nspk_ok, n_ref_spk, n_capped = [], 0, 0, 0, 0
    with _quiet():
        for it, r in zip(items, results):
            sp = it['score']
            ref = {k: ' '.join(v) for k, v in speaker_streams(it['gold'], sp).items() if v}
            hyp = {k: v for k, v in (r.get('parsed') or {}).items() if v} if r['status'] != 'fail' else {}
            n_hyp_spk = len(hyp)
            hyp, capped = cap_dict(hyp)
            n_capped += capped
            c = cp_word_error_rate(ref, hyp, reference_sort=False, hypothesis_sort=False)
            cps.append(c)
            n_ref_spk += len(ref)
            agree += c.errors == r['errors']
            nspk_ok += n_hyp_spk == len(ref)
        c = combine_error_rates(*cps)
    return {'cpwer': float(c.error_rate), 'cpwer_sub': c.substitutions / max(c.length, 1),
            'cpwer_del': c.deletions / max(c.length, 1), 'cpwer_ins': c.insertions / max(c.length, 1),
            'missed_speaker_rate': c.missed_speaker / max(n_ref_spk, 1),
            'falarm_speaker_per_item': c.falarm_speaker / max(len(items), 1),
            'speaker_count_accuracy': nspk_ok / max(len(items), 1), 'pyform_agree': agree / max(len(items), 1),
            'cpwer_spk_capped': n_capped}


@metric('pc_cpwer')
def pc_cpwer(items, results, name='pc_cpwer', **_):
    from meeteval.wer import cp_word_error_rate, combine_error_rates
    from ..forms.l1_speech import pc_speaker_streams
    from ._spk_cap import cap_dict
    from ..forms.l2_speaker import _ttrans_text
    cps, agree = [], 0
    with _quiet():
        for it, r in zip(items, results):
            sp = it['score']
            gold = it['gold']
            if sp['form'] == 'l2_ttrans':
                gold = _ttrans_text([[str(g[0]), g[1], g[2], g[3]] for g in sp['gold_segments']])
            ref = {k: ' '.join(v) for k, v in pc_speaker_streams(gold, sp).items() if v}
            hyp = {k: v for k, v in (r.get('parsed_pc') or {}).items() if v} if r['status'] != 'fail' else {}
            hyp = cap_dict(hyp)[0]
            c = cp_word_error_rate(ref, hyp, reference_sort=False, hypothesis_sort=False)
            cps.append(c)
            agree += c.errors == r.get('errors_pc')
        c = combine_error_rates(*cps)
    L = max(c.length, 1)
    return {name: float(c.error_rate), name + '_sub': c.substitutions / L, name + '_del': c.deletions / L,
            name + '_ins': c.insertions / L, 'pc_pyform_agree': agree / max(len(items), 1)}


@metric('wer_pc')
def wer_pc(items, results, **_):
    E = sum(r['errors_pc'] for r in results)
    N = sum(r['ref_len_pc'] for r in results)
    return {'wer_pc': E / max(N, 1)}


@metric('sa_presence')
def sa_presence(items, results, **_):
    """l1_sa_transcript diagnostic: share of voice samples whose speaking / not-speaking status the output gets right
    (a failure counts as both streams empty)."""
    ok = sum(r.get('presence_ok', 0) for r in results)
    n = sum(r.get('n_samples', 2) for r in results)
    return {'presence_accuracy': ok / max(n, 1)}
