"""Lane L2 corpus metrics.

der   Diarization error rate over items scored with the `l2_turns` form, computed by meeteval's md-eval-22
      port (NIST md-eval-22.pl): per item one session, reference = gold_turns, hypothesis = the form's parse,
      UEM = [0, duration], overlapping speech scored. DER = (missed + false alarm + speaker confusion) /
      scored reference speech time, summed over all items (corpus DER, as md-eval reports over a file list).
      Returned at the configured collar (default 0.25 s, the md-eval default) as `der`, and at collar 0 as
      `der_collar0`, with the miss / false-alarm / confusion shares of each.
      md-eval skips a session that has no reference or no hypothesis segment; those items are added exactly:
      no hypothesis -> all scored reference time (md-eval of the reference against itself gives it) is missed;
      no reference -> every hypothesised second is a false alarm.
      A very short item whose whole reference speech lies inside the collar (md-eval-22 dies on it with a division
      by zero) contributes no scored speech and only the false-alarm time outside the collar zones (10 ms frames).
      Failures are empty hypotheses. `pyform_agree` = share of items whose per-item frame DER (collar 0.25,
      10 ms grid) is within 0.02 of md-eval's (sanity check of the per-item value shown on the review page).
"""
import contextlib
import io
import logging
from decimal import Decimal

from ..metrics import metric
from ..forms.l2_speaker import frame_der


def _seglst(rows):
    from meeteval.io import SegLST
    return SegLST(rows)


def _union_len(turns):
    by = {}
    for s, a, b in turns:
        by.setdefault(s, []).append((a, b))
    tot = 0.0
    for iv in by.values():
        iv.sort()
        ca, cb = None, None
        for a, b in iv:
            if ca is None or a > cb:
                if ca is not None:
                    tot += cb - ca
                ca, cb = a, b
            else:
                cb = max(cb, b)
        if ca is not None:
            tot += cb - ca
    return tot


def _md_eval(items, hyps, collar):
    from meeteval.der import md_eval_22
    from meeteval.io.uem import UEM, UEMLine
    ref_rows, hyp_rows, uem = [], [], []
    per = {}
    for n, (it, hyp) in enumerate(zip(items, hyps)):
        sid = 'item%05d' % n
        ref = [[str(t[0]), float(t[1]), float(t[2])] for t in it['score']['gold_turns']]
        dur = float(it['score']['duration'])
        uem.append(UEMLine(filename=sid, channel=1, begin_time=0, end_time=dur))
        zero = bool(ref) and frame_der(ref, [], dur, collar)[3] == 0
        if ref and zero:
            # every reference second lies inside the collar: md-eval-22 divides by zero on such a file. Scored speech
            # is 0, so only false alarms outside the no-score zones can count (10 ms frame rule, as md-eval would).
            per[sid] = ('fa_frames', frame_der(ref, hyp, dur, collar)[1] if hyp else 0.0)
        elif ref and hyp:
            ref_rows += [dict(session_id=sid, speaker='r' + s, start_time=a, end_time=b, words='') for s, a, b in ref]
            hyp_rows += [dict(session_id=sid, speaker='h' + s, start_time=a, end_time=b, words='') for s, a, b in hyp]
        elif ref:
            per[sid] = ('miss', ref)
        else:
            per[sid] = ('fa', _union_len(hyp))
    out = {}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        logging.disable(logging.WARNING)
        try:
            if ref_rows:
                out = md_eval_22(_seglst(ref_rows), _seglst(hyp_rows), collar=collar, uem=UEM(uem))
            miss_only = [(sid, v[1]) for sid, v in per.items() if v[0] == 'miss']
            if miss_only:
                rr = [dict(session_id=sid, speaker='r' + s, start_time=a, end_time=b, words='')
                      for sid, ref in miss_only for s, a, b in ref]
                self_ = md_eval_22(_seglst(rr), _seglst(rr), collar=collar, uem=UEM(uem))
            else:
                self_ = {}
        finally:
            logging.disable(logging.NOTSET)
    tot = dict(scored=Decimal(0), miss=Decimal(0), fa=Decimal(0), conf=Decimal(0))
    item_der = {}
    for sid, r in out.items():
        tot['scored'] += r.scored_speaker_time
        tot['miss'] += r.missed_speaker_time
        tot['fa'] += r.falarm_speaker_time
        tot['conf'] += r.speaker_error_time
        item_der[sid] = float(r.error_rate) if r.scored_speaker_time else None
    for sid, v in per.items():
        if v[0] == 'miss':
            st = self_[sid].scored_speaker_time
            tot['scored'] += st
            tot['miss'] += st
            item_der[sid] = 1.0 if st else 0.0
        elif v[0] == 'fa_frames':
            tot['fa'] += Decimal(str(round(v[1], 6)))
            item_der[sid] = None
        else:
            tot['fa'] += Decimal(str(round(v[1], 6)))
            item_der[sid] = 1.0 if v[1] > 0 else 0.0
    return tot, item_der


@metric('der')
def der(items, results, collar=0.25, **_):
    hyps = [(r.get('parsed') or []) if r['status'] != 'fail' else [] for r in results]
    out = {}
    for c, name in ((collar, 'der'), (0.0, 'der_collar0')):
        tot, item_der = _md_eval(items, hyps, c)
        S = float(tot['scored']) or 1.0
        out[name] = float(tot['miss'] + tot['fa'] + tot['conf']) / S
        out[name + '_miss'] = float(tot['miss']) / S
        out[name + '_fa'] = float(tot['fa']) / S
        out[name + '_conf'] = float(tot['conf']) / S
        if c == collar:
            agree = 0
            for n, r in enumerate(results):
                d = item_der.get('item%05d' % n)
                agree += d is None or abs(d - r['value']) <= 0.02
            out['pyform_agree'] = agree / max(len(results), 1)
    out['speaker_count_accuracy'] = sum(1 for r in results if r['status'] != 'fail' and r['n_hyp_spk'] == r['n_ref_spk']) / max(len(results), 1)
    return out


def _seg_tokens(segs, sp, pc=False):
    from .. import core
    from ..forms.l1_speech import _pre
    out = []
    for s, a, b, w in segs:
        if pc:
            toks = core.pc_tokens(_pre(w, sp.get('pre') or []), sp.get('unit', 'word'))
        else:
            toks = core.tokens(core.normalise_text(_pre(w, sp.get('pre') or []), sp.get('norm', 'english')), sp.get('unit', 'word'))
        if toks:
            out.append((s, a, b, ' '.join(toks)))
    return out


def _suffixed(out, suffix):
    return {k + suffix: v for k, v in out.items()} if suffix else out


@metric('tcpwer')
def tcpwer(items, results, collar=5.0, suffix='', **_):
    """suffix (2026-11-25): appended to every key, so the same metric can be listed at two collars (e.g. '_collar5')."""
    return _suffixed(_tcpwer(items, results, collar, pc=False), suffix)


@metric('pc_tcpwer')
def pc_tcpwer(items, results, collar=5.0, suffix='', **_):
    """tcpWER (as `tcpwer`) on case- and punctuation-sensitive tokens (user 2026-11-23, punctuated targets): every
    segment's words become core.pc_tokens(_pre(words), unit) (speaker labels and times are parsed off first, so they
    are never scored), on both sides; same pseudo-word timing and collar. Keys pc_tcpwer (+ _sub/_del/_ins) and
    pc_cpwer_meeteval (time-agnostic, same streams)."""
    out = _tcpwer(items, results, collar, pc=True)
    return _suffixed({'pc_' + k: v for k, v in out.items()}, suffix)


def _tcpwer(items, results, collar, pc):
    """Time-constrained cpWER (meeteval tcpWER, CHiME-7/8 DASR, default collar 5 s) over items scored with
    `l2_ttrans`: per item, reference = gold_segments, hypothesis = the parsed timed lines (words normalised and
    tokenised exactly as the per-item cpWER), word times from meeteval's pseudo-word timing (character-based for the
    reference, character-based points for the hypothesis); a word only matches within its segment's time span +-
    collar. Item counts are summed (combine_error_rates). Failures are empty hypotheses (all words deleted).
    Also returns `cpwer_meeteval` (time-agnostic cpWER from the same token streams)."""
    import contextlib, io as _io
    from meeteval.io import SegLST
    from meeteval.wer import combine_error_rates, cp_word_error_rate
    from meeteval.wer.wer.time_constrained import time_constrained_minimum_permutation_word_error_rate as tcp
    from ._spk_cap import cap_segments
    tc, cp, agree, n_agree, n_capped = [], [], 0, 0, 0
    with contextlib.redirect_stdout(_io.StringIO()), contextlib.redirect_stderr(_io.StringIO()):
        logging.disable(logging.WARNING)
        try:
            for it, r in zip(items, results):
                sp = it['score']
                ref = _seg_tokens([[str(g[0]), float(g[1]), float(g[2]), g[3]] for g in sp['gold_segments']], sp, pc)
                hyp = _seg_tokens(r.get('segments') or [], sp, pc) if r['status'] != 'fail' else []
                hyp, capped = cap_segments(hyp)
                n_capped += capped
                R = SegLST([dict(session_id='x', speaker=s, start_time=a, end_time=b, words=w) for s, a, b, w in ref])
                H = SegLST([dict(session_id='x', speaker=s, start_time=a, end_time=max(a, b), words=w) for s, a, b, w in hyp])
                e = tcp(R, H, collar=collar)
                tc.append(e)
                if sp.get('tcp_collar') is not None and float(sp['tcp_collar']) == float(collar) and bool(sp.get('pc')) == pc:
                    n_agree += 1
                    agree += e.errors == r.get('tcp_errors')
                rs, hs = {}, {}
                for s, a, b, w in ref:
                    rs[s] = (rs.get(s, '') + ' ' + w).strip()
                for s, a, b, w in hyp:
                    hs[s] = (hs.get(s, '') + ' ' + w).strip()
                cp.append(cp_word_error_rate(rs, hs))
        finally:
            logging.disable(logging.NOTSET)
    t, c = combine_error_rates(*tc), combine_error_rates(*cp)
    L = max(t.length, 1)
    return {'tcpwer': float(t.error_rate), 'tcpwer_sub': t.substitutions / L, 'tcpwer_del': t.deletions / L,
            'tcpwer_ins': t.insertions / L, 'cpwer_meeteval': float(c.error_rate), 'tcp_spk_capped': n_capped,
            **({'tcp_pyform_agree': agree / n_agree} if n_agree else {})}


# ---------------------------------------------------------------- long-caption SPICE

from .. import config as _cfg

_SPICE_CACHE = _cfg.SPICE_CACHE   # FSD_SPICE_CACHE (default ~/.cache/fsd_eval/spice)


def _sentences(text):
    import re as _re
    return [s for s in _re.split(r'(?<=[.!?])\s+|\n+', text or '') if s.strip()]


def _ptb_sentences(texts):
    """PTB-tokenise every sentence separately (the COCO tokeniser of the caption aggregator) and re-join the sentences
    with ' . ', so the sentence boundaries that the tokeniser would strip survive for SPICE's own sentence splitter."""
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    d, n = {}, []
    for i, t in enumerate(texts):
        ss = _sentences(t)
        n.append(len(ss))
        for j, s in enumerate(ss):
            d['%d_%d' % (i, j)] = [{'caption': s}]
    tok = PTBTokenizer().tokenize(d) if d else {}
    out = []
    for i, k in enumerate(n):
        parts = [tok['%d_%d' % (i, j)][0] for j in range(k)]
        parts = [p for p in parts if p.strip()]
        out.append(' . '.join(parts) + ' .' if parts else '')
    return out


@metric('caption_long')
def caption_long(items, results, threads=8, heap='8G', **_):
    """The `caption` aggregator's COCO metrics (BLEU-1..4, METEOR, ROUGE-L, CIDEr-D; pycocoevalcap, PTB tokeniser) plus
    SPICE and SPIDEr = (CIDEr-D + SPICE) / 2 for multi-paragraph texts. SPICE is the unchanged SPICE-1.0 jar shipped
    with pycocoevalcap; the only change is its input: each hypothesis and reference is split into sentences (at . ! ?
    and line breaks) before PTB tokenisation and re-joined with ' . ', because the COCO tokeniser removes sentence
    punctuation and a ~300-word description then reaches SPICE's CoreNLP parser as one sentence (out of memory).
    For one-sentence captions this is identical to the standard pipeline. The parse cache is kept in
    FSD_SPICE_CACHE (deterministic; only speeds up re-runs). An empty hypothesis scores SPICE 0."""
    import json as _json, os as _os, subprocess, tempfile
    import numpy as np
    from ..metrics import METRICS, _hyps_refs
    import pycocoevalcap.spice.spice as _S
    out = METRICS['caption'](items, results, spice=False)
    hyps, refs = _hyps_refs(items, results)
    H = _ptb_sentences(hyps)
    flat = [x for rr in refs for x in rr]
    R = _ptb_sentences(flat)
    pos, data = 0, []
    for i, rr in enumerate(refs):
        data.append(dict(image_id=i, test=H[i], refs=R[pos:pos + len(rr)]))
        pos += len(rr)
    jar_dir = _os.path.dirname(_S.__file__)
    _os.makedirs(_SPICE_CACHE, exist_ok=True)
    scores = [0.0] * len(data)
    todo = [d for d in data if d['test'].strip()]
    if todo:
        with tempfile.TemporaryDirectory() as td:
            fin, fout = _os.path.join(td, 'in.json'), _os.path.join(td, 'out.json')
            with open(fin, 'w') as f:
                _json.dump(todo, f)
            subprocess.run(['java', '-Xmx' + heap, '-jar', 'spice-1.0.jar', fin, '-cache', _SPICE_CACHE, '-out', fout,
                            '-subset', '-silent', '-threads', str(int(threads))], cwd=jar_dir, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(fout) as f:
                for r in _json.load(f):
                    v = r['scores']['All']['f']
                    scores[int(r['image_id'])] = float(v) if v == v and v is not None else 0.0
    out['spice'] = float(np.mean(scores)) if scores else 0.0
    out['spider'] = (out['cider_d'] + out['spice']) / 2
    return out
