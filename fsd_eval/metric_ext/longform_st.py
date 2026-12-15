"""Long-form speech translation scored after re-segmentation (issues 2026-11-24, item 2).

longform_st(batch_size=16, tokenize_by_group={'zh': 'zh'}, default_tokenize='13a')
  Each item is a 15-60 s excerpt whose reference is several sentence segments (score.ref_segments, with the English
  source segments in score.src_segments and the target language in score.tgt). The model translates the excerpt as one
  block, so its output is first re-segmented onto the reference sentences with mweralign 1.4.1 (Matt Post's
  re-implementation of mwerSegmenter, Matusov et al. 2005: the minimum-WER segmentation used for IWSLT long-form /
  unsegmented ST). Tokenisation for the alignment follows the mweralign CLI with '-m none' (whitespace words) for German
  and Spanish and '-m cj -l zh' (Han characters) for Chinese, so nothing is downloaded. An empty output (or a failure)
  gives empty segments.
  Then, per target language, over all re-segmented sentences of the set:
    comet22_<tgt>  COMET-22 system score (mean segment score; metric_ext/comet.py, pinned wmt22-comet-da checkpoint)
    bleu_<tgt>, chrf_<tgt>  sacrebleu corpus BLEU (13a; zh tokeniser for Chinese) and chrF on the sentences
    n_seg_<tgt>  number of reference sentences
  and the equal-weight means over the languages present: comet22 (headline), bleu_macro, chrf_macro.
  With FSD_EVAL_SKIP_MODEL_METRICS=1 the COMET values are NaN (comet22_status says why); BLEU / chrF are still computed.
"""
import os
import sys
from collections import OrderedDict

from ..metrics import metric
from .comet import COMET_BATCH, comet_segment_scores, system_score


class _quiet_stdout:
    """mweralign's C++ core prints two log lines per call to fd 1/2; silence them during the alignment
    (Python exceptions still propagate)."""

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.fds = [os.dup(1), os.dup(2)]
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1)
        os.dup2(self.null, 2)

    def __exit__(self, *a):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.fds[0], 1)
        os.dup2(self.fds[1], 2)
        for f in self.fds + [self.null]:
            os.close(f)


def _mweralign():
    """Import mweralign without its side effect: its module calls logging.basicConfig(level=INFO) on the root logger,
    which would make every library's INFO messages print. Undo that after the import."""
    import logging
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    from mweralign import align_texts
    for hd in list(root.handlers):
        if hd not in handlers:
            root.removeHandler(hd)
    root.setLevel(level)
    logging.getLogger('mweralign').setLevel(logging.WARNING)
    return align_texts


def resegment(hyp, refs, tgt):
    """Split one hypothesis block into len(refs) segments (mwerSegmenter method). -> list of strings."""
    align_texts = _mweralign()
    if not (hyp or '').split():
        return [''] * len(refs)
    if tgt in ('zh', 'ja'):
        from mweralign.segmenter import CJSegmenter
        seg = CJSegmenter()
        ref_str = '\n'.join(' '.join(seg.encode(r.strip())) for r in refs)
        hyp_str = ' '.join(seg.encode(hyp.strip()))
        out = align_texts(ref_str, hyp_str, is_tokenized=False, forbid_midword_boundary=False)
        lines = [seg.decode(l) for l in out.split('\n')]
    else:
        ref_str = '\n'.join(r.strip() for r in refs)
        out = align_texts(ref_str, ' '.join(hyp.split()), is_tokenized=False, forbid_midword_boundary=False)
        lines = out.split('\n')
    lines = [l.strip() for l in lines]
    if len(lines) < len(refs):
        lines += [''] * (len(refs) - len(lines))
    elif len(lines) > len(refs):  # never seen; keep every word by joining the overflow into the last segment
        lines = lines[:len(refs) - 1] + [' '.join(lines[len(refs) - 1:]).strip()]
    return lines


@metric('longform_st')
def longform_st(items, results, batch_size=COMET_BATCH, tokenize_by_group=None, default_tokenize='13a', **_):
    import sacrebleu
    tok = dict({'zh': 'zh'} if tokenize_by_group is None else tokenize_by_group)
    groups = OrderedDict()
    with _quiet_stdout():
        for it, r in zip(items, results):
            sp = it['score']
            hyp = (r.get('parsed') or '') if r['status'] != 'fail' else ''
            segs = resegment(hyp, sp['ref_segments'], sp['tgt'])
            g = groups.setdefault(sp['tgt'], dict(src=[], mt=[], ref=[]))
            g['src'] += sp['src_segments']
            g['mt'] += segs
            g['ref'] += sp['ref_segments']
    out = {}
    triples, owner = [], []
    for g in sorted(groups):
        d = groups[g]
        out['bleu_' + g] = sacrebleu.corpus_bleu(d['mt'], [d['ref']], tokenize=tok.get(g, default_tokenize)).score
        out['chrf_' + g] = sacrebleu.corpus_chrf(d['mt'], [d['ref']]).score
        out['n_seg_' + g] = len(d['ref'])
        triples += [dict(src=s, mt=m, ref=f) for s, m, f in zip(d['src'], d['mt'], d['ref'])]
        owner += [g] * len(d['ref'])
    n = max(len(groups), 1)
    out['bleu_macro'] = sum(out['bleu_' + g] for g in groups) / n
    out['chrf_macro'] = sum(out['chrf_' + g] for g in groups) / n
    scores, status = comet_segment_scores(triples, batch_size)
    if scores is None:
        for g in groups:
            out['comet22_' + g] = float('nan')
        out['comet22'] = float('nan')
    else:
        for g in groups:
            out['comet22_' + g] = system_score([s for s, o in zip(scores, owner) if o == g])
        out['comet22'] = sum(out['comet22_' + g] for g in groups) / n
    out['comet22_status'] = status
    return out
