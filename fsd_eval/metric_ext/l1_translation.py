"""Lane L1 speech-translation corpus metrics.

bleu_chrf_grouped   sacrebleu corpus BLEU and chrF computed separately for each target language
                    (item['score']['tgt'], e.g. 'de', 'es', 'zh'), each with its own tokeniser
                    (params tokenize_by_group, default '13a'; 'zh' for Chinese), then averaged with equal
                    weight over the target languages present ('bleu_macro', 'chrf_macro'). Per-language
                    scores are returned as bleu_<tgt> / chrf_<tgt>. This is how multi-pair speech translation
                    sets (MuST-C, multilingual ST papers) report one number: per-direction BLEU, averaged.
                    Failures are empty hypotheses.
"""
from collections import OrderedDict

from ..metrics import metric


@metric('bleu_chrf_grouped')
def bleu_chrf_grouped(items, results, tokenize_by_group=None, default_tokenize='13a', **_):
    import sacrebleu
    tok = dict(tokenize_by_group or {})
    groups = OrderedDict()
    for it, r in zip(items, results):
        g = it['score']['tgt']
        groups.setdefault(g, ([], []))
        groups[g][0].append(r['parsed'] or '')
        groups[g][1].append(it['gold'])
    out = {}
    for g in sorted(groups):
        hyps, refs = groups[g]
        out['bleu_' + g] = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok.get(g, default_tokenize)).score
        out['chrf_' + g] = sacrebleu.corpus_chrf(hyps, [refs]).score
        out['n_' + g] = len(hyps)
    n = max(len(groups), 1)
    out['bleu_macro'] = sum(out['bleu_' + g] for g in groups) / n
    out['chrf_macro'] = sum(out['chrf_' + g] for g in groups) / n
    return out
