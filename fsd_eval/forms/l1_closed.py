"""Lane L1 (group E: closed-form and proficiency units) per-item forms. Pure Python: stdlib only (runs in Pyodide).

l1_gec
    Spoken grammatical error correction output: the learner's answer rewritten in correct English.
    params: norm (default 'lower_punct'), unit (default 'word') for the per-item WER against the corrected reference.
    parse:  same as text_edit (one "Sure, here is ...:" preamble and surrounding quotes dropped).
    fail:   empty output or a refusal; scored as an empty hypothesis.
    extras: errors/ref_len/sub/dele/ins (WER, read by metrics.error_rate) and `text` = the cleaned output as written
            (read by metric_ext/l1_gec.py `errant_f05`, which compares ERRANT edits source->output against
            source->reference; score.source holds the fluent transcript).
            With pc_secondary (optional bool) also errors_pc / ref_len_pc / sub_pc / dele_pc / ins_pc (case- and
            punctuation-sensitive word errors against the corrected reference, core.pc_tokens) for
            metrics.error_rate_pc (PC-WER, a secondary); status / parsed / value unchanged.
"""
from .. import core
from ..core import form


@form('l1_gec')
def _gec(sp, gold, pred):
    p = dict(sp)
    p.setdefault('norm', 'lower_punct')
    r = core.FORMS['text_edit'](p, gold, pred)
    r['text'] = core.strip_wrappers(pred) if r['status'] != 'fail' else ''
    if sp.get('pc_secondary'):
        from .l1_asr import pc_counts
        r.update(pc_counts(core.strip_wrappers(gold), r['text']))
    return r
