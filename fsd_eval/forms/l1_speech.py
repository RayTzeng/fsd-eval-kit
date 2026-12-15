"""Lane L1 (speech content) per-item forms. Pure Python: stdlib + `regex` only (runs in Pyodide).

Forms
-----
l1_asr_pc
    Punctuated transcript headlined by PC-WER (user 2026-11-23): exactly core `text_edit` with pc=True forced.
    value = the per-item case- and punctuation-sensitive rate (core.pc_tokens: case kept, punctuation marks as
    their own tokens, in-word apostrophes kept; the LibriSpeech-PC WER_PC tokenisation); the normalised counts
    stay in errors/ref_len/sub/dele/ins (metrics.error_rate, secondary) and the PC counts are
    errors_pc/ref_len_pc/sub_pc/dele_pc/ins_pc (metrics.error_rate_pc, headline).
    params: norm ('english' | 'basic' | ...), unit ('word' | 'char' | 'mixed') for both rates.
    parse:  same as text_edit (one "Sure, here is the transcript:" preamble and surrounding quotes dropped).
    fail:   empty output or a refusal; scored as an empty hypothesis for both rates.

l1_asr_clean
    `text_edit` (WER / CER / MER) after optional clean-ups on reference AND output, so a single-speaker transcript
    can be scored with the same AMI clean-ups as l1_spk_transcript.
    params: norm, unit (as text_edit), pre (list, same names as l1_spk_transcript below).
    parse / fail: exactly text_edit's.

l1_sa_transcript
    Speaker-attributed transcript against KNOWN voice samples (two enrollment clips + a meeting): the output gives
    each sample's words under its label, or says that the person does not speak. Scored by SA-WER (speaker-
    attributed WER with the attribution fixed by the samples, Kanda et al. 2020): per sample, the reference stream
    (empty when the person is absent) is aligned with the output stream for that sample; errors are summed over the
    samples and divided by the total reference words. Words given to an absent person are insertions.
    params: norm, unit, pre (as l1_spk_transcript).
    parse:  section headers "First voice sample:", "Second voice sample:", also "1st/2nd sample", "Sample 1:",
            "Voice sample 2:", "Person A:", "Speaker 2:", "Audio 1:" (case-insensitive; an optional "(...)" note,
            brackets or bold allowed before the colon). first/1st/1/one/A -> sample 1, second/2nd/2/two/B -> sample 2.
            Text before the first header is ignored (e.g. a "Both people speak." verdict); a repeated header
            continues that sample. A section that STARTS by saying the person does not speak ("This person does not speak...",
            "Doesn't talk", "She is silent", "Not heard"), or is only "none" / "silent" / "absent" / "-", counts as
            an empty stream (a real line such as "I don't speak French" in the middle of a section does not). A missing section = empty stream.
    fail:   empty output, a refusal, or no sample header at all (scored as empty streams).
    extras: errors/ref_len/sub/dele/ins (summed over samples), presence_ok (0-2: samples whose speaking / not
            speaking status the output got right), n_samples; parsed = {sample: normalised text}.
    pc:     (optional, bool; user 2026-11-23, punctuated targets) also count PC-SA-WER: per sample the same streams
            tokenised by core.pc_tokens(_pre(text, pre), unit) (case kept, each punctuation mark a token, in-word
            apostrophes kept; headers are removed by the parser, so their colon is never scored; an absent-person
            section stays empty). value = the PC rate; extras errors_pc/ref_len_pc/sub_pc/dele_pc/ins_pc
            (metrics.error_rate_pc) and parsed_pc = {sample: PC tokens joined by spaces}. The normalised counts and
            `parsed` are unchanged.

l1_spk_transcript
    Speaker-attributed transcript ("Speaker 1: ..." lines) scored by cpWER: the reference and hypothesis
    speakers are paired one-to-one so that the summed word errors are smallest (unpaired speakers count as
    all-deleted or all-inserted), as in CHiME-6 / meeteval. The per-item value here is an exact pure-Python
    cpWER (Hungarian assignment over per-speaker edit distances); the corpus number in task_eval.json is
    computed by meeteval (metric_ext/l1_speech.py `cpwer`).
    params: norm ('english' | 'basic'), unit ('word' | 'char' | 'mixed'),
            pre (optional list of text clean-ups applied to reference AND hypothesis before the normaliser):
              'underscore_acronyms'  "L_C_D_" -> "LCD", "T_V_s" -> "TVs" (AMI letter-sequence spelling)
              'drop_fragments'       drop cut-off word fragments written with a trailing hyphen ("doe-"; also
                                     when a sentence-final mark follows, "doe-." -> " .", since 2026-11-24).
    parse:  a speaker label opens a turn: "Speaker 1:", "Speaker1:", "SPEAKER_01:", "Spk 2:", "S2:",
            "Speaker A:", "[Speaker 1]:", "**Speaker 1:**", "说话人1：" / "发言人 2:", with ':' or a full-width '：'. Labels may start a
            line or sit mid-line (several turns on one line). Text without a label continues the previous
            speaker; text before the first label belongs to an unlabelled stream. Speakers are keyed by the
            label's number/letter ("Speaker 01" = "S1"). An output with no labels at all is scored as one
            speaker (lenient, not a failure). Before parsing, clean_lines removes zero-width characters, turns CR /
            CRLF / Unicode line separators into line breaks and drops a list bullet or number at the start of a line
            ("- Speaker 1: ...", "1. Speaker 1: ...") (2026-11-25).
    fail:   empty output or a refusal (scored as an empty hypothesis: every reference word deleted).
    extras: errors/ref_len/sub/dele/ins (cpWER counts; metrics.error_rate gives the same corpus number),
            n_ref_spk, n_hyp_spk; parsed = {speaker key: normalised text}.
    pc:     (optional, bool; user 2026-11-23, punctuated targets) also count PC-cpWER: every speaker stream (labels
            already removed by the parser, so the label colon is never scored) is tokenised by
            core.pc_tokens(_pre(text, pre), unit) (case kept, each punctuation mark a token, in-word apostrophes kept)
            and speakers are paired by their own minimum-error assignment, as meeteval cpWER on PC tokens does.
            value = the PC rate; extras errors_pc/ref_len_pc/sub_pc/dele_pc/ins_pc and parsed_pc = {speaker key: PC
            tokens joined by spaces} (metric_ext `pc_cpwer`). The normalised counts, n_*_spk and `parsed` are
            unchanged.
"""
import regex as re

from .. import core
from ..core import form, result

# ---------------------------------------------------------------- punctuation/case-sensitive tokens


def pc_tokens(s):
    """Case-sensitive word tokens with punctuation marks split off (= core.pc_tokens(s, 'word'))."""
    return core.pc_tokens(s, 'word')


@form('l1_asr_pc')
def _asr_pc(sp, gold, pred):
    return core.FORMS['text_edit'](dict(sp, pc=True), gold, pred)


# ---------------------------------------------------------------- speaker-attributed transcripts

_LABEL = re.compile(
    r'(?:^|(?<=\s))[\*\_\[\(]*\s*(?:(?:speaker|spkr|spk|说话人|发言人)\s*[\s_\-#]?\s*(\d{1,3}|[A-Za-z](?![A-Za-z]))|s[_\-#]?(\d{1,3}))'
    r'\s*[\*\_\]\)]*\s*[:：]\s*[\*\_]*', re.I)
_ACRO = re.compile(r'(?<![\p{L}_])((?:[A-Za-z]_)+)(s?)(?![\p{L}_])')
_FRAG = re.compile(r'(?<!\S)[\p{L}\']+-(?=[.?!]*(?:\s|$))')


_ZW = re.compile('[\u200b\u200c\u200d\u2060\ufeff]')
_LSEP = re.compile('\r\n?|[\u2028\u2029\x85]')
_BULLET = re.compile(r'^[ \t]*(?:[-*\u2022\u00b7\u2013][ \t]+|[0-9]{1,3}[.)][ \t]+)', re.M)


def clean_lines(text):
    """Layout clean-up before speaker / time parsing (issue c2bto08mliha66auezt5, 2026-11-25): zero-width characters
    removed; CR, CRLF and Unicode line / paragraph separators become '\n'; a list bullet ('- ', '* ', '\u2022 ', '\u00b7 ',
    '\u2013 ') or a list number ('1. ', '2) ') at the start of a line is removed, so it is never scored as a word or
    punctuation token. Applied to reference and output alike (references carry none of these)."""
    return _BULLET.sub('', _LSEP.sub('\n', _ZW.sub('', text)))


_END_MARK = re.compile(r'[,;:]+$')


def close_turn(text):
    """Eval-side reference normalisation for AMI (issue 6 of 2026-11-24; builders only, never applied to outputs):
    a turn that does not end in '.', '?' or '!' gets a full stop. A trailing ',' / ';' / ':' (a turn cut mid-clause)
    is replaced by it instead of being doubled. The normalised (Whisper) text is unchanged; for PC rates the turn end
    becomes one '.' token."""
    t = text.rstrip()
    if not t or t[-1] in '.?!':
        return t
    return _END_MARK.sub('', t) + '.'


def _spk_key(tok):
    return str(int(tok)) if tok.isdigit() else tok.upper()


def split_speakers(text):
    """[(speaker key or None, text)] turns in output order (after clean_lines)."""
    text = clean_lines(text)
    turns, pos, cur = [], 0, None
    for m in _LABEL.finditer(text):
        if m.start() > pos or cur is not None:
            turns.append((cur, text[pos:m.start()]))
        cur, pos = _spk_key(m.group(1) or m.group(2)), m.end()
    turns.append((cur, text[pos:]))
    return [(k, t) for k, t in turns if t.strip() or k is not None]


def spoken_text(text):
    """The words of a speaker-labelled text in order, labels removed (for the gold-aware refusal check)."""
    return ' '.join(t.strip() for _, t in split_speakers(text))


def _pre(s, pre):
    if 'underscore_acronyms' in pre:
        s = _ACRO.sub(lambda m: m.group(1).replace('_', '') + m.group(2), s)
    if 'drop_fragments' in pre:
        s = _FRAG.sub(' ', s)
    return s


def speaker_streams(text, sp):
    """{speaker key: [tokens]} after clean-up and normalisation; unlabelled text keyed '?'."""
    norm, unit, pre = sp.get('norm', 'english'), sp.get('unit', 'word'), sp.get('pre') or []
    out = {}
    for k, t in split_speakers(text):
        toks = core.tokens(core.normalise_text(_pre(t, pre), norm), unit)
        out.setdefault('?' if k is None else k, []).extend(toks)
    return out


def pc_speaker_streams(text, sp):
    """{speaker key: [PC tokens]} (core.pc_tokens after the `pre` clean-ups); unlabelled text keyed '?'."""
    unit, pre = sp.get('unit', 'word'), sp.get('pre') or []
    out = {}
    for k, t in split_speakers(text):
        out.setdefault('?' if k is None else k, []).extend(core.pc_tokens(_pre(t, pre), unit))
    return out


def hungarian(cost):
    """Minimum-cost perfect assignment on a square matrix (list of lists). Returns col index per row."""
    n = len(cost)
    INF = float('inf')
    u, v, p, way = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [INF] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    c = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if c < minv[j]:
                        minv[j], way[j] = c, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col = [0] * n
    for j in range(1, n + 1):
        if p[j]:
            col[p[j] - 1] = j - 1
    return col


def cp_errors(ref, hyp):
    """cpWER counts between {spk: tokens} dicts: (S, D, I, assignment list of (ref_spk, hyp_spk))."""
    rk, hk = sorted(ref), sorted(hyp)
    n = max(len(rk), len(hk), 1)
    rl = [ref[k] for k in rk] + [[]] * (n - len(rk))
    hl = [hyp[k] for k in hk] + [[]] * (n - len(hk))
    ops = [[core.edit_ops(a, b) for b in hl] for a in rl]
    col = hungarian([[sum(o) for o in row] for row in ops])
    S = D = I = 0
    pairs = []
    for i, j in enumerate(col):
        s, d, ins = ops[i][j]
        S, D, I = S + s, D + d, I + ins
        pairs.append((rk[i] if i < len(rk) else None, hk[j] if j < len(hk) else None))
    return S, D, I, pairs


@form('l1_spk_transcript')
def _spk_transcript(sp, gold, pred):
    ref = speaker_streams(gold, sp)
    ref = {k: v for k, v in ref.items() if v}
    n_ref = sum(map(len, ref.values()))
    body = core.strip_wrappers(pred)
    failed = not body or core.is_refusal(body, spoken_text(gold))
    hyp = {} if failed else {k: v for k, v in speaker_streams(body, sp).items() if v}
    S, D, I, pairs = cp_errors(ref, hyp)
    E = S + D + I
    rate = E / max(n_ref, 1)
    nolab = list(hyp) == ['?']
    det = '%s: %d sub, %d del, %d ins over %d ref words (cpWER %.1f%%); %d ref / %d hyp speakers%s' % (
        'empty or refusal, scored as empty' if failed else 'scored', S, D, I, n_ref, 100 * rate, len(ref),
        len(hyp), '; no speaker labels found, scored as one speaker' if nolab else '')
    extra = {}
    if sp.get('pc'):
        pref = {k: v for k, v in pc_speaker_streams(gold, sp).items() if v}
        phyp = {} if failed else {k: v for k, v in pc_speaker_streams(body, sp).items() if v}
        pS, pD, pI, _ = cp_errors(pref, phyp)
        pn = sum(map(len, pref.values()))
        rate = (pS + pD + pI) / max(pn, 1)
        extra = dict(errors_pc=pS + pD + pI, ref_len_pc=pn, sub_pc=pS, dele_pc=pD, ins_pc=pI,
                     parsed_pc={k: ' '.join(v) for k, v in phyp.items()})
        if not failed:
            det = 'PC cpWER %.1f%% (%d sub, %d del, %d ins over %d tokens); normalised: %s' % (
                100 * rate, pS, pD, pI, pn, det[len('scored: '):])
    return result('fail' if failed else 'scored',
                  parsed=None if failed else {k: ' '.join(v) for k, v in hyp.items()},
                  value=rate, detail=det, errors=E, ref_len=n_ref, sub=S, dele=D, ins=I,
                  n_ref_spk=len(ref), n_hyp_spk=len(hyp), **extra)


@form('l1_asr_clean')
def _asr_clean(sp, gold, pred):
    pre = sp.get('pre') or []
    return core.FORMS['text_edit'](sp, _pre(gold, pre), _pre(pred, pre))


_SA_HDR = re.compile(
    r'(?:^|(?<=\s))[\*_\[\(#]*\s*(?:(first|1st|second|2nd)\s+(?:voice\s+)?(?:sample|speaker|person|voice|recording|audio)'
    r'|(?:voice\s+)?(?:sample|speaker|person|voice|audio|recording)\s*#?\s*(1|2|one|two|a|b)(?![\p{L}\p{N}]))'
    r'\s*(?:\([^)\n]{0,40}\))?\s*[\*_\]\)]*\s*[:：]\s*[\*_]*', re.I)
_SA_ONE = ('first', '1st', '1', 'one', 'a')
_ABSENT = re.compile(
    r"^\W*(?:(?:(?:this|that|the)\s+(?:person|speaker|participant|voice|individual)|he|she|they)\s+)?"
    r"(?:(?:(?:does|did|do)\s*(?:not|n't)|never)\s+(?:speak|talk|appear|say\s+anything)"
    r"|(?:is|was|remains)\s+(?:silent|absent|not\s+(?:heard|present))|not\s+(?:heard|present)\b)"
    r"|^\W*(?:not\s+(?:heard|present)|silent|absent|no\s+speech|none|nothing|n/?a|-+)\W*$", re.I)


def sa_sections(text):
    """{'1': text, '2': text} from an output with voice-sample headers; None if no header."""
    out, cur, pos = {}, None, 0
    for m in _SA_HDR.finditer(text):
        if cur is not None:
            out[cur] = out.get(cur, '') + ' ' + text[pos:m.start()]
        tok = (m.group(1) or m.group(2)).lower()
        cur, pos = ('1' if tok in _SA_ONE else '2'), m.end()
    if cur is None:
        return None
    out[cur] = out.get(cur, '') + ' ' + text[pos:]
    return out


def sa_streams(text, sp, pc=False):
    """{'1': tokens, '2': tokens} (normalised, or core.pc_tokens when pc) or None when no header."""
    secs = sa_sections(text)
    if secs is None:
        return None
    norm, unit, pre = sp.get('norm', 'english'), sp.get('unit', 'word'), sp.get('pre') or []
    out = {}
    for k in ('1', '2'):
        t = secs.get(k, '')
        if _ABSENT.match(core.squash(t)):
            out[k] = []
        else:
            out[k] = core.pc_tokens(_pre(t, pre), unit) if pc else core.tokens(core.normalise_text(_pre(t, pre), norm), unit)
    return out


@form('l1_sa_transcript')
def _sa_transcript(sp, gold, pred):
    ref = sa_streams(gold, sp)
    body = core.strip_wrappers(pred)
    secs = sa_sections(gold)
    spoken = gold if secs is None else ' '.join(secs[k].strip() for k in ('1', '2') if k in secs)
    failed = not body or core.is_refusal(body, spoken)
    hyp = None if failed else sa_streams(body, sp)
    why = 'empty or refusal' if failed else 'no voice-sample labels found'
    if hyp is None:
        hyp = {'1': [], '2': []}
        failed = True
    S = D = I = 0
    pres = 0
    for k in ('1', '2'):
        s, d, i = core.edit_ops(ref[k], hyp[k])
        S, D, I = S + s, D + d, I + i
        pres += bool(ref[k]) == bool(hyp[k])
    n = len(ref['1']) + len(ref['2'])
    E = S + D + I
    rate = E / max(n, 1)
    det = '%s: %d sub, %d del, %d ins over %d ref words (SA-WER %.1f%%); presence right for %d of 2 samples' % (
        why + ', scored as empty' if failed else 'scored', S, D, I, n, 100 * rate, pres)
    extra = {}
    if sp.get('pc'):
        pref = sa_streams(gold, sp, pc=True)
        phyp = {'1': [], '2': []} if failed else sa_streams(body, sp, pc=True)
        pS = pD = pI = 0
        for k in ('1', '2'):
            s, d, i = core.edit_ops(pref[k], phyp[k])
            pS, pD, pI = pS + s, pD + d, pI + i
        pn = len(pref['1']) + len(pref['2'])
        rate = (pS + pD + pI) / max(pn, 1)
        extra = dict(errors_pc=pS + pD + pI, ref_len_pc=pn, sub_pc=pS, dele_pc=pD, ins_pc=pI,
                     parsed_pc={} if failed else {k: ' '.join(v) for k, v in phyp.items()})
        if not failed:
            det = 'PC SA-WER %.1f%% (%d sub, %d del, %d ins over %d tokens); normalised: %s' % (
                100 * rate, pS, pD, pI, pn, det[len('scored: '):])
    return result('fail' if failed else 'scored', parsed=None if failed else {k: ' '.join(v) for k, v in hyp.items()},
                  value=rate, detail=det, errors=E, ref_len=n, sub=S, dele=D, ins=I, presence_ok=pres, n_samples=2,
                  **extra)
