"""Rule-based sectioning of long music descriptions for section-wise FENSE (JamendoQA MusicCaptioning; issues round 2
follow-up, 2026-11-25). Pure Python (re only): imported by _fense_worker.py inside the fsd-eval-aac venv, and harmless
when metrics.py auto-imports metric_ext/*.py (it registers no aggregator; `fense_sectioned` lives in fense.py).

Sections (fixed order): overview (genre, style, duration, mood), tempo_key, instrumentation (instruments, production,
mix), vocals, lyrics, structure (form, dynamics, harmony / chords).

split_sections(text) -> OrderedDict section -> [sentences], headers stripped. Deterministic, no model:
  1. Headers. A line that starts with a short header (at most 5 words, optional markdown # / ** / bullet) followed by
     '–', '—', ':' or ' - ' ("Tempo & Key – The song runs at ...", "**Vocals:** ..."), or a line that is only such a
     header ("## Tempo and Key"), sets the section for the following sentences until the next header. The header
     text is mapped to a section by HEAD_MAP and removed from the text. A header that maps to no section is kept as
     ordinary text.
  2. Lexicon. A sentence outside any header (the opening paragraph of every reference, and all of a prose output)
     goes to the section whose keyword pattern (LEX) matches it most often; ties prefer the previous sentence's
     section, then the fixed order.
  3. Continuity. A sentence with no keyword at all stays in the previous sentence's section (the first one in
     'overview').
Sentences are split after . ! ? ... followed by whitespace and at line breaks, as in the full-length FENSE checker.
"""
import collections
import re

SECTIONS = ('overview', 'tempo_key', 'instrumentation', 'vocals', 'lyrics', 'structure')
HEAD_MAP = [  # header text -> section, first match wins
    ('tempo_key', r'tempo|\bkey\b|meter|rhythm'),
    ('lyrics', r'lyric|words'),
    ('vocals', r'vocal|voice|singing|singer'),
    ('instrumentation', r'instrument|production|arrangement|sound design|timbre'),
    ('structure', r'struct|dynamic|form\b|harmon|theor|chord|progression'),
    ('overview', r'overview|genre|style|mood|aesthetic|summary|duration|length'),
]
LEX = {
    'overview': r'\bgenre|\bstyle\b|\btrack is\b|\bpiece is\b|\bsong is\b|\bduration\b|\bseconds\b|\bminutes\b|\bmood'
                r'|\baesthetic|\batmospher|\bblend|\bleans?\b|\bvibe',
    'tempo_key': r'\bbpm\b|\btempo|beats per minute|\bkey\b|\bmajor\b|\bminor\b|time signature|\bmeter\b|\b\d/\d\b'
                 r'|rooted in|tonal cent',
    'instrumentation': r'guitar|\bbass\b|\bdrum|synth|piano|keyboard|\borgan\b|\bstrings\b|violin|cello|brass|\bhorns?\b'
                       r'|sax|trumpet|percussion|snare|\bkick|hi-hat|cymbal|\bpads?\b|production|\bmix(ed)?\b|stereo'
                       r'|reverb|compress|\beq\b|fidelity|lo-fi|\bsamples?\b|arrangement|instrument|distort|\bamp\b'
                       r'|\bflute|accordion|ukulele|\bbeat\b|programmed|808',
    'vocals': r'\bvocal|\bvoices?\b|\bsinger|\bsung\b|\bsing(s|ing)?\b|\brap(s|ping|per)?\b|falsetto|harmonies'
              r'|\bcrooned|\bchoir|\bbacking\b',
    'lyrics': r'\blyric|“|”|"|\bthemes?\b|\blines?\b|\bwords?\b|\bnarrat|\bstory|\bmetaphor|\brefrain\b'
              r'|\bsings? about',
    'structure': r'\bstructur|\bintro\b|\bverses?\b|\bchorus|\bbridge\b|\boutro|\bsections?\b|\bbuilds?\b|\bclimax'
                 r'|\bfades?\b|\bdynamic|crescendo|\bform\b|breakdown|\bchords?\b|progression|harmonic|\bmodal\b'
                 r'|cadence|\btonic\b|dominant|modulat|\bcoda\b|\bdrop\b',
}
_LEX = {k: re.compile(v, re.I) for k, v in LEX.items()}
_HEADER = re.compile(r'^\s*(?:[#>*\-]+\s*)?(?:\*\*)?([A-Z][A-Za-z&/\' ]{1,40}?)(?:\*\*)?\s*(?:[–—:]|\s-)\s*'
                     r'(?:\*\*)?\s*(.*)$')
_HEADER_ALONE = re.compile(r'^\s*(?:#+\s*)?(?:\*\*)?([A-Z][A-Za-z&/\' ]{1,40}?)(?:\*\*)?\s*:?\s*$')
_SENT = re.compile(r'(?<=[.!?…])\s+|\s*\n+\s*')
_BULLET = re.compile(r'^\s*[-*•]\s+')


def sentences(text):
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def head_section(h):
    if len(h.split()) > 5:
        return None
    for s, p in HEAD_MAP:
        if re.search(p, h, re.I):
            return s
    return None


def lex_section(sent, prev):
    sc = {s: len(_LEX[s].findall(sent)) for s in SECTIONS}
    m = max(sc.values())
    if m == 0:
        return prev
    best = [s for s in SECTIONS if sc[s] == m]
    return prev if prev in best else best[0]


def split_sections(text):
    out = collections.OrderedDict()
    cur_head, prev = None, 'overview'
    for line in text.split('\n'):
        if not line.strip():
            continue
        m = _HEADER_ALONE.match(line)
        if m and head_section(m.group(1)):
            cur_head = head_section(m.group(1))
            continue
        m = _HEADER.match(line)
        if m and head_section(m.group(1)):
            cur_head = head_section(m.group(1))
            line = m.group(2)
        for s in sentences(line):
            if not re.search(r'\w', s):
                continue
            sec = cur_head if cur_head else lex_section(s, prev)
            prev = sec
            out.setdefault(sec, []).append(s)
    return out


def section_texts(text):
    """-> OrderedDict section -> text (its sentences joined by spaces)."""
    return collections.OrderedDict((k, ' '.join(v)) for k, v in split_sections(text).items())


def strip_to_prose(text):
    """Probe helper: headers and bullets removed, all lines joined into one paragraph."""
    out = []
    for line in text.split('\n'):
        if not line.strip():
            continue
        m = _HEADER.match(line)
        if m and head_section(m.group(1)):
            line = m.group(2)
        out.append(_BULLET.sub('', line).strip())
    return ' '.join(out)
