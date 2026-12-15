"""Text normalisers used by the FullSpectrum eval scorers.

whisper_english.py is a verbatim copy of OpenAI Whisper's English normaliser, as shipped in
transformers 5.18.0 (models/whisper/english_normalizer.py). english.json is Whisper's British->American
spelling map (copied from whisper_normalizer 1.0.1). Both are vendored so that the scorer runs unchanged
in Pyodide on the atlas Evaluation page; the only dependency is `regex`.
"""
import json, os
from .whisper_english import BasicTextNormalizer, EnglishTextNormalizer

_HERE = os.path.dirname(os.path.abspath(__file__))
_EN = None
_BASIC = BasicTextNormalizer()


def english(s):
    """Whisper EnglishTextNormalizer (the standard for English WER)."""
    global _EN
    if _EN is None:
        with open(os.path.join(_HERE, 'english.json'), encoding='utf-8') as fh:
            _EN = EnglishTextNormalizer(json.load(fh))
    return _EN(s)


def basic(s):
    """Whisper BasicTextNormalizer (lowercase, symbols to spaces) for non-English text."""
    return _BASIC(s)
