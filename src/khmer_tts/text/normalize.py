"""Khmer text canonicalization, word segmentation, and punctuation filtering.

IMPORTANT -- on ``khnormal()``:
    ``khnormal()`` is a Unicode canonicalization step (reorders Khmer character
    sequences into canonical Unicode order, resolves equivalent representations,
    and removes zero-width joiners). It is a technical prerequisite for the
    morpheme-level segmenter and is NOT linguistic text normalization.
"""

from __future__ import annotations

# Punctuation set filtered out of segmentation output.
PUNCT: set[str] = {
    '។', '៕', '៖', '.', ',', '!', '?', ';', ':', '(', ')', '[', ']',
    '{', '}', '"', "'", '«', '»', '…', '-', '—', ' ',
}

# Lazy-loaded segmenter/normalizer callables (cached after first call).
_WORD_SEGMENT = None
_KHNORMAL = None


def tokenize_words(text: str) -> list[str]:
    """Unicode-canonicalize then segment Khmer text into morpheme-level tokens.

    Imports of ``khmer_nlp_toolkits`` are deferred to first call (and cached
    thereafter) so importing this module does not require the Khmer NLP stack.
    """
    global _WORD_SEGMENT, _KHNORMAL
    if _WORD_SEGMENT is None or _KHNORMAL is None:
        try:
            from khmer_nlp_toolkits.text.normalize import khnormal
            from khmer_nlp_toolkits.text.segmentation import word_segment

            _WORD_SEGMENT = word_segment
            _KHNORMAL = khnormal
        except Exception as exc:  # pragma: no cover - environment guard
            raise ImportError(
                "khmer_nlp_toolkits is required for word segmentation. "
                "Install with: pip install khmer_nlp_toolkits"
            ) from exc
    try:
        canonical = _KHNORMAL(text)
        words = _WORD_SEGMENT(canonical, word_type="mor", rt_type="list")
        return [w.strip() for w in words if w.strip() and w not in PUNCT]
    except Exception:
        return []


__all__ = ["PUNCT", "tokenize_words"]
