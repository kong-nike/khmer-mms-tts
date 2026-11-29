"""Khmer G2P helpers: aspiration restoration, phoneme filtering, and uroman.

Note that ``facebook/mms-tts-khm`` operates directly on native Khmer characters
(``is_uroman=False``). The utilities here support the corpus linguistic and
phonetic analysis pipeline (:mod:`khmer_tts.dataset.analyze`).
"""

from __future__ import annotations

from typing import Any

# Aspiration-restoration mapping for khmer-nlp-kcc G2P.
# Maps an initial aspirated Khmer consonant grapheme to
# (unaspirated_output, target_aspirated_phoneme).
ASPIRATED_MAP: dict[str, tuple[str, str]] = {
    'ខ': ('k', 'kh'), 'ឃ': ('k', 'kh'),   # Velar aspirated
    'ថ': ('t', 'th'), 'ធ': ('t', 'th'),   # Alveolar/Dental aspirated
    'ផ': ('p', 'ph'), 'ភ': ('p', 'ph'),   # Bilabial aspirated
    'ឆ': ('c', 'ch'), 'ឈ': ('c', 'ch'),   # Palatal aspirated
}

# Syllable/word boundary markers emitted by KhmerPhonemizer (not phonemes).
NON_PHONEME_TOKENS: set[str] = {'.', '|', '#', ''}


def restore_aspiration(word: str, phoneme_list: list[str]) -> list[str]:
    """Patch ``khmer-nlp-kcc`` G2P to restore dropped initial aspiration.

    ``khmer-nlp-kcc`` drops aspiration on certain initial aspirated consonant
    clusters (e.g., ``ខ`` -> ``/k/`` instead of ``/kh/``). When the first
    grapheme of ``word`` is in :data:`ASPIRATED_MAP` and ``phoneme_list[0]``
    matches the unaspirated form, this returns a new list with the first token
    upgraded to its aspirated counterpart.
    """
    if not phoneme_list or not word:
        return list(phoneme_list)
    out = list(phoneme_list)
    first_char = word[0]
    if first_char in ASPIRATED_MAP:
        expected_plain, target_asp = ASPIRATED_MAP[first_char]
        if out[0] == expected_plain:
            out[0] = target_asp
    return out


def romanize_khmer(word: str, uroman: Any) -> str:
    """Romanize a Khmer word using an initialized ``uroman.Uroman`` instance."""
    try:
        return uroman.romanize_string(word)
    except Exception:
        return ""


__all__ = [
    "ASPIRATED_MAP",
    "NON_PHONEME_TOKENS",
    "restore_aspiration",
    "romanize_khmer",
]
