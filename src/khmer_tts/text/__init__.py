"""Khmer text processing, segmentation, and G2P utilities."""

from .g2p import (
    ASPIRATED_MAP,
    NON_PHONEME_TOKENS,
    restore_aspiration,
    romanize_khmer,
)
from .normalize import PUNCT, tokenize_words

__all__ = [
    "PUNCT",
    "tokenize_words",
    "ASPIRATED_MAP",
    "NON_PHONEME_TOKENS",
    "restore_aspiration",
    "romanize_khmer",
]
