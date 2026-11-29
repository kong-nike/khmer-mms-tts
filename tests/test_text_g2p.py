"""Unit tests for Khmer text normalization constants and G2P helpers."""

from __future__ import annotations

from khmer_tts.text import (
    ASPIRATED_MAP,
    NON_PHONEME_TOKENS,
    PUNCT,
    restore_aspiration,
)


def test_punct_contains_khmer_and_typographic_marks():
    for ch in ("។", "៕", "៖", "«", "»", "…", "—", "-"):
        assert ch in PUNCT
    assert "" not in PUNCT


def test_non_phoneme_tokens_filters_syllable_boundary():
    assert "." in NON_PHONEME_TOKENS
    assert "" in NON_PHONEME_TOKENS


def test_restore_aspiration_upgrades_dropped_initial_aspiration():
    for grapheme, (plain, aspirated) in ASPIRATED_MAP.items():
        result = restore_aspiration(grapheme + "ា", [plain, "a"])
        assert result == [aspirated, "a"]


def test_restore_aspiration_preserves_already_aspirated_or_non_aspirated():
    assert restore_aspiration("ខា", ["kh", "a"]) == ["kh", "a"]
    assert restore_aspiration("កា", ["k", "a"]) == ["k", "a"]
    assert restore_aspiration("", ["k"]) == ["k"]
    assert restore_aspiration("ខា", []) == []


def test_restore_aspiration_does_not_mutate_input():
    original = ["k", "a"]
    upgraded = restore_aspiration("ខា", original)
    assert upgraded == ["kh", "a"]
    assert original == ["k", "a"]
