"""Phases 2-7 of the Khmer TTS data analysis pipeline.

This module ports Cells 3-8 of ``data_khmer.ipynb`` (plus the lexicon-merge
sub-step embedded in Cell 7) into Colab-decoupled Python. Each phase is a
standalone function that reads the configured subset's CSVs and writes its
own analysis artefact. The CLI runs them in order for the subset declared
in the config.

Pipeline (phase -> function -> output):

  Phase 2  :func:`segment_words`           -> tokens_<subset>.csv
  Phase 3  :func:`compute_word_frequency`  -> word_frequency_<subset>.csv
  Phase 4  :func:`compute_lexical_diversity` -> lexical_diversity_<subset>.csv
                                                     + lexical_diversity_summary.csv
  Phase 5  :func:`romanize_words`          -> uroman_<subset>.csv     (OPTIONAL)
  Phase 6  :func:`generate_ipa`            -> ipa_<subset>.csv
            :func:`merge_lexicon`          -> lexicon_<subset>.csv    (needs uroman)
  Phase 7  :func:`compute_phoneme_frequency`
                                               -> phoneme_frequency_<subset>.csv
                                               + phoneme_frequency_summary.csv

Key design notes (preserved verbatim from the original notebook so the
methodology chapter stays auditable):

  - khnormal() is a UNICODE CANONICALIZATION step (reorders Khmer character
    sequences into canonical Unicode order, resolves equivalent
    representations, removes zero-width joiners). It is a technical
    prerequisite for the segmenter and is NOT linguistic text normalization.
    The corpus was already linguistically normalized by the dataset creator
    (number-to-word, abbreviation expansion, spelling correction). No
    additional linguistic normalization is performed.

  - Uroman is an OPTIONAL stub phase (Phase 5). The primary G2P path is
    Khmer -> IPA directly via KhmerPhonemizer, following Channa (2025).

  - IPA generation runs PER-SUBSET (was only on the full dataset in the
    earliest draft).

  - Phoneme frequency cell added (was missing entirely in the earliest
    draft). Without it, the thesis cannot discuss phoneme coverage, rare
    phonemes, or distribution -- which are the entire point of the IPA phase.

  - Lexical diversity includes MATTR + MTLD via `lexicalrichness`
    (was TTR + Hapax only in the earliest draft).

  - Aspiration restoration patch is kept but explicitly documented as a
    known G2P limitation of khmer-nlp-kcc.

Reference (prior work in same lab):
  Channa, M. (2025). End-to-End Khmer Text-to-Speech (TTS) Model.
  CADT / IDRI Internship Report. Supervisor: Mr. Pov Phannet.
  Advisor: Ms. Lay Puthineath. Defense: 20 Aug 2025.
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Any

from tqdm.auto import tqdm

from khmer_tts.config import add_config_arg, load_config
from khmer_tts.paths import ensure_dirs

from .manifest import (
    SUBSET_ORDER,
    read_csv_rows,
    upsert_summary_row,
    write_dict_csv,
    write_rows_csv,
)


# ===========================================================================
# Phase 2 -- Word Segmentation (Cell 3)
# ===========================================================================

# Punctuation set filtered out of segmentation output. Copied verbatim from
# Cell 3.
PUNCT = {'។', '៕', '៖', '.', ',', '!', '?', ';', ':', '(', ')', '[', ']',
         '{', '}', '"', "'", '«', '»', '…', '-', '—', ' '}


def tokenize_words(text: str) -> list[str]:
    """Unicode-canonicalize then segment. Returns list of tokens (no
    punctuation).

    IMPORTANT -- on khnormal():
      khnormal() is a UNICODE CANONICALIZATION step (reorders Khmer character
      sequences into canonical Unicode order, resolves equivalent
      representations, removes zero-width joiners). It is a technical
      prerequisite for the segmenter and is NOT linguistic text normalization.
      The corpus was already linguistically normalized by the dataset creator
      (number-to-word, abbreviation expansion, spelling correction). No
      additional linguistic normalization is performed.

    Imports of ``khmer_nlp_toolkits`` are deferred to first call so that
    merely importing this module does not require the (heavy) Khmer NLP
    stack to be installed -- the CLI's ``--help`` should work without it.
    """
    try:
        from khmer_nlp_toolkits.text.segmentation import word_segment
        from khmer_nlp_toolkits.text.normalize import khnormal
    except Exception as e:  # pragma: no cover - environment guard
        raise ImportError(
            "khmer_nlp_toolkits is required for word segmentation. "
            "Install with: pip install khmer_nlp_toolkits"
        ) from e
    try:
        text = khnormal(text)
        words = word_segment(text, word_type="mor", rt_type='list')
        return [w.strip() for w in words if w.strip() and w not in PUNCT]
    except Exception:
        return []


def segment_words(cfg: dict[str, Any]) -> None:
    """Phase 2: tokenize ``normalized_text`` for the configured subset.

    Reads ``cfg["paths"]["subsets_dir"]/subset_<subset_id>.csv`` and writes
    ``cfg["paths"]["tokens_csv"]`` with columns
    ``subset, utterance_idx, token_idx, token``.

    Output schema (copied from Cell 3):
        subset, utterance_idx, token_idx, token
    """
    subset_id = cfg["subset_id"]
    subsets_dir = cfg["paths"]["subsets_dir"]
    analysis_dir = cfg["paths"]["analysis_dir"]
    ensure_dirs(analysis_dir)

    subset_path = os.path.join(subsets_dir, f"subset_{subset_id}.csv")
    if not os.path.exists(subset_path):
        print(f"  [skip] {subset_id}: file not found ({subset_path})")
        return

    records = read_csv_rows(subset_path)
    print(f"  Segmenting {subset_id} ({len(records):,} utterances)...")

    tokens_out_path = cfg["paths"]["tokens_csv"]
    total_tokens = 0
    ensure_dirs(os.path.dirname(tokens_out_path))
    with open(tokens_out_path, 'w', encoding='utf-8', newline='') as f:
        writer = _csv_writer(f, ['subset', 'utterance_idx', 'token_idx', 'token'])
        writer.writeheader()
        for utt_idx, row in enumerate(tqdm(records, desc=f"  {subset_id}", leave=False)):
            text = row.get('normalized_text', '').strip()
            if not text:
                continue
            tokens = tokenize_words(text)
            for tok_idx, tok in enumerate(tokens):
                # DictWriter (see _csv_writer) requires a dict, not a list.
                # Passing a list here raises AttributeError: 'list' object has
                # no attribute 'keys' -- this was Bug 4.1 in the migration log.
                writer.writerow({
                    "subset": subset_id,
                    "utterance_idx": utt_idx,
                    "token_idx": tok_idx,
                    "token": tok,
                })
            total_tokens += len(tokens)

    print(f"     -> {tokens_out_path}  ({total_tokens:,} tokens)")


# ===========================================================================
# Phase 3 -- Word Frequency (Cell 4)
# ===========================================================================

def compute_word_frequency(cfg: dict[str, Any]) -> None:
    """Phase 3: count token frequencies for the configured subset.

    Reads ``cfg["paths"]["tokens_csv"]`` and writes
    ``cfg["paths"]["word_freq_csv"]`` with columns ``NO, word, count``.

    Also prints summary stats (total words, unique words, top-100 coverage,
    rare words/hapax) and the top-30 words of the configured subset as a
    sanity check.
    """
    subset_id = cfg["subset_id"]
    analysis_dir = cfg["paths"]["analysis_dir"]

    tokens_path = cfg["paths"]["tokens_csv"]
    if not os.path.exists(tokens_path):
        print(f"  [skip] {subset_id}: tokens file not found ({tokens_path})")
        return

    tokens = [row['token'] for row in read_csv_rows(tokens_path)]

    freq = Counter(tokens)
    total_words = len(tokens)
    unique_words = len(freq)
    hapax = sum(1 for c in freq.values() if c == 1)
    top100_count = sum(c for _, c in freq.most_common(100))
    top100_pct = (top100_count / total_words * 100) if total_words > 0 else 0

    out_path = cfg["paths"]["word_freq_csv"]
    rows = ([i, word, count] for i, (word, count) in enumerate(
        freq.most_common(), start=1))
    write_rows_csv(out_path, ['NO', 'word', 'count'], rows)

    print(f"  {subset_id}: {total_words:>8,} tokens | {unique_words:>7,} types | "
          f"hapax={hapax:>5,} | top100 coverage={top100_pct:.1f}%")
    print(f"     -> {out_path}")

    # Top-30 sanity print for the configured subset (original printed this for
    # S4_19h only; per-subset mode prints it for whichever subset ran).
    print(f"\n{'=' * 60}")
    print(f"Top 30 words in {subset_id}")
    print(f"{'=' * 60}")
    print(f"{'NO':<5} {'Word':<20} {'Count':>10}")
    print("-" * 35)
    for i, (word, count) in enumerate(freq.most_common(30), start=1):
        print(f"{i:<5} {word:<20} {count:>10,}")


# ===========================================================================
# Phase 4 -- Lexical Diversity (Cell 5)
# ===========================================================================

# MATTR window and MTLD threshold, copied verbatim from Cell 5.
MATTR_WINDOW = 50
MTLD_THRESHOLD = 0.72

# Columns of the per-subset lexical_diversity_<subset>.csv.
_LEXICAL_FIELDS = ['metric', 'value']
# Columns of the cross-subset lexical_diversity_summary.csv.
_LEXICAL_SUMMARY_FIELDS = [
    'subset', 'total_words', 'unique_words', 'ttr', 'mattr', 'mtld', 'hapax',
]


def compute_lexical_diversity(cfg: dict[str, Any]) -> None:
    """Phase 4: compute TTR / MATTR / MTLD / Hapax for the configured subset.

    Reads ``cfg["paths"]["tokens_csv"]`` and writes:

      - ``cfg["paths"]["lexical_csv"]`` -- per-subset metric table
        (metric, value).
      - ``{analysis_dir}/lexical_diversity_summary.csv`` -- cross-subset
        summary, updated idempotently via :func:`upsert_summary_row` so a
        per-subset run does not clobber the other subsets' rows.

    Library: lexicalrichness (McCarthy & Jarvis 2010, 2007 metrics).

    IMPORTANT (copied from Cell 5): ``LexicalRichness`` expects a STRING (it
    tokenizes internally via whitespace split after lowercasing + digit
    stripping). Passing a list crashes with
    ``AttributeError: 'list' object has no attribute 'lower'``. For Khmer
    text, lowercasing is a no-op (no case) and there are no digits after
    segmentation, so the default preprocessor is safe.
    """
    try:
        from lexicalrichness import LexicalRichness
    except Exception as e:  # pragma: no cover - environment guard
        raise ImportError(
            "lexicalrichness is required for lexical diversity. "
            "Install with: pip install lexicalrichness"
        ) from e

    subset_id = cfg["subset_id"]
    analysis_dir = cfg["paths"]["analysis_dir"]

    tokens_path = cfg["paths"]["tokens_csv"]
    if not os.path.exists(tokens_path):
        print(f"  [skip] {subset_id}: tokens file not found ({tokens_path})")
        return

    tokens = [row['token'] for row in read_csv_rows(tokens_path)]
    if not tokens:
        print(f"  [skip] {subset_id}: no tokens")
        return

    total_words = len(tokens)
    unique_words = len(set(tokens))
    ttr = unique_words / total_words if total_words > 0 else 0
    freq = Counter(tokens)
    hapax = sum(1 for c in freq.values() if c == 1)

    # MATTR and MTLD via lexicalrichness.
    # IMPORTANT: see docstring -- LexicalRichness expects a STRING.
    lex = LexicalRichness(' '.join(tokens))
    window = min(MATTR_WINDOW, total_words)
    try:
        mattr = lex.mattr(window_size=window)
    except Exception as e:
        mattr = float('nan')
        print(f"  [warn] MATTR failed for {subset_id}: {e}")
    try:
        mtld = lex.mtld(threshold=MTLD_THRESHOLD)
    except Exception as e:
        mtld = float('nan')
        print(f"  [warn] MTLD failed for {subset_id}: {e}")

    # Save per-subset file.
    out_path = cfg["paths"]["lexical_csv"]
    rows = [
        ['total_words', total_words],
        ['unique_words', unique_words],
        ['ttr', round(ttr, 4)],
        ['mattr', round(mattr, 4) if mattr == mattr else 'nan'],
        ['mtld', round(mtld, 4) if mtld == mtld else 'nan'],
        ['hapax_legomena', hapax],
        ['mattr_window', window],
        ['mtld_threshold', MTLD_THRESHOLD],
    ]
    write_rows_csv(out_path, _LEXICAL_FIELDS, rows)

    # Idempotent upsert into the cross-subset summary.
    summary_path = os.path.join(analysis_dir, "lexical_diversity_summary.csv")
    summary_row = {
        'subset': subset_id,
        'total_words': total_words,
        'unique_words': unique_words,
        'ttr': round(ttr, 4),
        'mattr': round(mattr, 4) if mattr == mattr else 'nan',
        'mtld': round(mtld, 4) if mtld == mtld else 'nan',
        'hapax': hapax,
    }
    upsert_summary_row(summary_path, _LEXICAL_SUMMARY_FIELDS, 'subset', summary_row)

    print(f"  {subset_id}: TTR={ttr:.4f} | MATTR={mattr:.4f} | "
          f"MTLD={mtld:.4f} | Hapax={hapax:,}")
    print(f"     -> {out_path}")
    print(f"     -> {summary_path} (summary row upserted)")


# ===========================================================================
# Phase 5 -- Uroman (OPTIONAL stub) (Cell 6)
# ===========================================================================

def romanize_khmer(word: str, uroman: Any) -> str:
    """Romanize a Khmer word using uroman. Returns empty string on error.

    Faithfully copied from Cell 6. ``uroman`` is a ``uroman.Uroman`` instance
    (the caller initializes it once because loading is expensive).
    """
    try:
        return uroman.romanize_string(word)
    except Exception:
        return ""


def romanize_words(cfg: dict[str, Any]) -> None:
    """Phase 5 (OPTIONAL): romanize each unique word in the configured subset.

    Reads ``cfg["paths"]["word_freq_csv"]`` and writes
    ``{analysis_dir}/uroman_<subset>.csv`` with the simple 3-column format
    ``no, word, latin`` requested for the thesis appendix.

    Citation (for thesis bibliography):
      Zhang, B., Okabe, K., & Watanabe, S. (2022). uroman: A Universal
      Romanizer. In Proceedings of EMNLP 2022.

    This phase is OPTIONAL: the primary G2P path is Khmer -> IPA directly via
    KhmerPhonemizer (Phase 6), following Channa (2025). Uroman is kept only
    to populate the Latin column of the unified lexicon. The CLI does not
    run it by default; pass ``--phases ...uroman...`` to opt in.
    """
    try:
        from uroman import Uroman
    except Exception as e:  # pragma: no cover - environment guard
        raise ImportError(
            "uroman is required for Phase 5 (optional). "
            "Install with: pip install uroman"
        ) from e

    subset_id = cfg["subset_id"]
    analysis_dir = cfg["paths"]["analysis_dir"]
    ensure_dirs(analysis_dir)

    # Initialize Uroman ONCE (loading is expensive).
    uroman = Uroman()
    print("  Uroman initialized.")

    # Quick sanity check before processing.
    print("  Sanity check:")
    for w in ['ទៅ', 'ខ្ញុំ', 'កម្ពុជា']:
        print(f"    {w}  ->  {romanize_khmer(w, uroman)}")

    wf_path = cfg["paths"]["word_freq_csv"]
    if not os.path.exists(wf_path):
        print(f"  [skip] {subset_id}: word_frequency file not found ({wf_path})")
        return

    rows = read_csv_rows(wf_path)
    print(f"  Romanizing {subset_id} ({len(rows):,} words)...")

    out_path = os.path.join(analysis_dir, f"uroman_{subset_id}.csv")
    out_rows = ({
        'no': row['NO'],
        'word': row['word'],
        'latin': romanize_khmer(row['word'], uroman),
    } for row in rows)
    write_dict_csv(out_path, ['no', 'word', 'latin'], out_rows)
    print(f"     -> {out_path}")


# ===========================================================================
# Phase 6 -- G2P via KhmerPhonemizer + Lexicon merge (Cell 7)
# ===========================================================================

# -- ASPIRATION RESTORATION (documented G2P patch) --
# Copied verbatim from Cell 7. Maps the first Khmer grapheme of an aspirated
# consonant cluster to (expected_plain, target_aspirated) so that when
# khmer-nlp-kcc's g2p() emits the unaspirated form we can upgrade it.
ASPIRATED_MAP: dict[str, tuple[str, str]] = {
    'ខ': ('k', 'kh'), 'ឃ': ('k', 'kh'),   # Velar aspirated
    'ថ': ('t', 'th'), 'ធ': ('t', 'th'),   # Alveolar/Dental aspirated
    'ផ': ('p', 'ph'), 'ភ': ('p', 'ph'),   # Bilabial aspirated
    'ឆ': ('c', 'ch'), 'ឈ': ('c', 'ch'),   # Palatal aspirated
}


def restore_aspiration(word: str, phoneme_list: list[str]) -> list[str]:
    """Patch khmer-nlp-kcc G2P to restore dropped aspiration in initial
    aspirated consonant clusters. See :func:`generate_ipa` docstring for the
    full rationale.

    KNOWN G2P LIMITATION (documented for methodology chapter):
      khmer-nlp-kcc's g2p() drops aspiration in initial aspirated consonant
      clusters (e.g., ខ -> /k/ instead of /kʰ/). This function patches that
      by inspecting the first character of the Khmer grapheme and upgrading
      the first phoneme token to its aspirated counterpart when the model
      output the unaspirated version. Applied transparently to every word.
    """
    if not phoneme_list or not word:
        return phoneme_list
    first_char = word[0]
    if first_char in ASPIRATED_MAP:
        expected_plain, target_asp = ASPIRATED_MAP[first_char]
        if phoneme_list[0] == expected_plain:
            phoneme_list[0] = target_asp
    return phoneme_list


def generate_ipa(cfg: dict[str, Any]) -> None:
    """Phase 6: generate IPA for every unique word in the configured subset.

    Reads ``cfg["paths"]["word_freq_csv"]`` and writes
    ``cfg["paths"]["ipa_csv"]`` with columns
    ``NO, word, frequency, ipa_tokens, ipa_string``.

    Tool: khmer-nlp-kcc (https://github.com/seanghay/khmer-nlp-kcc).
    Provides ``nlp.g2p(khmer_word) -> list of phoneme tokens``. This is the
    same tool used by Channa (2025) at CADT/IDRI.

    The aspiration-restoration patch (:func:`restore_aspiration`) is applied
    transparently to every word; see its docstring for the limitation it
    addresses.
    """
    try:
        from khmer_nlp import KhmerNLP
        from khmer_nlp_toolkits.text.normalize import khnormal
    except Exception as e:  # pragma: no cover - environment guard
        raise ImportError(
            "khmer-nlp-kcc and khmer_nlp_toolkits are required for IPA "
            "generation. Install with: pip install khmer-nlp-kcc khmer_nlp_toolkits"
        ) from e

    subset_id = cfg["subset_id"]
    analysis_dir = cfg["paths"]["analysis_dir"]
    ensure_dirs(analysis_dir)

    nlp = KhmerNLP()

    wf_path = cfg["paths"]["word_freq_csv"]
    if not os.path.exists(wf_path):
        print(f"  [skip] {subset_id}: word_frequency file not found ({wf_path})")
        return

    rows = read_csv_rows(wf_path)
    print(f"  Generating IPA for {subset_id} ({len(rows):,} unique words)...")

    out_path = cfg["paths"]["ipa_csv"]
    ipa_fields = ['NO', 'word', 'frequency', 'ipa_tokens', 'ipa_string']
    out_rows: list[dict[str, Any]] = []
    for row in tqdm(rows, desc=f"  {subset_id}", leave=False):
        word = khnormal(row.get('word', ''))
        try:
            raw_phonemes = nlp.g2p(word)
            fixed = restore_aspiration(word, raw_phonemes)
            ipa_tokens = ' '.join(fixed) if fixed else ''
            ipa_string = ''.join(fixed) if fixed else ''
        except Exception:
            ipa_tokens = ''
            ipa_string = ''
        out_rows.append({
            'NO': row['NO'],
            'word': row['word'],
            'frequency': row['count'],
            'ipa_tokens': ipa_tokens,
            'ipa_string': ipa_string,
        })
    write_dict_csv(out_path, ipa_fields, out_rows)
    print(f"     -> {out_path}")

    # Sample verification on the configured subset (original printed first
    # 10 words of S4_19h; per-subset mode prints for whichever subset ran).
    print(f"\n{'=' * 70}")
    print(f"Sample IPA - first 10 words of {subset_id}")
    print(f"{'=' * 70}")
    print(f"{'NO':<5} {'Word':<15} {'Freq':>7} {'IPA tokens'}")
    print("-" * 60)
    for row in out_rows[:10]:
        print(f"{row['NO']:<5} {row['word']:<15} {row['frequency']:>7} {row['ipa_tokens']}")


def merge_lexicon(cfg: dict[str, Any]) -> None:
    """Combine ipa_<subset>.csv + uroman_<subset>.csv into lexicon_<subset>.csv.

    This is the lexicon-merge sub-step embedded in Cell 7 of the original
    notebook. The output is the thesis-appendix format with columns
    ``NO, word, frequency, ipa_tokens, ipa_string, latin``.

    Requires Phase 5 (uroman) to have run for the same subset; if the
    uroman CSV is missing this function skips with a warning rather than
    raising, so a default ``--phases`` run that omits uroman does not crash.
    """
    subset_id = cfg["subset_id"]
    analysis_dir = cfg["paths"]["analysis_dir"]

    ipa_path = cfg["paths"]["ipa_csv"]
    uroman_path = os.path.join(analysis_dir, f"uroman_{subset_id}.csv")

    # Pre-merge existence check (preserved from Cell 7's sanity print).
    print("Checking for lexicon files:")
    for sid in SUBSET_ORDER:
        path = os.path.join(analysis_dir, f"lexicon_{sid}.csv")
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  {sid}: EXISTS ({size:,} bytes)")
        else:
            print(f"  {sid}: NOT FOUND")

    if not os.path.exists(ipa_path):
        print(f"  [skip] {subset_id}: missing {os.path.basename(ipa_path)}")
        return
    if not os.path.exists(uroman_path):
        print(f"  [skip] {subset_id}: missing {os.path.basename(uroman_path)} "
              f"(run `--phases uroman` first)")
        return

    # Load uroman Latin column into a lookup keyed by 'no'.
    latin_lookup: dict[str, str] = {}
    for row in read_csv_rows(uroman_path):
        latin_lookup[row['no']] = row.get('latin', '')

    out_path = os.path.join(analysis_dir, f"lexicon_{subset_id}.csv")
    lex_fields = ['NO', 'word', 'frequency', 'ipa_tokens', 'ipa_string', 'latin']
    out_rows: list[dict[str, Any]] = []
    for row in read_csv_rows(ipa_path):
        row['latin'] = latin_lookup.get(row['NO'], '')
        out_rows.append({k: row.get(k, '') for k in lex_fields})
    n_rows = write_dict_csv(out_path, lex_fields, out_rows)
    print(f"  {subset_id}: {n_rows:,} rows -> {os.path.basename(out_path)}")

    # Sample verification.
    print(f"\n{'=' * 80}")
    print(f"Sample unified lexicon - first 10 words of {subset_id}")
    print(f"{'=' * 80}")
    print(f"{'NO':<5} {'Khmer':<12} {'Freq':>6} {'IPA tokens':<22} {'Latin'}")
    print("-" * 75)
    for row in out_rows[:10]:
        print(f"{row['NO']:<5} {row['word']:<12} {row['frequency']:>6} "
              f"{row['ipa_tokens']:<22} {row['latin']}")


# ===========================================================================
# Phase 7 -- Phoneme Frequency (Cell 8)
# ===========================================================================

# Tokens that are syllable/word boundary markers, not phonemes.
# IMPORTANT (copied from Cell 8): KhmerPhonemizer outputs "." as a syllable
# boundary marker between syllables in multi-syllable words (e.g.,
# "kampuciə" -> "k . a m . b u c . i ə"). This is NOT a phoneme. If not
# filtered, "." becomes the most frequent "phoneme" in the corpus (~50k
# occurrences in S4_19h) and silently corrupts the ranking. We skip it here.
# Add more here if KhmerPhonemizer emits other non-phoneme tokens in future
# versions.
NON_PHONEME_TOKENS = {'.', '|', '#', ''}

_PHONEME_FREQ_FIELDS = ['NO', 'phoneme', 'count', 'frequency_per_10k']
_PHONEME_SUMMARY_FIELDS = [
    'subset', 'total_phonemes', 'unique_phonemes',
    'top_phoneme', 'top_count', 'skipped_markers',
]


def compute_phoneme_frequency(cfg: dict[str, Any]) -> None:
    """Phase 7: count individual phoneme occurrences for the configured subset.

    Splits each word's IPA token sequence into individual phonemes, weights
    each occurrence by the word's corpus frequency, and writes:

      - ``cfg["paths"]["phoneme_freq_csv"]`` -- per-subset table with columns
        ``NO, phoneme, count, frequency_per_10k``.
      - ``{analysis_dir}/phoneme_frequency_summary.csv`` -- cross-subset
        summary, updated idempotently via :func:`upsert_summary_row`.

    Boundary markers (``.``, ``|``, ``#``, empty) are filtered out before
    counting -- see :data:`NON_PHONEME_TOKENS`.
    """
    subset_id = cfg["subset_id"]
    analysis_dir = cfg["paths"]["analysis_dir"]

    ipa_path = cfg["paths"]["ipa_csv"]
    if not os.path.exists(ipa_path):
        print(f"  [skip] {subset_id}: ipa file not found ({ipa_path})")
        return

    phoneme_counter: Counter[str] = Counter()
    skipped_markers = 0
    for row in read_csv_rows(ipa_path):
        tokens_str = row.get('ipa_tokens', '').strip()
        word_freq = int(row.get('frequency', 1))
        if not tokens_str:
            continue
        # Split on whitespace to get individual phonemes.
        for phoneme in tokens_str.split():
            if phoneme in NON_PHONEME_TOKENS:
                skipped_markers += word_freq
                continue
            # Weight by word frequency: a word appearing N times contributes
            # N occurrences of each of its phonemes to the corpus total.
            phoneme_counter[phoneme] += word_freq

    total_phonemes = sum(phoneme_counter.values())
    unique_phonemes = len(phoneme_counter)

    # Save per-subset phoneme frequency.
    out_path = cfg["paths"]["phoneme_freq_csv"]
    rows = ([i, phoneme, count,
             round((count / total_phonemes * 10000) if total_phonemes > 0 else 0, 2)]
            for i, (phoneme, count) in enumerate(
                phoneme_counter.most_common(), start=1))
    write_rows_csv(out_path, _PHONEME_FREQ_FIELDS, rows)

    top_phoneme, top_count = (
        phoneme_counter.most_common(1)[0] if phoneme_counter else ('', 0)
    )

    # Idempotent upsert into the cross-subset summary.
    summary_path = os.path.join(analysis_dir, "phoneme_frequency_summary.csv")
    summary_row = {
        'subset': subset_id,
        'total_phonemes': total_phonemes,
        'unique_phonemes': unique_phonemes,
        'top_phoneme': top_phoneme,
        'top_count': top_count,
        'skipped_markers': skipped_markers,
    }
    upsert_summary_row(summary_path, _PHONEME_SUMMARY_FIELDS, 'subset', summary_row)

    print(f"  {subset_id}: {total_phonemes:>10,} phonemes | {unique_phonemes:>3} unique | "
          f"top='{top_phoneme}' ({top_count:,}) | "
          f"skipped {skipped_markers:,} boundary markers")
    print(f"     -> {out_path}")
    print(f"     -> {summary_path} (summary row upserted)")

    # Print top 20 phonemes for the configured subset.
    print(f"\n{'=' * 60}")
    print(f"Top 20 phonemes in {subset_id}")
    print(f"{'=' * 60}")
    print(f"{'NO':<5} {'Phoneme':<10} {'Count':>12} {'Per 10k':>10}")
    print("-" * 40)
    for i, (phoneme, count) in enumerate(phoneme_counter.most_common(20), start=1):
        per_10k = (count / total_phonemes * 10000) if total_phonemes > 0 else 0
        print(f"{i:<5} {phoneme:<10} {count:>12,} {per_10k:>10.2f}")


# ===========================================================================
# Internal helpers
# ===========================================================================

def _csv_writer(fileobj, fieldnames):
    """csv.writer that also writes the header row (DictWriter, actually).

    Tiny shim so :func:`segment_words` can call ``writeheader()`` + 
    ``writerow({dict})`` while using :class:`csv.DictWriter` for consistent
    quoting. NOTE: callers MUST pass a dict (not a list) to ``writerow`` --
    see migration log Bug 4.1.
    """
    import csv as _csv
    return _csv.DictWriter(fileobj, fieldnames=fieldnames)


# ===========================================================================
# CLI
# ===========================================================================

# All phases the CLI knows about, in pipeline order.
_ALL_PHASES = [
    'segment', 'freq', 'lexical', 'uroman', 'ipa', 'lexicon', 'phoneme',
]
# Phases run by default. Uroman + lexicon merge are opt-in (uroman is
# documented as an OPTIONAL stub phase; lexicon merge depends on uroman).
_DEFAULT_PHASES = ['segment', 'freq', 'lexical', 'ipa', 'phoneme']

_PHASE_FUNCS = {
    'segment': segment_words,
    'freq': compute_word_frequency,
    'lexical': compute_lexical_diversity,
    'uroman': romanize_words,
    'ipa': generate_ipa,
    'lexicon': merge_lexicon,
    'phoneme': compute_phoneme_frequency,
}


def _run_phases(cfg: dict[str, Any], phases: list[str]) -> None:
    for phase in phases:
        func = _PHASE_FUNCS.get(phase)
        if func is None:
            raise ValueError(
                f"Unknown phase '{phase}'. Valid phases: {list(_PHASE_FUNCS)}"
            )
        print(f"\n{'=' * 70}\nPhase: {phase}  (subset={cfg['subset_id']})\n{'=' * 70}")
        func(cfg)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Run the Khmer TTS data analysis pipeline (Phases 2-7) for the "
            "configured subset."
        )
    )
    add_config_arg(parser)
    parser.add_argument(
        "--phases",
        default=",".join(_DEFAULT_PHASES),
        help=(
            "Comma-separated list of phases to run, in order. "
            f"Default: '{','.join(_DEFAULT_PHASES)}'. "
            f"Available: {','.join(_ALL_PHASES)}. "
            "'uroman' and 'lexicon' are opt-in (uroman is the OPTIONAL "
            "stub phase; lexicon merge requires uroman to have run)."
        ),
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    phases = [p.strip() for p in args.phases.split(',') if p.strip()]
    _run_phases(cfg, phases)
