"""Khmer MMS-TTS fine-tuning and evaluation pipeline.

A reproducible research pipeline for fine-tuning Meta's MMS-TTS
(``facebook/mms-tts-khm``, VITS) on Khmer speech across cumulative data-scale
subsets (S1-S4). All machine-specific paths live in a git-ignored
``configs/local.yaml``, so the same codebase runs on a laptop, local GPU
workstation, or hosted GPU instance (Lightning AI, Colab, etc.) without source
edits.

Stages:
    dataset.prepare   - build unified manifest, shared val/test, and S1-S4 subsets
    dataset.analyze   - word segmentation, lexical diversity, IPA, phoneme frequency
    train.environment - clone upstream, build MAS, convert discriminator, apply patches
    train.build_hf    - convert train/val CSVs into local HuggingFace datasets
    train.run         - resume-aware VITS fine-tuning via accelerate
    export            - fold weight_norm, strip discriminator, save inference model
    infer             - synthesize demo speech from Khmer text
    evaluate          - multi-seed MCD, DTW-aligned STOI, and ECAPA-TDNN SIM
    stats             - paired bootstrap 95% confidence intervals across subsets
    monitor           - parse TensorBoard logs, plot losses/LR, rank by val_loss_mel
    visualize         - publication-grade figures (600 DPI, Khmer font support)
"""

__version__ = "1.0.0"
