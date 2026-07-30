"""Khmer MMS-TTS fine-tuning pipeline.

A reproducible research pipeline for fine-tuning Facebook's MMS-TTS (VITS)
on Khmer speech data. Decoupled from Google Colab; paths are config-driven
so the same code runs on Colab, Lightning AI Studios, or a local GPU box.

Stages:
    dataset.prepare   - build S1-S4 subsets + train/val/test splits
    dataset.analyze   - statistics, lexical diversity, IPA, phoneme frequency
    train.environment - clone upstream, build MAS, convert discriminator
    train.run         - launch accelerate fine-tuning
    export            - fold weight_norm, strip discriminator, save clean model
    infer             - generate speech from text
    evaluate          - Mel Cepstral Distortion vs. shared test set
    monitor           - parse TensorBoard logs, plot losses / LR
    visualize         - publication-grade figures

Entry points:
    python -m khmer_tts.dataset.prepare --config configs/s4_19h.yaml
    python -m khmer_tts.train.run       --config configs/s4_19h.yaml
    python -m khmer_tts.export          --config configs/s4_19h.yaml --step 100000
    python -m khmer_tts.evaluate        --config configs/s4_19h.yaml --step 100000
"""

__version__ = "1.0.0"
