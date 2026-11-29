---
language:
  - km
license: mit
tags:
  - text-to-speech
  - tts
  - vits
  - mms-tts
  - khmer
  - low-resource
base_model: facebook/mms-tts-khm
pipeline_tag: text-to-speech
---

# Khmer MMS-TTS (Fine-Tuned VITS — Single-Speaker Female)

Fine-tuned checkpoint of Meta's [`facebook/mms-tts-khm`](https://huggingface.co/facebook/mms-tts-khm) (VITS) trained on a single-speaker Khmer female audiobook corpus as part of:

> **The Impact of Lexical Diversity and Data Scale on Fine-Tuning Khmer MMS-TTS**  
> Sokkong Lean¹ and Soklong Him²  
> ¹Department of Computer Science, Institute of Digital Technology (IDT), CADT  
> ²Institute of Digital Research and Innovation (IDRI), CADT

## Model Details

- **Architecture:** VITS (character-level Khmer tokenizer, `is_uroman=False`, no separate G2P module)
- **Base Model:** `facebook/mms-tts-khm`
- **Sample Rate:** 16 kHz mono
- **Training Data:** Cumulative subsets (5h, 10h, 15h, 17h) of a 19.03-hour single-speaker Khmer female audiobook corpus (11,746 utterances across 10 stories), courtesy of Sabay Digital Corporation
- **Training Setup:** Batch size 16, learning rate `2e-5` (cosine schedule, 1% warmup), `fp16`, seed 42, VITS loss weights (`disc=3, fmaps=1, gen=1, kl=1.5, duration=1, mel=35`), checkpoint selection via validation L1 mel-spectrogram loss (`val_loss_mel`)

## Evaluation Results (Shared Held-Out Test Set, n = 592, 3 Seeds)

| Subset | Hours | Optimal Checkpoint | MCD ↓ (dB) | DTW-STOI ↑ | ECAPA SIM ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| S1 | 5 | 30,000 | 5.130 | 0.608 | 0.802 |
| S2 | 10 | 48,000 | 4.914 | 0.617 | 0.811 |
| S3 | 15 | 86,000 | 4.867 | 0.622 | 0.826 |
| **S4** | **17** | **100,000** | **4.726** | **0.633** | **0.835** |

All adjacent pairwise paired-bootstrap 95% confidence intervals (10,000 resamples) exclude zero across all three metrics.

## Usage

```python
import soundfile as sf
import torch
from transformers import VitsModel, VitsTokenizer

model_id = "<path-or-hf-repo-id>"
model = VitsModel.from_pretrained(model_id)
tokenizer = VitsTokenizer.from_pretrained(model_id)

text = "ប្រាសាទ អង្គរវត្ត របស់ កម្ពុជា គឺជា បេតិកភណ្ឌ ពិភពលោក"
inputs = tokenizer(text, return_tensors="pt")
inputs["input_ids"] = inputs["input_ids"].long()

with torch.no_grad():
    waveform = model(**inputs).waveform[0].cpu().numpy()

sf.write("output.wav", waveform, model.config.sampling_rate)
```

## Limitations & Bias

- **Objective evaluation only:** Reported scores are objective metrics (MCD, DTW-aligned STOI, ECAPA-TDNN SIM); human perceptual testing (MOS / CMOS) and ASR-based WER were not conducted in this study.
- **Single speaker & domain:** Trained on a single female audiobook speaker; generalization to other speakers, conversational speech, or out-of-domain text is untested.
- **Character-level input:** Operates directly on Khmer script without an explicit G2P module.
- **Data licensing:** Model weights and dataset redistribution remain subject to Sabay Digital Corporation's dataset licensing terms.

## Citation

```bibtex
@article{lean2026khmer_mms_tts,
  title   = {The Impact of Lexical Diversity and Data Scale on Fine-Tuning Khmer MMS-TTS},
  author  = {Lean, Sokkong and Him, Soklong},
  journal = {Cambodia Academy of Digital Technology (CADT)},
  year    = {2026},
  url     = {https://github.com/kong-nike/khmer-mms-tts}
}
```
