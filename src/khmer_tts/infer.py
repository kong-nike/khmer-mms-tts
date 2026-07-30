"""Generate speech from text using an exported VITS model.

Loads the clean, weight-norm-folded model produced by :mod:`khmer_tts.export`
and runs ``VitsModel.from_pretrained`` + ``VitsTokenizer.from_pretrained`` on a
single text input.

The output wav is written to
``{project_root}/outputs/{subset_id}_{step}_demo.wav`` (peak-normalised to
0.95, matching the original notebook).

CLI::

    python -m khmer_tts.infer --config s4_19h --step 100000 \\
        --text "ប្រាសាទ អង្គរវត្ត របស់ កម្ពុជា"

If ``--text`` is omitted, ``cfg["full_generation_sample_text"]`` is used.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np
import soundfile as sf
import torch
from transformers import VitsModel, VitsTokenizer

from khmer_tts.config import add_config_arg, load_config
from khmer_tts.paths import ensure_dirs


def generate(cfg: dict[str, Any], step: int, text: str | None = None) -> str:
    """Synthesise ``text`` with the model exported at ``step``.

    Defaults to ``cfg["full_generation_sample_text"]`` when ``text`` is None
    or empty. Returns the path of the written wav file.
    """
    if not text:
        text = cfg["full_generation_sample_text"]

    export_dir = cfg["paths"]["final_model_dir"](step)
    config_sample_rate = cfg["sample_rate"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  Device: {device}")
    print(f"⏳ Loading exported model from {export_dir} ...")

    model = VitsModel.from_pretrained(export_dir).to(device)
    model.eval()
    tokenizer = VitsTokenizer.from_pretrained(export_dir)

    # The notebook printed ``model.config.sampling_rate`` so we follow the
    # model's own claim when writing the wav; fall back to the config value.
    out_rate = int(getattr(model.config, "sampling_rate", None) or config_sample_rate)
    print(f"✅ Model loaded (sampling_rate={out_rate}).")

    print(f"🎤 Synthesising: {text}")
    inputs = tokenizer(text, return_tensors="pt").to(device)
    # The notebook explicitly casts input_ids to long; keep it.
    inputs["input_ids"] = inputs["input_ids"].long()

    with torch.no_grad():
        wav = model(**inputs).waveform[0].cpu().numpy()

    if not np.isfinite(wav).all():
        raise RuntimeError(
            "NaN/Inf in synthesised waveform -- checkpoint may be corrupt."
        )

    # Peak-normalise to 0.95 (same as the notebook) so the demo is audible.
    peak = float(np.max(np.abs(wav)))
    if peak > 0:
        wav = wav / peak * 0.95

    out_dir = os.path.join(cfg["project_root"], "outputs")
    ensure_dirs(out_dir)
    out_path = os.path.join(out_dir, f"{cfg['subset_id']}_{step}_demo.wav")
    sf.write(out_path, wav, out_rate)

    duration = len(wav) / out_rate
    print(f"   Peak: {peak:.3f}  Duration: {duration:.2f}s")
    print(f"💾 Wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthesise speech from text using an exported VITS model."
    )
    add_config_arg(parser)
    parser.add_argument(
        "--step",
        type=int,
        required=True,
        help="Exported checkpoint step to load.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help=(
            "Text to synthesise. Defaults to "
            "cfg['full_generation_sample_text']."
        ),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    generate(cfg, args.step, args.text)


if __name__ == "__main__":
    main()
