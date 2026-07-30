"""Export a fine-tuned VITS checkpoint into a clean inference-ready model.

Reads a raw training checkpoint (which still stores weight_norm parameters as
``.weight_g`` + ``.weight_v`` pairs and also contains discriminator weights
from the training-time GAN setup) and writes a clean HuggingFace ``VitsModel``
directory that:

* has weight_norm folded into a single ``.weight`` tensor per layer,
* has all discriminator keys dropped (the inference model has no
  discriminator),
* is loadable by ``VitsModel.from_pretrained(...)`` /
  ``pipeline("text-to-speech", ...)``.

The :func:`fold_weight_norm` function (and the precise slicing offsets
``k[:-9]`` / ``k[:-7]``) is preserved verbatim from the original Colab
notebook -- an earlier version used ``k[:-8]`` which left a trailing dot in
key names and silently broke the subsequent ``load_state_dict``.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import VitsModel, VitsTokenizer

from khmer_tts.config import add_config_arg, load_config
from khmer_tts.paths import ensure_dirs


def fold_weight_norm(state_dict: dict, model_state_dict: dict) -> dict:
    """Fold weight_norm params (.weight_g + .weight_v) -> plain .weight.

    Formula: ``weight = weight_v * (weight_g / ||weight_v||)``.
    Also strips discriminator keys (not in the inference model).

    The slicing offsets are intentional and are the bug-fix that makes this
    function actually work:

    * ``".weight_g"`` and ``".weight_v"`` are **9** chars -> strip 9
      (``k[:-9]``); an earlier version used ``k[:-8]`` which left a trailing
      dot in the base key and silently broke the lookup below.
    * ``".weight"`` is **7** chars -> strip 7 (``k[:-7]``).
    """
    out, groups = {}, {}
    for k, v in state_dict.items():
        if "discriminator" in k:
            continue
        if k.endswith(".weight_g"):
            # ".weight_g" is 9 chars — strip 9, not 8
            groups.setdefault(k[:-9], {})["g"] = v
        elif k.endswith(".weight_v"):
            # ".weight_v" is 9 chars — strip 9, not 8
            groups.setdefault(k[:-9], {})["v"] = v
        else:
            out[k] = v

    # Now fold: for every .weight the model expects, check if we have g+v
    folded_count = 0
    for k in model_state_dict:
        if k in out:
            continue
        if k.endswith(".weight"):
            base = k[:-7]  # ".weight" is 7 chars
            if base in groups and "g" in groups[base] and "v" in groups[base]:
                g, v = groups[base]["g"], groups[base]["v"]
                v_norm = torch.norm(v, dim=list(range(1, v.dim())), keepdim=True)
                out[k] = v * (g / v_norm)
                folded_count += 1
    print(f"   Folded {folded_count} weight_norm layers")
    return out


def export_model(cfg: dict[str, Any], step: int) -> str:
    """Export the checkpoint at ``output_dir/checkpoint-{step}`` to ``final_model_dir(step)``.

    Loads the base architecture from ``cfg["base_model_id"]``, overlays the
    checkpoint weights (safetensors preferred, falls back to
    ``pytorch_model.bin``), folds weight_norm, drops discriminator keys, then
    calls ``save_pretrained`` on both model and tokenizer.

    Returns the export directory path.
    """
    base_model_id = cfg["base_model_id"]
    ckpt_path = os.path.join(cfg["paths"]["output_dir"], f"checkpoint-{step}")
    export_dir = cfg["paths"]["final_model_dir"](step)
    ensure_dirs(export_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  Device: {device}")

    # --- load architecture ---
    print("⏳ Loading model architecture...")
    model = VitsModel.from_pretrained(base_model_id).to(device)

    # --- load checkpoint weights (safetensors preferred, fall back to .bin) ---
    print(f"⏳ Loading checkpoint {step}...")
    weights_path = os.path.join(ckpt_path, "model.safetensors")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(ckpt_path, "pytorch_model.bin")
    sd = (
        load_file(weights_path)
        if weights_path.endswith(".safetensors")
        else torch.load(weights_path, map_location="cpu")
    )
    print(f"   Raw checkpoint: {len(sd)} keys")

    # --- fold weight_norm (drops discriminator at the same time) ---
    sd = fold_weight_norm(sd, model.state_dict())

    # --- load with strict=False: missing keys are expected to be discriminator-only ---
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [k for k in missing if "discriminator" not in k]
    if real_missing:
        print(f"   ⚠️  {len(real_missing)} STILL missing:")
        for k in real_missing[:10]:
            print(f"      {k}")
    else:
        print("   ✅ All keys loaded — 0 missing")

    model.eval()

    # --- save clean model + tokenizer together ---
    print(f"💾 Saving clean exported model to {export_dir} ...")
    model.save_pretrained(export_dir)

    tokenizer = VitsTokenizer.from_pretrained(base_model_id)
    tokenizer.save_pretrained(export_dir)

    print("✅ Export complete.")
    return export_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fold weight_norm + strip discriminator + save_pretrained. "
            "Produces a clean inference-ready VitsModel directory."
        )
    )
    add_config_arg(parser)
    parser.add_argument(
        "--step",
        type=int,
        required=True,
        help="Checkpoint step to export (e.g. 100000).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    export_model(cfg, args.step)


if __name__ == "__main__":
    main()
