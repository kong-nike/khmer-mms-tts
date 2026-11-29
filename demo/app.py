"""Lightweight Gradio web demo for Khmer MMS-TTS synthesis.

Install optional demo dependency::

    pip install -e ".[demo]"

Run with a locally exported fine-tuned model::

    python demo/app.py --model-dir /path/to/final_model/vits-female_S4_100000

Or preview with the base Hugging Face checkpoint::

    python demo/app.py --model-dir facebook/mms-tts-khm
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from transformers import VitsModel, VitsTokenizer

EXAMPLE_SENTENCES = [
    ["ប្រាសាទ អង្គរវត្ត របស់ កម្ពុជា គឺជា បេតិកភណ្ឌ ពិភពលោក", 0],
    ["សួស្តី នេះ គឺជា ការ សាកល្បង សំឡេង ភាសា ខ្មែរ", 0],
    ["ប្រទេស កម្ពុជា មាន វប្បធម៌ និង អរិយធម៌ ដ៏ រុងរឿង", 1],
]


def build_demo(model_dir: str, device: str | None = None):
    """Load VITS model + tokenizer and return a configured ``gradio.Blocks`` app."""
    import gradio as gr

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = VitsModel.from_pretrained(model_dir).to(resolved_device).eval()
    tokenizer = VitsTokenizer.from_pretrained(model_dir)
    sample_rate = int(getattr(model.config, "sampling_rate", 16000))

    def synthesize(text: str, seed: int) -> tuple[int, np.ndarray]:
        cleaned = (text or "").strip()
        if not cleaned:
            raise gr.Error("Please enter Khmer text to synthesize.")

        torch.manual_seed(int(seed))
        if resolved_device == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        inputs = tokenizer(cleaned, return_tensors="pt").to(resolved_device)
        inputs["input_ids"] = inputs["input_ids"].long()
        with torch.no_grad():
            wav = model(**inputs).waveform[0].detach().cpu().numpy().astype(np.float32)

        if not np.isfinite(wav).all():
            raise gr.Error("Synthesized waveform contained non-finite values.")

        peak = float(np.max(np.abs(wav)))
        if peak > 0:
            wav = wav / peak * 0.95
        return sample_rate, wav

    with gr.Blocks(title="Khmer MMS-TTS Demo") as app:
        gr.Markdown(
            "# Khmer MMS-TTS Speech Synthesis Demo\n"
            f"Loaded model: `{model_dir}` on `{resolved_device}` ({sample_rate} Hz)."
        )
        with gr.Row():
            with gr.Column():
                text_in = gr.Textbox(
                    label="Khmer Text",
                    placeholder="បញ្ចូល អត្ថបទ ភាសា ខ្មែរ នៅ ទីនេះ...",
                    lines=3,
                )
                seed_in = gr.Number(label="Synthesis Seed", value=0, precision=0)
                run_btn = gr.Button("Synthesize", variant="primary")
            with gr.Column():
                audio_out = gr.Audio(label="Synthesized Speech", type="numpy")

        gr.Examples(
            examples=EXAMPLE_SENTENCES,
            inputs=[text_in, seed_in],
        )
        run_btn.click(fn=synthesize, inputs=[text_in, seed_in], outputs=audio_out)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for Khmer MMS-TTS.")
    parser.add_argument(
        "--model-dir",
        default="facebook/mms-tts-khm",
        help="Path to exported VitsModel directory or Hugging Face model ID.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    args = parser.parse_args()

    app = build_demo(args.model_dir)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
