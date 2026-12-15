"""Gradio CPU demo Space for ``wiltodelta/raiw-source-classify``."""

from __future__ import annotations

import logging
import time
from typing import Any

import gradio as gr
from raiw_source_classify import SourceClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

_CLASSIFIER: SourceClassifier | None = None


def _get_classifier() -> SourceClassifier:
    global _CLASSIFIER
    if _CLASSIFIER is None:
        log.info("Loading wiltodelta/raiw-source-classify weights...")
        _CLASSIFIER = SourceClassifier.from_pretrained("wiltodelta/raiw-source-classify")
    return _CLASSIFIER


def classify_image(image_path: str | None) -> tuple[str, dict[str, Any]]:
    """Run ``raiw-source-classify`` on an uploaded image and format verdict + JSON."""
    if not image_path:
        return "Upload an image (minimum 256x256) to classify it.", {}
    t0 = time.perf_counter()
    res = _get_classifier().classify(image_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    payload = res.to_dict()
    payload["latency_ms"] = round(elapsed_ms, 1)

    if res.reason == "feature_unavailable":
        md = "### Image unavailable for pixel classification\n\nImages must be at least **256x256** and non-degenerate."
        return md, payload

    prob_pct = res.synthetic_probability * 100.0
    if res.synthetic_detected:
        verdict = f"### Likely AI-generated ({prob_pct:.1f}%)"
    else:
        verdict = f"### Likely real / non-AI ({prob_pct:.1f}% synthetic probability)"

    provider = f"`{res.label}`" if res.label != "unknown" else "`unknown` (abstained)"
    version = f"`{res.version_subfamily}`" if res.version_subfamily else "None"

    md = (
        f"{verdict}\n\n"
        f"- **Provider family:** {provider}\n"
        f"- **Model / export version:** {version}\n"
        f"- **Reason:** `{res.reason}`\n"
        f"- **CPU latency:** `{elapsed_ms:.0f} ms`\n"
        "- **Watermark truth:** `unknown` "
        "*(reads pixel generation/export patterns, not SynthID or cryptographic watermarks)*"
    )
    return md, payload


_get_classifier()

with gr.Blocks(title="RAIW Source Classify - AI Image Detector & 10-Provider Attribution") as demo:
    gr.Markdown(
        """
# AI Image Detector & 10-Provider Classifier (`raiw-source-classify`)

CPU-only, **Apache-2.0**, pickle-free ONNX (no PyTorch) synthetic-image detector and
10-provider generator/version classifier. See current benchmark numbers across 200 real photos,
UI screenshots, science diagrams, and scanned documents on the
[20-detector open benchmark](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard).
"""
    )
    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(type="filepath", label="Upload image (PNG, JPEG, WebP, HEIC)")
            btn = gr.Button("Classify image", variant="primary")
        with gr.Column(scale=1):
            verdict_out = gr.Markdown("Upload an image to see the verdict.")
            json_out = gr.JSON(label="Raw JSON response")

    btn.click(fn=classify_image, inputs=[img_in], outputs=[verdict_out, json_out])
    img_in.change(fn=classify_image, inputs=[img_in], outputs=[verdict_out, json_out])

    gr.Markdown(
        """
---
**Run locally (CPU, no PyTorch):**
```bash
pip install raiw-source-classify
raiw-source-classify image.jpg --json
# or Docker HTTP microservice (POST /classify):
docker run -p 8000:8000 ghcr.io/wiltodelta/raiw-source-classify:latest
```
[Model card](https://huggingface.co/wiltodelta/raiw-source-classify) ·
[PyPI](https://pypi.org/project/raiw-source-classify/) ·
[GitHub](https://github.com/wiltodelta/raiw-source-classify) ·
[20-detector leaderboard](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard) ·
[Hosted tools at raiw.cc](https://raiw.cc/which-ai-made-this-image)
"""
    )

if __name__ == "__main__":
    demo.launch()
