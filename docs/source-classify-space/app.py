"""Gradio CPU demo Space for ``wiltodelta/raiw-source-classify``."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, ImageOps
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


def patch_map(scores: list[list[float]]) -> Image.Image:
    """Keep the classifier's square grid and fixed score scale, including padding."""
    grid = Image.new("L", (len(scores[0]), len(scores)))
    grid.putdata([round(score * 255) for row in scores for score in row])
    colors = ImageOps.colorize(grid, black="#172554", mid="#c34e51", white="#fff18a")
    return colors.resize((384, 384), Image.Resampling.NEAREST)


def classify_image(image_path: str | None) -> tuple[str, dict[str, Any], Image.Image | None]:
    """Return the detection, original scores and a view of the spatial signal."""
    if not image_path:
        return "Choose an example or upload an image.", {}, None
    start = time.perf_counter()
    res = _get_classifier().classify(image_path, return_heatmap=True)
    payload = res.to_dict()
    payload["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    if res.reason == "feature_unavailable":
        return "Could not score this image. Try a detailed image at least 256x256 pixels.", payload, None

    verdict = "Likely AI-generated" if res.synthetic_detected else "No clear AI signal"
    provider = res.label if res.label != "unknown" else "Unknown (too little evidence to name a provider)"
    version = f" · {res.version_subfamily}" if res.version_subfamily else ""
    summary = (
        f"### {verdict}\n\n"
        f"AI score **{res.synthetic_probability:.1%}** · CPU {payload['latency_ms']:.0f} ms\n\n"
        f"Estimated provider and version: **{provider}{version}**"
    )
    if not res.patch_heatmap:
        return summary + "\n\nNo heatmap available.", payload, None
    return summary, payload, patch_map(res.patch_heatmap)


examples = Path(__file__).resolve().parent / "examples"
with gr.Blocks(
    title="AI image detector and source classifier",
    css=".score-image img {max-height: 300px !important; object-fit: contain !important;}",
) as demo:
    gr.Markdown(
        """
# AI image detector and source classifier

Check for AI generation and see which of ten providers the image most resembles.
The hosted Space receives your uploads. For private files, use the local command below.
"""
    )
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="filepath", elem_classes="score-image", label="Image · 256x256 pixels or larger")
            btn = gr.Button("Classify image", variant="primary")
            gr.Examples(
                examples=[str(examples / name) for name in ("openai-00.jpg", "openai-03.jpg", "waves.png")],
                inputs=img_in,
                label="Try an example",
                cache_examples=False,
            )
            gr.Markdown(
                "The landscape and dog came from GPT Image 1 Mini. Try the landscape to see how the detector "
                "can flag AI while the provider stays **unknown**. The chart was drawn with code."
            )
        with gr.Column():
            verdict_out = gr.Markdown("Choose an example or upload an image.")
            map_out = gr.Image(
                label="Patch heatmap · 24x24", format="png", interactive=False, elem_classes="score-image"
            )
            gr.Markdown(
                "Dark blue means a low patch score or padding. Yellow means a stronger AI signal. "
                "The grid shows the model input and cannot trace exact edit boundaries."
            )
            with gr.Accordion("Raw JSON response", open=False):
                json_out = gr.JSON(show_label=False)

    btn.click(fn=classify_image, inputs=img_in, outputs=[verdict_out, json_out, map_out])
    img_in.change(fn=classify_image, inputs=img_in, outputs=[verdict_out, json_out, map_out])

    gr.Markdown(
        """
### Where the detector can be wrong

On the [open benchmark](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard/blob/main/data/leaderboard.json),
RAIW Source Classify flagged **0/200** non-AI images (photos, screenshots, diagrams and scans)
and missed **57/378** AI images (15.1%). Results can change after resizing or compression.

Pixel patterns can suggest the wrong provider. A low score cannot prove authenticity.
This demo does not verify signed metadata or detect SynthID.

---
**Run locally (CPU, no PyTorch):**
```bash
pip install raiw-source-classify
raiw-source-classify image.jpg --json --heatmap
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
