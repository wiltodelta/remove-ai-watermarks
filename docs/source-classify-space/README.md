---
title: AI image detector and source classifier
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.25.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: "Try AI detection, provider estimates and patch heatmaps"
tags:
  - image-classification
  - ai-image-detector
  - ai-image-detection
  - image-forensics
  - explainability
  - onnx
  - cpu
models:
  - wiltodelta/raiw-source-classify
  - wiltodelta/ai-image-detector
---

# RAIW Source Classify (`wiltodelta/raiw-source-classify`)

Check an image for AI generation on CPU. Select a sample to see the detector score, estimated provider and patch heatmap. The model can return `unknown` for the provider even when it detects AI.

The landscape and animal examples are resized JPEG copies of [GPT Image 1 Mini exports](https://github.com/wiltodelta/remove-ai-watermarks/tree/main/data/evaluations/engine-selection/originals/openai) (00 and 03). The sine and cosine chart was drawn with Pillow.

The [benchmark results](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard/blob/main/data/leaderboard.json) report both false alarms and missed generations. The heatmap shows patch scores on the model input, including padding. It cannot establish which pixels were edited or verify provenance.

The hosted demo processes uploads on the Space server. For private images, install the classifier locally and run `raiw-source-classify image.jpg --json --heatmap`.

- **PyPI:** `pip install raiw-source-classify`
- **Docker HTTP API:** `docker run -p 8000:8000 ghcr.io/wiltodelta/raiw-source-classify:latest`
- **Weights & model card:** [`wiltodelta/raiw-source-classify`](https://huggingface.co/wiltodelta/raiw-source-classify)
- **20-detector benchmark:** [`wiltodelta/ai-image-detector-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard)
- **GitHub:** [`wiltodelta/raiw-source-classify`](https://github.com/wiltodelta/raiw-source-classify)
- **Project page & hosted tools:** [`wiltodelta.com/projects/raiw-source-classify`](https://wiltodelta.com/projects/raiw-source-classify/) · [`raiw.cc`](https://raiw.cc) · by [Victor Kuznetsov](https://wiltodelta.com/)
