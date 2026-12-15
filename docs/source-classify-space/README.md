---
title: AI Image Detector & 10-Provider Classifier (raiw-source-classify)
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.25.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: "CPU AI image detector & 10-generator attribution (0% FPR)"
models:
  - wiltodelta/raiw-source-classify
  - wiltodelta/ai-image-detector
---

# RAIW Source Classify (`wiltodelta/raiw-source-classify`)

Interactive CPU demo for the compact, Apache-2.0, pickle-free (ONNX, no PyTorch) AI image detector and 10-provider generator/version classifier.

- **PyPI:** `pip install raiw-source-classify`
- **Docker HTTP API:** `docker run -p 8000:8000 ghcr.io/wiltodelta/raiw-source-classify:latest`
- **Weights & model card:** [`wiltodelta/raiw-source-classify`](https://huggingface.co/wiltodelta/raiw-source-classify)
- **20-detector benchmark:** [`wiltodelta/ai-image-detector-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard)
- **GitHub:** [`wiltodelta/raiw-source-classify`](https://github.com/wiltodelta/raiw-source-classify)
