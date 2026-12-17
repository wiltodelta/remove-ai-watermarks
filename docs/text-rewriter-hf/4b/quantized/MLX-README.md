---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-4b
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
language:
  - en
  - ru
  - de
  - fr
  - es
  - pt
  - zh
  - ja
  - ko
datasets:
  - wiltodelta/ai-text-humanizer-bench
tags:
  - humanizer
  - ai-text-humanizer
  - mlx
  - apple-silicon
  - 4-bit
  - gemma4
  - multilingual
  - compact
  - remove-ai-watermarks
---

# RAIW Factual AI Text Humanizer E4B - MLX 4-bit (`gemma4-e4b-v11-2-dpo`)

Compact Apple Silicon 4-bit (`q_bits=4, q_group_size=64`, **3.94 GiB**) MLX quantization of [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) (`google/gemma-4-E4B-it`, Apache-2.0). Fits comfortably on **8 GB+ Apple Silicon Macs** while preserving `0.998` Non-EN bidirectional NLI, `0.077` Desklib AI, and `18/18` exact numbers in API mode.

```bash
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx --rewriter-model wiltodelta/raiw-text-rewriter-4b-mlx-4bit
```

- **Interactive benchmark & demo:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **GGUF for Ollama / `llama.cpp`:** [`ollama.com/wiltodelta/ai-text-humanizer:4b`](https://ollama.com/wiltodelta/ai-text-humanizer:4b) · [`wiltodelta/raiw-text-rewriter-4b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF)
- **Full `bf16` weights & benchmarks:** [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b)
- **Flagship 12B MLX 4-bit (6.27 GiB):** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
