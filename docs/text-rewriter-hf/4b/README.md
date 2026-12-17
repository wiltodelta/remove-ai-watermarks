---
license: apache-2.0
base_model: google/gemma-4-E4B-it
library_name: transformers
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
  - ai-humanizer
  - ai-text-humanizer
  - text-rewriting
  - factual-style-transfer
  - ai-watermark-removal
  - dpo
  - gemma4
  - mlx
  - gguf
  - multilingual
  - compact
  - remove-ai-watermarks
---

# RAIW Factual AI Text Humanizer E4B (`gemma4-e4b-v11-2-dpo`)

Compact open-weight (`bf16`, Apache-2.0) **Google Gemma-4-E4B** factual prose
rewriter trained with the exact same completion-only 9-language SFT + fact- and
Markdown-filtered structural DPO pipeline as
[`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b).
Designed for **8-16 GB Apple Silicon Macs**, fast local inference, and low-cost serving.

**Quantized builds:**
- **Apple Silicon MLX (`4-bit`, 3.94 GiB):** [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)
- **GGUF (`Q4_K_M` 4.94 GiB, `Q8_0` 7.43 GiB + Ollama `Modelfile`):** [`wiltodelta/raiw-text-rewriter-4b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF)
- **Flagship 12B & Ollama:** [`ollama.com/wiltodelta/ai-text-humanizer`](https://ollama.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Interactive benchmark & demo:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)

## Quickstart

```bash
# Apple Silicon 4-bit MLX (3.94 GiB, runs on 8 GB+ Macs):
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx --rewriter-model wiltodelta/raiw-text-rewriter-4b-mlx-4bit

# Transformers bf16:
pip install "remove-ai-watermarks[text]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-model wiltodelta/raiw-text-rewriter-4b

# Ollama:
ollama run wiltodelta/ai-text-humanizer:4b
```

## Evaluation (1-Shot, 9 Languages)

- **28-text multilingual H2H (native):** **`0.910`** ALL bidirectional NLI (`mDeBERTa-v3`), **`0.998`** Non-EN NLI, **`9/12` (75%)** exact numbers on long real-world EN posts/blogs, and **`0.077`** mean Desklib AI probability.
- **18-document fact-masked API mode (`0.7 / 0.9`, RAIW guards):** **`18/18` (100%)** `doc_fact_ok`, **`18/18` (100%)** `num_exact`, **`18/18` (100%)** `list_preserved`, **`0`** full rejects, **`7`** candidate fact failures (3x fewer than `v7` at `21`), **`25.0%`** unrewritten spans, **`0.969`** NLI.
