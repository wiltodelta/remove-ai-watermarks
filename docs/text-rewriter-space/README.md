---
title: AI Text Humanizer (9-Language Factual Rewriter, Gemma-4-12B)
emoji: ✍️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.25.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: "Apache-2.0 9-language AI text humanizer (Gemma-4-12B)"
tags:
  - text-generation
  - text-rewriting
  - multilingual
language: [en, ru, de, fr, es, pt, zh, ja, ko]
models:
  - wiltodelta/ai-text-humanizer
  - wiltodelta/raiw-text-rewriter-12b
  - wiltodelta/raiw-text-rewriter-12b-mlx-4bit
  - wiltodelta/raiw-text-rewriter-4b
  - wiltodelta/raiw-text-rewriter-4b-GGUF
  - wiltodelta/raiw-text-rewriter-4b-mlx-4bit
---

# AI Text Humanizer (`wiltodelta/ai-text-humanizer`)

Choose a language to see a fictional passage and a hand-edited rewrite. Click **Rewrite** to generate a fresh version with Gemma-4-12B (`gemma4-12b-v11-2-dpo`) on ZeroGPU. Use the copy button to copy the plain text.

The comparison strikes out deletions and underlines additions. It counts numeric strings and exact, case-sensitive substrings you list, including names and written dates. Check the meaning yourself. A rewrite can swap two values or reverse a claim while keeping every count unchanged.

[Compare models](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) on the [multilingual benchmark](https://huggingface.co/datasets/wiltodelta/ai-text-humanizer-bench).

## Run locally

- **Run locally with Ollama (6.9 GiB GGUF):** `ollama run wiltodelta/ai-text-humanizer` (or `ollama run wiltodelta/ai-text-humanizer:4b` for the [compact model](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF))
- **Ollama Registry:** [`ollama.com/wiltodelta/ai-text-humanizer`](https://ollama.com/wiltodelta/ai-text-humanizer)
- **GGUF weights:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **Full bf16 weights:** [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
- **Project page & hosted tools:** [`wiltodelta.com/projects/ai-text-humanizer`](https://wiltodelta.com/projects/ai-text-humanizer/) · [`raiw.cc`](https://raiw.cc) · by [Victor Kuznetsov](https://wiltodelta.com/)
