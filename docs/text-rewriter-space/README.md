---
title: AI Text Humanizer (9-Language Factual Rewriter, Qwen3.5-9B)
emoji: ✍️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.25.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: "Apache-2.0 9-language factual AI text humanizer (Qwen3.5-9B)"
models:
  - wiltodelta/ai-text-humanizer
  - wiltodelta/raiw-text-rewriter-9b
  - wiltodelta/raiw-text-rewriter-9b-GGUF
  - wiltodelta/raiw-text-rewriter-9b-mlx-4bit
---

# AI Text Humanizer (`wiltodelta/ai-text-humanizer`)

Interactive ZeroGPU demo for the Apache-2.0, 9-language factual AI text humanizer (`Qwen3.5-9B`, `qwen35-9b-v9-dpo`).

- **Benchmark (`v9-dpo`, 115 passages across 35 domains & 9 languages):** `98.3%` exact numeric fidelity, `93.9%` strict LLM fact-preservation pass across English, Russian, German, French, Spanish, Portuguese, Chinese, Japanese, and Korean.
- **Run locally with Ollama (5.3 GiB GGUF):** `ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M`
- **GGUF weights:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **Full bf16 weights:** [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-9b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)
