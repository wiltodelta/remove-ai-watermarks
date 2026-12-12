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

Interactive ZeroGPU demo for the Apache-2.0, 9-language factual AI text humanizer (`Qwen3.5-9B`, `qwen35-9b-v5-dpo`).

- **Benchmark:** `69/69 (100.0%)` live GPTZero 5.0b Human across English, Russian, Spanish, French, German, Italian, Portuguese, Polish, and Dutch (`97.2%` exact numeric fidelity, `0.957` median cosine similarity).
- **Run locally with Ollama (5.3 GiB GGUF):** `ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M`
- **GGUF weights:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **Full bf16 weights:** [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-9b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)
