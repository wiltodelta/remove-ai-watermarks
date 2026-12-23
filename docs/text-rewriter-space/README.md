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
models:
  - wiltodelta/ai-text-humanizer
  - wiltodelta/raiw-text-rewriter-12b
  - wiltodelta/raiw-text-rewriter-12b-GGUF
  - wiltodelta/raiw-text-rewriter-12b-mlx-4bit
---

# AI Text Humanizer (`wiltodelta/ai-text-humanizer`)

Interactive ZeroGPU demo for the Apache-2.0, 9-language factual AI text humanizer (`google/gemma-4-12B-it`, `gemma4-12b-v11-2-dpo`).

- **Benchmark (`gemma4-12b-v11-2-dpo`):** `0.991` Non-EN bidirectional NLI across 9 languages, `15/20` (75.0%) Human conversion on AI-flagged blind held-out texts in live GPTZero 5.0b, and `6/28` strict `Human + NLI>=0.80 + num_exact` on the adversarial 28-text H2H suite (`30/68` combined vs `28/68` for `Smaug`).
- **Run locally with Ollama (6.9 GiB GGUF):** `ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M`
- **GGUF weights:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **Full bf16 weights:** [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)
