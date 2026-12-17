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
  - wiltodelta/raiw-text-rewriter-12b-mlx-4bit
---

# AI Text Humanizer (`wiltodelta/ai-text-humanizer`)

Interactive ZeroGPU demo for the Apache-2.0, 9-language factual AI text humanizer (`google/gemma-4-12B-it`, `gemma4-12b-v11-2-dpo`).

- **Benchmark (`gemma4-12b-v11-2-dpo`):** `0.991` Non-EN bidirectional NLI across 9 languages, `18/18` exact numeric and list preservation in fact-masked API mode (`fact_fail = 8` vs `21` on `v7`, `17.3%` unrewritten spans vs `28.2%` on `v7`), and `6/12` (50%) live GPTZero 5.0b Human rate (`3/12` strict `Human + NLI>=0.80 + num_exact`, 3x `v7` and `#1 HF`).
- **Run locally with Ollama (6.9 GiB GGUF):** `ollama run wiltodelta/ai-text-humanizer` (or `:4b` for 8 GB machines)
- **Ollama Registry:** [`ollama.com/wiltodelta/ai-text-humanizer`](https://ollama.com/wiltodelta/ai-text-humanizer)
- **Interactive leaderboard:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard)
- **GGUF weights:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **Full bf16 weights:** [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)
