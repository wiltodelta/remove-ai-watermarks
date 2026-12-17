---
title: Open Factual AI Text Humanizer Leaderboard
emoji: ✍️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: "Open factual AI text humanizer benchmark across 9 languages"
models:
  - wiltodelta/ai-text-humanizer
  - wiltodelta/raiw-text-rewriter-12b
  - wiltodelta/raiw-text-rewriter-12b-mlx-4bit
  - wiltodelta/raiw-text-rewriter-4b
  - wiltodelta/raiw-text-rewriter-4b-GGUF
  - abacusai/Smaug-Humanizer
  - jialinyyzz/humanizer
datasets:
  - wiltodelta/ai-text-humanizer-bench
---

# Open Factual AI Text Humanizer Leaderboard

1-shot factual humanization benchmark across **9 languages** (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`), comparing open-weight Gemma-4 and Qwen3.5 humanizers on **live GPTZero 5.0b (`2026-11-04-base`)**, **bidirectional `mDeBERTa-v3` NLI**, **exact numeric fidelity**, and **18-doc fact-masked API reliability**.

- **Benchmark dataset:** [`wiltodelta/ai-text-humanizer-bench`](https://huggingface.co/datasets/wiltodelta/ai-text-humanizer-bench)
- **ZeroGPU live demo:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **Run locally with Ollama:** `ollama run wiltodelta/ai-text-humanizer` ([`ollama.com/wiltodelta/ai-text-humanizer`](https://ollama.com/wiltodelta/ai-text-humanizer))

Made by [Victor Kuznetsov](https://wiltodelta.com/).
