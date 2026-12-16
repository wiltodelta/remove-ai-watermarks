---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-12b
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
tags:
  - humanizer
  - ai-humanizer
  - ai-text-humanizer
  - mlx
  - apple-silicon
  - 4-bit
  - text-rewriting
  - rewriting
  - paraphrase
  - style-transfer
  - factual-style-transfer
  - ai-watermark-removal
  - gptzero
  - gemma4
  - multilingual
  - remove-ai-watermarks
model-index:
  - name: wiltodelta/raiw-text-rewriter-12b-mlx-4bit
    results:
      - task:
          type: text-generation
          name: Factual AI Text Humanization (9 Languages)
        dataset:
          name: RAIW 28-Text H2H + 18-Doc Multilingual API Suite (v11)
          type: raiw-text-v11-gemma4
        metrics:
          - name: Non-EN Bidirectional NLI (mDeBERTa-v3)
            type: accuracy
            value: 99.1
          - name: API-Mode Exact Numeric & List Preservation (N=18)
            type: accuracy
            value: 100.0
          - name: Live GPTZero 5.0b Human Rate (Real Long Posts & Blogs, N=12)
            type: accuracy
            value: 50.0
---

# RAIW Factual AI Text Humanizer 12B - MLX 4-bit (`gemma4-12b-v11-2-dpo`)

Apple Silicon 4-bit (`q_bits=4, q_group_size=64`, `4.501 bpw`, **6.27 GiB**) MLX quantization of [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b) (`google/gemma-4-12B-it`, Apache-2.0) built with `mlx-lm`. Automatically selected by `remove-ai-watermarks text invisible --rewriter-backend mlx`.

Rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) into natural human cadence in **1 shot** while preserving concrete facts, numbers, dates, and Markdown structure (`0.991` Non-EN bidirectional NLI, `18/18` exact numbers and lists in API mode).

![RAIW Text Rewriter 12B AI text humanizer benchmark card](humanizer-card.png)

## Quickstart (Apple Silicon)

```bash
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx
```

- **GGUF for Ollama / `llama.cpp`:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) / [`wiltodelta/raiw-text-rewriter-12b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-GGUF)
- **Full `bf16` weights & benchmarks:** [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Legacy Qwen3.5-9B / Compact 4B MLX:** [`wiltodelta/raiw-text-rewriter-9b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit) / [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)
- **GitHub (CLI & library):** [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
