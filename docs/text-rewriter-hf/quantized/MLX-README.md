---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-9b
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
  - qwen3.5
  - multilingual
  - remove-ai-watermarks
model-index:
  - name: wiltodelta/raiw-text-rewriter-9b-mlx-4bit
    results:
      - task:
          type: text-generation
          name: Factual AI Text Humanization (9 Languages, 35 Domains)
        dataset:
          name: Held-Out 35-Domain 9-Language Benchmark (v6)
          type: raiw-text-115-9lang-v6
        metrics:
          - name: Strict LLM Fact Judge Pass Rate (9 languages, N=115)
            type: accuracy
            value: 93.9
          - name: Exact Numeric Fidelity (9 languages, N=115)
            type: accuracy
            value: 98.3
          - name: Live GPTZero 5.0b Human Rate (12 EN domains, N=22)
            type: accuracy
            value: 95.5
---

# RAIW Factual AI Text Humanizer 9B - MLX 4-bit (`qwen35-9b-v6-dpo`)

Apple Silicon 4-bit (`q_bits=4, q_group_size=64`, **4.69 GiB**) MLX quantization of [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) (`Qwen/Qwen3.5-9B`, Apache-2.0) built with `mlx-lm`. Automatically selected by `remove-ai-watermarks text invisible --rewriter-backend mlx`.

Rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) and **35 domains** into natural human cadence in **1 shot** while preserving **98.3%** of exact numbers and **93.9%** strict factual fidelity.

![RAIW Text Rewriter 9B AI text humanizer benchmark card](humanizer-card.png)

## Quickstart (Apple Silicon)

```bash
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx
```

- **GGUF for Ollama / `llama.cpp`:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) / [`wiltodelta/raiw-text-rewriter-9b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-GGUF)
- **Full `bf16` weights & 9-language benchmarks:** [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)
- **Compact 4B MLX 4-bit (2.22 GiB):** [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)
- **GitHub (CLI & examples):** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)
