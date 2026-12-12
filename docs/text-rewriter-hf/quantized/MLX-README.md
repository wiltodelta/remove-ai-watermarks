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
          name: Factual AI Text Humanization (9 Languages)
        dataset:
          name: Broad 180-Passage 9-Language Held-Out Benchmark
          type: raiw-text-180-9lang
        metrics:
          - name: Live GPTZero 5.0b Human Rate (EN + non-EN, N=69)
            type: accuracy
            value: 100.0
          - name: Exact Numeric Fidelity (9 languages, N=180)
            type: accuracy
            value: 97.2
          - name: Exact Numeric Fidelity (Broad EN, N=60)
            type: accuracy
            value: 98.3
---

# RAIW Factual AI Text Humanizer 9B - MLX 4-bit (`qwen35-9b-v5-dpo`)

Apple Silicon 4-bit (`q_bits=4, q_group_size=64`) MLX quantization of [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) (`Qwen/Qwen3.5-9B`, Apache-2.0) built with `mlx-lm`.

Rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) into natural human cadence in **1 shot** while preserving **97.2%** of exact numbers (`98.3%` broad EN) and scoring **69/69 (100%) Human** on live GPTZero Model 5.0b.

![RAIW Text Rewriter 9B AI text humanizer benchmark card](humanizer-card.png)

## Quickstart (Apple Silicon)

```bash
pip install mlx-lm
python -m mlx_lm.generate \
  --model wiltodelta/raiw-text-rewriter-9b-mlx-4bit \
  --temp 0.7 \
  --top-p 0.9 \
  --max-tokens 1600 \
  --prompt "Rewrite the passage below into natural, varied human prose while preserving every single fact, number, date, name, and technical claim."
```

- **GGUF for Ollama / `llama.cpp`:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) / [`wiltodelta/raiw-text-rewriter-9b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-GGUF)
- **Full `bf16` weights & 9-language benchmarks:** [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)
- **GitHub (CLI & examples):** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)
