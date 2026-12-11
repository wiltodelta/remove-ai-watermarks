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
  - mlx
  - apple-silicon
  - 4-bit
  - text-rewriting
  - factual-style-transfer
  - ai-watermark-removal
  - qwen3.5
  - multilingual
  - remove-ai-watermarks
---

# RAIW Factual Text Rewriter 9B - MLX 4-bit (`qwen35-9b-v5-dpo`)

Apple Silicon 4-bit (`q_bits=4, q_group_size=64`) MLX quantization of [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) (`Qwen/Qwen3.5-9B`, Apache-2.0) built with `mlx-lm`.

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

See the base model card [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) for full architecture, 9-language benchmarks, and intended use.
