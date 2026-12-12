---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-4b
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
  - qwen3.5
  - multilingual
  - remove-ai-watermarks
---

# RAIW Factual Text Rewriter 4B - MLX 4-bit (`qwen35-4b-v6-dpo`)

Apple Silicon 4-bit (`q_bits=4, q_group_size=64`, **2.22 GiB**) MLX quantization of [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) (`Qwen/Qwen3.5-4B`, Apache-2.0) built with `mlx-lm`.

```bash
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md \
  --rewriter-backend mlx \
  --rewriter-model wiltodelta/raiw-text-rewriter-4b-mlx-4bit
```
