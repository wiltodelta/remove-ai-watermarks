---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-9b
base_model_relation: quantized
library_name: gguf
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
  - gguf
  - llama.cpp
  - text-rewriting
  - factual-style-transfer
  - ai-watermark-removal
  - qwen3.5
  - multilingual
  - remove-ai-watermarks
---

# RAIW Factual Text Rewriter 9B - GGUF (`qwen35-9b-v5-dpo`)

GGUF quantizations of [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) (`Qwen/Qwen3.5-9B`, Apache-2.0) for `llama.cpp`, Ollama, and LM Studio.

## Available files

| File | Quantization | Size | Recommended RAM / VRAM |
| --- | --- | ---: | ---: |
| `raiw-text-rewriter-9b-v5-Q4_K_M.gguf` | `Q4_K_M` (4-bit) | 5.3 GiB | 8 GB+ |
| `raiw-text-rewriter-9b-v5-Q8_0.gguf` | `Q8_0` (8-bit) | 8.9 GiB | 12 GB+ |

## Usage (`llama.cpp`)

Use the ChatML template with thinking disabled (`enable_thinking=false`), `temperature=0.7`, `top_p=0.9`, and context up to `4096` tokens. See the base model card [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) for full architecture, 9-language benchmarks, and intended use.
