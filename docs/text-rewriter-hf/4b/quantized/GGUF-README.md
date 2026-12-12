---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-4b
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
  - ollama
  - text-rewriting
  - qwen3.5
  - multilingual
  - remove-ai-watermarks
---

# RAIW Factual Text Rewriter 4B - GGUF (`qwen35-4b-v6-dpo`)

GGUF quantizations of [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) (`Qwen/Qwen3.5-4B`, Apache-2.0) for `llama.cpp`, Ollama, and LM Studio.

| File | Quantization | Size | Recommended RAM / VRAM |
| --- | --- | ---: | ---: |
| `raiw-text-rewriter-4b-v6-Q4_K_M.gguf` | `Q4_K_M` (4-bit) | 2.6 GiB | 4-6 GB+ |
| `raiw-text-rewriter-4b-v6-Q8_0.gguf` | `Q8_0` (8-bit) | 4.2 GiB | 6-8 GB+ |

```bash
ollama run hf.co/wiltodelta/raiw-text-rewriter-4b-GGUF:Q4_K_M
```
