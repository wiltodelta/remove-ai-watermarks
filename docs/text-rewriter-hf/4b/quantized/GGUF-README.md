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
datasets:
  - wiltodelta/ai-text-humanizer-bench
tags:
  - humanizer
  - ai-text-humanizer
  - gguf
  - llama.cpp
  - ollama
  - gemma4
  - multilingual
  - compact
  - remove-ai-watermarks
---

# RAIW Factual AI Text Humanizer E4B - GGUF (`gemma4-e4b-v11-2-dpo`)

Official GGUF quantizations of [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) (`google/gemma-4-E4B-it`, Apache-2.0) for **Ollama**, **`llama.cpp`**, and **LM Studio**.

```bash
ollama run wiltodelta/ai-text-humanizer:4b
```

| File | Quantization | Size | Recommended RAM / VRAM |
| --- | --- | ---: | ---: |
| `raiw-text-rewriter-e4b-v11-Q4_K_M.gguf` | `Q4_K_M` (4-bit) | 4.94 GiB | 8 GB+ |
| `raiw-text-rewriter-e4b-v11-Q8_0.gguf` | `Q8_0` (8-bit) | 7.43 GiB | 12 GB+ |

- **Ollama Registry:** [`ollama.com/wiltodelta/ai-text-humanizer:4b`](https://ollama.com/wiltodelta/ai-text-humanizer:4b)
- **Interactive benchmark & demo:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **Apple Silicon MLX 4-bit (3.94 GiB):** [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)
- **Flagship 12B GGUF:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
