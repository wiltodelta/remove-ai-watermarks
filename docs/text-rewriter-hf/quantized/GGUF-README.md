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
  - humanizer
  - ai-humanizer
  - ai-text-humanizer
  - gguf
  - llama.cpp
  - ollama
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
  - name: wiltodelta/ai-text-humanizer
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

# RAIW Factual AI Text Humanizer 9B - GGUF (`qwen35-9b-v5-dpo`)

Official GGUF quantizations of [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) (`Qwen/Qwen3.5-9B`, Apache-2.0) for **Ollama**, **`llama.cpp`**, and **LM Studio** (mirrored identically at [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) and [`wiltodelta/raiw-text-rewriter-9b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-GGUF)).

Rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) into natural human cadence in **1 shot** while preserving **97.2%** of exact numbers (`98.3%` broad EN, `100%` on `DE/ES/PT/FR/ZH/KO`) and scoring **69/69 (100%) Human** on live GPTZero Model 5.0b (`0.0002` median AI probability).

![RAIW Text Rewriter 9B AI text humanizer benchmark card](humanizer-card.png)

## Quickstart (Ollama, 1 command)

```bash
ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M
```

Or pull from the canonical GGUF repo:

```bash
ollama run hf.co/wiltodelta/raiw-text-rewriter-9b-GGUF:Q4_K_M
```

## Available files

| File | Quantization | Size | Recommended RAM / VRAM |
| --- | --- | ---: | ---: |
| `raiw-text-rewriter-9b-v5-Q4_K_M.gguf` | `Q4_K_M` (4-bit) | 5.3 GiB | 8 GB+ |
| `raiw-text-rewriter-9b-v5-Q8_0.gguf` | `Q8_0` (8-bit) | 8.9 GiB | 12 GB+ |

## Usage (`llama.cpp` / LM Studio)

Use the ChatML template with thinking disabled (`enable_thinking=false`), `temperature=0.7`, `top_p=0.9`, and context up to `4096` tokens.

- **Full `bf16` weights & 9-language benchmarks:** [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-9b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit)
- **GitHub (CLI & examples):** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)
