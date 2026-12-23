---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-12b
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
  - gemma4
  - multilingual
  - remove-ai-watermarks
model-index:
  - name: wiltodelta/ai-text-humanizer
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

# RAIW Factual AI Text Humanizer 12B - GGUF (`gemma4-12b-v11-2-dpo`)

Official GGUF quantizations of [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b) (`google/gemma-4-12B-it`, Apache-2.0) for **Ollama**, **`llama.cpp`**, and **LM Studio** (mirrored identically at [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) and [`wiltodelta/raiw-text-rewriter-12b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-GGUF)).

Rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) into natural human cadence in **1 shot** while preserving concrete facts, numbers, dates, and Markdown structure (`0.991` Non-EN bidirectional NLI, `15/20` (75.0%) Human conversion on AI-flagged blind held-out texts in live GPTZero 5.0b, and `6/28` strict `Human + NLI>=0.80 + num_exact` on the 28-text adversarial H2H suite).

![RAIW Text Rewriter 12B AI text humanizer benchmark card](humanizer-card.png)

## Quickstart (Ollama, 1 command)

```bash
ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M
```

Or pull from the canonical GGUF repo (or build from the bundled [`Modelfile`](Modelfile)):

```bash
ollama run hf.co/wiltodelta/raiw-text-rewriter-12b-GGUF:Q4_K_M
```

## Available files

| File | Quantization | Size | Recommended RAM / VRAM |
| --- | --- | ---: | ---: |
| `raiw-text-rewriter-12b-v11-Q4_K_M.gguf` | `Q4_K_M` (4-bit) | 6.9 GiB | 10 GB+ |
| `raiw-text-rewriter-12b-v11-Q8_0.gguf` | `Q8_0` (8-bit) | 11.8 GiB | 16 GB+ |

## Links

- **Full `bf16` weights & benchmarks:** [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **Legacy Qwen3.5-9B / Compact 4B:** [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) / [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b)
- **GitHub (CLI & library):** [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
