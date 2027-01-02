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
model-index:
  - name: wiltodelta/raiw-text-rewriter-4b-GGUF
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
            value: 99.8
          - name: All-Language Bidirectional NLI (mDeBERTa-v3, N=28)
            type: accuracy
            value: 91.0
          - name: EN12 Exact Numeric Preservation (N=12)
            type: accuracy
            value: 75.0
          - name: API-Mode Exact Numeric & List Preservation (N=18)
            type: accuracy
            value: 100.0
---

# AI Text Humanizer 4B GGUF

| Draft | Hand-edited example |
| --- | --- |
| On May 6, 2025, Mina Park conducted a review of 40 applications. Of those, 25% required a second review. | On May 6, 2025, Mina Park reviewed 40 applications. Of those, 25% needed a second look. |

Both versions say **Mina Park** reviewed **40** applications on **May 6, 2025**.
The **25%** refers to applications that needed another review. Check that the
rewrite keeps that distinction. Saying the second review already happened
would change the meaning even if every number matched. Either model can make mistakes.

Choose 4B when memory is tight. On an 8 GB Mac, start with [4-bit MLX](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit) and a short draft.

Official GGUF quantizations of [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) (`google/gemma-4-E4B-it`, Apache-2.0) for **Ollama**, **`llama.cpp`**, and **LM Studio**. Start with Q4_K_M for the smaller download.

The bundled [Modelfile](Modelfile) uses Q4_K_M.

## Run with Ollama

```bash
ollama run wiltodelta/ai-text-humanizer:4b "On May 6, 2025, Mina Park conducted a review of 40 applications. Of those, 25% required a second review."
```

| File | Quantization | Size | Recommended RAM / VRAM |
| --- | --- | ---: | ---: |
| `raiw-text-rewriter-e4b-v11-Q4_K_M.gguf` | `Q4_K_M` (4-bit) | 4.94 GiB | 8 GB+ |
| `raiw-text-rewriter-e4b-v11-Q8_0.gguf` | `Q8_0` (8-bit) | 7.43 GiB | 12 GB+ |

- **Ollama Registry:** [`ollama.com/wiltodelta/ai-text-humanizer:4b`](https://ollama.com/wiltodelta/ai-text-humanizer:4b)
- **Interactive benchmark & demo:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **Apple Silicon MLX 4-bit (3.94 GiB):** [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)
- **Flagship 12B GGUF:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
- **Project page & hosted tools:** [`wiltodelta.com/projects/ai-text-humanizer`](https://wiltodelta.com/projects/ai-text-humanizer/) · [`raiw.cc`](https://raiw.cc)

Checkpoint `gemma4-e4b-v11-2-dpo` (Apache-2.0). Made by [Victor Kuznetsov](https://wiltodelta.com/).
