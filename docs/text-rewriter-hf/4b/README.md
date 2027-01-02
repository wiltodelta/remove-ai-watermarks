---
license: apache-2.0
base_model: google/gemma-4-E4B-it
library_name: transformers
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
  - ai-humanizer
  - ai-text-humanizer
  - text-rewriting
  - factual-style-transfer
  - ai-watermark-removal
  - dpo
  - gemma4
  - mlx
  - gguf
  - multilingual
  - compact
  - remove-ai-watermarks
model-index:
  - name: wiltodelta/raiw-text-rewriter-4b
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

# AI Text Humanizer 4B

| Draft | Hand-edited example |
| --- | --- |
| On May 6, 2025, Mina Park conducted a review of 40 applications. Of those, 25% required a second review. | On May 6, 2025, Mina Park reviewed 40 applications. Of those, 25% needed a second look. |

Both versions say **Mina Park** reviewed **40** applications on **May 6, 2025**.
The **25%** refers to applications that needed another review. Check that the
rewrite keeps that distinction. Saying the second review already happened
would change the meaning even if every number matched. Either model can make mistakes.

Choose 4B when memory is tight. On an 8 GB Mac, start with [4-bit MLX](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit) and a short draft.

Use these original bf16 weights with Transformers. For the CLI, install Python 3.11-3.14 and save your text as `draft.md`. Choose one setup below.

**Quantized builds:**
- **Apple Silicon MLX (`4-bit`, 3.94 GiB):** [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)
- **GGUF (`Q4_K_M` 4.94 GiB, `Q8_0` 7.43 GiB + Ollama `Modelfile`):** [`wiltodelta/raiw-text-rewriter-4b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF)
- **Flagship 12B & Ollama:** [`ollama.com/wiltodelta/ai-text-humanizer`](https://ollama.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Interactive benchmark & demo:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
- **Project page & hosted tools:** [`wiltodelta.com/projects/ai-text-humanizer`](https://wiltodelta.com/projects/ai-text-humanizer/) · [`raiw.cc`](https://raiw.cc)

## Quickstart

```bash
# Apple Silicon 4-bit MLX (3.94 GiB, allow extra memory for context):
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx --rewriter-model wiltodelta/raiw-text-rewriter-4b-mlx-4bit

# Transformers bf16:
pip install "remove-ai-watermarks[text]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-model wiltodelta/raiw-text-rewriter-4b

# Ollama:
ollama run wiltodelta/ai-text-humanizer:4b
```

## Evaluation (1-Shot, 9 Languages)

- **28-text multilingual H2H (native):** **`0.910`** ALL bidirectional NLI (`mDeBERTa-v3`), **`0.998`** Non-EN NLI, **`9/12` (75%)** exact numbers on long real-world EN posts/blogs, and **`0.077`** mean Desklib AI probability.
- **18-document fact-masked API mode (`0.7 / 0.9`, RAIW guards):** **`18/18` (100%)** `doc_fact_ok`, **`18/18` (100%)** `num_exact`, **`18/18` (100%)** `list_preserved`, **`0`** full rejects, **`7`** candidate fact failures (3x fewer than `v7` at `21`), **`25.0%`** unrewritten spans, **`0.969`** NLI.

Checkpoint `gemma4-e4b-v11-2-dpo` (Apache-2.0). Made by [Victor Kuznetsov](https://wiltodelta.com/).
