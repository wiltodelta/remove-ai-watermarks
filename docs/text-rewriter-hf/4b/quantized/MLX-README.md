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
datasets:
  - wiltodelta/ai-text-humanizer-bench
tags:
  - humanizer
  - ai-text-humanizer
  - mlx
  - apple-silicon
  - 4-bit
  - gemma4
  - multilingual
  - compact
  - remove-ai-watermarks
model-index:
  - name: wiltodelta/raiw-text-rewriter-4b-mlx-4bit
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

# AI Text Humanizer 4B MLX 4-bit

| Draft | Hand-edited example |
| --- | --- |
| On May 6, 2025, Mina Park conducted a review of 40 applications. Of those, 25% required a second review. | On May 6, 2025, Mina Park reviewed 40 applications. Of those, 25% needed a second look. |

Both versions say **Mina Park** reviewed **40** applications on **May 6, 2025**.
The **25%** refers to applications that needed another review. Check that the
rewrite keeps that distinction. Saying the second review already happened
would change the meaning even if every number matched. Either model can make mistakes.

Choose 4B when memory is tight. On an 8 GB Mac, start with [4-bit MLX](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit) and a short draft.

Compact Apple Silicon 4-bit (`q_bits=4, q_group_size=64`, **3.94 GiB**) MLX quantization of [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) (`google/gemma-4-E4B-it`, Apache-2.0).

Use macOS on Apple silicon with Python 3.11-3.14. Save the draft as `draft.md`.

```bash
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx --rewriter-model wiltodelta/raiw-text-rewriter-4b-mlx-4bit
```

- **Interactive benchmark & demo:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **GGUF for Ollama / `llama.cpp`:** [`ollama.com/wiltodelta/ai-text-humanizer:4b`](https://ollama.com/wiltodelta/ai-text-humanizer:4b) · [`wiltodelta/raiw-text-rewriter-4b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF)
- **Full `bf16` weights & benchmarks:** [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b)
- **Flagship 12B MLX 4-bit (6.27 GiB):** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
- **Project page & hosted tools:** [`wiltodelta.com/projects/ai-text-humanizer`](https://wiltodelta.com/projects/ai-text-humanizer/) · [`raiw.cc`](https://raiw.cc)

Checkpoint `gemma4-e4b-v11-2-dpo` (Apache-2.0). Made by [Victor Kuznetsov](https://wiltodelta.com/).
