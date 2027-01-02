---
license: apache-2.0
base_model: wiltodelta/raiw-text-rewriter-12b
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
  - humanizer
  - ai-humanizer
  - ai-text-humanizer
  - mlx
  - apple-silicon
  - 4-bit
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
  - name: wiltodelta/raiw-text-rewriter-12b-mlx-4bit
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

# AI Text Humanizer 12B MLX 4-bit

| Draft | Hand-edited example |
| --- | --- |
| On May 6, 2025, Mina Park conducted a review of 40 applications. Of those, 25% required a second review. | On May 6, 2025, Mina Park reviewed 40 applications. Of those, 25% needed a second look. |

Both versions say **Mina Park** reviewed **40** applications on **May 6, 2025**.
The **25%** refers to applications that needed another review. Check that the
rewrite keeps that distinction. Saying the second review already happened
would change the meaning even if every number matched. Either model can make mistakes.

Budget about 10 GB for 12B at 4 bits. On an 8 GB machine, try [4B](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) with a short draft.

Apple Silicon 4-bit (`q_bits=4, q_group_size=64`, `4.501 bpw`, **6.27 GiB**) MLX quantization of [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b) (`google/gemma-4-12B-it`, Apache-2.0) built with `mlx-lm`.

Use macOS on Apple silicon with Python 3.11-3.14. Save the draft as `draft.md`.

```bash
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx
```

![RAIW Text Rewriter 12B AI text humanizer benchmark card](humanizer-card.png)

- **Live demo (ZeroGPU):** [`wiltodelta/ai-text-humanizer` Space](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **GGUF for Ollama / `llama.cpp`:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **Full `bf16` weights & benchmarks:** [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Compact 4B MLX:** [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
- **Project page & hosted tools:** [`wiltodelta.com/projects/ai-text-humanizer`](https://wiltodelta.com/projects/ai-text-humanizer/) · [`raiw.cc`](https://raiw.cc)

## Release history

For new Apple silicon runs, use this **Gemma 4 12B** MLX build or compact **Gemma 4 E4B** ([`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)). The earlier **Qwen3.5-9B** checkpoints ([`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b), [`wiltodelta/raiw-text-rewriter-9b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit)) remain archived for reproducing prior evaluations.

Checkpoint `gemma4-12b-v11-2-dpo` (Apache-2.0). Made by [Victor Kuznetsov](https://wiltodelta.com/).
