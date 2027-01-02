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
datasets:
  - wiltodelta/ai-text-humanizer-bench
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

# AI Text Humanizer 12B GGUF

| Draft | Hand-edited example |
| --- | --- |
| On May 6, 2025, Mina Park conducted a review of 40 applications. Of those, 25% required a second review. | On May 6, 2025, Mina Park reviewed 40 applications. Of those, 25% needed a second look. |

Both versions say **Mina Park** reviewed **40** applications on **May 6, 2025**.
The **25%** refers to applications that needed another review. Check that the
rewrite keeps that distinction. Saying the second review already happened
would change the meaning even if every number matched. Either model can make mistakes.

Budget about 10 GB for 12B at 4 bits. On an 8 GB machine, try [4B](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) with a short draft.

Official GGUF quantizations of [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b) (`google/gemma-4-12B-it`, Apache-2.0) for **Ollama**, **`llama.cpp`**, and **LM Studio**. Start with Q4_K_M for the smaller download, or [try the live demo](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer) in your browser.

The bundled [Modelfile](Modelfile) uses Q4_K_M.

## Run with Ollama

```bash
ollama run wiltodelta/ai-text-humanizer "On May 6, 2025, Mina Park conducted a review of 40 applications. Of those, 25% required a second review."
```

For the smaller model, run `ollama run wiltodelta/ai-text-humanizer:4b`. To pull 12B from Hugging Face, run `ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M`.

## Available files

| File | Quantization | Size | Recommended RAM / VRAM |
| --- | --- | ---: | ---: |
| `raiw-text-rewriter-12b-v11-Q4_K_M.gguf` | `Q4_K_M` (4-bit) | 6.9 GiB | 10 GB+ |
| `raiw-text-rewriter-12b-v11-Q8_0.gguf` | `Q8_0` (8-bit) | 11.8 GiB | 16 GB+ |

![RAIW Text Rewriter 12B AI text humanizer benchmark card](humanizer-card.png)

## Links

- **Live demo (ZeroGPU):** [`wiltodelta/ai-text-humanizer` Space](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **Ollama Registry:** [`ollama.com/wiltodelta/ai-text-humanizer`](https://ollama.com/wiltodelta/ai-text-humanizer)
- **Full `bf16` weights & benchmarks:** [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
- **Apple Silicon MLX 4-bit:** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **Interactive benchmark & dataset:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer-bench`](https://huggingface.co/datasets/wiltodelta/ai-text-humanizer-bench)
- **Compact 4B:** [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b) · [`wiltodelta/raiw-text-rewriter-4b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF)
- **GitHub:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks)
- **Project page & hosted tools:** [`wiltodelta.com/projects/ai-text-humanizer`](https://wiltodelta.com/projects/ai-text-humanizer/) · [`raiw.cc`](https://raiw.cc)

## Release history

For new local runs, use this **Gemma 4 12B** GGUF build or compact **Gemma 4 E4B** ([`wiltodelta/raiw-text-rewriter-4b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF)). The earlier **Qwen3.5-9B** checkpoints ([`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)) remain archived for reproducing prior evaluations.

Checkpoint `gemma4-12b-v11-2-dpo` (Apache-2.0). Made by [Victor Kuznetsov](https://wiltodelta.com/).
