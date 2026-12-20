---
license: apache-2.0
base_model: google/gemma-4-12B-it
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
  - rewriting
  - paraphrase
  - style-transfer
  - factual-style-transfer
  - ai-watermark-removal
  - gptzero
  - dpo
  - gemma4
  - gguf
  - mlx
  - llama.cpp
  - ollama
  - multilingual
  - remove-ai-watermarks
model-index:
  - name: wiltodelta/raiw-text-rewriter-12b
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

# RAIW Factual AI Text Humanizer 12B (`gemma4-12b-v11-2-dpo`)

Open-weight (`bf16`, Apache-2.0) **Gemma-4-12B** factual prose rewriter trained
with completion-only 9-language SFT on cleaned pre-2022 human pairs + fact- and
Markdown-filtered deep structural DPO for
[`remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks).
It rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT,
ZH, JA, KO`) into natural human cadence in **1 shot** while preserving concrete
facts, numbers, dates, and Markdown structure (`0.991` Non-EN bidirectional NLI,
`18/18` exact numeric and list preservation in fact-masked API mode, and `3/12`
strict `Human + NLI>=0.80 + num_exact` passes on live GPTZero 5.0b).

![RAIW Text Rewriter 12B AI text humanizer benchmark card](humanizer-card.png)

**Quantized & compact builds:**
- **12B GGUF (`Q4_K_M` 6.9 GiB, `Q8_0` 11.8 GiB + Ollama):** [`ollama.com/wiltodelta/ai-text-humanizer`](https://ollama.com/wiltodelta/ai-text-humanizer) · [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer)
- **12B Apple Silicon MLX (`4-bit`, 6.27 GiB):** [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **Interactive benchmark & dataset:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) · [`wiltodelta/ai-text-humanizer-bench`](https://huggingface.co/datasets/wiltodelta/ai-text-humanizer-bench)
- **Legacy Qwen3.5-9B & Compact 4B:** [`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b) / [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b)

## Quickstart

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-wiltodelta%2Fraiw--text--rewriter--12b-yellow)](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)

With Ollama installed, run the 12B model or the smaller 4B model.

```bash
ollama run wiltodelta/ai-text-humanizer
ollama run wiltodelta/ai-text-humanizer:4b
```

```bash
pip install "remove-ai-watermarks[text]"
# Apple Silicon 4-bit MLX:
pip install "remove-ai-watermarks[text-mlx]"
```

```python
import remove_ai_watermarks as raiw

result = raiw.remove_text_invisible("draft.md", "clean.md")
print(result.rewritten_spans, result.model_id)
```

Command line (installed CLI or zero-setup `uv run` with `infer.py`):

```bash
remove-ai-watermarks text invisible draft.md -o clean.md
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx
uv run https://huggingface.co/wiltodelta/raiw-text-rewriter-12b/resolve/main/infer.py draft.md
```

## Model architecture

- **Base model:** `google/gemma-4-12B-it` (Apache-2.0, `bfloat16`, ~23.8 GiB weights).
- **Stage 1 (Completion-Only 9-Language SFT):** 2-epoch `bf16` LoRA (`r = 64`,
  `alpha = 128`, `lr = 1e-4`, `completion_only_loss = True`, `max_length = 2560`)
  on `1,182` strictly filtered `(AI -> authentic pre-2022 human)` pairs across
  **9 languages** (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`), gated by bidirectional
  `mDeBERTa-v3` NLI (`>= 0.88`), exact numeric fidelity, layout preservation,
  shallow-copy removal (`trigram_jaccard <= 0.35` on EN), and dual-mode
  (native + fact-masked API) prompt formatting (`eval_loss = 0.890`,
  `eval_mean_token_accuracy = 0.791`).
- **Stage 2 (Fact- & Markdown-Filtered Structural DPO):** 2-epoch `bf16` LoRA
  DPO (`r = 32`, `alpha = 64`, `beta = 0.10`, `lr = 6e-6`) on `341` clean pairs
  (`323` deep structural contrast pairs filtered to 100% exact numeric fidelity,
  list preservation, and zero invented Markdown prefixes + `18` fact-masked API
  pairs), reaching `0.886` reward accuracy and `+0.733` reward margin.
- **Inference settings:** Gemma-4 canonical template with system instruction
  folded into the user turn, `temperature = 1.0`, `top_p = 0.95`, `bfloat16`
  on CUDA/MPS (or `0.7 / 0.9` in fact-masked API mode).

## Evaluation

Evaluated **1-shot** (no Best-of-K reranking) head-to-head against our prior
Qwen3.5-9B models and top open-weight Gemma-4 / Qwen3.5 humanizers on:
1. **12 real-world long posts & blogs (live GPTZero Model 5.0b `2026-11-04-base` + `mDeBERTa-v3` NLI + exact numeric check)**
2. **28-text multilingual H2H suite** (`12` long real-world + `16` 9-language genre stress texts)
3. **18-document fact-masked API-mode suite** (`temperature = 0.7`, `top_p = 0.9`, RAIW `v0.93.7+` deterministic guards)

| Model (1-Shot) | Live **GPTZero 5.0b** Human | `mean_cgp` | Strict `Human + NLI>=0.80 + num` | `ALL NLI` (28) | `Non-EN NLI` | `EN12 num_exact` | `Desklib AI` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RAIW `gemma4-12b-v11-2-dpo` (this model)** | **6/12 (50.0%)** | **0.490** | **3/12** | **0.819** | **0.991** | **7/12** | **0.160** |
| `abacusai/Smaug-Humanizer` (12B Gemma-4) | 8/12 (66.7%) | 0.382 | 3/12 | 0.830 | 0.910 | 4/12 | 0.208 |
| `jialinyyzz/humanizer` (#1 HF, 12B Gemma-4) | 6/12 (50.0%) | 0.478 | 1/12 | 0.935 | 0.999 | 1/12 | 0.122 |
| Prior RAIW `qwen35-9b-v9-dpo` | 7/12 (58.3%) | 0.436 | 3/12 | 0.635 | 0.663 | 4/12 | 0.224 |
| Prior RAIW `qwen35-9b-v7-dpo` (prod) | 4/12 (+2 mixed) | 0.599 | 1/12 | 0.679 | 0.797 | 8/12 | 0.193 |

**18-document fact-masked API-mode reliability (`0.7 / 0.9`, RAIW guards):**
- **`fact_fail`:** `8` (2.6x fewer than `qwen35-9b-v7` at `21`, 4.75x fewer than `v9` at `38`)
- **`unrewritten_spans`:** `9/52 (17.3%)` (down from `28.2%` on `v7`)
- **`num_exact`:** `18/18 (100%)` · **`list_preserved`:** `18/18 (100%)` · **`full_reject_docs`:** `0` · **`NLI`:** `0.941`

## Intended use and limitations

This model is built to give authors control over AI-generated drafts they
created or edited themselves (removing token-level LLM watermark distributions
and smoothing uniform AI phrasing while preserving technical facts). It is not
intended to fabricate facts, alter citations, or misrepresent authorship where
disclosure is required. Always review regenerated technical or legal text
before publication.
