---
license: apache-2.0
task_categories:
  - text-generation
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
  - text-rewriting
  - factual-style-transfer
  - benchmark
  - gptzero
  - nli
  - multilingual
pretty_name: Open Factual AI Text Humanizer Benchmark (9 Languages, 1-Shot)
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/results.jsonl
---

# Open Factual AI Text Humanizer Benchmark (9 Languages, 1-Shot)

Structured evaluation records comparing open-weight AI text humanizers in **1-shot mode** (no Best-of-K reranking) on **factual preservation**, **multilingual semantic fidelity**, and **live GPTZero 5.0b (`2026-11-04-base`) evasion**.

- **Interactive leaderboard Space:** [`wiltodelta/ai-text-humanizer-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard)
- **Flagship Apache-2.0 12B model (GGUF / Ollama):** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) · [bf16 weights](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b) · [MLX 4-bit](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
- **Compact Apache-2.0 E4B model (3.94 GiB MLX):** [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b)
- **ZeroGPU live demo Space:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer)
- **Author & project page:** [Victor Kuznetsov](https://wiltodelta.com/) · [`wiltodelta.com/projects/ai-text-humanizer`](https://wiltodelta.com/projects/ai-text-humanizer/) · [`raiw.cc`](https://raiw.cc)

## Why factual humanization needs a strict benchmark

Most AI text humanizer benchmarks only check whether an AI detector flips from `AI` to `Human`. In practice, aggressive paraphrasing silently corrupts numbers, dates, percentages, Markdown lists, and non-English meaning. On this 1-shot benchmark:

- **Strict pass (`Human + NLI>=0.80 + num_exact`)** requires passing live GPTZero 5.0b **without** breaking semantic entailment (`mDeBERTa-v3` bidirectional NLI `>= 0.80`) or mutating numbers.
- **`wiltodelta/raiw-text-rewriter-12b` (`gemma4-12b-v11-2-dpo`)** reaches **`3/12` strict passes** (3x higher than `#1 HF` `jialinyyzz/humanizer` at `1/12`), **`7/12`** exact numbers on long EN posts (vs `4/12` on `Smaug-Humanizer` and `1/12` on `jialinyyzz/humanizer`), **`0.991` Non-EN NLI** across 8 non-English languages, and **`18/18` (100%)** exact numeric and list preservation in fact-masked API mode.

## Evaluation suites (`data/results.jsonl`)

Each row in `data/results.jsonl` records verified 1-shot metrics across three suites:

| Suite | Scope | Key Metrics |
| --- | --- | --- |
| **Live GPTZero 5.0b (12 Real Long Posts & Blogs)** | `N=12` real-world long English posts/blogs, live `2026-11-04-base` | `gptzero_human_count`, `gptzero_mean_cgp`, `strict_human_nli_num_count` (`Human + NLI>=0.80 + num_exact`) |
| **28-Text Multilingual H2H** | `12` long real-world + `16` 9-language genre stress texts (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) | `all_nli_min`, `non_en_nli_min`, `en12_num_exact`, `en12_desklib_ai` |
| **18-Doc Fact-Masked API Mode** | `18` technical/Markdown docs (`temperature=0.7`, `top_p=0.9`, RAIW deterministic guards) | `api_num_exact_docs`, `api_list_preserved_docs`, `api_fact_fail_candidates`, `api_unrewritten_rate`, `api_mean_nli_min` |

## Intended use

This benchmark measures open-weight factual prose regeneration for authors editing their own AI-assisted drafts under Apache-2.0. It is not intended to fabricate facts or misrepresent authorship where disclosure is required.
