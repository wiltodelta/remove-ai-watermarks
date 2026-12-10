---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
library_name: transformers
pipeline_tag: text-generation
language:
  - en
  - ru
tags:
  - text-rewriting
  - factual-style-transfer
  - ai-watermark-removal
  - dpo
  - qwen3.5
  - remove-ai-watermarks
---

# RAIW Factual Text Rewriter 9B (`qwen35-9b-v2-dpo`)

Open-weight (`bf16`, Apache-2.0) **Qwen3.5-9B** factual prose rewriter trained
with SFT + fact-gated offline DPO for
[`remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks).
It rewrites AI-generated English and Russian prose into natural human cadence
while preserving **100% of concrete facts, numbers, dates, entities, units, and
Markdown structure** in a single pass (1-shot, no Best-of-K sampling required).

## Quickstart

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-wiltodelta%2Fraiw--text--rewriter--9b-yellow)](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)

```bash
pip install "remove-ai-watermarks[text-invisible]"
```

```python
import remove_ai_watermarks as raiw

result = raiw.remove_text_invisible("draft.md", "clean.md")
print(result.changed, result.verification_passed)
```

Command line (installed CLI or zero-setup `uv run` with the bundled `infer.py`):

```bash
remove-ai-watermarks text draft.md -o clean.md --invisible
uv run https://huggingface.co/wiltodelta/raiw-text-rewriter-9b/resolve/main/infer.py draft.md
```

## Model architecture

- **Base model:** `Qwen/Qwen3.5-9B` (Apache-2.0, `bfloat16`, ~18 GB weights).
- **Stage 1 (Supervised Fine-Tuning):** 1-epoch `bf16` LoRA (`r = 64`,
  `alpha = 128`, `completion_only_loss = True`, `max_seq_length = 3072`) on
  `8,045` strict numeric-exact `(AI -> authentic pre-2022 human)` pairs across
  7 domains (English arXiv, Hacker News, Wikipedia, Wikinews, 500-850w Markdown
  articles, and Russian Wikipedia medium + long-form Markdown) generated from
  3 diverse teacher families (`gpt-4o-mini`, `gpt-4.1-mini`,
  `gemini-3.1-flash-lite-preview`).
- **Stage 2 (Fact-Gated Offline DPO):** `bf16` DPO (`beta = 0.08`,
  `lr = 5e-6`, `max_new_tokens = 1600`) optimizing a calibrated 2-model
  surrogate stack (`desklib/ai-text-detector-v1.01` +
  `fakespot-ai/roberta-base-ai-text-detection-v1`, calibrated against live
  GPTZero Model 5.0b) gated by hard exact-number, length-ratio, and Markdown
  heading-preservation checks.
- **Inference settings:** ChatML template with `enable_thinking=False`,
  `temperature=0.7`, `top_p=0.9`, `bfloat16` on CUDA/MPS.

## Evaluation

Evaluated **1-shot** (no Best-of-K reranking) on a frozen 20-passage 5-domain
English held-out test set (`4` arXiv + `4` Hacker News + `4` Wikinews + `4`
Wikipedia + `4` long-form 500-850w Markdown) plus `8` held-out Russian passages
(medium + long-form Markdown):

| Model (1-Shot, Frozen 20-Passage 5-Domain EN Test) | Parameters | Languages | Live **GPTZero 5.0b** Human Rate | Live **GPTZero 5.0b** Mean / Median AI | Exact Numbers (`num_exact`) | Strict LLM Fact Judge (`gpt-4.1-mini`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **RAIW `qwen35-9b-v2-dpo` (this model)** | **9B** | **EN + RU** | **20/20 (100%)** | **0.008 / 0.000** | **20/20 (100.0%)** | 19/20 (95.0%) |
| `jialinyyzz/humanizer` (`Gemma-4-12B`) | 12B | EN + ZH | 20/20 (100%) | 0.004 / 0.000 | 18/20 (90.0%) | 20/20 (100.0%) |

Per-domain live **GPTZero Model 5.0b** mean AI probability (`1 - P(human)`):

- `en_arxiv_pre2022`: **0.003** (`4/4` Human)
- `en_hn_pre2022`: **0.000** (`4/4` Human)
- `en_wikinews_pre2022`: **0.000** (`4/4` Human)
- `en_wikipedia_pre2022`: **0.011** (`4/4` Human)
- `en_wikipedia_long_md_pre2022` (500-850w Markdown): **0.028** (`4/4` Human, `4/4` strict LLM fact pass)

Russian held-out evaluation (`8` passages: `4` medium + `4` long-form Markdown):
`6/8` (`75.0%`) strict LLM fact judge, `26/28` (`92.9%`) overall 7-domain exact
numeric fidelity.

## Intended use and limitations

This model is built to give authors control over AI-generated drafts they
created or edited themselves (removing token-level LLM watermark distributions
and smoothing uniform AI phrasing while preserving technical facts). It is not
intended to fabricate facts, alter citations, or misrepresent authorship where
disclosure is required. Always review regenerated technical or legal text
before publication.
