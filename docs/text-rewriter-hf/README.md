---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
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
  - qwen3.5
  - gguf
  - llama.cpp
  - ollama
  - multilingual
  - remove-ai-watermarks
model-index:
  - name: wiltodelta/raiw-text-rewriter-9b
    results:
      - task:
          type: text-generation
          name: Factual AI Text Humanization (9 Languages, 35 Domains)
        dataset:
          name: Held-Out 35-Domain 9-Language Benchmark (v6)
          type: raiw-text-115-9lang-v6
        metrics:
          - name: Strict LLM Fact Judge Pass Rate (9 languages, N=115)
            type: accuracy
            value: 93.9
          - name: Exact Numeric Fidelity (9 languages, N=115)
            type: accuracy
            value: 98.3
          - name: Live GPTZero 5.0b Human Rate (12 EN domains, N=22)
            type: accuracy
            value: 95.5
---

# RAIW Factual AI Text Humanizer 9B (`qwen35-9b-v9-dpo`)

Open-weight (`bf16`, Apache-2.0) **Qwen3.5-9B** factual prose rewriter trained
with cleaned 9-language SFT (35 domains, including business, finance, legal,
policy, software engineering, writing, academia, RFCs, and long/extra-long
Markdown) + EN-stratified & multilingual fact-only offline DPO for
[`remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks).
It rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT,
ZH, JA, KO`) into natural human cadence while preserving **98.3%** of exact
numbers and **93.9%** strict factual fidelity in a single pass (1-shot, no
Best-of-K sampling required).

![RAIW Text Rewriter 9B AI text humanizer benchmark card](humanizer-card.png)

**Quantized & compact builds:**
- **9B GGUF (`Q4_K_M` 5.3 GiB, `Q8_0` 8.9 GiB + Ollama `Modelfile`):** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) / [`wiltodelta/raiw-text-rewriter-9b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-GGUF)
- **9B Apple Silicon MLX (`4-bit`, 4.69 GiB):** [`wiltodelta/raiw-text-rewriter-9b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit)
- **Compact 4B family (`bf16`, GGUF `2.6 GiB`, MLX `2.22 GiB`):** [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b)

## Quickstart

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-wiltodelta%2Fraiw--text--rewriter--9b-yellow)](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)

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

Command line (installed CLI, Ollama GGUF, or zero-setup `uv run` with `infer.py`):

```bash
remove-ai-watermarks text invisible draft.md -o clean.md
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx
ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M
uv run https://huggingface.co/wiltodelta/raiw-text-rewriter-9b/resolve/main/infer.py draft.md
```

## Model architecture

- **Base model:** `Qwen/Qwen3.5-9B` (Apache-2.0, `bfloat16`, ~16.7 GiB weights).
- **Stage 1 (Supervised Fine-Tuning):** 1-epoch `bf16` LoRA (`r = 64`,
  `alpha = 128`, `completion_only_loss = True`, `max_seq_length = 4096`) on
  `13,665` strictly cleaned, numeric-exact, Markdown-exact, script-consistent
  `(AI -> authentic pre-2022 human)` pairs (`15,135` total across train/valid/test,
  single unified system prompt) covering **9 languages** (`EN, RU, DE, FR, ES,
  PT, ZH, JA, KO`) and **35 domains** (business/workplace, personal finance,
  law, policy/Federal Register, software engineering, writing, academia, arXiv,
  Hacker News, Wikinews, IETF RFCs 7200-8104, and Wikipedia medium/long/xlong
  750-1,600w Markdown) generated from 3 diverse teacher families (`gpt-4o-mini`,
  `gpt-4.1-mini`, `gemini-3.1-flash-lite-preview`).
- **Stage 2 (EN-Stratified + Multilingual Fact-Only Offline DPO):** `bf16` DPO
  (`beta = 0.08`, `lr = 5e-6`, `max_new_tokens = 2000`) across `2,000`
  stratified prompts (`1,500` EN optimizing the calibrated `Desklib + RoBERTa`
  surrogate stack gated by `trigram_jaccard < 0.55`, exact numbers, Markdown
  headings, and strict `gpt-4.1-mini` fact judge; plus `500` non-EN fact-only
  DPO prompts across `RU, DE, FR, ES, PT, ZH, JA, KO` gated solely by hard
  factual/script checks + `gpt-4.1-mini` judge with zero English detector
  dilution).
- **Stage 3 (`v7 -> v9` On-Policy Live GPTZero 5.0b Oracle DPO):** warm-started
  through anti-copy casual/first-person alignment (`v7`) and two on-policy
  live **GPTZero Model 5.0b** oracle-in-the-loop SFT + DPO rounds (`v8` -> `v9`:
  `1,243` SFT examples + `436` on-policy DPO pairs combining `231` direct live
  GPTZero 5.0b pairs, `54` high-margin style pairs, and `151` explicit
  fact-guard negative pairs) to generalize beyond pre-2022 benchmarks onto
  modern social, clinical/health, landing-page, and developer prose.
- **Inference settings:** ChatML template with `enable_thinking=False`,
  `temperature=1.0`, `top_p=0.95`, `bfloat16` on CUDA/MPS.

## Evaluation

Evaluated **1-shot** (no Best-of-K reranking) across:
1. **Broad 9-language regression benchmark (`N = 180`):** **`177/180 (98.3%)`**
   exact numbers and **`174/180 (96.7%)`** Markdown preservation (`100%` exact
   numbers on `de, es, fr, ja, ko, pt, zh`; `59/60 = 98.3%` on `en`;
   `13/15 = 86.7%` on `ru`), improving over `v5` (`97.2%` / `93.3%`).
2. **Held-out modern real-world prose (`N = 24`, social posts, clinical/health
   blogs, landing pages, developer portfolio prose, live GPTZero Model 5.0b):**
   **`16/24 (66.7% Human)`**, `1` Mixed, `7` AI (`meanAI = 0.320`, `0` missing
   digits across all `24/24` passages), up from `12.5%` on `v7` and `41.7%` on
   `v8`.
3. **Prior 35-domain 9-language baseline (`N = 115`) & 12-domain EN live
   GPTZero 5.0b reference:**

| Model (1-Shot) | Parameters | Live **GPTZero 5.0b** Human Rate | Live **GPTZero 5.0b** Mean / Median AI | Strict LLM Fact Judge / MD Check | Exact Numbers |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RAIW `qwen35-9b-v9-dpo` (this model)** | **9B** | **16/24 (66.7%)** modern real-world | **0.320** (modern real-world) | **174/180 (96.7%)** MD (`9 langs`) | **177/180 (98.3%)** (`N = 180`, 9 langs) |
| Prior RAIW `qwen35-9b-v6-dpo` | 9B | 21/22 (95.5%)\* (`12 EN domains`) | 0.0727 / 0.0001 | 108/115 (93.9%) LLM (`9 langs`) | 113/115 (98.3%) (`N = 115`, 9 langs) |
| **RAIW `qwen35-4b-v6-dpo` (compact 4B)** | **4B** | **11/12 (91.7%)** (`0` AI) | **0.1097 / 0.0005** | **104/115 (90.4%)** LLM (`9 langs`) | **112/115 (97.4%)** (`N = 115`, 9 langs) |
| Prior RAIW `qwen35-9b-v5-dpo` (`N = 180`) | 9B | 40/40 (100%) | 0.0186 / 0.0001 | 148/180 (82.2%) LLM / 93.3% MD | 175/180 (97.2%) (`N = 180`, 9 langs) |

_\*`9B-v6` scored **100% Human** on all 11 business/law/finance/policy/SWE/writing/academia/RFC/HN/Wikinews/Long-MD domains (`1/2` on arXiv)._

**Per-language strict `gpt-4.1-mini` fact audit (`N = 115`, 1-shot):**

- `en` (`N = 52`, 14 domains): **50/52 (96.2%)** LLM fact pass, **51/52 (98.1%)** exact numbers
- `ru` (`N = 10`): **10/10 (100.0%)** LLM fact pass, **10/10 (100.0%)** exact numbers
- `ja` (`N = 8`): **8/8 (100.0%)** LLM fact pass, **8/8 (100.0%)** exact numbers
- `ko` (`N = 4`): **4/4 (100.0%)** LLM fact pass, **4/4 (100.0%)** exact numbers
- `es` (`N = 12`): **11/12 (91.7%)** LLM fact pass, **12/12 (100.0%)** exact numbers
- `pt` (`N = 11`): **10/11 (90.9%)** LLM fact pass, **11/11 (100.0%)** exact numbers
- `fr` (`N = 7`): **6/7 (85.7%)** LLM fact pass, **7/7 (100.0%)** exact numbers
- `de` (`N = 7`): **6/7 (85.7%)** LLM fact pass, 6/7 (85.7%) exact numbers
- `zh` (`N = 4`): **3/4 (75.0%)** LLM fact pass, **4/4 (100.0%)** exact numbers

## Intended use and limitations

This model is built to give authors control over AI-generated drafts they
created or edited themselves (removing token-level LLM watermark distributions
and smoothing uniform AI phrasing while preserving technical facts). It is not
intended to fabricate facts, alter citations, or misrepresent authorship where
disclosure is required. Always review regenerated technical or legal text
before publication.
