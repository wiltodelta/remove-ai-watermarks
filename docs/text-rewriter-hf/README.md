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
          name: Factual AI Text Humanization (9 Languages)
        dataset:
          name: Broad 180-Passage 9-Language Held-Out Benchmark
          type: raiw-text-180-9lang
        metrics:
          - name: Live GPTZero 5.0b Human Rate (EN + non-EN, N=69)
            type: accuracy
            value: 100.0
          - name: Exact Numeric Fidelity (9 languages, N=180)
            type: accuracy
            value: 97.2
          - name: Exact Numeric Fidelity (Broad EN, N=60)
            type: accuracy
            value: 98.3
          - name: Markdown Structure Preservation (N=180)
            type: accuracy
            value: 93.3
---

# RAIW Factual AI Text Humanizer & Rewriter 9B (`qwen35-9b-v5-dpo`)

Open-weight (`bf16`, Apache-2.0) **Qwen3.5-9B** **AI text humanizer** and
factual prose rewriter trained with 9-language SFT + EN-stratified fact-gated
offline DPO for
[`remove-ai-watermarks`](https://github.com/wiltodelta/remove-ai-watermarks).
It rewrites AI-generated prose across **9 languages** (`EN, RU, DE, FR, ES, PT,
ZH, JA, KO`) - including long-form and extra-long (750-1,600 word) Markdown
articles - into natural human cadence while preserving concrete facts, numbers,
dates, entities, units, and structure in a single pass (1-shot, no Best-of-K
sampling required).

![RAIW Text Rewriter 9B AI text humanizer benchmark card](humanizer-card.png)

**Official quantized builds (run locally on 8-16 GB laptops):**
- **GGUF (`Q4_K_M` 5.3 GiB, `Q8_0` 8.9 GiB) for Ollama / `llama.cpp` / LM Studio:** [`wiltodelta/ai-text-humanizer`](https://huggingface.co/wiltodelta/ai-text-humanizer) / [`wiltodelta/raiw-text-rewriter-9b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-GGUF)
- **Apple Silicon MLX (`4-bit`):** [`wiltodelta/raiw-text-rewriter-9b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit)
- **Standalone GitHub repo:** [`wiltodelta/ai-text-humanizer`](https://github.com/wiltodelta/ai-text-humanizer)

## Quickstart

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-wiltodelta%2Fraiw--text--rewriter--9b-yellow)](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b)
[![GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-Ollama%20%2F%20llama.cpp-blue)](https://huggingface.co/wiltodelta/ai-text-humanizer)
[![MLX 4-bit](https://img.shields.io/badge/%F0%9F%A4%97%20MLX-Apple%20Silicon%204--bit-black)](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b-mlx-4bit)

### 1. Local 1-command run with Ollama (GGUF, 5.3 GiB)

```bash
ollama run hf.co/wiltodelta/ai-text-humanizer:Q4_K_M
```

Or on Apple Silicon with `mlx-lm`:

```bash
uvx --from mlx-lm mlx_lm.generate --model wiltodelta/raiw-text-rewriter-9b-mlx-4bit --prompt "Rewrite in natural human prose preserving all facts and numbers: ..."
```

### 2. Standard Hugging Face `transformers` (`bf16`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "wiltodelta/raiw-text-rewriter-9b"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [
    {"role": "system", "content": "Rewrite the passage in natural human prose while preserving every fact, number, date, unit, entity, and Markdown heading."},
    {"role": "user", "content": "Paste your draft here..."},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = model.generate(**tok(text, return_tensors="pt").to(model.device), max_new_tokens=1600, do_sample=True, temperature=0.7, top_p=0.9)
print(tok.decode(out[0][tok(text, return_tensors="pt").input_ids.shape[1]:], skip_special_tokens=True))
```

### 3. Via `remove-ai-watermarks` (adds deterministic span protection & fact verification)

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
  `alpha = 128`, `completion_only_loss = True`, `max_seq_length = 4096`) on
  `15,448` strict numeric-exact, Markdown-exact `(AI -> authentic pre-2022 human)`
  pairs (`17,153` total across train/valid/test, single unified system prompt,
  `234` native `[[RAIW_SPAN_N]]` protected-span pairs) covering **9 languages**
  (`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) and formal pre-2022 corpora (arXiv,
  Hacker News, Wikinews, IETF RFCs 7200-8104, Wikipedia medium/long/extra-long
  750-1,600w Markdown) generated from 3 diverse teacher families (`gpt-4o-mini`,
  `gpt-4.1-mini`, `gemini-3.1-flash-lite-preview`).
- **Stage 2 (EN-Stratified Fact-Gated Offline DPO):** `bf16` DPO (`beta = 0.08`,
  `lr = 5e-6`, `max_new_tokens = 2000`) stratified across all 7 English domains
  (`1,800` prompts), optimizing a calibrated 2-model surrogate stack
  (`desklib/ai-text-detector-v1.01` + `fakespot-ai/roberta-base-ai-text-detection-v1`,
  calibrated against live GPTZero Model 5.0b) gated by hard exact-number,
  length-ratio, Markdown heading-preservation, and strict `gpt-4.1-mini` LLM
  factual-audit checks.
- **Inference settings:** ChatML template with `enable_thinking=False`,
  `temperature=0.7`, `top_p=0.9`, `bfloat16` on CUDA/MPS.

## Evaluation

Evaluated **1-shot** (no Best-of-K reranking) on a broad **180-passage
9-language held-out set** (`60` EN across 7 domains incl. long 500-850w and
extra-long 750-1,600w Markdown + IETF RFCs, plus `15` passages in each of
`RU, DE, FR, ES, PT, ZH, JA, KO`) and **85 live GPTZero Model 5.0b scans**
(`40` EN outputs + `29` non-EN outputs + `16` non-EN `ai_input` baselines):

| Model (1-Shot) | Parameters | Languages | Live **GPTZero 5.0b** Human Rate | Live **GPTZero 5.0b** Mean / Median AI | Exact Numbers (`num_exact`) | Strict LLM Fact Judge (`gpt-4.1-mini`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **RAIW `qwen35-9b-v5-dpo` (broad EN + long/xlong MD + RFC)** | **9B** | **9 langs** | **40/40 (100%)** | **0.019 / 0.0001** | **59/60 (98.3%)** | 54/60 (90.0%) |
| **RAIW `qwen35-9b-v5-dpo` (all 9 languages, `N = 180`)** | **9B** | **9 langs** | **69/69 (100%)**\* | **0.017 / 0.0002** | **175/180 (97.2%)** | 148/180 (82.2%) |
| Previous RAIW `qwen35-9b-v2-dpo` (frozen EN 20) | 9B | EN + RU | 20/20 (100%) | 0.008 / 0.000 | 20/20 (100.0%) | 19/20 (95.0%) |
| `jialinyyzz/humanizer` (`Gemma-4-12B`, frozen EN 20) | 12B | EN + ZH | 20/20 (100%) | 0.004 / 0.000 | 18/20 (90.0%) | 20/20 (100.0%) |

_\*All `40/40` EN (`2026-11-04-base`) and `29/29` non-EN (`2026-11-25-multilingual`) `v5` outputs scored Human. On non-EN `ai_input` baselines, GPTZero's multilingual model flagged only `2/16` as AI (`PT` `0.567 -> 0.0001`, `JA` `0.991 -> 0.0016`)._

**Broad EN live GPTZero Model 5.0b (`N = 40` across 7 domains & 3 lengths):**

- `en_ietf_rfc_pre2022`: **5/5 (100%)** Human, mean AI `0.0001`
- `en_wikinews_pre2022`: **5/5 (100%)** Human, mean AI `0.0001`
- `en_wikipedia_pre2022`: **5/5 (100%)** Human, mean AI `0.0009`
- `en_hn_pre2022`: **5/5 (100%)** Human, mean AI `0.0115`
- `en_wikipedia_long_md_pre2022` (500-850w MD): **8/8 (100%)** Human, mean AI `0.0175`
- `en_wikipedia_xlong_md_pre2022` (750-1,600w MD): **7/7 (100%)** Human, mean AI `0.0284`, **7/7 (100%)** strict LLM fact pass & exact numbers
- `en_arxiv_pre2022`: **5/5 (100%)** Human, mean AI `0.0689`

**Per-language strict audit (`N = 180`, 1-shot):**

- `en` (`N = 60`): **90.0%** LLM fact pass, **98.3%** exact numbers
- `de`, `es`, `pt` (`N = 15` each): **93.3%** LLM fact pass, **100.0%** exact numbers, **100.0%** Markdown exact
- `ko` (`N = 15`): **86.7%** LLM fact pass, **100.0%** exact numbers
- `ru` (`N = 15`): **73.3%** LLM fact pass, **80.0%** exact numbers
- `ja` (`N = 15`): **66.7%** LLM fact pass, **93.3%** exact numbers
- `fr`, `zh` (`N = 15` each): **60.0%** LLM fact pass, **100.0%** exact numbers

## Intended use and limitations

This model is built to give authors control over AI-generated drafts they
created or edited themselves (removing token-level LLM watermark distributions
and smoothing uniform AI phrasing while preserving technical facts). It is not
intended to fabricate facts, alter citations, or misrepresent authorship where
disclosure is required. Always review regenerated technical or legal text
before publication.
