---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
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
  - text-rewriting
  - factual-style-transfer
  - ai-watermark-removal
  - dpo
  - qwen3.5
  - multilingual
  - compact
  - remove-ai-watermarks
---

# RAIW Factual Text Rewriter 4B (`qwen35-4b-v6-dpo`)

Compact open-weight (`bf16`, Apache-2.0) **Qwen3.5-4B** factual prose rewriter
trained on the exact same cleaned 9-language, 35-domain `v6` dataset +
EN-stratified & multilingual fact-only offline DPO pipeline as
[`wiltodelta/raiw-text-rewriter-9b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-9b).
Designed for 8 GB laptops, fast local inference, and low-cost serving.

**Quantized builds:**
- **GGUF (`Q4_K_M` 2.6 GiB, `Q8_0` 4.2 GiB + Ollama `Modelfile`):** [`wiltodelta/raiw-text-rewriter-4b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF)
- **Apple Silicon MLX (`4-bit`, 2.22 GiB):** [`wiltodelta/raiw-text-rewriter-4b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-mlx-4bit)

## Quickstart

```bash
pip install "remove-ai-watermarks[text]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-model wiltodelta/raiw-text-rewriter-4b

# Apple Silicon 4-bit MLX (2.22 GiB):
pip install "remove-ai-watermarks[text-mlx]"
remove-ai-watermarks text invisible draft.md -o clean.md --rewriter-backend mlx --rewriter-model wiltodelta/raiw-text-rewriter-4b-mlx-4bit

# Ollama:
ollama run hf.co/wiltodelta/raiw-text-rewriter-4b-GGUF:Q4_K_M
```

## Evaluation (1-Shot, 35 Domains & 9 Languages)

- **Strict LLM Fact Judge (`gpt-4.1-mini`, `N = 115`, 9 languages):** **104/115 (90.4%)** (`100%` on `RU`, `DE`, `ES`, `PT`, `KO`; `90.4%` on `EN`; `85.7%` on `FR`; `75.0%` on `ZH`)
- **Exact Numbers (`num_exact`, `N = 115`):** **112/115 (97.4%)**
- **Live GPTZero Model 5.0b (12 EN domains incl. business/law/finance/policy/SWE/RFC/long-MD):** **11/12 (91.7%) Human, `0` AI flags** (`median AI = 0.0005`, `mean AI = 0.1097`)
