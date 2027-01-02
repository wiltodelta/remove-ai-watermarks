# Experimental Research: SFT + RL/DPO Factual Style Rewriter for Post-Hoc AI Detectors

> **Release status (`v11.2`):** `gemma4-12b-v11-2-dpo` (`google/gemma-4-12B-it`, 9 languages)
> supersedes the earlier Qwen3.5-9B checkpoints as the published model at
> [`wiltodelta/raiw-text-rewriter-12b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b)
> (`docs/text-rewriter-hf/`), with quantized builds at
> [`wiltodelta/raiw-text-rewriter-12b-GGUF`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-GGUF)
> and [`wiltodelta/raiw-text-rewriter-12b-mlx-4bit`](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit)
> (plus the compact [`wiltodelta/raiw-text-rewriter-4b`](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b)
> line), and is the default local rewriter for `remove_text_invisible` /
> `remove-ai-watermarks text --invisible` ([`CLAUDE.md`](../CLAUDE.md),
> [`docs/legal-and-safety.md`](legal-and-safety.md)). Earlier `qwen35-9b-*`
> repos remain archived for reproducing prior evaluations.

---

## 1. Verified Dead-End Baselines (GPTZero Model 5.0b)

Live browser tests against GPTZero Model 5.0b (`https://app.gptzero.me/`,
authenticated browser session, no API) established that **all six non-trained
LLM baselines scored 100% AI / 0% Human**:

| # | Baseline approach | Model / settings | GPTZero 5.0b verdict | Notes |
| --- | --- | --- | --- | --- |
| 1 | Direct factual rewrite | `qwen/qwen4-max` | **100% AI / 0% Human** | Clean prose, strong AI signature |
| 2 | "Human style / burstiness" prompted rewrite | `qwen/qwen4-max` | **100% AI / 0% Human** | Prompted style cues do not shift token distribution |
| 3 | Plain Hacker News practitioner rewrite | `deepseek/deepseek-v4.1-flash-1017` (`temp=1.0`, no em-dashes, no headings) | **100% AI / 0% Human** | Formatting rules do not fool token-level model |
| 4 | EN -> RU -> EN back-translation | `deepseek-v4.1-flash-1017` + `qwen/qwen4-35b-a3b` | **100% AI / 0% Human** | Target EN decoder re-injects LLM token distribution |
| 5 | Local anti-peak logit warping | `Qwen/Qwen2.5-1.5B-Instruct` (`penalty=2.8`, `temp=1.15`) | **100% AI / 0% Human** | Destroyed factual accuracy without lowering AI score |
| 6 | Radical Reddit discourse rewrite | Lowercase, slang, reordered paragraphs, `temp=1.25`, `freq=0.6`, `pres=0.5` | **100% AI / 0% Human** | Surface register changes do not mask LLM likelihood curve |

**Core conclusion:** GPTZero 5.0b classifies the underlying autoregressive
token-probability distribution (likelihood curvature, syntactic cadence, and
fine-tuned transformer representations) of off-the-shelf RLHF/instruct LLMs.
Prompting, translation, and naive logit warping cannot move an off-the-shelf
model's conditional distribution onto authentic human prose without destroying
factuality. Changing the distribution itself requires **training** the model's
weights on authentic human targets (`SFT`) and optimizing against a calibrated
anti-AI + factual-fidelity objective (`DPO` / `GRPO`).

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    HumanCorpus["Authentic Pre-2022 Human Corpus<br/>(Multi-domain, dense facts)"] --> Teacher["Diverse Teacher LLMs<br/>(2-3 families: AI rewrite of human)"]
    Teacher --> FactFilter["Two-Tier Factual Filter<br/>1. verify_text_rewrite_facts()<br/>2. LLM strict JSON fact audit"]
    FactFilter --> Split["Leak-Free Split by source_id<br/>85% train / 10% valid / 5% test"]
    Split --> SFT["Phase 1: SFT (LoRA / QLoRA)<br/>Input: AI rewrite -> Target: Authentic Human<br/>Base: Qwen2.5-7B/14B-Instruct"]
    SFT --> Rollout["Sample K=4..8 Candidates per Prompt<br/>(temperature 0.7..1.0)"]
    Rollout --> Reward["Composite Gated Reward<br/>fact_gate * (1 - P_surrogate(AI)) * len_penalty - copy_penalty"]
    Surrogate["Calibrated Surrogate Ensemble<br/>Desklib DeBERTa + RoBERTa + Fast-DetectGPT + Binoculars<br/>(calibrated vs 60-100 GPTZero 5.0b probes)"] --> Reward
    Reward --> DPO["Phase 2: Offline DPO or Online GRPO<br/>KL penalty beta=0.05..0.10"]
    DPO --> Eval["Held-Out Multi-Domain Evaluation<br/>1. Deterministic + LLM Fact Audit<br/>2. Local Surrogate Ensemble<br/>3. Live GPTZero 5.0b (SHA-256 cached CDP)"]
```

### 2.1 Stage 1: Paired Data Pipeline (`AI -> Authentic Human`)

The single most important architectural principle is **target distribution
purity**: the SFT target (`assistant`) must be **real, unedited human prose**,
never LLM-generated "humanized" text.

- **Human sources (strictly pre-November 2022 or independently verified human):**
  1. Technical engineering blogs, RFCs, and pre-2022 Hacker News / StackExchange
     long-form answers.
  2. Scientific & clinical abstracts/excerpts (pre-2022 arXiv / PubMed Central
     open-access subset).
  3. Journalism & business reporting (pre-2022 Reuters / Guardian / SEC filings).
  4. Narrative, historical, and explanatory essays (pre-2022 Wikipedia featured
     articles, book reviews, public-domain essays).
- **Length window:** 120–450 words per passage (matches GPTZero's reliable
  classification window and typical real-world document paragraphs).
- **Forward corruption (creating the `user` input):**
  - Rewrite each authentic human passage using **2–3 distinct teacher LLM
    families** (e.g., `deepseek/deepseek-v4.1-flash-1017`, `qwen/qwen4-max`,
    and a third family such as Llama/Mistral/Gemini) with a neutral,
    fact-preserving prompt (`AI_CORRUPTION_SYSTEM_PROMPT`).
  - Why multiple teacher families: prevents the SFT rewriter from overfitting to
    a single generator's phrasing quirks.
- **Two-tier factual filtering (implemented in `scripts/train_style_rewriter.py build-pairs`):**
  1. **Tier 1 (zero-cost deterministic):** `remove_ai_watermarks.text.verify_text_rewrite_facts(human, ai_rewrite)`
     rejects any pair where numbers, units, percentages, numeric bounds, dates,
     named entities, frequencies, or polarity drifted during teacher corruption.
  2. **Tier 2 (LLM JSON audit):** `verify_facts_with_llm(..., disable_reasoning=True)`
     checks semantic equivalence (participant roles, causal direction, no added
     or dropped claims). Setting `disable_reasoning=True` prevents token-budget
     truncation on long passages.
- **Leak-free splitting:** Hash `source_id` / `author_id` via SHA-256 into
  `85% train / 10% valid / 5% test` so no article or author spans splits.

### 2.2 Stage 2: Calibrated Multi-Detector Surrogate & Composite Reward

Optimizing against a **single** open-source detector invites reward hacking (as
confirmed empirically in Section 3 below). We therefore combine two orthogonal
detector families:

1. **Zero-shot likelihood / curvature signals (catch token-probability signatures):**
   - **Analytical Fast-DetectGPT** (`fast_detectgpt_z`): closed-form conditional
     probability curvature $z = \frac{\sum_t \log p(x_t \mid x_{<t}) - \sum_t \mathbb{E}_p[\log p(y \mid x_{<t})]}{\sqrt{\sum_t \operatorname{Var}_p[\log p(y \mid x_{<t})]}}$
     in a single forward pass.
   - **Binoculars** (`binoculars_score = PPL(observer) / X-PPL(observer, performer)`):
     e.g., `Qwen/Qwen2.5-1.5B` + `Qwen/Qwen2.5-1.5B-Instruct` locally, or
     `tiiuae/falcon-7b` + `tiiuae/falcon-7b-instruct` on CUDA GPU.
2. **Supervised transformer classifiers (catch discourse & phrasing patterns):**
   - `desklib/ai-text-detector-v1.01` (`DeBERTa-v3-large`, top open RAID score).
   - `fakespot-ai/roberta-base-ai-text-detection-v1` (`RoBERTa-base`, fast local signal).
3. **GPTZero 5.0b calibration:**
   - Score a small 60–100 passage stratified probe set (human, direct AI,
     prompted AI, early SFT outputs) on live GPTZero 5.0b (~10K–15K words out
     of ~295K trial credits, SHA-256 cached).
   - Fit a regularized logistic regression stacking head over standardized
     `[fast_detectgpt_z, -binoculars_score, desklib_prob, roberta_prob]` to
     predict `P_surrogate(AI | text)` and measure Spearman $\rho$ against live
     GPTZero 5.0b.

**Composite RL/DPO reward (`compute_composite_reward` in `scripts/train_style_rewriter.py`):**

$$
R(x, y) = \max\!\Big(0,\; \mathbb{I}[\text{fact\_gate}(x, y)] \cdot \big(1 - P_{\text{surrogate}}(\text{AI} \mid y)\big) \cdot \text{len\_penalty}(x, y) - \lambda_{\text{copy}} \max(0, \text{trigram\_jaccard}(x, y) - \tau)\Big)
$$

- **Hard factual gate ($\mathbb{I}[\text{fact\_gate}] \in \{0, 1\}$):** If Tier-1
  deterministic OR Tier-2 LLM factual audit fails, reward is immediately **0**.
  The policy can never trade a number, date, or entity for a lower AI score.
- **Length stability (`len_penalty`):** Full credit in `[0.80, 1.25]` word ratio;
  linear decay outside to prevent truncation or padding hacks.
- **Anti-copy penalty:** Penalizes word-trigram Jaccard overlap above
  $\tau = 0.65$ so the model cannot cheat by copying the input verbatim.

### 2.3 Stage 3: Two-Phase Training Loop (SFT -> DPO / GRPO)

- **Base model selection:** **7B–14B instruct model** (e.g., `Qwen2.5-7B-Instruct`
  first, then `Qwen2.5-14B-Instruct` or `Llama-3.1-8B-Instruct` ablation). Our
  PoC confirmed that 1.5B models corrupt concrete facts during rewriting (0/12
  deterministic fact passes), so smaller models are ruled out.
- **Phase 1 — SFT (LoRA / QLoRA):**
  - Target modules: all attention + MLP projections (`q, k, v, o, gate, up, down`),
    rank $r = 32$, $\alpha = 64$, `lr = 1e-5`, 2 epochs, cosine schedule.
  - Purpose: move the model's baseline distribution from RLHF-prose onto real
    human prose while preserving 100% factual rewriting behavior.
  - **Local Apple M5 32 GB feasibility:** `mlx_lm.lora` on
    `mlx-community/Qwen2.5-7B-Instruct-4bit` can run a full 2K–5K pair pilot SFT
    locally overnight (~1–3 hours) with zero GPU rental cost!
- **Phase 2 — Preference Optimization (Offline Iterative DPO or Online GRPO):**
  - Generate $K = 6$ candidates per prompt from the SFT checkpoint at
    `temp ∈ {0.7, 0.85, 1.0}`.
  - Score every candidate with `compute_composite_reward`.
  - Construct DPO pairs `(prompt, chosen, rejected)` where `chosen` passes the
    hard factual gate and `reward(chosen) - reward(rejected) >= 0.20`.
  - Optimize DPO with KL regularization $\beta = 0.08$ (1–2 iterations) so
    fluency and factuality remain anchored to the SFT model.
  - Online GRPO (`trl.GRPOTrainer` on 1× A100/H100 80 GB) is a clean upgrade
    if offline iterative DPO plateaus.

### 2.4 Stage 4: Held-Out Evaluation Protocol

Every candidate checkpoint is evaluated on a frozen, held-out multi-domain test
set (`N = 100` passages across 5+ domains, zero source/author overlap with train):

1. **Factual fidelity (hard gate):**
   - Tier-1 deterministic `verify_text_rewrite_facts` pass rate **>= 98%**.
   - Tier-2 LLM strict factual audit pass rate **>= 97%**.
2. **Local surrogate ensemble:** AUROC / mean `P_surrogate(AI)` drop relative to
   input AI text across *all* ensemble members (preventing single-detector
   overfitting).
3. **Live GPTZero Model 5.0b verification:**
   - Run via `scripts/train_style_rewriter.py eval-gptzero-probe` over
     authenticated Chrome CDP (opening a single tab to `https://app.gptzero.me/`
     and closing only that tab on exit).
   - Every text is keyed by UTF-8 SHA-256 in a persistent JSON cache so no
     identical text is ever scanned twice.
   - **Target success threshold:** Median GPTZero AI probability **< 20%**
     (i.e., > 80% Human) across held-out domains while maintaining >= 97%
     factual fidelity.

---

## 3. Proof-of-Concept Surrogate Calibration Results

We ran `scripts/train_style_rewriter.py calibrate-surrogates` locally on Apple
M5 (32 GB, MPS) against the built-in 6-domain factual probe set (6 authentic
human passages + 12 AI counterparts generated by `Qwen/Qwen2.5-1.5B-Instruct`:
6 direct rewrites + 6 "Hacker News human-style" prompted rewrites at `temp=1.0`,
total `N = 18`).

### 3.1 Aggregate Detector Performance

| Detector / Signal | Higher = AI? | Human Mean | AI Mean | AUROC | TPR @ 5% FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | Yes | 0.348 | 0.861 | **0.903** | **0.583** |
| Analytical `fast_detectgpt_z` (`Qwen2.5-1.5B-Instruct`) | Yes | -4.559 | -3.725 | **0.708** | **0.500** |
| `-mean_nll` (negative log-likelihood) | Yes | -3.072 | -2.867 | 0.625 | 0.083 |
| `-sentence_nll_cv` (sentence burstiness CV) | Yes | -0.189 | -0.190 | 0.500 | 0.167 |

### 3.2 Per-Domain Breakdown (Selected Signals)

| Domain (`pair_id`) | Variant | Words | `fast_detectgpt_z` | `roberta_ai_prob` | `fact_ok` (Tier-1) |
| --- | --- | ---: | ---: | ---: | --- |
| `systems_engineering` | authentic human | 101 | -4.84 | 0.229 | — |
| `systems_engineering` | AI direct | 129 | -4.21 | 0.996 | False |
| `systems_engineering` | AI prompted human-style | 109 | -4.85 | 0.945 | False |
| `materials_science` | authentic human | 109 | -5.32 | 0.018 | — |
| `materials_science` | AI direct | 80 | -4.88 | 0.473 | False |
| `materials_science` | AI prompted human-style | 148 | -3.69 | 0.795 | False |
| `business_operations` | authentic human | 96 | -3.94 | 0.551 | — |
| `business_operations` | AI direct | 136 | -3.13 | 0.975 | False |
| `business_operations` | AI prompted human-style | 127 | -3.53 | 0.999 | False |
| `history` | authentic human | 101 | -3.64 | 0.232 | — |
| `history` | AI direct | 105 | -3.42 | 0.999 | False |
| `history` | AI prompted human-style | 187 | -2.53 | 1.000 | False |
| `clinical_research` | authentic human | 103 | -3.84 | 0.958 | — |
| `clinical_research` | AI direct | 128 | -2.80 | 0.998 | False |
| `clinical_research` | AI prompted human-style | 181 | -1.36 | 0.507 | False |
| `incident_report` | authentic human | 96 | -5.77 | 0.097 | — |
| `incident_report` | AI direct | 104 | -5.94 | 0.977 | False |
| `incident_report` | AI prompted human-style | 97 | -4.34 | 0.670 | False |

### 3.3 Key Empirical Takeaways from the PoC

1. **Prompted "human style" still triggers local surrogates** (0.67–1.00 on
   RoBERTa across 5 of 6 domains), matching the live GPTZero 5.0b dead-end
   findings.
2. **Single-detector reward hacking is already visible:** On `clinical_research`,
   prompted rewriting dropped `roberta_ai_prob` from `0.998 -> 0.507`, but
   pushed `fast_detectgpt_z` *upward* from `-2.80 -> -1.36` (more AI-like token
   curvature). Combining supervised DeBERTa/RoBERTa + zero-shot Fast-DetectGPT
   / Binoculars is mandatory to block reward hacking.
3. **Formal clinical/academic human prose causes false positives on RoBERTa**
   (`0.958` on authentic `clinical_research`), confirming why adding
   `desklib/ai-text-detector-v1.01` + Binoculars and calibrating against live
   GPTZero 5.0b is essential before RL.
4. **Simple sentence burstiness (`sentence_nll_cv`) is noise on short passages**
   (`AUROC = 0.500`) and should not be used as a standalone RL signal.
5. **1.5B models cannot preserve dense facts** (`0/12` deterministic fact passes
   for `Qwen2.5-1.5B-Instruct`), confirming that both dataset teacher corruption
   and the trained rewriter must use stronger models (frontier API teachers for
   data; **7B–14B** base model for SFT+DPO).

### 3.4 Live GPTZero Model 5.0b Calibration Results (`N = 60`, Pre-2022 Multi-Domain Probes)

To calibrate the local surrogate reward against real commercial verdicts without
white-box bias, we built a 60-sample stratified probe set (`9,835` words total,
~3.3% of the 297K trial balance) from **authentic pre-2022 human texts** across
three distinct registers — English Wikipedia 2021 revisions (5), arXiv 2019–2021
abstracts (5), and Hacker News 2021 comments (5) — paired with three black-box
`gpt-4o-mini` variants (`direct`, `prompted_human` at `temp=1.0`, and
`mixed_50_human_50_ai`). All 60 verdicts were collected from live **GPTZero
Model 5.0b** (`2026-11-04-base`, `api.gptzero.me/v3/ai/text`) in authenticated
Chrome and cached by UTF-8 SHA-256 outside the repository.

#### GPTZero 5.0b Ground-Truth Distribution by Variant

| Variant | N | Mean `1 - P(human)` | Mean `completely_generated_prob` | Predicted classes |
| --- | ---: | ---: | ---: | --- |
| `authentic_pre2022_human` (Wiki / arXiv / HN) | 15 | **0.000** (max 0.0016) | 0.000 | `15 human` (0% FPR) |
| `mixed_50_human_50_ai` | 15 | **0.395** | 0.221 | `10 human, 4 mixed, 1 ai` |
| `gpt4o_mini_direct` | 15 | **0.699** | 0.481 | `5 human, 6 mixed, 4 ai` |
| `gpt4o_mini_prompted_human` (`temp=1.0`) | 15 | **0.974** | 0.846 | `0 human, 4 mixed, 11 ai` |

Notice that prompting `gpt-4o-mini` to write like a "candid human practitioner"
with varied sentence lengths actually **increased** GPTZero 5.0b detection from
`0.699` to `0.974` (`0/15` Human), directly corroborating the earlier dead-end
baselines.

#### Local Surrogate Calibration vs Live GPTZero 5.0b (`N = 60`)

| Surrogate / Ensemble | Spearman $\rho$ vs `1 - P(human)` | Spearman $\rho$ vs `cgp` | AUROC (`GZ >= 0.5`) | TPR @ 5% FPR (`GZ >= 0.5`) | AUROC (true AI vs Human) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | **+0.805** | **+0.763** | **0.918** | 0.600 | 0.904 |
| `desklib/ai-text-detector-v1.01` (`DeBERTa-v3-large`)\* | **+0.723** | **+0.703** | **0.876** | 0.400 | 0.895 |
| **2-Model Supervised Stack (`Desklib + RoBERTa`, 15-fold LOPO OOF)** | **+0.751** | **+0.717** | **0.883** | **0.633** | **0.904** |
| 4-Model Stack (`+ Fast-DetectGPT + Binoculars`, LOPO OOF) | +0.760 | +0.699 | 0.886 | 0.200 | 0.913 |
| `fast_detectgpt_z` (`Qwen2.5-1.5B-Instruct`) | -0.158 | -0.077 | 0.386 | 0.067 | 0.458 |
| `-binoculars_score` (`Qwen2.5-1.5B` / `1.5B-Instruct`) | -0.232 | -0.158 | 0.353 | 0.000 | 0.393 |
| `-mean_nll` (`Qwen2.5-1.5B-Instruct`) | +0.170 | +0.172 | 0.553 | 0.000 | 0.521 |
| `-sentence_nll_cv` (`Qwen2.5-1.5B-Instruct`) | +0.051 | +0.063 | 0.586 | 0.033 | 0.504 |

_\*Initial Desklib runs surfaced a weight-loading bug: `desklib/ai-text-detector-v1.01`
stores its DeBERTa-v3-large weights under a `model.` prefix in `model.safetensors`,
which caused `AutoModel.from_pretrained` to silently leave the backbone randomly
initialized (`AUROC = 0.557`). Fixing `ClassifierSurrogateScorer` in
`scripts/train_style_rewriter.py` to strip the `model.` prefix and load with
`strict=True` raised Desklib to `AUROC = 0.876` (`rho = +0.723`)._

#### Per-Domain AUROC (`GZ >= 0.5`) and Surrogate Selection Decision

| Domain (`n = 20` each) | `Desklib DeBERTa` | `fakespot RoBERTa` | `Fast-DetectGPT (Qwen 1.5B)` | `Binoculars (Qwen 1.5B)` |
| --- | ---: | ---: | ---: | ---: |
| `wikipedia_pre2022` | 0.865 | **0.948** | 0.667 | 0.552 |
| `arxiv_pre2022` | 0.824 | **0.923** | 0.264 | 0.198 |
| `hn_pre2022` | **0.879** | **0.879** | 0.202 | 0.212 |

**Actionable calibration decision for Phase 2 RL/DPO:**
- **Drop 1.5B Qwen zero-shot detectors (`Fast-DetectGPT` / `Binoculars`) from
  the RL reward.** On black-box commercial LLM rewrites of pre-2022 arXiv and HN
  prose, 1.5B Qwen zero-shot metrics invert (`AUROC = 0.20–0.26`), degrading
  stacking `TPR @ 5% FPR` from `0.633` down to `0.200`.
- **Use the calibrated 2-architecture supervised stack (`Desklib DeBERTa-v3-large`
  + `fakespot RoBERTa-base`, fitted weights `w_desklib = +0.774`,
  `w_roberta = +1.083`, `bias = -0.010`, OOF `TPR @ 5% FPR = 0.633`,
  `AUROC = 0.883`, `rho = +0.751`)** as the primary local RL surrogate reward,
  optionally adding a 7B+ Falcon Binoculars pair only if we run on CUDA GPU.

### 3.5 Pilot SFT Results (Local Apple M5 32 GB, `Qwen2.5-7B-Instruct-4bit`, 1 Epoch)

We harvested `3,597` authentic pre-2022 human passages (`arXiv 2019–2021`,
`Hacker News 2019–2021`, `Wikipedia pre-2022`), generated `3,400` paired
`(AI -> Human)` rewrites evenly across `gpt-4o-mini` and `gpt-4.1-mini` (~$1.50
API spend), and filtered to **2,743** clean pairs with exact numeric-multiset
preservation, length ratio `[0.70, 1.40]`, and `trigram_jaccard < 0.75`, split
leak-free by SHA-256 `source_id` (`train = 2,317`, `valid = 306`, `test = 120`;
`1,705` arXiv, `941` HN, `97` Wikipedia).

We trained `mlx-community/Qwen2.5-7B-Instruct-4bit` locally on Apple M5 32 GB
with `python -m mlx_lm lora --mask-prompt --grad-checkpoint --num-layers 16
--batch-size 2 --grad-accumulation-steps 4 --learning-rate 1e-5` (`11.53M`
trainable parameters, `$0` compute). Validation loss dropped from `1.932` at
`iter 1` to `1.206` at `iter 290` (1 full epoch, saved cleanly with `0` NaN
tensors) and `1.133` at `iter 500`, before hitting an fp16 gradient overflow
(`nan`) at `iter 520` (confirming that longer MLX runs should save every 100
steps and enable gradient clipping).

#### Held-Out Test Set (`N = 29`) — Local Calibrated Surrogates & Fidelity

| Variant (`test.jsonl`, `N = 29`) | `Desklib DeBERTa` | `fakespot RoBERTa` | Calibrated Stack `P(AI)` | Exact Numeric Fidelity | Trigram Overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `human_ref` (authentic pre-2022) | 0.116 | 0.204 | 0.157 | — | — |
| `ai_input` (`gpt-4o-mini` / `gpt-4.1-mini`) | 0.793 | 0.855 | 0.731 | — | — |
| `base_7b` (`Qwen2.5-7B-4bit`, no SFT) | 0.786 | 0.883 | 0.743 | 100.0% | 0.477 |
| **`sft_7b_290` (1-epoch local MLX LoRA)** | **0.422 (-46%)** | **0.445 (-50%)** | **0.366 (-51%)** | **93.1% (27/29)** | **0.353** |

#### Held-Out Live GPTZero Model 5.0b Evaluation (`12` passages × `3` variants = `36` scans, `5,792` words)

| Variant | Mean `1 - P(human)` | Median `1 - P(human)` | Mean `cgp` | `< 20% AI` Pass Rate | Predicted Classes |
| --- | ---: | ---: | ---: | ---: | --- |
| `ai_input` (`gpt-4o-mini` / `gpt-4.1-mini`) | 0.803 | 1.000 | 0.458 | 1/12 (8%) | `1 ai, 8 mixed, 3 human` |
| `base_7b` (`Qwen2.5-7B-4bit`, no SFT) | 0.797 | 1.000 | 0.482 | 2/12 (17%) | `2 ai, 8 mixed, 2 human` |
| **`sft_7b_290` (1-epoch local MLX LoRA)** | **0.183 (-77%)** | **0.000** | **0.183** | **9/11 (82%)\*** | **`9 human, 2 ai`** |

_\*One `hn_pre2022` SFT scan timed out on the XHR capture; the remaining 11/12
had exact API responses._

| Domain (`n = 4` held-out each) | `ai_input` mean (Human) | `base_7b` mean (Human) | **`sft_7b_290` mean (Human)** |
| --- | ---: | ---: | ---: |
| `arxiv_pre2022` | 0.752 (1/4) | 0.888 (0/4) | **0.000 (4/4 = 100% Human)** |
| `hn_pre2022` | 0.812 (1/4) | 0.750 (1/4) | **0.004 (3/3 = 100% Human)** |
| `wikipedia_pre2022` (only 97 train pairs) | 0.844 (1/4) | 0.754 (1/4) | **0.500 (2/4 = 50% Human)** |

**Key takeaway:** A single epoch of local `$0` MLX LoRA SFT on `(AI -> authentic
pre-2022 human)` pairs already hits **0.000 median GPTZero 5.0b AI probability**
and **100% Human** on well-represented domains (`arXiv` 4/4, `HN` 3/3) while
preserving `93.1%` exact numeric fidelity. The remaining two gaps are cleanly
isolated and directly addressable:
1. **Domain coverage:** `wikipedia_pre2022` had only 97 training examples (vs
   1,705 arXiv / 941 HN), explaining its `2/4` score; adding 1,500–2,000
   encyclopedic/journalism/business human pairs closes this gap.
2. **Factual fidelity (`93.1% -> >= 98%`) and residual AI cases:** Phase 2
   offline DPO / best-of-$K$ reranking with our calibrated `Desklib + RoBERTa`
   stack and hard `fact_gate` will push both factual accuracy and all-domain
   GPTZero pass rate above target.

### 3.6 SFT v2 (4-Domain Balanced) + Phase 2 Best-of-4 (`fact_gate + Desklib/RoBERTa`) Results

To close both gaps from Section 3.5, we added `1,449` pre-2022 encyclopedic and
journalism passages (`839` Wikipedia + `610` Wikinews, ~$0.65 API spend),
forming a balanced 4-domain dataset (`sft_data_v2`: **3,838** numeric-exact
pairs; `train = 3,239`, `valid = 412`, `test = 187`; `1,705` arXiv, `941` HN,
`779` Wikipedia, `413` Wikinews). We trained `mlx-community/Qwen2.5-7B-Instruct-4bit`
locally on Apple M5 32 GB with `adamw`, cosine LR decay (`8e-6 -> 1e-6`,
`warmup = 40`), `--mask-prompt`, `--grad-checkpoint`, and `--save-every 100`.
Validation loss reached **`1.040`** at `iter 400` (`0000400_adapters.safetensors`,
`0` NaN tensors).

We then evaluated `SFT_v2_400` single-shot (`temp = 0.70`) and **Phase 2
Best-of-4** (`temp ∈ {0.70, 0.80, 0.90, 0.95}`, hard `fact_gate` + calibrated
`Desklib + RoBERTa` reranking) on **20 held-out 4-domain test passages** (`5`
Wikipedia + `5` Wikinews + `5` HN + `5` arXiv = `60` live GPTZero Model 5.0b
scans, `10,098` words, `0` missing):

#### Held-Out 4-Domain Surrogate & Fidelity Comparison (`N = 20`)

| Variant | `Desklib DeBERTa` | `fakespot RoBERTa` | Calibrated Stack `P(AI)` | Exact Numeric Fidelity | Full `fact_gate` Pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| `human_ref` (authentic pre-2022) | 0.165 | 0.306 | 0.227 | — | — |
| `ai_input` (`gpt-4o-mini` / `gpt-4.1-mini`) | 0.812 | 0.840 | 0.730 | — | — |
| `sft_v2_single` (1-shot SFT v2, `iter 400`) | 0.512 | 0.463 | 0.407 | 90.0% (18/20) | 75.0% (15/20) |
| **`sft_v2_bok4` (SFT v2 + Best-of-4 + `fact_gate`)** | **0.242** | **0.229** | **0.214** | **95.0% (19/20)** | **95.0% (19/20)** |

#### Held-Out Live GPTZero Model 5.0b Evaluation (`N = 20` passages × `3` variants = `60` scans, `0` missing)

| Variant | Mean `1 - P(human)` | Median `1 - P(human)` | Mean `cgp` | `< 20% AI` Pass Rate | Predicted Classes |
| --- | ---: | ---: | ---: | ---: | --- |
| `ai_input` (`gpt-4o-mini` / `gpt-4.1-mini`) | 0.832 | 1.000 | 0.450 | 2/20 (10%) | `1 ai, 15 mixed, 4 human` |
| `sft_v2_single` (1-shot SFT v2) | **0.029 (-96.5%)** | **0.000** | 0.026 | **19/20 (95%)** | **`20 human` (100%)** |
| **`sft_v2_bok4` (SFT v2 + Best-of-4 + `fact_gate`)** | **0.018 (-97.8%)** | **0.000** | **0.018** | **19/20 (95%)** | **`20 human` (100%)** |

| Domain (`n = 5` held-out each) | `ai_input` mean (Human) | `sft_v2_single` mean (Human) | **`sft_v2_bok4` mean (Human)** |
| --- | ---: | ---: | ---: |
| `wikipedia_pre2022` | 0.875 (1/5) | 0.086 (5/5) | **0.000 (5/5 = 100% Human)** |
| `wikinews_pre2022` | 1.000 (0/5) | 0.002 (5/5) | **0.000 (5/5 = 100% Human)** |
| `arxiv_pre2022` | 0.801 (1/5) | 0.029 (5/5) | **0.000 (5/5 = 100% Human)** |
| `hn_pre2022` | 0.650 (2/5) | 0.000 (5/5) | **0.070 (5/5 = 100% Human)** |

**Conclusion:** Both pilot gaps are completely closed locally on Apple M5 32 GB
(`$0` GPU compute, ~$2.15 total API spend): **20/20 (100%)** held-out rewrites
classify as **Human** on live GPTZero Model 5.0b with **`0.018` mean / `0.000`
median AI probability**, `0.000` mean AI probability across Wikipedia, Wikinews,
and arXiv, and **`95%` (19/20)** exact numeric + full `fact_gate` fidelity.

---

## 4. Estimated Dataset, Compute, and GPTZero Credit Budget

| Phase | Scale | Hardware / Service | Estimated Cost |
| --- | --- | --- | --- |
| **Step A: GPTZero 5.0b Surrogate Calibration** | 80 passages (~16K words) | Authenticated Chrome CDP + local M5 MPS (`Desklib` + `RoBERTa` + `Fast-DetectGPT` + `Binoculars`) | **$0** (~16K / 295K GPTZero credits = 5.4%) |
| **Step B: Pilot SFT Dataset (`AI -> Human`)** | 3,000 accepted pairs (~3,600 generated across 2–3 OpenRouter teachers + Tier-2 fact audit) | OpenRouter API (`deepseek-v4.1-flash` + `qwen4-max` + 3rd family) | **~$3–$8** |
| **Step C: Pilot SFT Training (`Qwen2.5-7B-Instruct`)** | 3,000 pairs, 2 epochs, LoRA | **Local Apple M5 32 GB** (`mlx_lm.lora`, 4-bit) — *or* 1× A100 80 GB (~40 min) | **$0** locally (or **~$1.50** on rented A100) |
| **Step D: Pilot DPO Iteration 1** | 3,000 prompts × 6 rollouts = 18K scored candidates -> ~2,500 DPO pairs | 1× A100 80 GB (~2–3 hrs rollout + scoring + DPO) | **~$5–$8** |
| **Step E: Held-Out GPTZero 5.0b Eval (Pilot)** | 100 held-out passages × 3 checkpoints (Base / SFT / SFT+DPO) = ~60K words | Authenticated Chrome CDP (SHA-256 cached) | **$0** (~60K / 295K credits = 20%) |
| **Full-Scale Run (if Pilot succeeds)** | 15K–25K pairs, `Qwen2.5-14B-Instruct` SFT + 2× DPO/GRPO | 1× H100 80 GB (~6–10 hrs total) + OpenRouter data gen | **~$45–$85** total |

**Total pilot cost before committing to full-scale 14B training:** **~$8–$18**
(or **~$3–$8** if Pilot SFT runs locally on Apple M5 via MLX) and **~25%** of
the remaining 295K GPTZero trial credits.

---

## 5. Decisions Needed Before Launching Pilot Training

1. ~~**Live GPTZero 5.0b calibration probe (~16K words):**~~ **Completed**
   (Section 3.4: 60/60 probes, 9,835 words, SHA-256 cached; `Desklib + RoBERTa`
   stack selected with OOF `TPR @ 5% FPR = 0.633`, `AUROC = 0.883`,
   `rho = +0.751`).
2. ~~**Pilot SFT compute choice:**~~ **Decided: Local Apple M5 32 GB** via
   `python -m mlx_lm lora --mask-prompt --grad-checkpoint` on
   `mlx-community/Qwen2.5-7B-Instruct-4bit` ($0). Pre-2022 human base corpus
   (`3,478` passages: `2,139` arXiv 2019–2021 + `1,339` Hacker News 2019–2021,
   `593,266` words) is already harvested outside the repository.
3. **Teacher generation for 3,000 pilot `AI -> Human` pairs:** Confirm spending
   **~$1.20** on `gpt-4o-mini` (already configured via `OPENAI_API_KEY_1` in
   `.env`: 1,500 `gpt-4o-mini` pairs + 1,500 local `Qwen2.5-7B-Instruct-4bit`
   MLX pairs + Tier-2 `gpt-4o-mini` fact audit on all 3,000 pairs) before
   launching local MLX SFT.

---

## 6. Unified Low-Cost Production Training Scenario (`Qwen/Qwen3.5-9B`, Local MLX + Modal H100)

To minimize cost per iteration while shipping production-ready `bf16` weights
for cloud `vLLM` serving on Modal (and matching 4-bit local weights on Apple
Silicon), we lock in **`Qwen/Qwen3.5-9B`** (Apache-2.0, released 2026-02-27,
~18 GB in `bf16`; local 4-bit mirror `mlx-community/Qwen3.5-9B-4bit`, ~5.5 GB)
and split development into two synchronized tracks over the exact same
`sft_data_prod_v1` ChatML dataset (**8,911** strict numeric-exact pairs:
`train = 8,045`, `valid = 413`, `test = 453`; EN + RU + 1,145 long-form
Markdown passages across 3 teacher families: `gpt-4o-mini`, `gpt-4.1-mini`,
`gemini-3.1-flash-lite-preview`):

### Track A: Local Apple Silicon Prototyping (`$0` GPU)

Use the external cloud/MLX training harness `modal_train_rewriter.py`
(maintained outside `scripts/`, since cloud GPU harnesses stay out of this
repository per `.claude/rules/development.md`) with `local-mlx` for prompt,
domain-mix, and filtering experiments before spending cloud GPU dollars:

```bash
uv run python /path/to/modal_train_rewriter.py local-mlx \
  --base-model mlx-community/Qwen3.5-9B-4bit \
  --data-dir "$HOME/Library/Application Support/remove-ai-watermarks/gptzero-prod/sft_data_prod_v1" \
  --output-dir "$HOME/Library/Application Support/remove-ai-watermarks/gptzero-prod/adapters_qwen35_9b_mlx" \
  --iters 400 --learning-rate 6e-6 --save-every 100
```

- Uses `adamw` + cosine LR decay (`6e-6 -> 1e-6`, `warmup = 40`), `--mask-prompt`,
  `--grad-checkpoint`, and `--save-every 100` to guard against late fp16 NaNs.
- Evaluate locally with `Best-of-2/4` (`fact_gate + Desklib/RoBERTa`) + cached
  live GPTZero 5.0b probes (`$0`).

### Track B: Modal 1× H100 `bf16` Production Release (`~$2.50–$3.50` per full release)

Once a dataset/prompt mix passes Track A, promote it to a clean `bf16` release
on Modal Volume `raiw-style-rewriter` (directly mountable by a scale-to-zero
Modal `vLLM` production endpoint):

```bash
# 1) Upload dataset once to persistent Modal Volume (~3s)
uvx --from modal modal volume put raiw-style-rewriter \
  "$HOME/Library/Application Support/remove-ai-watermarks/gptzero-prod/sft_data_prod_v1" \
  /datasets/sft_data_prod_v1

# 2) Run full low-cost bf16 pipeline:
#    1-epoch LoRA SFT (r=32, ~20m) -> merge -> batched vLLM K=4 build-dpo (~8m)
#    -> 1-epoch bf16 DPO (beta=0.08, ~15m) -> final merge
uvx --from modal modal run /path/to/modal_train_rewriter.py \
  --release-tag qwen35-9b-v1 --dataset-name sft_data_prod_v1
```

| Stage (Modal 1× H100 `~$4.29/hr`) | Duration | Estimated Cost | Output on `/vol` |
| --- | ---: | ---: | --- |
| 1-epoch `bf16` LoRA SFT (`r=32`, 8,045 pairs) | ~18–22 min | ~$1.40 | `/vol/models/qwen35-9b-v1-sft` |
| Batched `vLLM` `K=4` rollout + `Desklib/RoBERTa` + `fact_gate` (3,000 prompts) | ~7–10 min | ~$0.60 | `/vol/runs/qwen35-9b-v1/dpo_pairs.jsonl` |
| 1-epoch `bf16` DPO (`beta=0.08`) + final `merge` | ~15–20 min | ~$1.20 | `/vol/models/qwen35-9b-v1-dpo` |
| **Total per production release** | **~40–50 min** | **~$2.50–$3.50** | Ready for Modal `vLLM` serving + GGUF/MLX export |

**Total budget to production-grade model (2–3 releases):** **~$6–$10** on Modal
(covered by Modal's `$30/mo` Starter credit if active), with `$0` spent on
failed data experiments because every ablation is pre-validated locally on M5.

---

## 7. Modal H100 Production Releases (`v1` & `v2`) and Head-to-Head Market Benchmark

We executed two full `bf16` SFT + Offline DPO generations of **`Qwen/Qwen3.5-9B`**
(Apache-2.0) on Modal 1× H100 over `sft_data_prod_v1` (**8,911** strict
numeric-exact pairs: `train = 8,045`, `valid = 413`, `test = 453`; 7 domains,
EN + RU + 1,145 long-form Markdown passages across `gpt-4o-mini`, `gpt-4.1-mini`,
and `gemini-3.1-flash-lite-preview`), persisted on Modal Volume
`raiw-style-rewriter`:

### 7.1 Progression Across Generations (`v1` -> `v2`, 1-Shot, Zero Best-of-K)

| Generation (Modal Volume path) | SFT Setup | DPO Setup | 28-Test 7-Domain `num_exact` | 28-Test `Desklib` / `RoBERTa` / `Stack` | Strict LLM Fact Judge (`gpt-4.1-mini`, 1-shot) |
| --- | --- | --- | ---: | --- | --- |
| `qwen35-9b-v1-sft` | `r=32`, full-seq loss, `max_len=2048` | — | 82.1% | 0.671 / 0.646 / 0.572 | — |
| `qwen35-9b-v1-dpo` | `r=32`, full-seq loss | `1,035` pairs, `max_new=512` | 85.7% | 0.552 / 0.448 / 0.412 | **20/20 (100%)** std 5 domains; 21/28 all (long-form truncated) |
| `qwen35-9b-v2-sft` | `r=64`, **`completion_only_loss=True`**, `max_len=3072` | — | 89.3% | 0.603 / 0.532 / 0.486 | — |
| **`qwen35-9b-v2-dpo`** | `r=64`, `completion_only_loss=True`, `max_len=3072` | `max_new=1600` + Markdown gate | **92.9% (26/28)** | **0.545 / 0.432 / 0.408** | **19/20 (95%) EN incl. 4/4 (100%) long-form Markdown**; 25/28 all |

### 7.2 Head-to-Head Live Benchmark vs `#1` Open-Source Leader (`jialinyyzz/humanizer` 12B)

Evaluated **1-shot** (no Best-of-K) on the exact same frozen 20-passage
5-domain English held-out test set (`4` arXiv + `4` HN + `4` Wikinews + `4`
Wikipedia + `4` long-form 500–850w Markdown = `40` live GPTZero Model 5.0b
scans):

| Model (1-Shot, Frozen 20-Passage 5-Domain EN Test) | Size (`bf16`) | Languages | Live **GPTZero 5.0b** `<20% AI` | Live **GPTZero 5.0b** Mean / Median `1 - P(human)` | Exact Numbers (`num_exact`) | Strict LLM Fact Judge (`gpt-4.1-mini`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Our `qwen35-9b-v2-dpo` (`Qwen3.5-9B`, Apache-2.0)** | **9B (~18 GB)** | **EN + RU** | **20/20 (100% Human)** | **0.008 / 0.000** | **20/20 (100.0%)** | 19/20 (95.0%) |
| `jialinyyzz/humanizer` (`Gemma-4-12B`, Apache-2.0, 508K dl) | 12B (~24 GB) | EN + ZH | 20/20 (100% Human) | 0.004 / 0.000 | 18/20 (90.0%) | 20/20 (100.0%) |

Per-domain live **GPTZero Model 5.0b** (`ours` vs `jialinyyzz`, mean `1 - P(human)`):
- `en_arxiv_pre2022`: **0.003 (4/4)** vs 0.002 (4/4)
- `en_hn_pre2022`: **0.000 (4/4)** vs 0.000 (4/4)
- `en_wikinews_pre2022`: **0.000 (4/4)** vs 0.000 (4/4)
- `en_wikipedia_pre2022`: **0.011 (4/4)** vs 0.017 (4/4)
- `en_wikipedia_long_md_pre2022` (500–850w Markdown): **0.028 (4/4)** vs 0.000 (4/4)

**Production verdict:** Our 9B `qwen35-9b-v2-dpo` matches the #1 12B market
leader at **20/20 (100%) Human** on live GPTZero Model 5.0b in **1-shot**
(including 500–850w Markdown), **beats it by +10% on exact numeric fidelity
(100% vs 90%)**, adds native **Russian** support, and is **25% smaller and
cheaper to serve** on Modal `vLLM`. Ready weights live on Modal Volume
`raiw-style-rewriter` at `/vol/models/qwen35-9b-v2-dpo`.

### 7.3 Generation 3 (`qwen35-9b-v3-dpo`) Ablation: Strict LLM Fact Judge in DPO + Expanded Corpus

We trained a third generation (`qwen35-9b-v3-dpo`) on Modal 1× H100 (`1h 29m`)
with two simultaneous changes:
1. **Strict LLM fact judge (`gpt-4.1-mini`) inside `build-dpo`:** Audited `2,319`
   rollout candidates that had already passed regex `hard_fact_gate`; `2,171`
   (`93.6%`) passed semantic equivalence, and the judge caught **`87` top-ranked
   candidates** with subtle omissions or entity distortions before DPO, emitting
   `809` LLM-verified preference pairs (`rewards/accuracies = 0.900`,
   `rewards/margins = +0.407`).
2. **Expanded 8-domain dataset (`sft_data_prod_v3`, 10,350 pairs):** Kept all
   `8,911` `v1` pairs and added `1,439` new pairs (`735` RU Wikipedia medium +
   long Markdown, plus `704` HN-sourced `en_business_essay_pre2022` comments).

#### Honest A/B Comparison (`v2` vs `v3`, 1-Shot, Zero Best-of-K)

| Metric | **`qwen35-9b-v2-dpo` (Production Champion)** | `qwen35-9b-v3-dpo` |
| --- | --- | --- |
| **Live GPTZero 5.0b (Frozen EN 20)** | **20/20 (100% Human)**, `mean=0.008`, `med=0.000` | 19/20 (95% Human; 1 mixed `0.244`), `mean=0.021`, `med=0.000` |
| **Live GPTZero 5.0b (All EN 24 incl. biz)** | — | 23/24 (95.8% Human; `4/4` biz `mean=0.0001`), `mean=0.017` |
| **Exact Numbers (`num_exact`, Frozen EN 20)** | **20/20 (100.0%)** | 18/20 (90.0%) |
| **Strict LLM Fact Judge (`gpt-4.1-mini`, EN 20)** | **19/20 (95.0%)** (`4/4` EN long MD) | 14/20 (70.0%) (`1/4` EN long MD) |
| **Strict LLM Fact Judge (All RU 8)** | **6/8 (75.0%)** | 5/8 (62.5%) |
| **Strict LLM Fact Judge (All domains)** | **25/28 (89.3%)** | 22/32 (68.8%) |

**Root-cause diagnosis of the `v3` regression:**
- While the strict LLM fact judge inside `build-dpo` worked cleanly (catching 87
  subtle fact errors), SFT data quality regressed due to two confounding factors
  in `sft_data_prod_v3`:
  1. Adding `704` casual HN forum comments under `en_business_essay_pre2022`
     pulled the model toward informal phrasing and caused it to strip `###`
     Markdown headings on `2/4` `en_wikipedia_long_md_pre2022` and `1/4`
     `ru_wikipedia_long_md_pre2022` test articles.
  2. The newly appended `1,439` rows used a slightly different system prompt
     string than the original `8,911` `v1` rows, splitting SFT conditioning.
- **Decision:** Keep **`/vol/models/qwen35-9b-v2-dpo`** as the **production
  champion checkpoint** for deployment and publication. Any future `v4` run
  should start from `v1`'s clean `8,911` pairs with a single identical system
  prompt, add only formal Markdown-preserving RU/EN prose (no forum comments),
  and retain `v3`'s strict `gpt-4.1-mini` LLM fact-judge inside `build-dpo`.

### 7.4 Generation 4 (`qwen35-9b-v4-dpo`): Clean Corpus + Stratified 7-Domain LLM-Judged DPO

We ran `qwen35-9b-v4-dpo` on Modal 1× H100 (`ap-RXH9uBLATIz22hU8LFC0Xw`) fixing
every root cause from `v3` plus a newly discovered DPO sampling bug:
1. **Stratified 7-domain DPO prompt sampling:** Earlier runs (`v2`/`v3`) sliced
   `train.jsonl[:1200]`, which was `100%` `en_arxiv_pre2022` (`0%` RU, `0%`
   Markdown, `0%` Wikipedia/Wikinews/HN). `v4` uses round-robin stratified
   sampling across all 7 domains (`179` arXiv, `179` HN, `178` Wikinews, `178`
   Wikipedia, `178` Wikipedia long-MD, `178` RU Wikipedia, `130` RU Wikipedia
   long-MD) with length-sorted batching and strict `gpt-4.1-mini` fact auditing.
2. **Clean formal dataset (`sft_data_prod_v4`, 9,500 pairs):** Kept all `8,911`
   `v1` pairs + `589` clean formal RU Wikipedia pairs (exact Markdown heading
   count parity, zero casual HN forum comments, single byte-for-byte identical
   system prompt, deterministically shuffled `train.jsonl`).

#### Strict LLM Fact-Judge & Surrogate Results (`v2` vs `v3` vs `v4`, 1-Shot, Zero Best-of-K)

| Metric (Held-Out 7-Domain Test, `N = 28`: 20 EN + 8 RU) | `qwen35-9b-v2-dpo` | `qwen35-9b-v3-dpo` | **`qwen35-9b-v4-dpo`** |
| --- | ---: | ---: | ---: |
| **ALL 28 Strict LLM Fact Judge (`gpt-4.1-mini`)** | **25/28 (89.3%)** | 22/32 (68.8%) | **25/28 (89.3%)** |
| **ALL 28 Exact Numbers (`num_exact`)** | **26/28 (92.9%)** | 29/32 (90.6%) | **26/28 (92.9%)** |
| **ALL RU 8 Strict LLM Fact Judge** | 6/8 (75.0%) | 5/8 (62.5%) | **7/8 (87.5%)** (`4/4` med, `3/4` long MD) |
| **FROZEN EN 20 Strict LLM Fact Judge** | **19/20 (95.0%)** | 14/20 (70.0%) | 18/20 (90.0%) (`4/4` arXiv, HN, Wiki, Wiki-long-MD; `2/4` Wikinews) |
| **FROZEN EN 20 Exact Numbers (`num_exact`)** | **20/20 (100.0%)** | 18/20 (90.0%) | 19/20 (95.0%) |
| **28-Test Mean Calibrated Stack `P(AI)`** | **0.408** | 0.451 | 0.503 |
| **Live GPTZero 5.0b (Frozen EN 20)** | **20/20 (100% Human)**, mean `0.008` | 19/20 (95%), mean `0.021` | 19/20 (95% Human; `4/4` HN/Wikinews/Wiki/Long-MD, `3/4` arXiv), mean `0.043`, med `0.0002` |

**Final champion selection:**
- **`/vol/models/qwen35-9b-v2-dpo`** is locked in as the **production champion
  release** (20/20 = **100% Human** on live GPTZero 5.0b at `0.008` mean AI,
  20/20 = **100%** exact numbers, 19/20 = **95%** strict LLM fact judge on EN,
  4/4 on 500–850w EN Markdown, 6/8 on RU, and lowest 28-test surrogate score
  `0.408`).
- **`/vol/models/qwen35-9b-v4-dpo`** completely recovered from `v3`'s Markdown
  regression (`4/4` EN long Markdown, `19/20` live GPTZero 5.0b) and achieved
  our highest Russian factual fidelity (`7/8 = 87.5%`), making it a strong
  RU-focused reference checkpoint on the same Modal Volume.

### 7.5 Generation 5 (`qwen35-9b-v5-dpo`): 9-Language Formal Corpus + EN-Only Stratified DPO + GGUF Quantization

We trained **`qwen35-9b-v5-dpo`** on Modal 1× H100 (`ap-peFI7HT1gkGigIhkHcM7bm`)
over **`sft_data_prod_v5`** (**17,153** strict numeric-exact, Markdown-exact
pairs: `train = 15,448`, `valid = 849`, `test = 856`; `unique_system_prompts = 1`;
`234` native `[[RAIW_SPAN_N]]` protected-span pairs) covering **9 languages**
(`EN, RU, DE, FR, ES, PT, ZH, JA, KO`) across formal pre-2022 corpora (including
EN extra-long 750–1,600w Markdown and pre-2022 IETF RFCs), with `max_seq_length = 4096`
and **EN-only stratified DPO** (`--dpo-lang en`, `1,800` prompts across all 7 EN
domains + strict `gpt-4.1-mini` LLM fact judge -> `7.0 MiB` verified DPO pairs).

#### Held-Out 9-Language Evaluation (`N = 85`, 1-Shot, Zero Best-of-K)

| Language | `N` | Strict LLM Fact Judge (`gpt-4.1-mini`) | Exact Numbers (`num_exact`) | Mean Calibrated Stack `P(AI)` |
| --- | ---: | ---: | ---: | ---: |
| `en` (all 7 domains incl. xlong MD & IETF RFC) | 28 | 24/28 (85.7%) | **27/28 (96.4%)** | 0.503 |
| `en` (frozen 5 domains, `N = 20`) | 20 | 18/20 (90.0%) | **20/20 (100.0%)** | 0.467 |
| `es` | 8 | **8/8 (100.0%)** | **8/8 (100.0%)** | 0.139 |
| `zh` | 4 | **4/4 (100.0%)** | **4/4 (100.0%)** | 0.344 |
| `pt` | 8 | **7/8 (87.5%)** | **8/8 (100.0%)** | 0.328 |
| `de` | 8 | **7/8 (87.5%)** | 7/8 (87.5%) | 0.118 |
| `ja` | 5 | **4/5 (80.0%)** | 4/5 (80.0%) | 0.480 |
| `ko` | 8 | 6/8 (75.0%) | **8/8 (100.0%)** | 0.121 |
| `fr` | 8 | 5/8 (62.5%) | **8/8 (100.0%)** | 0.141 |
| `ru` | 8 | 5/8 (62.5%) | 7/8 (87.5%) | 0.471 |
| **ALL 9 LANGUAGES** | **85** | **70/85 (82.4%)** | **81/85 (95.3%)** | **0.334** |

#### Live GPTZero Model 5.0b Evaluation (`N = 28` EN Passages Across 7 Domains, 1-Shot)

| Domain (`n = 4` held-out each) | Human Rate | Mean AI (`cgp`) | Median AI (`cgp`) |
| --- | ---: | ---: | ---: |
| `en_arxiv_pre2022` | **4/4 (100%)** | 0.0037 | 0.0007 |
| `en_ietf_rfc_pre2022` (formal IETF RFCs) | **4/4 (100%)** | **0.0000** | **0.0000** |
| `en_wikinews_pre2022` | **4/4 (100%)** | **0.0000** | **0.0000** |
| `en_wikipedia_pre2022` | **4/4 (100%)** | **0.0000** | **0.0000** |
| `en_wikipedia_long_md_pre2022` (500–850w MD) | **4/4 (100%)** | **0.0009** | 0.0004 |
| `en_wikipedia_xlong_md_pre2022` (750–1,600w MD) | **4/4 (100%)** | **0.0002** | 0.0001 |
| `en_hn_pre2022` | 3/4 (75%) | 0.2500 | 0.0000 |
| **ALL 24 Formal/Tech/Long-MD (6 domains)** | **24/24 (100%)** | **0.0008** | **0.0000** |
| **ALL 28 EN (7 domains)** | **27/28 (96.4%)** | **0.0364** | **0.0000** |

#### Broad 9-Language & Long-Article Strict Audit (`N = 180`, 1-Shot, Zero Best-of-K)

| Language | `N` | Strict LLM Fact Judge (`gpt-4.1-mini`) | Exact Numbers (`num_exact`) | Exact Markdown (`md_ok`) |
| --- | ---: | ---: | ---: | ---: |
| `en` (7 domains incl. long & xlong MD, IETF RFC) | 60 | **54/60 (90.0%)** | **59/60 (98.3%)** | 52/60 (86.7%) |
| `de` | 15 | **14/15 (93.3%)** | **15/15 (100.0%)** | **15/15 (100.0%)** |
| `es` | 15 | **14/15 (93.3%)** | **15/15 (100.0%)** | **15/15 (100.0%)** |
| `pt` | 15 | **14/15 (93.3%)** | **15/15 (100.0%)** | **15/15 (100.0%)** |
| `ko` | 15 | **13/15 (86.7%)** | **15/15 (100.0%)** | 14/15 (93.3%) |
| `ru` | 15 | 11/15 (73.3%) | 12/15 (80.0%) | 12/15 (80.0%) |
| `ja` | 15 | 10/15 (66.7%) | 14/15 (93.3%) | **15/15 (100.0%)** |
| `fr` | 15 | 9/15 (60.0%) | **15/15 (100.0%)** | **15/15 (100.0%)** |
| `zh` | 15 | 9/15 (60.0%) | **15/15 (100.0%)** | **15/15 (100.0%)** |
| **ALL 9 LANGUAGES** | **180** | **148/180 (82.2%)** | **175/180 (97.2%)** | **168/180 (93.3%)** |

By article length bucket (`N = 180`, raw single-pass generation; in production, `remove_text_invisible` preserves Markdown headings verbatim via `split_protected_text_spans`):

| Length Bucket | `N` | Strict LLM Fact Judge | Exact Numbers (`num_exact`) | Raw Single-Pass `md_ok` |
| --- | ---: | ---: | ---: | ---: |
| `medium` (~150–450w) | 123 | 101/123 (82.1%) | 120/123 (97.6%) | **123/123 (100.0%)** |
| `long` (~500–850w) | 50 | 40/50 (80.0%) | 48/50 (96.0%) | 42/50 (84.0%) |
| `xlong` (750–1,600w MD) | 7 | **7/7 (100.0%)** | **7/7 (100.0%)** | 3/7 (42.9%) |

#### Broad Multilingual Live GPTZero Model 5.0b Evaluation (`N = 85` Scans: 40 EN + 29 Non-EN Outputs + 16 Non-EN Baselines)

Evaluated via `api.gptzero.me/v3/ai/text` (`2026-11-04-base` for EN, `2026-11-25-multilingual` for non-EN):

**English (`N = 40` held-out `v5_output` across all 7 domains & 3 length buckets):**

| Slice | `N` | Human Rate | Mean AI (`cgp`) | Median AI (`cgp`) | Max AI (`cgp`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `en_arxiv_pre2022` | 5 | **5/5 (100%)** | 0.0689 | 0.0000 | 0.3443 |
| `en_hn_pre2022` | 5 | **5/5 (100%)** | 0.0115 | 0.0002 | 0.0314 |
| `en_ietf_rfc_pre2022` | 5 | **5/5 (100%)** | **0.0001** | **0.0000** | 0.0002 |
| `en_wikinews_pre2022` | 5 | **5/5 (100%)** | **0.0001** | **0.0000** | 0.0003 |
| `en_wikipedia_pre2022` | 5 | **5/5 (100%)** | 0.0009 | 0.0000 | 0.0043 |
| `en_wikipedia_long_md_pre2022` (500–850w) | 8 | **8/8 (100%)** | 0.0175 | 0.0010 | 0.0535 |
| `en_wikipedia_xlong_md_pre2022` (750–1,600w) | 7 | **7/7 (100%)** | 0.0284 | 0.0011 | 0.1667 |
| **ALL 40 EN (`24` medium, `9` long, `7` xlong)** | **40** | **40/40 (100%)** | **0.0186** | **0.0001** | **0.3443** |

**Non-English (`8` languages, `2026-11-25-multilingual`, `ai_input` before vs `v5_output` after):**

| Language | `ai_input` Before (`n = 2`) | `v5_output` After | After Mean / Median AI (`cgp`) |
| --- | --- | --- | ---: |
| `ru` | 2/2 Human (mean `0.0003`) | **4/4 Human (100%)** | `0.0312` / `0.0026` |
| `de` | 2/2 Human (mean `0.0058`) | **4/4 Human (100%)** | `0.0394` / `0.0007` |
| `fr` | 2/2 Human (mean `0.0032`) | **4/4 Human (100%)** | `0.0016` / `0.0002` |
| `es` | 2/2 Human (mean `0.0173`) | **4/4 Human (100%)** | `0.0003` / `0.0003` |
| `pt` | 1/2 Human, **1/2 AI (`0.5674`)** | **4/4 Human (100%)** (flipped `0.5674 -> 0.0001`) | `0.0368` / `0.0144` |
| `zh` | 2/2 Human (mean `0.0320`) | **2/2 Human (100%)** | `0.0019` / `0.0019` |
| `ja` | 1/2 Human, **1/2 AI (`0.9912`)** | **3/3 Human (100%)** (flipped `0.9912 -> 0.0016`) | `0.0008` / `0.0004` |
| `ko` | 2/2 Human (mean `0.0007`) | **4/4 Human (100%)** | `0.0003` / `0.0002` |
| **ALL 8 Non-EN** | 14/16 Human, **2/16 AI** (mean `0.1049`, max `0.9912`) | **29/29 Human (100%)** | **`0.0153` / `0.0003`** (max `0.1561`) |

Note: GPTZero's `2026-11-25-multilingual` detector is noticeably less sensitive on non-English LLM rewrites of pre-2022 encyclopedic text than its English `2026-11-04-base` model (flagging only `2/16` non-EN `ai_input` baselines as AI). On both caught non-EN baselines (`pt` `0.5674` and `ja` `0.9912`), `v5` dropped AI probability to `0.0001` and `0.0016` (`human`), and all `69/69` `v5_output` passages across all 9 languages scored **100% Human**.

#### Quantized Artifacts Built on Modal Volume (`raiw-style-rewriter`)

- **Merged `bf16`:** `/vol/models/qwen35-9b-v5-dpo` (~18 GB)
- **GGUF `Q4_K_M`:** `/vol/quantized/qwen35-9b-v5-gguf/raiw-text-rewriter-9b-v5-Q4_K_M.gguf` (**5.3 GiB**)
- **GGUF `Q8_0`:** `/vol/quantized/qwen35-9b-v5-gguf/raiw-text-rewriter-9b-v5-Q8_0.gguf` (**8.9 GiB**)
- **MLX `4-bit`:** `/vol/quantized/qwen35-9b-v5-mlx-4bit` (**4.69 GiB**)

### 7.6 Generation 6 (`qwen35-9b-v6-dpo` & `qwen35-4b-v6-dpo`): Cleaned Corpus + Business/Web Domains + Multilingual Fact-Only DPO

Auditing the `32/180` LLM-judge failures from `v5` revealed three systematic corpus defects: broken MediaWiki template holes (`1,934` rows), mid-sentence truncations (`1,651` rows), and `zh` Simplified/Traditional script drift (`19` rows). We filtered all `3,404` noisy rows from `v5` (`13,549` clean base pairs kept) and harvested `3,950` new pre-2022 everyday, business, finance, legal, policy, writing, academia, and software-engineering passages (StackExchange `workplace`, `money`, `law`, `softwareengineering`, `writing`, `academia`, `ru/es/pt/ja`, plus US Federal Register), yielding **`sft_data_prod_v6`** (`train = 13,665`, `valid = 736`, `test = 734`, `15,135` total across 35 domains and 9 languages).

We trained both **`qwen35-9b-v6-dpo`** (`Qwen/Qwen3.5-9B`, `trigram_jaccard < 0.55` anti-copy gate, `1,500` EN DPO + `500` non-EN fact-only DPO) and a compact **`qwen35-4b-v6-dpo`** (`Qwen/Qwen3.5-4B`, `1,800` EN DPO + `600` non-EN fact-only DPO) on Modal 1× H100 (`max_seq_length = 4096`).

#### Held-Out 35-Domain 9-Language Strict Audit (`N = 115`, 1-Shot, Zero Best-of-K)

| Language | `N` | **`qwen35-9b-v6-dpo` LLM Judge** | `qwen35-4b-v6-dpo` LLM Judge | `v5 9B` LLM Judge | **`qwen35-9b-v6-dpo` Exact Numbers** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `en` (14 domains) | 52 | **50/52 (96.2%)** | 47/52 (90.4%) | 90.0% | **51/52 (98.1%)** |
| `ru` | 10 | **10/10 (100.0%)** | **10/10 (100.0%)** | 73.3% | **10/10 (100.0%)** |
| `ja` | 8 | **8/8 (100.0%)** | 4/8 (50.0%) | 66.7% | **8/8 (100.0%)** |
| `ko` | 4 | **4/4 (100.0%)** | **4/4 (100.0%)** | 86.7% | **4/4 (100.0%)** |
| `es` | 12 | 11/12 (91.7%) | **12/12 (100.0%)** | 93.3% | **12/12 (100.0%)** |
| `pt` | 11 | 10/11 (90.9%) | **11/11 (100.0%)** | 93.3% | **11/11 (100.0%)** |
| `de` | 7 | 6/7 (85.7%) | **7/7 (100.0%)** | 93.3% | 6/7 (85.7%) |
| `fr` | 7 | **6/7 (85.7%)** | **6/7 (85.7%)** | 60.0% | **7/7 (100.0%)** |
| `zh` | 4 | **3/4 (75.0%)** | **3/4 (75.0%)** | 60.0% | **4/4 (100.0%)** |
| **ALL 9 LANGUAGES** | **115** | **108/115 (93.9%)** | **104/115 (90.4%)** | **82.2%** | **113/115 (98.3%)** |

Surrogate mean calibrated stack `P(AI)` (`N = 115`): **`0.3755`** (`9B-v6`), **`0.3809`** (`4B-v6`), both lower than `v2 9B` (`0.408`).

#### Live GPTZero Model 5.0b Evaluation (`N = 34` Scored Across 12 EN Domains, Incl. Business/Law/Finance/Policy/SWE/Writing/Academia, 1-Shot)

| Model (`1-Shot`, 12 EN Domains) | Human Rate | Mixed / AI | Mean AI (`cgp`) | Median AI (`cgp`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`qwen35-9b-v6-dpo`** (`N = 22`) | **21/22 (95.5%)** | `0` / `1` | **0.0727** | **0.0001** | **100% Human** across all 11 business/law/finance/policy/SWE/writing/academia/RFC/HN/Wikinews/Long-MD domains (`1/2` on arXiv) |
| **`qwen35-4b-v6-dpo`** (`N = 12`, **2.22 GiB** MLX 4-bit) | **11/12 (91.7%)** | `1` / **`0`** | **0.1097** | **0.0005** | **Zero AI flags** across all 12 domains (`1` borderline `0.500` mixed on SWE) |

#### Quantized `v6` Artifacts on Modal Volume (`raiw-style-rewriter`)

- **`qwen35-9b-v6-dpo`:** `bf16` (`/vol/models/qwen35-9b-v6-dpo`), `GGUF` (`Q4_K_M` **5.3 GiB**, `Q8_0` **8.9 GiB** at `/vol/quantized/qwen35-9b-v6-gguf`), `MLX 4-bit` (`/vol/quantized/qwen35-9b-v6-mlx-4bit`).
- **`qwen35-4b-v6-dpo`:** `bf16` (`/vol/models/qwen35-4b-v6-dpo`), `GGUF` (`Q4_K_M` **2.6 GiB**, `Q8_0` **4.2 GiB** at `/vol/quantized/qwen35-4b-v6-gguf`), `MLX 4-bit` (**2.22 GiB** at `/vol/quantized/qwen35-4b-v6-mlx-4bit`).

### 7.7 Generation 7 (`qwen35-9b-v7-dpo`): Anti-Copy Casual & First-Person Warm-Start

Prior generations (`v1`–`v6`) trained exclusively on formal AI teacher rewrites, which caused `v6` to trigger a copy-verbatim shortcut (`trigram_jaccard = 0.51–0.68`) on casual first-person social posts (contractions, emoji, URLs, trailing hashtag lines).

We warm-started **`qwen35-9b-v7-dpo`** from `/vol/models/qwen35-9b-v6-dpo` on `sft_data_prod_v7` (`4,996` train / `385` valid / `392` test: `2,773` strict anti-copy casual/first-person pairs with `trigram_jaccard < 0.45` mixed with `2,500` stratified 9-language `v6` replay pairs), followed by `500`-prompt EN DPO with `trigram_jaccard < 0.45` hard gating:

- **Held-out 15-domain casual + formal eval (`eval_dpo.json`, `N = 49`):** DPO raised `gate_pass_rate` from `69.4%` (SFT) to **`75.5%`** (`num_exact = 89.8%`, `100%` on `en_arxiv`, `en_wikipedia`, `en_wikinews`, `casual_en_hn`, `casual_en_se_writing`, `casual_en_wikinews`).
- **Live GPTZero Model 5.0b (`2026-11-04-base`) on casual first-person social post (1-pass, `temp=0.85`, `top_p=0.92`):** dropped from `100.0% AI / 0.0% Human` to **`98.91% Human / 1.09% AI`** (`high` confidence, `trigram_jaccard = 0.302`) with 100% of numbers, dates, product names, emoji, URL, and hashtags preserved.
- **Library alignment (`v0.93.1`):** `split_protected_text_spans` now locks hashtag-only lines as `markdown_structure`, and native `raiw-text-rewriter-*` local rewriters default to `temperature=0.85, top_p=0.92`.
- **Artifacts on Modal Volume (`raiw-style-rewriter`):** `bf16` (`/vol/models/qwen35-9b-v7-dpo`), `GGUF` (`/vol/quantized/qwen35-9b-v7-gguf`), `MLX 4-bit` (`/vol/quantized/qwen35-9b-v7-mlx-4bit`).

### 7.8 Generations 8–9 (`qwen35-9b-v9-dpo`): On-Policy Live GPTZero 5.0b Oracle DPO

Real-world evaluation on modern 2026 content (social posts, clinical/health blogs, product landing pages, and developer portfolio prose) showed `v7` still flagged AI on most modern articles (`12.5%` Human on 16 AI-flagged real passages). We ran two on-policy oracle-in-the-loop warm-start rounds:

- **Generation 8 (`qwen35-9b-v8-dpo`):** `K=6` rollout from `v7` across `174` disjoint modern prompts, `598` candidates scored directly on live **GPTZero Model 5.0b**, yielding `53` live-verified Human SFT targets + `77` direct live GPTZero DPO pairs -> lifted 24-text real-world Human rate to **`41.7%`** (`10/24`, `meanAI = 0.581`, `trigram_jaccard = 0.268`).
- **Generation 9 (`qwen35-9b-v9-dpo`, published):** trained a prompt-grouped 5-fold CV `FacebookAI/roberta-large` surrogate (`OOF ROC-AUC = 0.8875`, Spearman `0.7497`) on `631` leak-free live GPTZero 5.0b labels, ran `K=6` rollout from `v8` across `250` prompts (`1,500` candidates), and trained `v9` on `1,243` SFT examples + `436` on-policy DPO pairs (`231` live GPTZero 5.0b gold pairs + `54` high-margin style pairs + `151` explicit fact-guard negative pairs):
  - **24 strictly held-out real-world modern texts (1-shot, live GPTZero 5.0b):** **`16/24 (66.7% Human)`**, `1` Mixed, `7` AI (`meanAI = 0.320`, `trigram_jaccard = 0.234`, `0` missing digits across all `24/24` passages).
  - **Broad 180-passage 9-language regression benchmark (`eval_broad_180.json`):** **`177/180 (98.3%)` `num_exact`** and **`174/180 (96.7%)` `md_ok`** (exceeding `v5`'s `97.2%` / `93.3%`, with `100%` `num_exact` on `de, es, fr, ja, ko, pt, zh`).
  - **Surrogate reranking negative result:** after `v9` trained against the surrogate, out-of-distribution Goodhart shift dropped surrogate AUC on unseen `v9` outputs to `0.5332`, so 1-shot `v9` (`66.7%`) beat surrogate Best-of-4 (`54.2%`); runtime stays pure 1-shot with zero reranker overhead.
  - **Library alignment (`v0.93.3`):** raised native `raiw-text-rewriter-*` default sampling in `_local_rewrite_sampling` from `(0.85, 0.92)` to `(1.0, 0.95)` (anti-copy retry cap `1.08`, `+0.04` step) after end-to-end MLX 4-bit verification confirmed `t=1.02` flips medical blogs from `AI` to `0.000–0.003 Human` with exact digits preserved.
  - **Artifacts on Modal Volume (`raiw-style-rewriter`):** `bf16` (`/vol/models/qwen35-9b-v9-dpo`), `GGUF` (`/vol/quantized/qwen35-9b-v9-gguf`), `MLX 4-bit` (`/vol/quantized/qwen35-9b-v9-mlx-4bit`).

### 7.9 Generations 11–13 (Gemma-4 12B & E4B): Full Live GPTZero 5.0b Audit and v12/v13 Ablations

Following the base-model switch to `google/gemma-4-12B-it` (`wiltodelta/raiw-text-rewriter-12b`, checkpoint `gemma4-12b-v11-2-dpo`) and `google/gemma-4-E4B-it` (`wiltodelta/raiw-text-rewriter-4b`, checkpoint `gemma4-e4b-v11-2-dpo`), we ran a 266-scan live GPTZero 5.0b audit (`2026-11-04-base` EN + `2026-12-16-multilingual` non-EN), an end-to-end shipped-pipeline seed-variance check, and two follow-up training ablations (`v12-dpo`, `v13-dpo`).

#### Live GPTZero 5.0b Head-to-Head (`N = 28` Adversarial H2H + `N = 40` Blind Held-Out + `N = 18` Fact-Masked API)

| Model (1-Shot) | H2H-28 Human | H2H-28 Strict `H+NLI+num` | Blind-20 AI-Flagged Human | Blind-20 `mean_cgp` | Blind-20 `NLI` | Blind-20 Strict `H+NLI+num` | 12 Long EN Human | `Jaccard` (EN 12) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemma4-12b-v11-2-dpo` (published)** | 9/28 (32.1%) | **6/28 (#1)** | 15/20 (75.0%) | 0.269 | 0.727 | 9/20 | 7/12 (58.3%) | 0.282 |
| `abacusai/Smaug-Humanizer` (12B Gemma-4) | 10/28 (35.7%) | 4/28 | **16/20 (80.0%)** | **0.214** | 0.724 | 9/20 | **9/12 (75.0%)** | **0.201** |
| `jialinyyzz/humanizer` (#1 HF, 12B Gemma-4) | 7/28 (25.0%) | 2/28 | — | — | — | — | — | — |
| `qwen35-9b-v9-dpo` (legacy 9B) | **14/28 (50.0%)** | 4/28 | — | — | — | — | — | — |
| `gemma4-e4b-v11-2-dpo` (compact 4B) | 3/28 (10.7%) | 2/28 | — | — | — | — | — | — |
| `gemma4-12b-v12-dpo` (ablation, not shipped) | — | — | 11/20 (55.0%) | 0.442 | **0.790** | **10/20** | 4/12 (33.3%) | 0.337 |
| `gemma4-12b-v13-dpo` (ablation, not shipped) | — | — | 11/20 (55.0%) | 0.463 | 0.675 | 7/20 | 4/12 (33.3%) | 0.520 |

Key verified findings:

- **Published `v11.2` leads on strict clean passes across all 68 live-scanned texts (`30/68` vs `28/68` for `Smaug`)**, and `4b` (`3/28 = 10.7%`, `mean_cgp = 0.889` across H2H-28; on the 12-post `heldout_real_en` subset from the same 2026-12-23 audit: `3/12` Human, `1/12` Mixed, `8/12` AI, `mean_cgp = 0.742`, **`2/12` strict** — specifically **`0/9` Human on the 9 pure-English posts under `2026-11-04-base`** and `3/3` Human / `2/3` strict on the 3 Russian posts under `2026-12-16-multilingual`, left `null` in `leaderboard.json` because earlier model runs scored those 3 Russian posts under `2026-11-25-multilingual`) is scoped as a compact token-watermark scrubber rather than a post-hoc detector evader.
- **Fact-masked API mode (`0.7 / 0.9` + `[[RAIW_SPAN_k]]` masks) scored `0/18` Human (`mean_cgp = 1.000`)** on both `12b` and `4b`. Library CLI (`--rewriter-backend api|ollama`) and `build_text_api_rewriter` now route `raiw-text-rewriter*` and `ai-text-humanizer` models through native unmasked `1.0 / 0.95` rewriting with bidirectional ALL-CAPS/URL guards, symmetric small-cardinal swaps (`3 <-> three`), CJK character 3-gram anti-copy, and typed `_PlaceholderMismatchError` per-span fallback.
- **Shipped-pipeline seed variance (`remove_text_invisible()`, `seed=0` vs `seed=42`):** hard clinical blogs (`veedma_blog_5473`, `veedma_blog_1898`) stayed `0/3` AI (`cgp = 1.000`) across seeds while `veedma_landing_` stayed `2/2` Human (`cgp = 0.061–0.065`), confirming that long-EN failures are weight-determined rather than seed noise.
- **Why `v12-dpo` and `v13-dpo` were not shipped:**
  - **`v12-dpo`** (`4,242` expanded SFT pairs from `v6/v7` + `184` on-policy DPO pairs with `91` hard semantic negatives) improved `NLI` (`0.727 -> 0.790`) and strict `H+NLI+num` (`9/20 -> 10/20`), but adding 3,000+ conservative `v6/v7` pairs raised long-EN `Jaccard` (`0.282 -> 0.337`) and dropped raw Human rate (`75% -> 55%`).
  - **Domain-shift probe before `v13`:** on legacy `sft_train.jsonl` prompts, `v11.2` already passed `313/318` (**98.4% Human**), whereas on 79 fresh 3-paragraph essays generated directly by base `google/gemma-4-12B-it`, **both `Smaug` (`0/79`, 0.0%) and `v11.2` (`3/79`, 3.8%) failed**.
  - **`v13-dpo`** (warm-started from `v11.2` on `198` reverse `modern Gemma-4 AI -> pre-2022 human` pairs + `80` non-EN anchors + `278` DPO pairs vs `v11.2`'s own modern-AI rollouts and `80` hard semantic negatives) cracked two hard plain-prose Veedma blogs (`veedma_blog_5473` at `cgp = 0.203`, `veedma_blog_1710` at `cgp = 0.323`) plus `de_ev_explainer` (`0.000`) and `ru_official_notice` (`0.006`), but plain-prose-only training caused verbatim copying on HTML/landing pages (`Jaccard = 0.66–0.98`), keeping overall Blind-20 at `11/20 (55%)`.
- **Conclusion:** keep `gemma4-12b-v11-2-dpo` as the production checkpoint. Future gains beyond `v11.2` require mixed HTML+prose distribution-level RL (e.g., GRPO-MMD) rather than additional SFT/DPO passes on synthetic or legacy pairs.
- **Archived training & evaluation data (DigitalOcean Spaces):** indexed in `s3://raiw/research/text-rewriter-datasets-2026-12/README.md` and `complete.json` (SHA-256 verified):
  - `modal-vol-datasets-v1-v11-2026-12-18.tar.gz` — full Modal volume snapshot of `sft_data_prod_v1..v7`, `v8_oracle/`, `v9/`, `v10/`, `v10_dual/`, `v10_from_v7/`, and production `v11_gemma4/` (`sft_train.jsonl`, `clean_pairs_for_grpo.jsonl`, `v11_1_dpo_pairs.jsonl`).
  - `eval-benchmarks-v10-v11-2026-12-18.tar.gz` — Modal training, evaluation, and quantization scripts (`modal_v11_2_gemma4_sft.py`, `modal_v11_2_gemma4_dpo.py`, `modal_quantize_gemma4_v11.py`) plus H2H and GPTZero evaluation suites.
  - `local-raw-corpora-and-evals-v1-v10-2026-12-29.tar.gz` — raw pre-2022 source corpora (`corpus_pre2022_*`, `pairs_raw_*`), `gptzero-calibration` (60 probes), pilot datasets, `real_content_eval/`, `head_to_head/`, `eval_v1..v6/`, and `v5..v10` evals & Modal harnesses (obsolete local weights excluded).
  - `text-benchmarks-nov-dec-2026.tar.gz` — Nov-Dec 2026 text watermark benchmark data runs (`threefry`, `open-baselines`, `automark`, `reflip`, `postmark27`, etc.; `.venv`/binaries excluded) plus Dec 11 GPTZero review CSVs.
  - `live-gptzero-300k-2026-12-23/`, `v12-gemma4-2026-12-23/`, and `v13-gemma4-2026-12-23/` — each with a `manifest.json` covering live GPTZero 5.0b scans, blind40 held-out outputs, and `v12`/`v13` ablation scripts/labels.
  - Companion git-tracked real provider text watermark captures live in `data/captures/2026-12/text/` (`prompts.json` + `manifest.csv`).
