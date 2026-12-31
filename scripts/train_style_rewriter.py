#!/usr/bin/env python3
"""Experimental SFT + DPO/GRPO factual style-rewriter harness for AI-detector research.

This training harness is intentionally kept outside the installed
``remove_ai_watermarks`` package while feeding the supported span-protected
prose rewriter checkpoints (see ``CLAUDE.md`` and ``docs/gptzero-ml-research.md``). It
provides five composable stages for researching whether supervised fine-tuning
on ``(AI rewrite -> authentic human text)`` pairs followed by DPO/GRPO with a
calibrated surrogate detector and strict factual-fidelity gate can lower
post-hoc stylometric AI-detector scores without altering facts:

1. ``calibrate-surrogates``: benchmark local open-source detectors
   (analytical Fast-DetectGPT curvature, sentence-level perplexity/burstiness,
   optional Binoculars, and supervised RoBERTa/DeBERTa classifiers) on paired
   human vs. AI texts and calibrate them against optional GPTZero 5.0b labels.
2. ``build-pairs``: construct ``(ai_text -> human_text)`` SFT datasets with
   deterministic factual-gate filtering and leak-free source-level splits.
3. ``score-reward``: evaluate candidate rewrites under the composite
   ``fact_gate * human_score * length_penalty`` reward and optionally emit DPO
   preference pairs ``(prompt, chosen, rejected)``.
4. ``train-sft`` / ``train-dpo``: generate reproducible MLX (Apple Silicon) or
   TRL/PEFT (CUDA GPU) training configs and optionally launch training.
5. ``eval-gptzero-probe``: SHA-256-cached Playwright CDP probe against live
   GPTZero (dry-run by default to report word-credit cost before spending).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from remove_ai_watermarks.text import verify_text_rewrite_facts  # noqa: E402
from remove_ai_watermarks.text_api import build_chat_completion_client  # noqa: E402

log = logging.getLogger(__name__)

DEFAULT_CAUSAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_CLASSIFIER_MODEL = "fakespot-ai/roberta-base-ai-text-detection-v1"
DEFAULT_MLX_BASE_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
DEFAULT_CUDA_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SFT_SYSTEM_PROMPT = (
    "Rewrite the user's passage into natural, authentic human prose. "
    "Preserve every concrete fact, number, date, percentage, proper noun, "
    "technical identifier, polarity, and causal claim with 100% fidelity. "
    "Do not add new facts, omit existing facts, or include preamble."
)

AI_CORRUPTION_SYSTEM_PROMPT = (
    "Rewrite the user's passage in clean, polished, standard informational prose. "
    "Keep every single fact, number, date, unit, proper noun, and technical claim "
    "strictly accurate. Return only the rewritten passage."
)

FACT_VERIFIER_SYSTEM_PROMPT = (
    "You are a strict factual-equivalence auditor. Compare SOURCE and CANDIDATE. "
    "Return ONLY valid JSON with keys: "
    '{"facts_preserved": true|false, "missing_facts": [...], "altered_facts": [...], "added_facts": [...]}. '
    "Mark facts_preserved=false if ANY number, date, entity, unit, negation, or causal claim changed."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\u0410-\u042f\u04010-9\"'(\[])")
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?")


@dataclass(frozen=True)
class ProbeSample:
    """Single labeled text sample for surrogate calibration."""

    sample_id: str
    pair_id: str
    domain: str
    label: Literal["human", "ai"]
    variant: str
    text: str
    gptzero_ai_prob: float | None = None


@dataclass(frozen=True)
class SurrogateMetrics:
    """Per-sample local detector measurements."""

    sample_id: str
    pair_id: str
    domain: str
    label: Literal["human", "ai"]
    variant: str
    word_count: int
    fast_detectgpt_z: float
    mean_nll: float
    perplexity: float
    sentence_nll_std: float
    sentence_nll_cv: float
    classifier_ai_prob: float | None
    binoculars_score: float | None
    gptzero_ai_prob: float | None
    deterministic_fact_ok: bool | None


@dataclass(frozen=True)
class RewardBreakdown:
    """Composite RL/DPO reward decomposition for a candidate rewrite."""

    deterministic_fact_ok: bool
    llm_fact_ok: bool | None
    fact_gate: float
    surrogate_ai_prob: float
    human_score: float
    length_ratio: float
    length_penalty: float
    trigram_overlap: float
    copy_penalty: float
    total_reward: float


# Built-in multi-domain authentic-style human reference passages containing dense
# concrete facts (dates, measurements, named entities, technical identifiers)
# for zero-setup PoC surrogate calibration.
BUILTIN_HUMAN_PROBES: tuple[dict[str, str], ...] = (
    {
        "pair_id": "tech_sqlite_wal",
        "domain": "systems_engineering",
        "text": (
            "We moved our ingest worker off rollback journal mode onto SQLite WAL in March 2024 "
            "after tail latency on the Raspberry Pi 5 nodes crossed 420 ms during nightly compaction. "
            "With PRAGMA synchronous=NORMAL and a 64 MiB cache_size, p99 write time dropped to 18 ms "
            "at 1,400 rows per second. The catch was checkpoint starvation: two long-lived analytics "
            "queries kept holding read snapshots open for nearly 40 minutes, which let the -wal file "
            "balloon past 2.3 GiB before we added a 30-second query timeout and moved reporting to a "
            "separate replica synced every 5 minutes."
        ),
    },
    {
        "pair_id": "science_lithium_battery",
        "domain": "materials_science",
        "text": (
            "In the 2023 Argonne cycling trials, nickel-rich NMC811 pouch cells held 87.4% of initial "
            "discharge capacity after 1,000 full cycles at 25 C when the upper cutoff voltage was "
            "capped at 4.20 V instead of 4.35 V. Pushing the cutoff to 4.35 V added roughly 11% more "
            "first-cycle energy density, from 248 Wh/kg to 275 Wh/kg, yet accelerated cathode cracking "
            "and drove impedance growth up by 63% over the same cycle window. Researchers led by "
            "Dr. Elena Vance traced most of the capacity fade to transition-metal dissolution above "
            "4.28 V rather than lithium plating on the graphite anode."
        ),
    },
    {
        "pair_id": "finance_port_logistics",
        "domain": "business_operations",
        "text": (
            "Port of Tacoma container throughput slipped 6.2% year over year in Q2 2025 to 812,400 TEU "
            "after three trans-Pacific carriers shifted weekly sailings to Prince Rupert to dodge "
            "drayage bottlenecks along Interstate 5. Rail dwell time still averaged 4.8 days in May, "
            "down from 7.1 days in January 2025 once Union Pacific added 14 extra intermodal well-car "
            "consists. Terminal operators budgeted $19.5 million for yard crane electrification in FY2026, "
            "expecting diesel fuel spend to fall by $2.1 million a year once all 12 rubber-tired "
            "gantries are converted."
        ),
    },
    {
        "pair_id": "history_maritime_radio",
        "domain": "history",
        "text": (
            "Following the sinking of RMS Titanic on April 15, 1912, delegates from 29 countries met "
            "in London for the 1912 International Radiotelegraph Convention and mandated continuous "
            "24-hour listening watches on 500 kHz for passenger ships carrying more than 50 people. "
            "Before that rule took effect in July 1913, coastal freighters like SS Californian routinely "
            "shut down their Marconi spark-gap sets at 11:30 p.m. because only a single operator was "
            "paid to staff the wireless shack. Even with the new convention, enforcement lagged on "
            "smaller cargo vessels until vacuum-tube auto-alarms became affordable in the late 1920s."
        ),
    },
    {
        "pair_id": "medicine_sleep_cohort",
        "domain": "clinical_research",
        "text": (
            "Across 4,180 adults aged 45 to 68 tracked in the Zurich Longitudinal Sleep Study between "
            "2016 and 2024, irregular bedtimes varying by more than 90 minutes across the week "
            "correlated with a 1.34 hazard ratio for incident hypertension, even after adjusting for "
            "mean sleep duration, BMI, and smoking status. Participants averaging 7.2 hours on a steady "
            "schedule showed lower morning systolic readings by 4.6 mmHg compared with peers logging "
            "the same weekly total through 5.5-hour weeknights and 9.5-hour weekend catch-up sleep. "
            "Actigraphy wristbands recorded at least 14 consecutive nights per wave with 92% adherence."
        ),
    },
    {
        "pair_id": "ops_incident_postmortem",
        "domain": "incident_report",
        "text": (
            "At 08:14 UTC on November 12, 2025, TLS handshake failures spiked to 38% across eu-central-1 "
            "edge nodes after an automated cert-manager renewal rotated the intermediate CA bundle "
            "without reloading the Envoy SDS cache. Customers on API v3 saw HTTP 503 errors for 19 "
            "minutes until on-call engineer Priya Nair rolled back config revision r-4821 at 08:33 UTC "
            "and drained 6 stuck proxies in Frankfurt. No customer data was lost, though 14,200 webhook "
            "deliveries had to be replayed from the Kafka dead-letter topic over the next 45 minutes."
        ),
    },
)


def sha256_text(text: str) -> str:
    """Return hex SHA-256 of normalized UTF-8 text for oracle verdict caching."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize_words(text: str) -> list[str]:
    """Extract lowercase word tokens for length and n-gram overlap metrics."""
    return [match.group(0).lower() for match in _WORD_RE.finditer(text)]


def trigram_jaccard(left: str, right: str) -> float:
    """Compute word-trigram Jaccard similarity to detect near-verbatim copying."""
    left_words = tokenize_words(left)
    right_words = tokenize_words(right)
    if len(left_words) < 3 or len(right_words) < 3:
        return 0.0
    left_ngrams = {tuple(left_words[i : i + 3]) for i in range(len(left_words) - 2)}
    right_ngrams = {tuple(right_words[i : i + 3]) for i in range(len(right_words) - 2)}
    union = left_ngrams | right_ngrams
    if not union:
        return 0.0
    return len(left_ngrams & right_ngrams) / len(union)


def split_sentences(text: str) -> list[str]:
    """Split prose into non-empty sentence chunks for burstiness scoring."""
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute exact Mann-Whitney U AUROC without requiring scikit-learn."""
    if len(labels) != len(scores) or not labels:
        return float("nan")
    positives = [score for label, score in zip(labels, scores, strict=True) if label == 1]
    negatives = [score for label, score in zip(labels, scores, strict=True) if label == 0]
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def compute_tpr_at_fpr(labels: Sequence[int], scores: Sequence[float], max_fpr: float = 0.05) -> float:
    """Compute highest TPR achievable while keeping empirical FPR <= max_fpr."""
    if len(labels) != len(scores) or not labels:
        return float("nan")
    positives = [score for label, score in zip(labels, scores, strict=True) if label == 1]
    negatives = [score for label, score in zip(labels, scores, strict=True) if label == 0]
    if not positives or not negatives:
        return float("nan")
    thresholds = sorted(set(scores), reverse=True)
    best_tpr = 0.0
    for threshold in thresholds:
        fpr = sum(1 for neg in negatives if neg >= threshold) / len(negatives)
        if fpr <= max_fpr:
            tpr = sum(1 for pos in positives if pos >= threshold) / len(positives)
            best_tpr = max(best_tpr, tpr)
    return best_tpr


def spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation with average-rank tie handling."""
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")

    def _ranks(values: Sequence[float]) -> list[float]:
        indexed = sorted(enumerate(values), key=lambda pair: pair[1])
        ranks = [0.0] * len(values)
        i = 0
        while i < len(indexed):
            j = i
            while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry, strict=True))
    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    if var_x <= 0.0 or var_y <= 0.0:
        return float("nan")
    return cov / math.sqrt(var_x * var_y)


def _select_torch_device(preferred: str = "auto") -> str:
    import torch

    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CausalSurrogateScorer:
    """Computes analytical Fast-DetectGPT curvature, perplexity, and sentence burstiness.

    Uses the exact closed-form conditional probability curvature from Bao et al.
    (ICLR 2024, Fast-DetectGPT):

        z = (sum_t log p(x_t | x_<t) - sum_t E_{y~p}[log p(y | x_<t)])
            / sqrt(sum_t Var_{y~p}[log p(y | x_<t)])

    Higher ``z`` means the observed tokens sit unusually close to the model's
    high-probability peaks (characteristic of LLM sampling); lower ``z`` means
    more surprising human-like lexical choices.
    """

    def __init__(self, model_name: str = DEFAULT_CAUSAL_MODEL, device: str = "auto") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = _select_torch_device(device)
        dtype = torch.float16 if self.device in {"cuda", "mps"} else torch.float32
        log.info("Loading causal surrogate model %s on %s (%s)", model_name, self.device, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.train(False)

    def _token_stats(self, text: str, max_length: int = 1024) -> tuple[float, float]:
        """Return (fast_detectgpt_z, mean_nll) for a text span."""
        import torch

        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = encoded["input_ids"].to(self.device)
        if input_ids.shape[1] < 4:
            return 0.0, 0.0

        with torch.no_grad():
            logits = self.model(input_ids=input_ids).logits[:, :-1, :].float()
            labels = input_ids[:, 1:].unsqueeze(-1)
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)

            observed_log_probs = log_probs.gather(dim=-1, index=labels).squeeze(-1)
            expected_log_probs = (probs * log_probs).sum(dim=-1)
            expected_sq_log_probs = (probs * log_probs.square()).sum(dim=-1)
            variance = torch.clamp(expected_sq_log_probs - expected_log_probs.square(), min=1e-8)

            discrepancy = (observed_log_probs.sum() - expected_log_probs.sum()) / torch.sqrt(variance.sum())
            mean_nll = float((-observed_log_probs.mean()).item())
            return float(discrepancy.item()), mean_nll

    def score(self, text: str) -> dict[str, float]:
        """Score full passage and per-sentence NLL burstiness."""
        z_score, mean_nll = self._token_stats(text)
        sentence_nlls: list[float] = []
        for sentence in split_sentences(text):
            if len(tokenize_words(sentence)) >= 4:
                _, sent_nll = self._token_stats(sentence, max_length=256)
                sentence_nlls.append(sent_nll)
        if len(sentence_nlls) >= 2:
            s_mean = sum(sentence_nlls) / len(sentence_nlls)
            s_var = sum((v - s_mean) ** 2 for v in sentence_nlls) / len(sentence_nlls)
            s_std = math.sqrt(s_var)
            s_cv = s_std / max(s_mean, 1e-6)
        else:
            s_std = 0.0
            s_cv = 0.0
        return {
            "fast_detectgpt_z": z_score,
            "mean_nll": mean_nll,
            "perplexity": math.exp(min(mean_nll, 20.0)),
            "sentence_nll_std": s_std,
            "sentence_nll_cv": s_cv,
        }

    def generate_rewrite(
        self,
        text: str,
        *,
        system_prompt: str,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
    ) -> str:
        """Generate a local rewrite using the loaded causal LM (for PoC probes)."""
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=max(temperature, 1e-3),
                top_p=0.92,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0, inputs["input_ids"].shape[1] :]
        return str(self.tokenizer.decode(generated, skip_special_tokens=True)).strip()


class BinocularsScorer:
    """Zero-shot Binoculars scorer (Hans et al., ICML 2024): PPL(observer) / X-PPL(observer, performer).

    Lower Binoculars scores indicate AI-generated text; higher scores indicate human text.
    """

    def __init__(self, observer_name: str, performer_name: str, device: str = "auto") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = _select_torch_device(device)
        dtype = torch.float16 if self.device in {"cuda", "mps"} else torch.float32
        log.info("Loading Binoculars pair observer=%s performer=%s on %s", observer_name, performer_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(observer_name)
        self.observer = (
            AutoModelForCausalLM.from_pretrained(observer_name, torch_dtype=dtype).to(self.device).train(False)
        )
        self.performer = (
            AutoModelForCausalLM.from_pretrained(performer_name, torch_dtype=dtype).to(self.device).train(False)
        )

    def score(self, text: str, max_length: int = 1024) -> float:
        """Return Binoculars ratio (higher = more human, lower = more AI)."""
        import torch
        import torch.nn.functional as F

        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = encoded["input_ids"].to(self.device)
        if input_ids.shape[1] < 4:
            return 1.0
        with torch.no_grad():
            obs_logits = self.observer(input_ids=input_ids).logits[:, :-1, :].float()
            perf_logits = self.performer(input_ids=input_ids).logits[:, :-1, :].float()
            labels = input_ids[:, 1:]
            ppl = F.cross_entropy(obs_logits.transpose(1, 2), labels, reduction="mean")
            perf_probs = torch.softmax(perf_logits, dim=-1)
            obs_log_probs = torch.log_softmax(obs_logits, dim=-1)
            x_ppl = -(perf_probs * obs_log_probs).sum(dim=-1).mean()
            return float((ppl / torch.clamp(x_ppl, min=1e-6)).item())


class ClassifierSurrogateScorer:
    """Supervised sequence classifier AI-probability scorer (RoBERTa / DeBERTa).

    Supports both standard ``AutoModelForSequenceClassification`` checkpoints
    (such as ``fakespot-ai/roberta-base-ai-text-detection-v1``) and
    ``desklib/ai-text-detector-v1.01`` (DeBERTa-v3-large + mean pooling + sigmoid).
    """

    def __init__(self, model_name: str = DEFAULT_CLASSIFIER_MODEL, device: str = "auto") -> None:
        import torch
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = _select_torch_device(device)
        log.info("Loading classifier surrogate %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        config = AutoConfig.from_pretrained(model_name)
        architectures = getattr(config, "architectures", None) or []
        self._is_desklib = "DesklibAIDetectionModel" in architectures

        if self._is_desklib:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            self.backbone = AutoModel.from_config(config).to(self.device).train(False)
            self.head = torch.nn.Linear(int(config.hidden_size), 1).to(self.device).train(False)
            weights_path = hf_hub_download(repo_id=model_name, filename="model.safetensors")
            state = load_file(weights_path, device=self.device)
            backbone_state = {
                (k[len("model.") :] if k.startswith("model.") else k): v
                for k, v in state.items()
                if not k.startswith("classifier.")
            }
            self.backbone.load_state_dict(backbone_state, strict=True)
            self.head.weight.data.copy_(state["classifier.weight"])
            self.head.bias.data.copy_(state["classifier.bias"])
            self.model: Any = None
            self._ai_label_idx = 1
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).train(False)
            self.backbone = None
            self.head = None
            id2label = getattr(config, "id2label", None) or {}
            ai_idx = 1
            for idx_key, label_name in id2label.items():
                if any(token in str(label_name).lower() for token in ("ai", "fake", "chatgpt", "machine", "generated")):
                    ai_idx = int(idx_key)
                    break
            self._ai_label_idx = ai_idx

    def score_ai_prob(self, text: str, max_length: int = 512) -> float:
        """Return P(AI | text) in [0, 1]."""
        import torch

        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            if self._is_desklib:
                if self.backbone is None or self.head is None:
                    raise RuntimeError("Desklib backbone and classification head must be initialized.")
                outputs = self.backbone(**encoded)
                hidden = outputs.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
                pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                logit = self.head(pooled).squeeze()
                return float(torch.sigmoid(logit).item())
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)
            return float(probs[0, self._ai_label_idx].item())


def compute_composite_reward(
    source_text: str,
    candidate_text: str,
    *,
    surrogate_ai_prob: float,
    llm_fact_ok: bool | None = None,
    copy_threshold: float = 0.65,
    copy_weight: float = 0.5,
) -> RewardBreakdown:
    """Compute gated RL/DPO reward that never trades factual fidelity for lower AI score."""
    det_ok = verify_text_rewrite_facts(source_text, candidate_text)
    fact_pass = det_ok and (llm_fact_ok is not False)
    fact_gate = 1.0 if fact_pass else 0.0

    src_words = max(len(tokenize_words(source_text)), 1)
    cand_words = len(tokenize_words(candidate_text))
    length_ratio = cand_words / src_words
    if 0.80 <= length_ratio <= 1.25:
        length_penalty = 1.0
    else:
        deviation = min(abs(length_ratio - 0.80), abs(length_ratio - 1.25))
        length_penalty = max(0.0, 1.0 - 2.0 * deviation)

    overlap = trigram_jaccard(source_text, candidate_text)
    copy_penalty = copy_weight * max(0.0, overlap - copy_threshold)
    human_score = max(0.0, min(1.0, 1.0 - surrogate_ai_prob))
    total = max(0.0, fact_gate * human_score * length_penalty - copy_penalty)

    return RewardBreakdown(
        deterministic_fact_ok=det_ok,
        llm_fact_ok=llm_fact_ok,
        fact_gate=fact_gate,
        surrogate_ai_prob=surrogate_ai_prob,
        human_score=human_score,
        length_ratio=length_ratio,
        length_penalty=length_penalty,
        trigram_overlap=overlap,
        copy_penalty=copy_penalty,
        total_reward=total,
    )


def verify_facts_with_llm(
    source_text: str,
    candidate_text: str,
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    disable_reasoning: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Tier-2 strict LLM factual-equivalence audit using repo's Chat Completions client."""
    client = build_chat_completion_client(
        base_url=base_url,
        model=model,
        api_key=api_key,
        max_completion_tokens=1024,
        temperature=0.0,
        disable_reasoning=disable_reasoning,
    )
    messages = [
        {"role": "system", "content": FACT_VERIFIER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"SOURCE:\n{source_text}\n\nCANDIDATE:\n{candidate_text}",
        },
    ]
    raw = client(messages, response_format={"type": "json_object"})
    parsed: dict[str, Any] = json.loads(raw)
    return bool(parsed.get("facts_preserved", False)), parsed


def _load_probe_samples(
    probe_jsonl: Path | None,
    causal_scorer: CausalSurrogateScorer | None,
    *,
    generate_ai_counterparts: bool,
) -> list[ProbeSample]:
    if probe_jsonl is not None:
        samples: list[ProbeSample] = []
        with probe_jsonl.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                label = row["label"]
                if label not in ("human", "ai"):
                    raise ValueError(f"Line {line_no}: label must be 'human' or 'ai', got {label!r}")
                samples.append(
                    ProbeSample(
                        sample_id=str(row.get("sample_id", f"row_{line_no}")),
                        pair_id=str(row.get("pair_id", f"pair_{line_no}")),
                        domain=str(row.get("domain", "general")),
                        label=label,
                        variant=str(row.get("variant", label)),
                        text=str(row["text"]),
                        gptzero_ai_prob=(
                            float(row["gptzero_ai_prob"]) if row.get("gptzero_ai_prob") is not None else None
                        ),
                    )
                )
        return samples

    samples = []
    for item in BUILTIN_HUMAN_PROBES:
        pair_id = item["pair_id"]
        domain = item["domain"]
        human_text = item["text"]
        samples.append(
            ProbeSample(
                sample_id=f"{pair_id}__human",
                pair_id=pair_id,
                domain=domain,
                label="human",
                variant="authentic_human",
                text=human_text,
            )
        )
        if generate_ai_counterparts and causal_scorer is not None:
            ai_direct = causal_scorer.generate_rewrite(
                human_text,
                system_prompt=AI_CORRUPTION_SYSTEM_PROMPT,
                temperature=0.7,
            )
            samples.append(
                ProbeSample(
                    sample_id=f"{pair_id}__ai_direct",
                    pair_id=pair_id,
                    domain=domain,
                    label="ai",
                    variant="ai_direct_rewrite",
                    text=ai_direct,
                )
            )
            ai_humanized = causal_scorer.generate_rewrite(
                human_text,
                system_prompt=(
                    "Rewrite this passage so it sounds like a casual human expert writing on Hacker News. "
                    "Vary sentence lengths, avoid em-dashes and corporate filler, and keep every single "
                    "fact, date, number, and name intact. Output only the passage."
                ),
                temperature=1.0,
            )
            samples.append(
                ProbeSample(
                    sample_id=f"{pair_id}__ai_prompted_human",
                    pair_id=pair_id,
                    domain=domain,
                    label="ai",
                    variant="ai_prompted_human_style",
                    text=ai_humanized,
                )
            )
    return samples


def cmd_calibrate_surrogates(args: argparse.Namespace) -> int:
    """Run local surrogate detector calibration and print + save structured report."""
    causal_scorer = CausalSurrogateScorer(model_name=args.causal_model, device=args.device)
    classifier_scorer = (
        ClassifierSurrogateScorer(model_name=args.classifier_model, device=args.device)
        if args.classifier_model
        else None
    )
    binoculars_scorer = (
        BinocularsScorer(args.binoculars_observer, args.binoculars_performer, device=args.device)
        if args.binoculars_observer and args.binoculars_performer
        else None
    )

    samples = _load_probe_samples(
        Path(args.probe_jsonl) if args.probe_jsonl else None,
        causal_scorer,
        generate_ai_counterparts=args.probe_jsonl is None,
    )
    human_by_pair = {s.pair_id: s.text for s in samples if s.label == "human"}

    metrics: list[SurrogateMetrics] = []
    for sample in samples:
        causal_out = causal_scorer.score(sample.text)
        clf_prob = classifier_scorer.score_ai_prob(sample.text) if classifier_scorer is not None else None
        bino_score = binoculars_scorer.score(sample.text) if binoculars_scorer is not None else None
        fact_ok: bool | None = None
        if sample.label == "ai" and sample.pair_id in human_by_pair:
            fact_ok = verify_text_rewrite_facts(human_by_pair[sample.pair_id], sample.text)

        metrics.append(
            SurrogateMetrics(
                sample_id=sample.sample_id,
                pair_id=sample.pair_id,
                domain=sample.domain,
                label=sample.label,
                variant=sample.variant,
                word_count=len(tokenize_words(sample.text)),
                fast_detectgpt_z=causal_out["fast_detectgpt_z"],
                mean_nll=causal_out["mean_nll"],
                perplexity=causal_out["perplexity"],
                sentence_nll_std=causal_out["sentence_nll_std"],
                sentence_nll_cv=causal_out["sentence_nll_cv"],
                classifier_ai_prob=clf_prob,
                binoculars_score=bino_score,
                gptzero_ai_prob=sample.gptzero_ai_prob,
                deterministic_fact_ok=fact_ok,
            )
        )

    binary_labels = [1 if m.label == "ai" else 0 for m in metrics]
    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "causal_model": args.causal_model,
        "classifier_model": args.classifier_model,
        "binoculars_pair": (
            [args.binoculars_observer, args.binoculars_performer]
            if args.binoculars_observer and args.binoculars_performer
            else None
        ),
        "n_samples": len(metrics),
        "n_human": sum(1 for m in metrics if m.label == "human"),
        "n_ai": sum(1 for m in metrics if m.label == "ai"),
        "detectors": {},
    }

    def _summarize_signal(name: str, values: Sequence[float], *, higher_is_ai: bool = True) -> dict[str, Any]:
        oriented = list(values) if higher_is_ai else [-v for v in values]
        human_vals = [v for m, v in zip(metrics, values, strict=True) if m.label == "human"]
        ai_vals = [v for m, v in zip(metrics, values, strict=True) if m.label == "ai"]
        result: dict[str, Any] = {
            "higher_is_ai": higher_is_ai,
            "human_mean": sum(human_vals) / max(len(human_vals), 1),
            "ai_mean": sum(ai_vals) / max(len(ai_vals), 1),
            "auroc": compute_auroc(binary_labels, oriented),
            "tpr_at_5pct_fpr": compute_tpr_at_fpr(binary_labels, oriented, max_fpr=0.05),
        }
        gz_pairs = [
            (o, m.gptzero_ai_prob) for m, o in zip(metrics, oriented, strict=True) if m.gptzero_ai_prob is not None
        ]
        if len(gz_pairs) >= 3:
            result["spearman_vs_gptzero"] = spearman_rank_correlation(
                [p[0] for p in gz_pairs],
                [float(p[1]) for p in gz_pairs if p[1] is not None],
            )
        summary["detectors"][name] = result
        return result

    _summarize_signal("fast_detectgpt_z", [m.fast_detectgpt_z for m in metrics], higher_is_ai=True)
    _summarize_signal("neg_mean_nll", [-m.mean_nll for m in metrics], higher_is_ai=True)
    _summarize_signal("neg_sentence_nll_cv", [-m.sentence_nll_cv for m in metrics], higher_is_ai=True)
    if all(m.classifier_ai_prob is not None for m in metrics):
        _summarize_signal(
            "classifier_ai_prob",
            [float(m.classifier_ai_prob) for m in metrics if m.classifier_ai_prob is not None],
            higher_is_ai=True,
        )
    if all(m.binoculars_score is not None for m in metrics):
        _summarize_signal(
            "binoculars_score",
            [float(m.binoculars_score) for m in metrics if m.binoculars_score is not None],
            higher_is_ai=False,
        )

    fact_checks = [m.deterministic_fact_ok for m in metrics if m.deterministic_fact_ok is not None]
    if fact_checks:
        summary["ai_counterpart_deterministic_fact_pass_rate"] = sum(1 for ok in fact_checks if ok) / len(fact_checks)

    payload = {
        "summary": summary,
        "samples": [asdict(m) for m in metrics],
    }
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log.info("Wrote calibration report to %s", out_path)

    print(json.dumps(summary, indent=2))
    return 0


def cmd_build_pairs(args: argparse.Namespace) -> int:
    """Build ChatML (AI -> Human) SFT pairs with factual filtering and leak-free splits."""
    input_path = Path(args.human_jsonl)
    rows: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "input_rows": len(rows),
                    "target_output_dir": args.output_dir,
                    "teacher_model": args.teacher_model,
                    "split_ratios": {"train": 0.85, "valid": 0.10, "test": 0.05},
                },
                indent=2,
            )
        )
        return 0

    client = build_chat_completion_client(
        base_url=args.teacher_base_url,
        model=args.teacher_model,
        api_key=os.environ.get(args.api_key_env),
        max_completion_tokens=1024,
        temperature=0.7,
        disable_reasoning=True,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    rejected = 0

    for row in rows:
        source_id = str(row.get("source_id") or row.get("id") or sha256_text(row["human_text"])[:12])
        human_text = str(row["human_text"]).strip()
        ai_text = client(
            [
                {"role": "system", "content": AI_CORRUPTION_SYSTEM_PROMPT},
                {"role": "user", "content": human_text},
            ]
        ).strip()

        if not verify_text_rewrite_facts(human_text, ai_text):
            rejected += 1
            continue

        bucket_int = int(sha256_text(source_id)[:8], 16) % 100
        split_name = "train" if bucket_int < 85 else ("valid" if bucket_int < 95 else "test")
        splits[split_name].append(
            {
                "source_id": source_id,
                "domain": row.get("domain", "general"),
                "messages": [
                    {"role": "system", "content": SFT_SYSTEM_PROMPT},
                    {"role": "user", "content": ai_text},
                    {"role": "assistant", "content": human_text},
                ],
            }
        )

    for split_name, records in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "accepted": {k: len(v) for k, v in splits.items()},
                "rejected_by_fact_gate": rejected,
                "output_dir": str(out_dir),
            },
            indent=2,
        )
    )
    return 0


def cmd_score_reward(args: argparse.Namespace) -> int:
    """Score (source, candidate) pairs under the composite factual + human-style reward."""
    classifier = ClassifierSurrogateScorer(model_name=args.classifier_model, device=args.device)
    rows: list[dict[str, Any]] = []
    with Path(args.candidates_jsonl).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))

    results: list[dict[str, Any]] = []
    for row in rows:
        source_text = str(row["source_text"])
        candidate_text = str(row["candidate_text"])
        ai_prob = classifier.score_ai_prob(candidate_text)
        llm_ok: bool | None = None
        if args.verifier_base_url and args.verifier_model:
            llm_ok, _ = verify_facts_with_llm(
                source_text,
                candidate_text,
                base_url=args.verifier_base_url,
                model=args.verifier_model,
                api_key=os.environ.get(args.api_key_env),
            )
        breakdown = compute_composite_reward(
            source_text,
            candidate_text,
            surrogate_ai_prob=ai_prob,
            llm_fact_ok=llm_ok,
        )
        results.append({"id": row.get("id"), **asdict(breakdown)})

    print(json.dumps(results, indent=2))
    return 0


def cmd_train_sft(args: argparse.Namespace) -> int:
    """Emit or launch LoRA/QLoRA SFT training on MLX (Apple Silicon) or TRL (CUDA)."""
    out_dir = Path(args.output_dir)
    if args.backend == "mlx":
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "lora",
            "--model",
            args.base_model or DEFAULT_MLX_BASE_MODEL,
            "--train",
            "--data",
            args.data_dir,
            "--adapter-path",
            str(out_dir),
            "--iters",
            str(args.iters),
            "--batch-size",
            str(args.batch_size),
            "--grad-accumulation-steps",
            "4",
            "--learning-rate",
            str(args.learning_rate),
            "--num-layers",
            str(args.lora_layers),
            "--mask-prompt",
            "--grad-checkpoint",
        ]
        if args.dry_run:
            print(json.dumps({"backend": "mlx", "dry_run": True, "command": cmd}, indent=2))
            return 0
        out_dir.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(cmd, check=False)  # noqa: S603
        return int(completed.returncode)

    trl_recipe = {
        "backend": "trl_cuda_qlora",
        "dry_run": bool(args.dry_run),
        "base_model": args.base_model or DEFAULT_CUDA_BASE_MODEL,
        "data_dir": args.data_dir,
        "output_dir": str(out_dir),
        "qlora": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"},
        "lora": {
            "r": 32,
            "lora_alpha": 64,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        "training": {
            "num_train_epochs": 2,
            "learning_rate": args.learning_rate,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": 8,
            "bf16": True,
            "packing": False,
        },
    }
    print(json.dumps(trl_recipe, indent=2))
    return 0


def cmd_eval_gptzero_probe(args: argparse.Namespace) -> int:
    """Estimate credit cost (dry-run) or query live GPTZero 5.0b via authenticated Chrome CDP."""
    probe_path = Path(args.probe_jsonl)
    rows: list[dict[str, Any]] = []
    with probe_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))

    cache_path = Path(args.cache_json)
    cache: dict[str, Any] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    uncached = [row for row in rows if sha256_text(str(row["text"])) not in cache]
    estimated_words = sum(len(tokenize_words(str(row["text"]))) for row in uncached)

    if args.dry_run or not args.execute:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "total_rows": len(rows),
                    "cached_hits": len(rows) - len(uncached),
                    "uncached_to_query": len(uncached),
                    "estimated_word_credits": estimated_words,
                    "cdp_endpoint": args.cdp_endpoint,
                    "note": "Pass --execute (without --dry-run) to query live GPTZero in a new Chrome tab.",
                },
                indent=2,
            )
        )
        return 0

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.connect_over_cdp(args.cdp_endpoint)
        context = browser.contexts[0]
        page = context.new_page()
        try:
            page.goto("https://app.gptzero.me/", wait_until="domcontentloaded", timeout=30000)
            for row in uncached:
                text = str(row["text"])
                digest = sha256_text(text)
                textarea = page.locator("textarea").first
                textarea.wait_for(state="visible", timeout=15000)
                textarea.fill(text)
                scan_btn = page.get_by_role("button", name=re.compile(r"scan|check", re.I)).first
                scan_btn.click()
                page.wait_for_timeout(4500)
                body_text = page.locator("body").inner_text()
                ai_match = re.search(r"(\d{1,3})%\s*AI", body_text, re.I)
                human_match = re.search(r"(\d{1,3})%\s*Human", body_text, re.I)
                cache[digest] = {
                    "sample_id": row.get("sample_id"),
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "gptzero_ai_prob": int(ai_match.group(1)) / 100.0 if ai_match else None,
                    "gptzero_human_prob": int(human_match.group(1)) / 100.0 if human_match else None,
                }
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        finally:
            page.close()

    print(json.dumps({"queried": len(uncached), "cache_path": str(cache_path)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for the style-rewriter research harness."""
    parser = argparse.ArgumentParser(description="Experimental SFT+RL factual style-rewriter harness.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_cal = subparsers.add_parser("calibrate-surrogates", help="Benchmark local surrogate detectors.")
    p_cal.add_argument("--probe-jsonl", default=None, help="Optional JSONL of labeled human/ai probe texts.")
    p_cal.add_argument("--causal-model", default=DEFAULT_CAUSAL_MODEL)
    p_cal.add_argument("--classifier-model", default=DEFAULT_CLASSIFIER_MODEL)
    p_cal.add_argument("--binoculars-observer", default=None)
    p_cal.add_argument("--binoculars-performer", default=None)
    p_cal.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    p_cal.add_argument("--output-json", default=None)
    p_cal.set_defaults(func=cmd_calibrate_surrogates)

    p_pairs = subparsers.add_parser("build-pairs", help="Build (AI -> Human) SFT dataset pairs.")
    p_pairs.add_argument("--human-jsonl", required=True)
    p_pairs.add_argument("--output-dir", required=True)
    p_pairs.add_argument("--teacher-base-url", default="https://openrouter.ai/api/v1")
    p_pairs.add_argument("--teacher-model", default="deepseek/deepseek-v4.1-flash-1017")
    p_pairs.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p_pairs.add_argument("--dry-run", action="store_true")
    p_pairs.set_defaults(func=cmd_build_pairs)

    p_rew = subparsers.add_parser("score-reward", help="Score candidate rewrites under the composite reward.")
    p_rew.add_argument("--candidates-jsonl", required=True)
    p_rew.add_argument("--classifier-model", default=DEFAULT_CLASSIFIER_MODEL)
    p_rew.add_argument("--verifier-base-url", default=None)
    p_rew.add_argument("--verifier-model", default=None)
    p_rew.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p_rew.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    p_rew.set_defaults(func=cmd_score_reward)

    p_sft = subparsers.add_parser("train-sft", help="Emit or run LoRA/QLoRA SFT training.")
    p_sft.add_argument("--backend", choices=("mlx", "trl"), default="mlx")
    p_sft.add_argument("--base-model", default=None)
    p_sft.add_argument("--data-dir", required=True)
    p_sft.add_argument("--output-dir", required=True)
    p_sft.add_argument("--iters", type=int, default=600)
    p_sft.add_argument("--batch-size", type=int, default=2)
    p_sft.add_argument("--learning-rate", type=float, default=1e-5)
    p_sft.add_argument("--lora-layers", type=int, default=16)
    p_sft.add_argument("--dry-run", action="store_true")
    p_sft.set_defaults(func=cmd_train_sft)

    p_gz = subparsers.add_parser("eval-gptzero-probe", help="SHA-256-cached live GPTZero browser probe.")
    p_gz.add_argument("--probe-jsonl", required=True)
    p_gz.add_argument("--cache-json", required=True)
    p_gz.add_argument("--cdp-endpoint", default="http://127.0.0.1:9222")
    p_gz.add_argument("--dry-run", action="store_true")
    p_gz.add_argument("--execute", action="store_true")
    p_gz.set_defaults(func=cmd_eval_gptzero_probe)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
