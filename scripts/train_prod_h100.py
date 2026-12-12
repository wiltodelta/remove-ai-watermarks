#!/usr/bin/env python3
"""Production CUDA H100/A100 bf16 SFT + Offline Iterative DPO pipeline for Qwen3.5-9B.

Isolated experimental/production training script (outside ``src/remove_ai_watermarks``).
Designed to run on a single NVIDIA H100 80 GB (or A100 80 GB) in ``bfloat16`` to
eliminate fp16 gradient overflow, scale to ~9K-20K multi-domain EN+RU+long-form
strict-fact-audited pairs, and optimize both factual fidelity (>=98%) and
detector evasion (GPTZero 5.0b / Desklib / RoBERTa) at ~$3/release via:

1. ``sft``: 1-epoch bf16 LoRA (r=32, alpha=64, all linear projections) with
   assistant-only loss masking, cosine LR decay, and grad-norm clipping.
2. ``build-dpo``: generates K=4 candidates per prompt from the SFT checkpoint
   (via batched vLLM when installed, falling back to HF generate), scores every
   candidate under ``fact_gate * (1 - P_stack(AI))`` using the calibrated
   ``Desklib DeBERTa-v3-large + fakespot RoBERTa`` stack, and emits strict DPO
   preference triples ``(prompt, chosen, rejected)``.
3. ``dpo``: 1-epoch bf16 ``trl.DPOTrainer`` (beta=0.08, lr=5e-6, max_grad_norm=1.0).
4. ``merge``: merges LoRA weights into standalone bf16 weights for vLLM/GGUF.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

log = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B"
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Calibrated 2-architecture stacking weights fitted on 60 live GPTZero 5.0b probes
# (docs/gptzero-ml-research.md Section 3.4: OOF AUROC=0.883, TPR@5%FPR=0.633, rho=+0.751).
STACK_WEIGHTS = {
    "w_desklib": 0.7735410022613095,
    "w_roberta": 1.082989819991872,
    "bias": -0.009798025316713872,
    "mu_desklib": 0.5294605234211001,
    "sd_desklib": 0.37039199128906414,
    "mu_roberta": 0.6313719695550389,
    "sd_roberta": 0.4002937584466329,
}

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?")


def trigram_jaccard(left: str, right: str) -> float:
    """Compute Unicode-aware word-trigram Jaccard similarity."""
    lw = [m.group(0).casefold() for m in _WORD_RE.finditer(left)]
    rw = [m.group(0).casefold() for m in _WORD_RE.finditer(right)]
    if len(lw) < 3 or len(rw) < 3:
        return 0.0
    ln = {tuple(lw[i : i + 3]) for i in range(len(lw) - 2)}
    rn = {tuple(rw[i : i + 3]) for i in range(len(rw) - 2)}
    union = ln | rn
    return len(ln & rn) / len(union) if union else 0.0


class _SurrogateClassifier:
    """Self-contained Desklib DeBERTa-v3-large / RoBERTa AI-probability scorer."""

    def __init__(self, model_name: str, device: str = "cuda") -> None:
        import torch
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        config = AutoConfig.from_pretrained(model_name)
        architectures = getattr(config, "architectures", None) or []
        self._is_desklib = "DesklibAIDetectionModel" in architectures

        if self._is_desklib:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            self.backbone: Any = AutoModel.from_config(config).to(device).train(False)
            self.head: Any = torch.nn.Linear(int(config.hidden_size), 1).to(device).train(False)
            weights_path = hf_hub_download(repo_id=model_name, filename="model.safetensors")
            state = load_file(weights_path, device=device)
            backbone_state = {
                (k[len("model.") :] if k.startswith("model.") else k): v
                for k, v in state.items()
                if not k.startswith("classifier.")
            }
            self.backbone.load_state_dict(backbone_state, strict=True)
            self.head.weight.data.copy_(state["classifier.weight"])
            self.head.bias.data.copy_(state["classifier.bias"])
            self.model: Any = None
            self._ai_idx = 1
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).train(False)
            self.backbone = None
            self.head = None
            id2label = getattr(config, "id2label", None) or {}
            self._ai_idx = next(
                (int(k) for k, v in id2label.items() if any(t in str(v).lower() for t in ("ai", "fake", "generated"))),
                1,
            )

    def score_ai_prob(self, text: str, max_length: int = 512) -> float:
        import torch

        encoded = {
            k: v.to(self.device)
            for k, v in self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).items()
        }
        with torch.no_grad():
            if self._is_desklib:
                hidden = self.backbone(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
                pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                return float(torch.sigmoid(self.head(pooled).squeeze()).item())
            probs = torch.softmax(self.model(**encoded).logits, dim=-1)
            return float(probs[0, self._ai_idx].item())


def calibrated_stack_ai_prob(desklib_prob: float, roberta_prob: float) -> float:
    """Return calibrated P(AI | text) from Desklib DeBERTa + fakespot RoBERTa."""
    z_d = (desklib_prob - STACK_WEIGHTS["mu_desklib"]) / STACK_WEIGHTS["sd_desklib"]
    z_r = (roberta_prob - STACK_WEIGHTS["mu_roberta"]) / STACK_WEIGHTS["sd_roberta"]
    logit = STACK_WEIGHTS["w_desklib"] * z_d + STACK_WEIGHTS["w_roberta"] * z_r + STACK_WEIGHTS["bias"]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))


def numeric_multiset_exact(source_text: str, candidate_text: str) -> bool:
    """Return True iff every numeric token multiset matches exactly."""
    return sorted(_NUM_RE.findall(source_text)) == sorted(_NUM_RE.findall(candidate_text))


def hard_fact_gate(source_text: str, candidate_text: str) -> bool:
    """Strict zero-latency factual + structural gate for DPO pair selection and Best-of-K."""
    if len(candidate_text.strip()) < 200:
        return False
    if not numeric_multiset_exact(source_text, candidate_text):
        return False
    src_words = max(len(source_text.split()), 1)
    ratio = len(candidate_text.split()) / src_words
    if not (0.72 <= ratio <= 1.38):
        return False
    src_hdrs = len(re.findall(r"^#{2,4}\s+", source_text, flags=re.M))
    if src_hdrs > 0 and len(re.findall(r"^#{2,4}\s+", candidate_text, flags=re.M)) == 0:
        return False
    return trigram_jaccard(source_text, candidate_text) < 0.55


def cmd_sft(args: argparse.Namespace) -> int:
    """Run bf16 LoRA SFT on CUDA H100/A100 via transformers + peft + trl."""
    cfg = {
        "stage": "sft_bf16_lora",
        "base_model": args.base_model,
        "data_dir": args.data_dir,
        "output_dir": args.output_dir,
        "lora": {
            "r": args.lora_r,
            "lora_alpha": args.lora_r * 2,
            "lora_dropout": 0.05,
            "target_modules": LORA_TARGET_MODULES,
        },
        "training": {
            "bf16": True,
            "num_train_epochs": args.epochs,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "learning_rate": args.learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "max_grad_norm": 1.0,
            "max_length": args.max_seq_length,
            "assistant_only_loss": True,
            "save_steps": args.save_steps,
            "eval_steps": args.save_steps,
            "load_best_model_at_end": True,
        },
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **cfg}, indent=2))
        return 0

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    data_dir = Path(args.data_dir)
    dataset = load_dataset(
        "json",
        data_files={"train": str(data_dir / "train.jsonl"), "validation": str(data_dir / "valid.jsonl")},
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    def _to_prompt_completion(example: dict[str, Any]) -> dict[str, str]:
        msgs = example["messages"]
        try:
            prompt_str = str(
                tokenizer.apply_chat_template(
                    msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            prompt_str = str(tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True))
        completion_str = str(msgs[2]["content"]) + (tokenizer.eos_token or "")
        return {"prompt": prompt_str, "completion": completion_str}

    train_ds = dataset["train"].map(_to_prompt_completion, remove_columns=dataset["train"].column_names)
    val_ds = dataset["validation"].map(_to_prompt_completion, remove_columns=dataset["validation"].column_names)

    sft_cfg = SFTConfig(
        output_dir=args.output_dir,
        bf16=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        max_grad_norm=1.0,
        max_length=args.max_seq_length,
        completion_only_loss=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    return 0


FACT_JUDGE_SYSTEM = (
    "You are a strict factual-fidelity auditor. Compare ORIGINAL and REWRITE. "
    'Return ONLY valid JSON: {"pass": true/false, "score": 0..5, "issues": ["..."]}. '
    "Set pass=true ONLY if every concrete fact, number, date, name, entity, unit, "
    "causal claim, and Markdown heading structure from ORIGINAL is preserved without "
    "omission, distortion, or hallucinated new facts (pure stylistic/lexical rephrasing is expected)."
)


def _llm_fact_judge_one(client: Any, model: str, source_text: str, candidate: str) -> bool:
    """Return True iff the LLM fact auditor marks candidate semantically faithful."""
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=220,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": FACT_JUDGE_SYSTEM},
                {"role": "user", "content": f"ORIGINAL:\n{source_text}\n\nREWRITE:\n{candidate}"},
            ],
        )
        raw = str(resp.choices[0].message.content or "{}")
        parsed = json.loads(raw)
        return bool(parsed.get("pass")) and int(parsed.get("score", 0)) >= 4
    except Exception as exc:
        log.warning("LLM fact judge call failed (%s); treating candidate as unverified/rejected.", exc)
        return False


def cmd_build_dpo(args: argparse.Namespace) -> int:
    """Sample K candidates per prompt and emit strict fact-gated DPO preference pairs."""
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "stage": "build_dpo",
                    "sft_model": args.sft_model,
                    "prompts_jsonl": args.prompts_jsonl,
                    "output_jsonl": args.output_jsonl,
                    "num_candidates": args.num_candidates,
                    "min_reward_margin": args.min_margin,
                },
                indent=2,
            )
        )
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [
        json.loads(line) for line in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    dpo_lang = str(getattr(args, "dpo_lang", "") or "").strip().lower()
    non_en_fact_limit = int(getattr(args, "non_en_fact_dpo_limit", 0) or 0)
    non_en_rows: list[dict[str, Any]] = []
    if dpo_lang:
        before = len(rows)
        if non_en_fact_limit > 0:
            non_en_rows = [r for r in rows if str(r.get("lang", "en")).lower() != dpo_lang]
        rows = [r for r in rows if str(r.get("lang", "en")).lower() == dpo_lang]
        log.info("Filtered DPO prompts to lang=%s: %d -> %d", dpo_lang, before, len(rows))

    def _stratify(pool_rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        if cap <= 0 or len(pool_rows) <= cap:
            return pool_rows
        by_dom: dict[str, list[dict[str, Any]]] = {}
        for row in pool_rows:
            by_dom.setdefault(str(row.get("domain", "general")), []).append(row)
        dom_names = sorted(by_dom.keys())
        selected: list[dict[str, Any]] = []
        idx = 0
        while len(selected) < cap:
            added_any = False
            for dom in dom_names:
                bucket = by_dom[dom]
                if idx < len(bucket):
                    selected.append(bucket[idx])
                    added_any = True
                    if len(selected) >= cap:
                        break
            if not added_any:
                break
            idx += 1
        return selected

    rows = _stratify(rows, args.limit)
    if non_en_fact_limit > 0 and non_en_rows:
        non_en_selected = _stratify(non_en_rows, non_en_fact_limit)
        log.info("Appending %d stratified non-%s fact-only DPO prompts", len(non_en_selected), dpo_lang)
        rows = rows + non_en_selected
    log.info(
        "Stratified DPO prompt selection (%d total across %d domains): %s",
        len(rows),
        len({str(r.get("domain", "general")) for r in rows}),
        {
            d: sum(1 for r in rows if str(r.get("domain", "general")) == d)
            for d in sorted({str(r.get("domain", "general")) for r in rows})
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    desklib = _SurrogateClassifier(model_name="desklib/ai-text-detector-v1.01", device="cuda")
    roberta = _SurrogateClassifier(model_name="fakespot-ai/roberta-base-ai-text-detection-v1", device="cuda")

    temps = [0.70, 0.85, 0.95, 1.05][: args.num_candidates]
    prompts: list[str] = []
    for row in rows:
        msgs = row["messages"][:2]
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(str(prompt_str))

    candidates_per_row: list[list[str]] = [[] for _ in rows]
    used_vllm = False
    if args.use_vllm:
        try:
            from vllm import LLM, SamplingParams

            llm = LLM(
                model=args.sft_model,
                dtype="bfloat16",
                max_model_len=2048,
                gpu_memory_utilization=0.80,
                language_model_only=True,
            )
            for temp in temps:
                params = SamplingParams(temperature=temp, top_p=0.92, max_tokens=600)
                outputs = llm.generate(prompts, params)
                for idx, out in enumerate(outputs):
                    candidates_per_row[idx].append(out.outputs[0].text.strip())
            del llm
            torch.cuda.empty_cache()
            used_vllm = True
        except Exception as exc:
            log.warning(
                "vLLM rollout unavailable for %s (%s); falling back to batched bf16 HF generate.",
                args.sft_model,
                exc,
            )

    if not used_vllm:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.sft_model,
            dtype=torch.bfloat16,
            device_map="auto",
        ).train(False)
        bs = max(1, int(args.gen_batch_size))
        # Sort by prompt length so short prompts don't pad to long Markdown length (3x faster).
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for start in range(0, len(order), bs):
            batch_indices = order[start : start + bs]
            batch_prompts = [prompts[i] for i in batch_indices]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1800).to(
                model.device
            )
            in_len = inputs["input_ids"].shape[1]
            batch_max_new = min(2000, max(512, int(in_len * 1.35)))
            for temp in temps:
                with torch.no_grad():
                    out_ids = model.generate(
                        **inputs,
                        max_new_tokens=batch_max_new,
                        do_sample=True,
                        temperature=temp,
                        top_p=0.92,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                decoded = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
                for orig_idx, cand in zip(batch_indices, decoded, strict=True):
                    candidates_per_row[orig_idx].append(str(cand).strip())
            log.info(
                "Batched DPO rollout progress: %d / %d (in_len=%d, max_new=%d)",
                min(start + bs, len(order)),
                len(order),
                in_len,
                batch_max_new,
            )
        del model
        torch.cuda.empty_cache()

    dpo_pairs: list[dict[str, Any]] = []
    llm_judge_model = str(getattr(args, "llm_fact_judge_model", "") or "").strip()
    openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    use_llm_judge = bool(llm_judge_model and openai_api_key)
    if llm_judge_model and not openai_api_key:
        log.warning(
            "LLM fact judge %s requested but OPENAI_API_KEY is unset; using hard_fact_gate only.", llm_judge_model
        )

    # First pass: score EN candidates with hard_fact_gate + calibrated Desklib/RoBERTa stack,
    # and non-EN fact-only candidates with hard_fact_gate only (no English detector dilution).
    row_scored: list[tuple[list[dict[str, str]], str, str, list[tuple[float, bool, str]]]] = []
    for row, cands in zip(rows, candidates_per_row, strict=True):
        msgs = row["messages"][:2]
        source_text = str(msgs[1]["content"])
        row_lang = str(row.get("lang", "en")).lower()
        fact_only = bool(dpo_lang and non_en_fact_limit > 0 and row_lang != dpo_lang)
        scored: list[tuple[float, bool, str]] = []
        for cand in cands:
            gate_ok = hard_fact_gate(source_text, cand)
            if fact_only:
                reward = 1.0 if gate_ok else 0.0
            else:
                ai_prob = calibrated_stack_ai_prob(desklib.score_ai_prob(cand), roberta.score_ai_prob(cand))
                reward = (1.0 - ai_prob) if gate_ok else 0.0
            scored.append((reward, gate_ok, cand))
        scored.sort(key=lambda item: item[0], reverse=True)
        row_scored.append((msgs, source_text, row_lang, scored))

    llm_checked = 0
    llm_passed = 0
    llm_caught_bad_top = 0

    if use_llm_judge:
        from openai import OpenAI

        judge_client = OpenAI(api_key=openai_api_key)
        # Verify top-2 gate-passing candidates for EN, and all gate-passing candidates for non-EN fact-only DPO.
        to_verify: list[tuple[int, int, str, str]] = []
        for r_idx, (_, src, row_lang, scored) in enumerate(row_scored):
            fact_only = bool(dpo_lang and non_en_fact_limit > 0 and row_lang != dpo_lang)
            cap_verify = len(scored) if fact_only else 2
            passing_indices = [c_idx for c_idx, (_, ok, _) in enumerate(scored) if ok][:cap_verify]
            for c_idx in passing_indices:
                to_verify.append((r_idx, c_idx, src, scored[c_idx][2]))

        log.info(
            "Running strict LLM fact judge (%s) on %d candidate rewrites across %d prompts...",
            llm_judge_model,
            len(to_verify),
            len(row_scored),
        )
        verdicts: dict[tuple[int, int], bool] = {}
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {
                pool.submit(_llm_fact_judge_one, judge_client, llm_judge_model, src, cand): (r_idx, c_idx)
                for r_idx, c_idx, src, cand in to_verify
            }
            for fut, key in futs.items():
                ok = bool(fut.result())
                verdicts[key] = ok
                llm_checked += 1
                if ok:
                    llm_passed += 1

        for r_idx, (msgs, _, _, scored) in enumerate(row_scored):
            updated: list[tuple[float, bool, str]] = []
            top_was_rejected = False
            for c_idx, (reward, ok, cand) in enumerate(scored):
                if ok and (r_idx, c_idx) in verdicts:
                    if verdicts[(r_idx, c_idx)]:
                        updated.append((reward, True, cand))
                    else:
                        if c_idx == 0:
                            top_was_rejected = True
                        updated.append((0.0, False, cand))
                else:
                    updated.append((reward, ok, cand))
            if top_was_rejected:
                llm_caught_bad_top += 1
            updated.sort(key=lambda item: item[0], reverse=True)
            best_r, best_ok, best_txt = updated[0]
            worst_r, _, worst_txt = updated[-1]
            if best_ok and (best_r - worst_r) >= args.min_margin:
                dpo_pairs.append(
                    {
                        "prompt": msgs,
                        "chosen": [{"role": "assistant", "content": best_txt}],
                        "rejected": [{"role": "assistant", "content": worst_txt}],
                        "reward_chosen": round(best_r, 4),
                        "reward_rejected": round(worst_r, 4),
                    }
                )
    else:
        for msgs, _, _, scored in row_scored:
            best_r, best_ok, best_txt = scored[0]
            worst_r, _, worst_txt = scored[-1]
            if best_ok and (best_r - worst_r) >= args.min_margin:
                dpo_pairs.append(
                    {
                        "prompt": msgs,
                        "chosen": [{"role": "assistant", "content": best_txt}],
                        "rejected": [{"role": "assistant", "content": worst_txt}],
                        "reward_chosen": round(best_r, 4),
                        "reward_rejected": round(worst_r, 4),
                    }
                )

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for pair in dpo_pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "prompts": len(rows),
                "dpo_pairs_emitted": len(dpo_pairs),
                "llm_judge_model": llm_judge_model if use_llm_judge else None,
                "llm_judge_checked": llm_checked,
                "llm_judge_passed": llm_passed,
                "llm_judge_caught_bad_top": llm_caught_bad_top,
                "output_jsonl": str(out_path),
            },
            indent=2,
        )
    )
    return 0


def cmd_dpo(args: argparse.Namespace) -> int:
    """Run bf16 DPO post-training with KL beta regularization and grad clipping."""
    cfg = {
        "stage": "dpo_bf16",
        "sft_model": args.sft_model,
        "dpo_jsonl": args.dpo_jsonl,
        "output_dir": args.output_dir,
        "beta": args.beta,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "max_grad_norm": 1.0,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, **cfg}, indent=2))
        return 0

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    dataset = load_dataset("json", data_files={"train": args.dpo_jsonl})["train"]
    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.sft_model, torch_dtype=torch.bfloat16, device_map="auto")
    peft_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    dpo_cfg = DPOConfig(
        output_dir=args.output_dir,
        bf16=True,
        beta=args.beta,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        max_grad_norm=1.0,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        seed=42,
    )
    trainer = DPOTrainer(
        model=model,
        args=dpo_cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    return 0


def cmd_eval_test(args: argparse.Namespace) -> int:
    """Evaluate a merged model in 1-shot on stratified 7-domain held-out test passages."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_rows = [
        json.loads(line) for line in Path(args.test_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for row in test_rows:
        by_dom.setdefault(str(row.get("domain", "general")), []).append(row)
    selected: list[dict[str, Any]] = []
    for dom in sorted(by_dom):
        selected.extend(by_dom[dom][: args.per_domain])

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, device_map="auto").train(False)

    prompts: list[str] = []
    for row in selected:
        msgs = row["messages"][:2]
        try:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(str(p))

    generations: list[str] = []
    bs = 8
    for start in range(0, len(prompts), bs):
        inputs = tokenizer(
            prompts[start : start + bs], return_tensors="pt", padding=True, truncation=True, max_length=1800
        ).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=1600,
                do_sample=True,
                temperature=0.7,
                top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
            )
        generations.extend(
            str(x).strip() for x in tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
        )
    del model
    torch.cuda.empty_cache()

    desklib = _SurrogateClassifier(model_name="desklib/ai-text-detector-v1.01", device="cuda")
    roberta = _SurrogateClassifier(model_name="fakespot-ai/roberta-base-ai-text-detection-v1", device="cuda")

    records: list[dict[str, Any]] = []
    for row, gen_txt in zip(selected, generations, strict=True):
        ai_in = str(row["messages"][1]["content"])
        dp = desklib.score_ai_prob(gen_txt)
        rp = roberta.score_ai_prob(gen_txt)
        records.append(
            {
                "source_id": row["source_id"],
                "lang": row.get("lang", "en"),
                "domain": row.get("domain", "general"),
                "length_bucket": row.get("length_bucket", "medium"),
                "has_markdown": row.get("has_markdown", False),
                "ai_input": ai_in,
                "output": gen_txt,
                "desklib_prob": round(dp, 4),
                "roberta_prob": round(rp, 4),
                "stack_prob": round(calibrated_stack_ai_prob(dp, rp), 4),
                "num_exact": numeric_multiset_exact(ai_in, gen_txt),
                "gate_ok": hard_fact_gate(ai_in, gen_txt),
            }
        )

    n = max(len(records), 1)
    summary = {
        "model_dir": args.model_dir,
        "n": len(records),
        "mean_desklib": round(sum(r["desklib_prob"] for r in records) / n, 4),
        "mean_roberta": round(sum(r["roberta_prob"] for r in records) / n, 4),
        "mean_stack": round(sum(r["stack_prob"] for r in records) / n, 4),
        "num_exact_rate": round(sum(1 for r in records if r["num_exact"]) / n, 4),
        "gate_pass_rate": round(sum(1 for r in records if r["gate_ok"]) / n, 4),
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    """Merge LoRA adapter into standalone bf16 weights ready for vLLM / GGUF export."""
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "base_model": args.base_model,
                    "adapter_dir": args.adapter_dir,
                    "output_dir": args.output_dir,
                },
                indent=2,
            )
        )
        return 0

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="auto")
    merged = PeftModel.from_pretrained(base, args.adapter_dir).merge_and_unload()
    merged.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for production H100 training pipeline."""
    parser = argparse.ArgumentParser(description="Production CUDA H100 bf16 SFT + DPO pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sft = sub.add_parser("sft", help="Run bf16 LoRA SFT.")
    p_sft.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_sft.add_argument("--data-dir", required=True)
    p_sft.add_argument("--output-dir", required=True)
    p_sft.add_argument("--lora-r", type=int, default=32)
    p_sft.add_argument("--epochs", type=int, default=1)
    p_sft.add_argument("--batch-size", type=int, default=4)
    p_sft.add_argument("--grad-accum", type=int, default=4)
    p_sft.add_argument("--learning-rate", type=float, default=2e-5)
    p_sft.add_argument("--max-seq-length", type=int, default=2048)
    p_sft.add_argument("--save-steps", type=int, default=200)
    p_sft.add_argument("--dry-run", action="store_true")
    p_sft.set_defaults(func=cmd_sft)

    p_bd = sub.add_parser("build-dpo", help="Generate fact-gated DPO preference pairs.")
    p_bd.add_argument("--sft-model", required=True)
    p_bd.add_argument("--prompts-jsonl", required=True)
    p_bd.add_argument("--output-jsonl", required=True)
    p_bd.add_argument("--num-candidates", type=int, default=4)
    p_bd.add_argument("--min-margin", type=float, default=0.20)
    p_bd.add_argument("--limit", type=int, default=2000)
    p_bd.add_argument("--gen-batch-size", type=int, default=32)
    p_bd.add_argument("--use-vllm", action="store_true", help="Use batched vLLM for 4-5x faster rollout generation.")
    p_bd.add_argument(
        "--dpo-lang",
        default="",
        help="Optional language filter (e.g. 'en') for DPO rollout prompts when surrogates are English-only.",
    )
    p_bd.add_argument(
        "--non-en-fact-dpo-limit",
        type=int,
        default=0,
        help="Stratified non-dpo-lang prompts for fact-only DPO (LLM fact judge + hard gate, no EN detector).",
    )
    p_bd.add_argument(
        "--llm-fact-judge-model",
        default="",
        help="Optional OpenAI model (e.g. gpt-4.1-mini) for strict DPO factual-fidelity auditing.",
    )
    p_bd.add_argument("--dry-run", action="store_true")
    p_bd.set_defaults(func=cmd_build_dpo)

    p_dpo = sub.add_parser("dpo", help="Run bf16 DPO post-training.")
    p_dpo.add_argument("--sft-model", required=True)
    p_dpo.add_argument("--dpo-jsonl", required=True)
    p_dpo.add_argument("--output-dir", required=True)
    p_dpo.add_argument("--beta", type=float, default=0.08)
    p_dpo.add_argument("--learning-rate", type=float, default=5e-6)
    p_dpo.add_argument("--epochs", type=int, default=1)
    p_dpo.add_argument("--dry-run", action="store_true")
    p_dpo.set_defaults(func=cmd_dpo)

    p_m = sub.add_parser("merge", help="Merge LoRA adapter into standalone bf16 weights.")
    p_m.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p_m.add_argument("--adapter-dir", required=True)
    p_m.add_argument("--output-dir", required=True)
    p_m.add_argument("--dry-run", action="store_true")
    p_m.set_defaults(func=cmd_merge)

    p_ev = sub.add_parser("eval-test", help="Evaluate merged model 1-shot on stratified held-out test set.")
    p_ev.add_argument("--model-dir", required=True)
    p_ev.add_argument("--test-jsonl", required=True)
    p_ev.add_argument("--output-json", required=True)
    p_ev.add_argument("--per-domain", type=int, default=4)
    p_ev.set_defaults(func=cmd_eval_test)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
