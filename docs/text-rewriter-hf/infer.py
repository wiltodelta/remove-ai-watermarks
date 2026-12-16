#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.6",
#     "transformers>=5.0,<6",
#     "accelerate>=1.0",
#     "safetensors>=0.5",
# ]
# ///
"""Standalone CLI inference for ``wiltodelta/raiw-text-rewriter-12b``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODEL_ID = "wiltodelta/raiw-text-rewriter-12b"
SYSTEM_PROMPT = (
    "Rewrite the user's passage into natural, authentic human prose in the same language. "
    "Preserve every concrete fact, number, date, percentage, proper noun, technical identifier, "
    "polarity, causal claim, and Markdown structure with 100% fidelity. "
    "Do not add new facts, omit existing facts, or include preamble."
)


def rewrite_text(text: str, *, model_id: str = MODEL_ID, temperature: float = 1.0, max_new_tokens: int = 1600) -> str:
    """Rewrite a single passage in 1-shot bfloat16."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).train(False)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device).train(False)

    if isinstance(getattr(tokenizer, "chat_template", None), str) and "<|turn>" in tokenizer.chat_template:
        messages = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{text}"}]
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    in_len = int(inputs["input_ids"].shape[1])
    with torch.no_grad():
        out = model.generate(
            **inputs,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    return str(tokenizer.decode(out[0][in_len:], skip_special_tokens=True)).strip()


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Rewrite text with wiltodelta/raiw-text-rewriter-12b.")
    parser.add_argument("input", nargs="?", help="Path to UTF-8 text/Markdown file (defaults to stdin).")
    parser.add_argument("-o", "--output", help="Optional output file path (defaults to stdout).")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=1600)
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8") if args.input else sys.stdin.read()
    rewritten = rewrite_text(
        text, model_id=args.model_id, temperature=args.temperature, max_new_tokens=args.max_new_tokens
    )
    if args.output:
        Path(args.output).write_text(rewritten + "\n", encoding="utf-8")
    else:
        sys.stdout.write(rewritten + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
