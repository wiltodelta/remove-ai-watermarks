"""Gradio ZeroGPU demo Space for ``wiltodelta/ai-text-humanizer`` (``wiltodelta/raiw-text-rewriter-12b``)."""

from __future__ import annotations

import logging
import time

import gradio as gr
import spaces
import torch
from comparison import compare
from examples_text import EXAMPLES
from transformers import AutoModelForImageTextToText, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

MODEL_ID = "wiltodelta/raiw-text-rewriter-12b"
SYSTEM_PROMPT = (
    "Rewrite the user's passage into natural, authentic human prose in the same language. "
    "Preserve every concrete fact, number, date, percentage, proper noun, technical identifier, "
    "polarity, causal claim, and Markdown structure with 100% fidelity. "
    "Do not add new facts, omit existing facts, or include preamble."
)

log.info("Loading tokenizer and bf16 weights for %s...", MODEL_ID)
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
MODEL = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).train(False)
log.info("Model loaded into host RAM; ready for ZeroGPU inference.")


@spaces.GPU(duration=120)
def rewrite_text(text: str, temperature: float, max_new_tokens: int) -> tuple[str, str]:
    """Rewrite a single passage in 1-shot bfloat16 on ZeroGPU."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "", "Paste a passage (1-4 paragraphs) to rewrite it."

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if next(MODEL.parameters()).device.type != device:
        MODEL.to(device)

    messages = [
        {"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{cleaned}"},
    ]
    try:
        prompt = TOKENIZER.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = TOKENIZER.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = TOKENIZER(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    in_len = int(inputs["input_ids"].shape[1])

    with torch.inference_mode():
        out = MODEL.generate(
            **inputs,
            tokenizer=TOKENIZER,
            max_new_tokens=int(max_new_tokens),
            do_sample=temperature > 0,
            temperature=max(float(temperature), 1e-5),
            top_p=0.95,
            pad_token_id=TOKENIZER.eos_token_id,
        )

    rewritten = str(TOKENIZER.decode(out[0][in_len:], skip_special_tokens=True)).strip()
    elapsed = time.perf_counter() - t0
    out_tokens = int(out.shape[1] - in_len)
    stats = f"Rewritten in **{elapsed:.1f}s** on `{device}` ({out_tokens} tokens, `temperature={temperature:.2f}`)."
    return rewritten, stats


def example(language: str) -> tuple[str, str, str, str, str]:
    original, edited, terms = EXAMPLES[language]
    return (
        original,
        edited,
        terms,
        "Hand-edited example. Click **Rewrite** for a model result.",
        compare(original, edited, terms),
    )


def run(text: str, temperature: float, tokens: int, terms: str) -> tuple[str, str, str]:
    if not text.strip():
        return "", "Paste a passage or choose an example.", ""
    result, stats = rewrite_text(text, temperature, tokens)
    return result, stats, compare(text, result, terms)


CSS = """
.review {overflow-wrap:anywhere}
.review h3 {margin:1em 0 .4em}
.review .edits {white-space:pre-wrap;line-height:1.85}
.review del {background:#ffe0df;color:#842124}
.review ins {background:#cef5e6;color:#085340}
.review table {width:100%;text-align:left;border-collapse:collapse;margin-top:.7em;table-layout:fixed}
.review th,.review td {padding:.45em;border-bottom:1px solid var(--border-color-primary)}
.review td:nth-child(2),.review td:nth-child(3) {font-variant-numeric:tabular-nums}
"""
original, edited, terms, note, review = example("English")
with gr.Blocks(title="AI Text Humanizer", css=CSS) as demo:
    gr.Markdown(
        "# AI Text Humanizer\nRewrite a passage in the same language. "
        "Compare the edits and check what happened to names, dates and numbers."
    )
    language = gr.Radio(list(EXAMPLES), value="English", label="Load an example")
    with gr.Row():
        text_in = gr.Textbox(value=original, lines=5, label="Original", interactive=True)
        text_out = gr.Textbox(value=edited, lines=5, label="Rewrite", interactive=False, show_copy_button=True)
    stats_out = gr.Markdown(note)
    checks = gr.Textbox(
        value=terms, lines=2, label="Names, dates or phrases to check (one per line, case-sensitive)", interactive=True
    )
    with gr.Accordion("Generation settings", open=False), gr.Row():
        temp_slider = gr.Slider(0.1, 1.2, value=1.0, step=0.05, label="Temperature")
        max_tok = gr.Slider(128, 1600, value=768, step=64, label="Max new tokens")
    btn = gr.Button("Rewrite", variant="primary")
    comparison = gr.HTML(review)
    language.input(example, language, [text_in, text_out, checks, stats_out, comparison], queue=False)
    text_in.input(lambda: ("", "", "", ""), None, [text_out, checks, stats_out, comparison], queue=False)
    checks.input(compare, [text_in, text_out, checks], comparison, queue=False)
    btn.click(run, [text_in, temp_slider, max_tok, checks], [text_out, stats_out, comparison])

    gr.Markdown(
        """
---
This demo runs Gemma-4-12B (`gemma4-12b-v11-2-dpo`, Apache-2.0) on ZeroGPU.
[Compare models](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) ·
[Benchmark dataset](https://huggingface.co/datasets/wiltodelta/ai-text-humanizer-bench)

**Run locally with Ollama (Ollama, 6.9 GiB GGUF):**
```bash
ollama run wiltodelta/ai-text-humanizer
# For smaller machines
ollama run wiltodelta/ai-text-humanizer:4b
```
[Ollama](https://ollama.com/wiltodelta/ai-text-humanizer) ·
[Compact 4B GGUF](https://huggingface.co/wiltodelta/raiw-text-rewriter-4b-GGUF) ·
[GGUF weights](https://huggingface.co/wiltodelta/ai-text-humanizer) ·
[bf16 weights](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b) ·
[MLX 4-bit (Apple Silicon)](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit) ·
[GitHub](https://github.com/wiltodelta/ai-text-humanizer) ·
[Hosted tools at raiw.cc](https://raiw.cc)
"""
    )

if __name__ == "__main__":
    demo.launch()
