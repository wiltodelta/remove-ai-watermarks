"""Gradio ZeroGPU demo Space for ``wiltodelta/ai-text-humanizer`` (``wiltodelta/raiw-text-rewriter-12b``)."""

from __future__ import annotations

import logging
import time

import gradio as gr
import spaces
import torch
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


@spaces.GPU(duration=60)
def rewrite_text(text: str, temperature: float, max_new_tokens: int) -> tuple[str, str]:
    """Rewrite a single passage in 1-shot bfloat16 on ZeroGPU."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "", "Paste a passage (1-4 paragraphs) to rewrite it."

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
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


EXAMPLES = [
    [
        (
            "Artificial intelligence has fundamentally transformed modern software engineering by enabling "
            "automated code generation, comprehensive test synthesis, and rapid vulnerability triage. "
            "In 2025, engineering teams reported a 34.2% reduction in median pull-request review latency "
            "after adopting local 9B-parameter models running on consumer workstations with 16 GB of unified memory."
        ),
        1.0,
        768,
    ],
    [
        (
            "Современные локальные языковые модели позволяют обрабатывать документы полностью на устройстве "
            "пользователя без передачи данных во внешние облачные сервисы. По результатам тестирования в марте "
            "2026 года, квантованная модель размером 5,3 ГБ обеспечила 98,3% точности сохранения числовых фактов "
            "на 9 языках."
        ),
        1.0,
        768,
    ],
    [
        (
            "Die Umstellung auf lokale Inferenz reduziert nicht nur die laufenden API-Kosten um bis zu 68 %, "
            "sondern erleichtert auch die Einhaltung strenger Datenschutzvorgaben in europäischen Unternehmen."
        ),
        1.0,
        512,
    ],
]

with gr.Blocks(title="AI Text Humanizer - 9-Language Factual Rewriter (Gemma-4-12B)") as demo:
    gr.Markdown(
        """
# AI Text Humanizer (`wiltodelta/ai-text-humanizer`)

Apache-2.0, **9-language** factual prose rewriter built on **Google Gemma-4-12B** (`gemma4-12b-v11-2-dpo`).
Preserves every number, date, percentage, proper noun, list, and technical identifier while removing
synthetic phrasing (`0.991` Non-EN bidirectional NLI, `18/18` exact numeric and list preservation in
fact-masked API mode, and `3/12` strict `Human + NLI>=0.80 + num_exact` passes on live GPTZero 5.0b).
"""
    )
    with gr.Row():
        with gr.Column(scale=1):
            text_in = gr.Textbox(
                lines=10,
                label="Input text (EN, RU, DE, FR, ES, PT, ZH, JA, KO)",
                placeholder="Paste AI-drafted prose here...",
            )
            with gr.Row():
                temp_slider = gr.Slider(0.1, 1.2, value=1.0, step=0.05, label="Temperature")
                max_tok = gr.Slider(128, 1600, value=768, step=64, label="Max new tokens")
            btn = gr.Button("Humanize text", variant="primary")
        with gr.Column(scale=1):
            text_out = gr.Textbox(lines=10, label="Humanized output", show_copy_button=True)
            stats_out = gr.Markdown("Paste text and click **Humanize text**.")

    btn.click(fn=rewrite_text, inputs=[text_in, temp_slider, max_tok], outputs=[text_out, stats_out])
    gr.Examples(examples=EXAMPLES, inputs=[text_in, temp_slider, max_tok])

    gr.Markdown(
        """
---
**Run locally in 1 command (Ollama, 6.9 GiB GGUF):**
```bash
ollama run wiltodelta/ai-text-humanizer
```
[Ollama](https://ollama.com/wiltodelta/ai-text-humanizer) ·
[Leaderboard](https://huggingface.co/spaces/wiltodelta/ai-text-humanizer-leaderboard) ·
[GGUF weights](https://huggingface.co/wiltodelta/ai-text-humanizer) ·
[bf16 weights](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b) ·
[MLX 4-bit (Apple Silicon)](https://huggingface.co/wiltodelta/raiw-text-rewriter-12b-mlx-4bit) ·
[GitHub](https://github.com/wiltodelta/ai-text-humanizer) ·
[Hosted tools at raiw.cc](https://raiw.cc)
"""
    )

if __name__ == "__main__":
    demo.launch()
