#!/usr/bin/env python3
"""Render and verify ``docs/text-rewriter-hf/humanizer-card.png``.

Single source of truth: ``docs/text-rewriter-hf/metrics.json``. The rendered PNG
carries ``tEXt`` metadata recording the model id, checkpoint tag, and a digest
of the card payload so tests catch drift automatically on future releases.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
from pathlib import Path
from typing import Any

from _card_render import local_font_css, render_html_card_png
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent

log = logging.getLogger(__name__)

METRICS_PATH = REPO_ROOT / "docs" / "text-rewriter-hf" / "metrics.json"
OUTPUT_PNG = REPO_ROOT / "docs" / "text-rewriter-hf" / "humanizer-card.png"

PNG_META_MODEL_ID = "raiw_model_id"
PNG_META_CHECKPOINT = "raiw_checkpoint_tag"
PNG_META_CARD_DIGEST = "raiw_card_digest"

# Frozen 1-shot baseline rows from the v11 12-post GPTZero 5.0b + 28-text H2H suite.
_BASELINE_ROWS: tuple[dict[str, str], ...] = (
    {
        "label": "abacusai/Smaug-Humanizer (12B)",
        "gptzero": "8/12 (66.7%)",
        "strict": "3/12",
        "non_en_nli": "0.910",
        "num_exact": "4/12",
    },
    {
        "label": "jialinyyzz/humanizer (#1 HF, 12B)",
        "gptzero": "6/12 (50.0%)",
        "strict": "1/12",
        "non_en_nli": "0.999",
        "num_exact": "1/12",
    },
    {
        "label": "Prior RAIW qwen35-9b-v9-dpo",
        "gptzero": "7/12 (58.3%)",
        "strict": "3/12",
        "non_en_nli": "0.663",
        "num_exact": "4/12",
    },
    {
        "label": "Prior RAIW qwen35-9b-v7-dpo",
        "gptzero": "4/12 (+2 mix)",
        "strict": "1/12",
        "non_en_nli": "0.797",
        "num_exact": "8/12",
    },
)


def build_card_payload(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Extract the deterministic humanizer-card payload from ``metrics.json``."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    h2h = metrics["evaluation_1shot_v11_h2h_28"]
    gz = metrics["evaluation_1shot_gptzero_v11_12_real_long"]
    api = metrics["evaluation_api_mode_18_doc"]
    sizes = metrics["quantized_sizes_gib"]
    training = metrics["training"]

    gptzero_pct = round(100.0 * float(gz["human_rate"]), 1)
    api_num_pct = round(100.0 * int(api["num_exact_docs"]) / int(api["total_docs"]), 1)
    api_list_pct = round(100.0 * int(api["list_preserved_docs"]) / int(api["total_docs"]), 1)
    unrewritten_pct = round(100.0 * float(api["unrewritten_rate"]), 1)

    current_row = {
        "label": f"RAIW {metrics['checkpoint_tag']} (12B)",
        "gptzero": f"{gz['human_count']}/{gz['total']} ({gptzero_pct:.1f}%)",
        "strict": f"{gz['human_and_both']}/{gz['total']}",
        "non_en_nli": f"{float(h2h['non_en_nli_min']):.3f}",
        "num_exact": f"{h2h['en12_num_exact']}/{h2h['en12_total']}",
        "is_raiw": True,
    }

    rows = [current_row, *({**row, "is_raiw": False} for row in _BASELINE_ROWS)]

    rewritten_spans = int(api["total_prose_spans"]) - int(api["unrewritten_spans"])
    rewritten_pct = round(100.0 - unrewritten_pct, 1)
    fact_fail = int(api["fact_fail_candidates"])
    v7_fact_ratio = 21.0 / max(fact_fail, 1)
    api_bars = [
        {
            "label": "Exact numeric preservation",
            "value": f"{api['num_exact_docs']}/{api['total_docs']} ({api_num_pct:.0f}%)",
            "pct": api_num_pct,
            "tone": "good",
        },
        {
            "label": "Markdown list preservation",
            "value": f"{api['list_preserved_docs']}/{api['total_docs']} ({api_list_pct:.0f}%)",
            "pct": api_list_pct,
            "tone": "good",
        },
        {
            "label": "API bidirectional NLI (mDeBERTa-v3)",
            "value": f"{float(api['mean_nli_min']):.3f}",
            "pct": round(100.0 * float(api["mean_nli_min"]), 1),
            "tone": "good",
        },
        {
            "label": "Rewritten prose spans (vs 71.8% v7)",
            "value": f"{rewritten_spans}/{api['total_prose_spans']} ({rewritten_pct:.1f}%)",
            "pct": rewritten_pct,
            "tone": "accent",
        },
        {
            "label": "Candidate fact failures (vs 21 v7 / 38 v9)",
            "value": f"{fact_fail} ({v7_fact_ratio:.1f}x lower)",
            "pct": round(100.0 * fact_fail / 38.0, 1),
            "tone": "warn",
        },
    ]

    return {
        "model_id": str(metrics["model_id"]),
        "checkpoint_tag": str(metrics["checkpoint_tag"]),
        "base_model": str(metrics["base_model"]),
        "license": str(metrics["license"]).upper(),
        "languages": [str(lang).upper() for lang in metrics["languages"]],
        "gguf_q4_gib": float(sizes["gguf_q4_k_m"]),
        "mlx_4bit_gib": float(sizes["mlx_4bit"]),
        "sft_pairs_train": int(training["sft_pairs_train"]),
        "dpo_pairs_total": int(training["dpo_pairs_total"]),
        "non_en_nli": f"{float(h2h['non_en_nli_min']):.3f}",
        "all_nli": f"{float(h2h['all_nli_min']):.3f}",
        "h2h_total": int(h2h["total"]),
        "api_total_docs": int(api["total_docs"]),
        "api_num_str": f"{api['num_exact_docs']}/{api['total_docs']} ({api_num_pct:.0f}%)",
        "api_nli": f"{float(api['mean_nli_min']):.3f}",
        "api_full_rejects": int(api["full_reject_docs"]),
        "gptzero_total": int(gz["total"]),
        "gptzero_str": f"{gz['human_count']}/{gz['total']} ({gptzero_pct:.0f}%)",
        "gptzero_strict_str": f"{gz['human_and_both']}/{gz['total']}",
        "gptzero_strict_mult": int(gz["human_and_both"]),
        "gptzero_version": str(gz["version"]),
        "rows": rows,
        "api_bars": api_bars,
    }


def compute_card_digest(payload: dict[str, Any], html_text: str | None = None) -> str:
    """Return a deterministic SHA-256 hex digest of the card payload and rendered HTML."""
    rendered = render_html(payload) if html_text is None else html_text
    blob = json.dumps(
        {"payload": payload, "html": rendered},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _card_metadata(payload: dict[str, Any], digest: str) -> dict[str, str]:
    return {
        PNG_META_MODEL_ID: str(payload["model_id"]),
        PNG_META_CHECKPOINT: str(payload["checkpoint_tag"]),
        PNG_META_CARD_DIGEST: digest,
    }


def render_html(payload: dict[str, Any], *, font_css: str = "") -> str:
    """Render the self-contained 1600x900 Pacific Press Raw Ochre HTML visual card."""
    e = html.escape
    lang_count = len(payload["languages"])
    non_en_lang_count = max(lang_count - 1, 0)
    license_label = "Apache 2.0" if payload["license"].lower() == "apache-2.0" else payload["license"]
    langs_text = " · ".join(payload["languages"])
    rows_html: list[str] = []
    for row in payload["rows"]:
        tr_cls = ' class="row-raiw"' if row["is_raiw"] else ""
        rows_html.append(
            f"<tr{tr_cls}>"
            f'<td class="col-model">{e(row["label"])}</td>'
            f'<td class="col-num">{e(row["gptzero"])}</td>'
            f'<td class="col-num col-strict">{e(row["strict"])}</td>'
            f'<td class="col-num">{e(row["non_en_nli"])}</td>'
            f'<td class="col-num">{e(row["num_exact"])}</td>'
            "</tr>"
        )

    bars_html: list[str] = []
    for bar in payload["api_bars"]:
        bars_html.append(
            '<div class="bar-item">'
            '<div class="bar-top">'
            f'<span class="bar-label">{e(bar["label"])}</span>'
            f'<span class="bar-val">{e(bar["value"])}</span>'
            "</div>"
            '<div class="bar-track">'
            f'<div class="bar-fill tone-{e(bar["tone"])}" style="width: {bar["pct"]:.1f}%"></div>'
            "</div>"
            "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  {font_css}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1600px;
    height: 900px;
    overflow: hidden;
    background: linear-gradient(180deg, #292116 0%, #18130C 100%);
    color: #F2F4F7;
    font-family: 'Alegreya Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  body {{
    padding: 24px;
  }}
  .canvas {{
    width: 100%;
    height: 100%;
    border: 1px solid rgba(240, 207, 160, 0.22);
    padding: 34px 44px 26px 44px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
  }}
  h1 {{
    font-family: 'Alegreya', Georgia, serif;
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -0.016em;
    color: #F2F4F7;
    line-height: 1.08;
  }}
  h1 .it {{
    font-style: italic;
    font-weight: 700;
    color: #F0CFA0;
  }}
  .subtitle {{
    font-size: 20px;
    color: #CBBBA2;
    margin-top: 8px;
  }}
  .meta-box {{
    text-align: right;
    padding-bottom: 4px;
  }}
  .meta-box .big {{
    font-size: 21px;
    font-weight: 500;
    color: #F5EFE6;
  }}
  .meta-box .sub {{
    margin-top: 4px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 13.5px;
    color: #F0CFA0;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
  }}
  .kpi {{
    background: rgba(20, 16, 10, 0.72);
    border: 1px solid rgba(240, 207, 160, 0.18);
    border-radius: 12px;
    padding: 18px 20px;
  }}
  .kpi.kpi-accent {{
    background: rgba(240, 207, 160, 0.08);
    border-color: rgba(240, 207, 160, 0.34);
  }}
  .kpi-label {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    color: #B9A484;
  }}
  .kpi-value {{
    font-family: 'Alegreya', Georgia, serif;
    font-size: 40px;
    font-weight: 800;
    line-height: 1.05;
    color: #F2F4F7;
    margin-top: 8px;
  }}
  .kpi.kpi-accent .kpi-value {{
    color: #F0CFA0;
  }}
  .kpi-sub {{
    margin-top: 8px;
    font-size: 15px;
    line-height: 1.35;
    color: #C3B59E;
  }}
  .panels {{
    display: grid;
    grid-template-columns: 1.24fr 0.96fr;
    gap: 18px;
  }}
  .panel {{
    background: rgba(20, 16, 10, 0.72);
    border: 1px solid rgba(240, 207, 160, 0.18);
    border-radius: 14px;
    padding: 22px 24px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .panel-title {{
    font-size: 19px;
    font-weight: 500;
    color: #F5EFE6;
    margin-bottom: 14px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
  }}
  thead th {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11.5px;
    font-weight: 500;
    color: #9C8A6F;
    text-align: left;
    padding: 0 8px 10px 0;
    border-bottom: 1px solid rgba(240, 207, 160, 0.16);
  }}
  thead th.col-num {{ text-align: right; padding-right: 0; padding-left: 10px; }}
  tbody td {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 13.5px;
    padding: 11px 8px 11px 0;
    color: #C8BEA9;
    border-bottom: 1px solid rgba(240, 207, 160, 0.09);
  }}
  tbody td.col-num {{ text-align: right; padding-right: 0; padding-left: 10px; }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tbody tr.row-raiw td {{
    color: #F5EFE6;
    background: rgba(240, 207, 160, 0.09);
  }}
  tbody tr.row-raiw td.col-model {{
    color: #F0CFA0;
    padding-left: 8px;
    border-radius: 6px 0 0 6px;
  }}
  tbody tr.row-raiw td:last-child {{
    padding-right: 8px;
    border-radius: 0 6px 6px 0;
  }}
  .bars {{
    display: flex;
    flex-direction: column;
    gap: 13px;
  }}
  .bar-top {{
    display: flex;
    justify-content: space-between;
    font-size: 15px;
    margin-bottom: 5px;
  }}
  .bar-label {{ color: #DDD2C0; }}
  .bar-val {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 13.5px;
    color: #F0CFA0;
  }}
  .bar-track {{
    width: 100%;
    height: 7px;
    border-radius: 4px;
    background: rgba(240, 207, 160, 0.12);
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 4px;
  }}
  .bar-fill.tone-good {{ background: #F0CFA0; }}
  .bar-fill.tone-accent {{ background: #C8A474; }}
  .bar-fill.tone-warn {{ background: #9C7E58; }}
  .panel-note {{
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid rgba(240, 207, 160, 0.12);
    font-size: 14px;
    line-height: 1.4;
    color: #A79880;
  }}
  .footer {{
    border-top: 1px solid rgba(240, 207, 160, 0.16);
    padding-top: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 13.5px;
    color: #A9977C;
  }}
  .footer .colophon {{ color: #D8C7AE; }}
</style>
</head>
<body>
<div class="canvas">
  <div class="header">
    <div>
      <h1>AI Text Humanizer 12B <span class="it">natural prose, facts intact.</span></h1>
      <div class="subtitle">
        Open-weight {lang_count}-language rewriter on {e(payload["base_model"])} &middot;
        built to preserve dates, numbers, lists and Markdown
      </div>
    </div>
    <div class="meta-box">
      <div class="big">{e(payload["model_id"])}</div>
      <div class="sub">Hugging Face &middot; Ollama &middot; GGUF &middot; MLX</div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi kpi-accent">
      <div class="kpi-label">Non-EN bidirectional NLI</div>
      <div class="kpi-value">{e(payload["non_en_nli"])}</div>
      <div class="kpi-sub">
        mDeBERTa-v3 across {non_en_lang_count} non-EN langs
        &middot; {e(payload["all_nli"])} all (N={payload["h2h_total"]})
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">API-mode fact fidelity</div>
      <div class="kpi-value">{e(payload["api_num_str"])}</div>
      <div class="kpi-sub">
        Exact numbers &amp; lists &middot; {payload["api_full_rejects"]} full rejects
        &middot; {e(payload["api_nli"])} NLI
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Live GPTZero 5.0b (1-shot)</div>
      <div class="kpi-value">{e(payload["gptzero_str"])}</div>
      <div class="kpi-sub">
        {e(payload["gptzero_strict_str"])} strict (Human+NLI+num)
        &middot; {payload["gptzero_strict_mult"]}x v7 &amp; #1 HF
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Local footprint</div>
      <div class="kpi-value">{payload["mlx_4bit_gib"]:.2f} GiB</div>
      <div class="kpi-sub">Apple silicon MLX 4-bit &middot; {payload["gguf_q4_gib"]:.1f} GiB GGUF ({langs_text})</div>
    </div>
  </div>

  <div class="panels">
    <div class="panel">
      <div>
        <div class="panel-title">1-Shot Benchmark Comparison (No Best-of-K Reranking)</div>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th class="col-num">GPTZero 5.0b</th>
              <th class="col-num">Strict pass</th>
              <th class="col-num">Non-EN NLI</th>
              <th class="col-num">EN12 num</th>
            </tr>
          </thead>
          <tbody>
            {"".join(rows_html)}
          </tbody>
        </table>
      </div>
      <div class="panel-note">
        Trained on {e(payload["base_model"])} with {payload["sft_pairs_train"]:,} {len(payload["languages"])}-language
        SFT pairs + {payload["dpo_pairs_total"]} fact- &amp; Markdown-filtered structural DPO pairs.
        Strict pass = Human + NLI&gt;=0.80 + exact numbers.
      </div>
    </div>

    <div class="panel">
      <div>
        <div class="panel-title">{payload["api_total_docs"]}-Doc Fact-Masked API Mode (0.7 / 0.9, RAIW Guards)</div>
        <div class="bars">
          {"".join(bars_html)}
        </div>
      </div>
      <div class="panel-note">
        Live GPTZero {e(payload["gptzero_version"])} evaluated on {payload["gptzero_total"]} real long posts/blogs.
        Compact Gemma-4-E4B build also available (3.94 GiB MLX 4-bit).
      </div>
    </div>
  </div>

  <div class="footer">
    <div>Ollama, GGUF &amp; MLX &middot; {lang_count} languages &middot; {e(license_label)}</div>
    <div class="colophon">by Victor Kuznetsov &middot; wiltodelta.com</div>
  </div>
</div>
</body>
</html>
"""


def render_humanizer_card(
    output_path: Path = OUTPUT_PNG,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, str]:
    """Render ``humanizer-card.png`` and stamp its ``tEXt`` freshness metadata."""
    payload = build_card_payload(metrics_path=metrics_path)
    digest = compute_card_digest(payload)
    metadata = _card_metadata(payload, digest)
    html_for_chrome = render_html(payload, font_css=local_font_css())
    render_html_card_png(html_for_chrome, output_path, metadata, temp_prefix="raiw-humanizer-card-")
    return metadata


def verify_humanizer_card(
    png_path: Path = OUTPUT_PNG,
    metrics_path: Path = METRICS_PATH,
) -> list[str]:
    """Return a list of drift errors if ``humanizer-card.png`` is stale or missing."""
    if not png_path.is_file():
        return [f"Missing {png_path}; run `uv run python scripts/render_text_rewriter_card.py`."]

    payload = build_card_payload(metrics_path=metrics_path)
    expected = _card_metadata(payload, compute_card_digest(payload))

    with Image.open(png_path) as img:
        actual = {key: str(img.info.get(key, "")) for key in expected}

    errors: list[str] = []
    for key, exp_val in expected.items():
        if actual[key] != exp_val:
            errors.append(
                f"{png_path.name} metadata {key}={actual[key]!r} != {exp_val!r}; "
                "run `uv run python scripts/render_text_rewriter_card.py`"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that docs/text-rewriter-hf/humanizer-card.png matches metrics.json.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.check:
        errors = verify_humanizer_card()
        if errors:
            for err in errors:
                log.error("%s", err)
            return 1
        log.info("humanizer-card.png is current.")
        return 0

    meta = render_humanizer_card()
    log.info(
        "Rendered %s (%s, digest=%s).",
        OUTPUT_PNG.relative_to(REPO_ROOT),
        meta[PNG_META_CHECKPOINT],
        meta[PNG_META_CARD_DIGEST][:12],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
