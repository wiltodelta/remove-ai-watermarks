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
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, PngImagePlugin

REPO_ROOT = Path(__file__).resolve().parent.parent

log = logging.getLogger(__name__)

METRICS_PATH = REPO_ROOT / "docs" / "text-rewriter-hf" / "metrics.json"
OUTPUT_PNG = REPO_ROOT / "docs" / "text-rewriter-hf" / "humanizer-card.png"

PNG_META_MODEL_ID = "raiw_model_id"
PNG_META_CHECKPOINT = "raiw_checkpoint_tag"
PNG_META_CARD_DIGEST = "raiw_card_digest"

_CHROME_CANDIDATES: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
)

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
    repos = metrics["quantized_repos"]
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
        "gguf_alias": str(repos["gguf_alias"]),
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


def render_html(payload: dict[str, Any]) -> str:
    """Render the self-contained 1600x900 HTML visual card."""
    e = html.escape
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
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1600px;
    height: 900px;
    overflow: hidden;
    background: radial-gradient(1200px 600px at 15% 0%, #102331 0%, #09101a 55%, #070c14 100%);
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    padding: 46px 56px 38px 56px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 24px;
  }}
  .eyebrow {{
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #34d399;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 40px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
    line-height: 1.12;
  }}
  .subtitle {{
    margin-top: 10px;
    font-size: 18px;
    color: #94a3b8;
    font-weight: 400;
  }}
  .repo-pill {{
    background: rgba(15, 29, 46, 0.85);
    border: 1px solid #26405c;
    border-radius: 14px;
    padding: 14px 22px;
    text-align: right;
    min-width: 390px;
  }}
  .repo-pill-top {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: #7dd3fc;
    margin-bottom: 6px;
  }}
  .repo-pill-id {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 18px;
    font-weight: 700;
    color: #f8fafc;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 20px;
    margin-top: 26px;
  }}
  .kpi {{
    background: rgba(15, 25, 40, 0.88);
    border: 1px solid #1e324a;
    border-radius: 16px;
    padding: 20px 24px;
  }}
  .kpi-primary {{
    border-color: #1f7a63;
    background: linear-gradient(145deg, rgba(16, 44, 48, 0.92), rgba(13, 24, 38, 0.92));
  }}
  .kpi-label {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: #8ba3bc;
    margin-bottom: 10px;
  }}
  .kpi-value {{
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
    line-height: 1.05;
  }}
  .kpi-primary .kpi-value {{ color: #34d399; }}
  .kpi-sub {{
    margin-top: 10px;
    font-size: 13.5px;
    color: #94a3b8;
    line-height: 1.35;
  }}
  .panels {{
    display: grid;
    grid-template-columns: 1.25fr 0.95fr;
    gap: 22px;
    margin-top: 24px;
    flex: 1;
  }}
  .panel {{
    background: rgba(13, 22, 36, 0.88);
    border: 1px solid #1e324a;
    border-radius: 18px;
    padding: 24px 28px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .panel-title {{
    font-size: 20px;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 16px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14.5px;
  }}
  th {{
    text-align: left;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #7c93ad;
    padding: 0 8px 12px 8px;
    border-bottom: 1px solid #20344c;
  }}
  th.col-num, td.col-num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  td {{
    padding: 13px 8px;
    border-bottom: 1px solid rgba(32, 52, 76, 0.55);
    color: #cbd5e1;
  }}
  tr.row-raiw td {{
    background: rgba(20, 83, 72, 0.34);
    color: #ffffff;
    font-weight: 700;
  }}
  tr.row-raiw td:first-child {{
    border-top-left-radius: 8px;
    border-bottom-left-radius: 8px;
    color: #34d399;
  }}
  tr.row-raiw td:last-child {{
    border-top-right-radius: 8px;
    border-bottom-right-radius: 8px;
  }}
  tr:last-child td {{ border-bottom: none; }}
  .panel-note {{
    margin-top: 14px;
    font-size: 13px;
    color: #7c93ad;
  }}
  .bars {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .bar-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 7px;
    font-size: 14.5px;
  }}
  .bar-label {{ color: #cbd5e1; font-weight: 500; }}
  .bar-val {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 14px;
    font-weight: 700;
    color: #f8fafc;
  }}
  .bar-track {{
    height: 11px;
    border-radius: 999px;
    background: #142235;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 999px;
  }}
  .tone-good {{ background: linear-gradient(90deg, #10b981, #34d399); }}
  .tone-accent {{ background: linear-gradient(90deg, #0ea5e9, #38bdf8); }}
  .tone-warn {{ background: linear-gradient(90deg, #f59e0b, #fbbf24); }}
  .footer {{
    margin-top: 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 15px;
    color: #94a3b8;
  }}
  .cmd-wrap {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .cmd {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 14.5px;
    color: #e2e8f0;
    background: #0f1b2b;
    border: 1px solid #243b55;
    border-radius: 8px;
    padding: 7px 14px;
  }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="eyebrow">
        OPEN-WEIGHT {len(payload["languages"])}-LANGUAGE FACTUAL AI TEXT HUMANIZER · {e(payload["license"])}
      </div>
      <h1>RAIW Text Rewriter 12B ({e(payload["checkpoint_tag"])})</h1>
      <div class="subtitle">
        1-shot factual prose humanizer on {e(payload["base_model"])} - preserves numbers, dates,
        lists, and Markdown across {len(payload["languages"])} languages
      </div>
    </div>
    <div class="repo-pill">
      <div class="repo-pill-top">HUGGING FACE · GGUF · MLX</div>
      <div class="repo-pill-id">{e(payload["model_id"])}</div>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi kpi-primary">
      <div class="kpi-label">NON-EN BIDIRECTIONAL NLI</div>
      <div class="kpi-value">{e(payload["non_en_nli"])}</div>
      <div class="kpi-sub">
        mDeBERTa-v3 across {len(payload["languages"]) - 1} non-EN langs ·
        {e(payload["all_nli"])} ALL (N={payload["h2h_total"]})
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">API-MODE FACT FIDELITY</div>
      <div class="kpi-value">{e(payload["api_num_str"])}</div>
      <div class="kpi-sub">
        Exact numbers &amp; lists · {payload["api_full_rejects"]} full rejects · {e(payload["api_nli"])} NLI
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">LIVE GPTZERO 5.0B (1-SHOT)</div>
      <div class="kpi-value">{e(payload["gptzero_str"])}</div>
      <div class="kpi-sub">
        {e(payload["gptzero_strict_str"])} strict (Human+NLI+num) · {payload["gptzero_strict_mult"]}x v7 &amp; #1 HF
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">LOCAL FOOTPRINT</div>
      <div class="kpi-value">{payload["mlx_4bit_gib"]:.2f} GiB</div>
      <div class="kpi-sub">Apple Silicon MLX 4-bit · {payload["gguf_q4_gib"]:.1f} GiB GGUF Q4_K_M ({langs_text})</div>
    </div>
  </div>

  <div class="panels">
    <div class="panel">
      <div>
        <div class="panel-title">1-Shot Benchmark Comparison (No Best-of-K Reranking)</div>
        <table>
          <thead>
            <tr>
              <th>MODEL</th>
              <th class="col-num">GPTZERO 5.0B</th>
              <th class="col-num">STRICT PASS</th>
              <th class="col-num">NON-EN NLI</th>
              <th class="col-num">EN12 NUM</th>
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
    <div class="cmd-wrap">
      <span>Run locally via Ollama:</span>
      <span class="cmd">ollama run hf.co/{e(payload["gguf_alias"])}:Q4_K_M</span>
    </div>
    <div>{e(payload["license"])} · Victor Kuznetsov</div>
  </div>
</body>
</html>
"""


def _find_chrome() -> str:
    for candidate in _CHROME_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise RuntimeError("Headless Chrome/Chromium is required to render humanizer-card.png.")


def render_humanizer_card(
    output_path: Path = OUTPUT_PNG,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, str]:
    """Render ``humanizer-card.png`` and stamp its ``tEXt`` freshness metadata."""
    payload = build_card_payload(metrics_path=metrics_path)
    html_text = render_html(payload)
    digest = compute_card_digest(payload, html_text=html_text)
    metadata = _card_metadata(payload, digest)
    chrome = _find_chrome()

    with tempfile.TemporaryDirectory(prefix="raiw-humanizer-card-") as tmpdir:
        tmp = Path(tmpdir)
        html_file = tmp / "humanizer_card.html"
        raw_png = tmp / "raw.png"
        html_file.write_text(html_text, encoding="utf-8")

        subprocess.run(  # noqa: S603
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--user-data-dir={tmp / 'chrome-profile'}",
                "--window-size=1600,900",
                "--force-device-scale-factor=2",
                f"--screenshot={raw_png}",
                html_file.as_uri(),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        meta = PngImagePlugin.PngInfo()
        for key, value in metadata.items():
            meta.add_text(key, value)

        with Image.open(raw_png) as img:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path, format="PNG", pnginfo=meta, optimize=True)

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
