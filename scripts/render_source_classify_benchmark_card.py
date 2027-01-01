#!/usr/bin/env python3
"""Render and verify ``docs/source-classify-hf/benchmark-card.png``.

Single source of truth: ``docs/source-classify-hf/metrics.json`` and
``docs/ai-image-detector-leaderboard/data/leaderboard.json``. The rendered PNG
carries ``tEXt`` metadata recording the release tag, artifact SHA-256, and a
digest of the card payload so tests catch drift automatically on future
releases.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import sys
from pathlib import Path
from typing import Any

from _card_render import local_font_css, render_html_card_png
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

log = logging.getLogger(__name__)

METRICS_PATH = REPO_ROOT / "docs" / "source-classify-hf" / "metrics.json"
LEADERBOARD_PATH = REPO_ROOT / "docs" / "ai-image-detector-leaderboard" / "data" / "leaderboard.json"
OUTPUT_PNG = REPO_ROOT / "docs" / "source-classify-hf" / "benchmark-card.png"

RAIW_MODEL_ID = "wiltodelta/raiw-source-classify"
FOOTNOTE_MODEL_ID = "s-gehring/detectra-openfake"
CARD_MODEL_IDS: tuple[str, ...] = (
    RAIW_MODEL_ID,
    "OwensLab/commfor-model-384",
    "abacusai/Smaug-AI-Image-Detector",
    "Organika/sdxl-detector",
    "umm-maybe/AI-image-detector",
    "Sumsub/Sumsub-ffs-synthetic-2.0",
    "Ateeqq/ai-vs-human-image-detector",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
)

PNG_META_TAG = "raiw_release_tag"
PNG_META_ARTIFACT_SHA = "raiw_artifact_sha256"
PNG_META_CARD_DIGEST = "raiw_card_digest"


def _format_license(raw: str) -> tuple[str, str]:
    normalized = raw.strip().lower()
    if normalized == "apache-2.0":
        return "Apache-2.0", "badge-apache"
    if normalized == "mit":
        return "MIT", ""
    if "nc" in normalized:
        return raw.upper(), "badge-nc"
    return raw.upper(), ""


def _format_cpu_latency(ms: float) -> str:
    if ms >= 10_000:
        return f"{ms / 1000.0:.1f} s CPU"
    if ms >= 1_000:
        return f"{ms / 1000.0:.2f} s CPU"
    return f"{round(ms)} ms CPU"


def _fpr_class(pct: float) -> str:
    if pct <= 0.0:
        return "fpr-zero"
    if pct <= 15.0:
        return "fpr-low"
    if pct <= 35.0:
        return "fpr-med"
    return "fpr-high"


def _format_fpr(pct: float) -> str:
    if abs(pct - round(pct)) < 1e-6:
        return f"{round(pct)}%"
    return f"{pct:.1f}%"


def build_card_payload(
    metrics_path: Path = METRICS_PATH,
    leaderboard_path: Path = LEADERBOARD_PATH,
) -> dict[str, Any]:
    """Extract the deterministic benchmark-card data payload from JSON sources."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    leaderboard = json.loads(leaderboard_path.read_text(encoding="utf-8"))

    by_id = {row["model_id"]: row for row in leaderboard["results"]}
    missing = [mid for mid in (*CARD_MODEL_IDS, FOOTNOTE_MODEL_ID) if mid not in by_id]
    if missing:
        raise ValueError(f"Missing expected models in {leaderboard_path}: {missing}")

    total_detectors = len(leaderboard["results"])
    failing_detectors = sum(1 for row in leaderboard["results"] if float(row["non_ai_fpr_pct"]) > 0.0)
    raiw_row = by_id[RAIW_MODEL_ID]
    footnote_row = by_id[FOOTNOTE_MODEL_ID]

    rows: list[dict[str, Any]] = []
    for mid in CARD_MODEL_IDS:
        row = by_id[mid]
        slices = row["slice_fpr_pct"]
        rows.append(
            {
                "model_id": mid,
                "is_hero": mid == RAIW_MODEL_ID,
                "license": row["license"],
                "weights_mb": round(float(row["weights_mb"])),
                "median_cpu_ms": float(row["median_cpu_ms"]),
                "non_ai_fpr_pct": float(row["non_ai_fpr_pct"]),
                "ai_recall_pct": float(row["ai_recall_pct"]),
                "native_ai_recall_pct": float(row["native_ai"]["recall_pct"]),
                "slices": {
                    "camera_photo": float(slices["camera_photo"]),
                    "ui_screenshot": float(slices["ui_screenshot"]),
                    "science_diagram": float(slices["science_diagram"]),
                    "scanned_document": float(slices["scanned_document"]),
                },
            }
        )

    return {
        "release_tag": str(metrics["github_release_tag"]),
        "artifact_sha256": str(metrics["artifact_sha256"]).lower(),
        "total_detectors": total_detectors,
        "failing_detectors": failing_detectors,
        "non_ai_count": int(leaderboard["non_ai_count"]),
        "ai_count": int(leaderboard["native_ai_count"]) + int(leaderboard["arena_ai_count"]),
        "provider_count": len([c for c in metrics["classes"] if c != "unknown"]),
        "raiw_weights_mb_rounded": round(float(raiw_row["weights_mb"])),
        "raiw_recall_pct": float(raiw_row["ai_recall_pct"]),
        "rows": rows,
        "footnote": {
            "model_id": FOOTNOTE_MODEL_ID,
            "license": str(footnote_row["license"]).upper(),
            "ai_recall_pct": float(footnote_row["ai_recall_pct"]),
        },
    }


def compute_card_digest(payload: dict[str, Any]) -> str:
    """Return a stable SHA-256 digest of the benchmark-card payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def render_html(payload: dict[str, Any], *, font_css: str = "") -> str:
    """Render the 1600x900 Pacific Press Verdigris Teal HTML benchmark card."""
    raiw_recall = float(payload["raiw_recall_pct"])
    total_images = int(payload["non_ai_count"]) + int(payload["ai_count"])
    per_slice = int(payload["non_ai_count"]) // 4

    row_blocks: list[str] = []
    for row in payload["rows"]:
        lic_label, lic_class = _format_license(row["license"])
        cpu_str = _format_cpu_latency(row["median_cpu_ms"])
        if row["is_hero"]:
            meta_tail = f"+ {payload['provider_count']}-provider attribution"
            recall_sub = f"{row['native_ai_recall_pct']:.1f}% native AI"
        else:
            meta_tail = "non-commercial" if "nc" in row["license"].lower() else "binary only"
            if row["non_ai_fpr_pct"] == 0.0:
                delta = row["ai_recall_pct"] - raiw_recall
                sign = "&minus;" if delta < 0 else "+"
                recall_sub = f"{sign}{abs(delta):.1f} pp vs RAIW"
            else:
                recall_sub = f"{row['non_ai_fpr_pct']:.1f}% overall FPR"

        slice_cells = []
        for key in ("camera_photo", "ui_screenshot", "science_diagram", "scanned_document"):
            val = float(row["slices"][key])
            slice_cells.append(
                f'          <td class="num-col"><span class="cell {_fpr_class(val)}">{_format_fpr(val)}</span></td>'
            )

        badge_cls = f"badge {lic_class}" if lic_class else "badge"
        tr_class = ' class="hero"' if row["is_hero"] else ""
        row_blocks.append(
            "\n".join(
                [
                    f"        <tr{tr_class}>",
                    "          <td>",
                    f'            <div class="model-name">{html.escape(row["model_id"])}</div>',
                    '            <div class="model-meta">',
                    f'              <span class="{badge_cls}">{html.escape(lic_label)}</span>',
                    f"              <span>{row['weights_mb']} MB &middot; {cpu_str} &middot; {meta_tail}</span>",
                    "            </div>",
                    "          </td>",
                    *slice_cells,
                    '          <td class="recall-col">',
                    f'            <div class="recall-val">{row["ai_recall_pct"]:.1f}%</div>',
                    f'            <div class="recall-sub">{recall_sub}</div>',
                    "          </td>",
                    "        </tr>",
                ]
            )
        )

    fn = payload["footnote"]
    rows_html = "\n".join(row_blocks)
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
    background: linear-gradient(180deg, #12272A 0%, #0B181A 100%);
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
    border: 1px solid rgba(156, 224, 224, 0.22);
    padding: 34px 44px 26px 44px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 28px;
  }}
  .title-block h1 {{
    font-family: 'Alegreya', Georgia, serif;
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -0.016em;
    line-height: 1.08;
    color: #F2F4F7;
  }}
  .title-block h1 .it {{
    font-style: italic;
    font-weight: 700;
    color: #9CE0E0;
  }}
  .subtitle {{
    margin-top: 8px;
    font-size: 20px;
    color: #B4CCCC;
  }}
  .meta-box {{
    text-align: right;
    padding-bottom: 4px;
  }}
  .meta-box .big {{
    font-size: 21px;
    font-weight: 500;
    color: #EEF6F6;
  }}
  .meta-box .sub {{
    margin-top: 4px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 13.5px;
    color: #9CE0E0;
  }}
  .card {{
    background: rgba(8, 20, 22, 0.72);
    border: 1px solid rgba(156, 224, 224, 0.20);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 20px 44px rgba(0, 0, 0, 0.42);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
  }}
  thead th {{
    padding: 15px 14px 13px 14px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0.02em;
    color: #9BB8B8;
    border-bottom: 1px solid rgba(156, 224, 224, 0.16);
    text-align: center;
    vertical-align: bottom;
  }}
  thead th.left {{ text-align: left; padding-left: 24px; }}
  thead th.right {{ text-align: right; padding-right: 24px; }}
  .th-sub {{
    display: block;
    margin-top: 3px;
    font-size: 11px;
    color: #6F8E8E;
    letter-spacing: 0;
  }}
  tbody tr {{
    border-bottom: 1px solid rgba(156, 224, 224, 0.10);
  }}
  tbody tr:last-child {{ border-bottom: none; }}
  tbody tr.hero {{
    background: rgba(156, 224, 224, 0.09);
    border-bottom: 1px solid rgba(156, 224, 224, 0.28);
  }}
  tbody td {{
    padding: 12px 14px;
    vertical-align: middle;
  }}
  tbody td:first-child {{ padding-left: 24px; }}
  tbody td.recall-col {{ text-align: right; padding-right: 24px; }}
  .model-name {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 16px;
    font-weight: 500;
    color: #DCE8E8;
  }}
  tr.hero .model-name {{
    color: #F2F4F7;
    font-size: 17px;
  }}
  .model-meta {{
    margin-top: 4px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
    color: #82A0A0;
  }}
  .badge {{
    padding: 1px 7px;
    border-radius: 5px;
    font-size: 11px;
    border: 1px solid rgba(156, 224, 224, 0.24);
    color: #B4D2D2;
    background: rgba(255, 255, 255, 0.03);
  }}
  .badge-apache {{
    border-color: rgba(156, 224, 224, 0.42);
    color: #9CE0E0;
    background: rgba(156, 224, 224, 0.10);
  }}
  .badge-nc {{
    border-color: rgba(231, 198, 132, 0.34);
    color: #E7C684;
  }}
  .num-col {{ text-align: center; }}
  .cell {{
    display: inline-block;
    min-width: 64px;
    padding: 5px 10px;
    border-radius: 7px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 14.5px;
    font-weight: 500;
    text-align: center;
  }}
  .fpr-zero {{
    color: #9CE0E0;
    background: rgba(156, 224, 224, 0.10);
    border: 1px solid rgba(156, 224, 224, 0.28);
  }}
  .fpr-low {{
    color: #E7C684;
    background: rgba(231, 198, 132, 0.10);
    border: 1px solid rgba(231, 198, 132, 0.26);
  }}
  .fpr-med {{
    color: #E5AE78;
    background: rgba(229, 174, 120, 0.12);
    border: 1px solid rgba(229, 174, 120, 0.30);
  }}
  .fpr-high {{
    color: #EC9B94;
    background: rgba(236, 155, 148, 0.13);
    border: 1px solid rgba(236, 155, 148, 0.32);
  }}
  .recall-val {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 17px;
    font-weight: 500;
    color: #DCE8E8;
  }}
  tr.hero .recall-val {{ color: #9CE0E0; font-size: 18px; }}
  .recall-sub {{
    margin-top: 3px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11.5px;
    color: #82A0A0;
  }}
  .footer {{
    border-top: 1px solid rgba(156, 224, 224, 0.16);
    padding-top: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 13px;
    color: #8CA8A8;
  }}
  .footer strong {{ color: #DCE8E8; font-weight: 500; }}
  .footer .colophon {{ color: #B4CCCC; }}
</style>
</head>
<body>
<div class="canvas">
  <div class="header">
    <div class="title-block">
      <h1>
        {payload["failing_detectors"]} of {payload["total_detectors"]} open AI image detectors
        <span class="it">fail on real non-AI traps.</span>
      </h1>
      <div class="subtitle">
        False-positive rate on {payload["non_ai_count"]} real non-AI images ({per_slice} per slice)
        &middot; lower is better &middot; reproducible {total_images}-image benchmark
      </div>
    </div>
    <div class="meta-box">
      <div class="big">raiw-source-classify</div>
      <div class="sub">
        {payload["raiw_weights_mb_rounded"]} MB &middot; CPU ONNX &middot;
        {payload["provider_count"]} providers + version
      </div>
    </div>
  </div>

  <div class="card">
    <table>
      <thead>
        <tr>
          <th class="left" style="width: 39%;">Model</th>
          <th style="width: 11.5%;">Camera photos<span class="th-sub">{per_slice} real</span></th>
          <th style="width: 11.5%;">UI screenshots<span class="th-sub">{per_slice} real</span></th>
          <th style="width: 11.5%;">Science diagrams<span class="th-sub">{per_slice} real</span></th>
          <th style="width: 11.5%;">Scanned docs<span class="th-sub">{per_slice} real</span></th>
          <th class="right" style="width: 15%;">
            AI Recall<span class="th-sub">{payload["ai_count"]} AI images</span>
          </th>
        </tr>
      </thead>
      <tbody>
{rows_html}
      </tbody>
    </table>
  </div>

  <div class="footer">
    <div>
      Note: <strong>{html.escape(fn["model_id"])}</strong> also hits 0% FPR
      ({fn["ai_recall_pct"]:.1f}% recall) under non-commercial
      <strong>{html.escape(fn["license"])}</strong>.
    </div>
    <div class="colophon">
      ONNX model &middot; CPU &middot; Apache 2.0 &middot; by Victor Kuznetsov &middot; wiltodelta.com
    </div>
  </div>
</div>
</body>
</html>
"""


def render_benchmark_card(
    output_path: Path = OUTPUT_PNG,
    metrics_path: Path = METRICS_PATH,
    leaderboard_path: Path = LEADERBOARD_PATH,
) -> dict[str, str]:
    """Render ``benchmark-card.png`` and stamp its ``tEXt`` freshness metadata."""
    payload = build_card_payload(metrics_path=metrics_path, leaderboard_path=leaderboard_path)
    digest = compute_card_digest(payload)
    metadata = {
        PNG_META_TAG: payload["release_tag"],
        PNG_META_ARTIFACT_SHA: payload["artifact_sha256"],
        PNG_META_CARD_DIGEST: digest,
    }
    html_text = render_html(payload, font_css=local_font_css())
    render_html_card_png(html_text, output_path, metadata, temp_prefix="raiw-bench-card-")
    return metadata


def verify_benchmark_card(
    png_path: Path = OUTPUT_PNG,
    metrics_path: Path = METRICS_PATH,
    leaderboard_path: Path = LEADERBOARD_PATH,
) -> list[str]:
    """Return a list of drift errors if ``benchmark-card.png`` is stale or missing."""
    if not png_path.is_file():
        return [f"Missing {png_path}; run `uv run python scripts/render_source_classify_benchmark_card.py`."]

    payload = build_card_payload(metrics_path=metrics_path, leaderboard_path=leaderboard_path)
    expected = {
        PNG_META_TAG: payload["release_tag"],
        PNG_META_ARTIFACT_SHA: payload["artifact_sha256"],
        PNG_META_CARD_DIGEST: compute_card_digest(payload),
    }

    with Image.open(png_path) as img:
        actual = {key: str(img.info.get(key, "")) for key in expected}

    errors: list[str] = []
    for key, exp_val in expected.items():
        if actual[key] != exp_val:
            errors.append(
                f"{png_path.name} metadata {key}={actual[key]!r} != {exp_val!r}; "
                "run `uv run python scripts/render_source_classify_benchmark_card.py`"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that docs/source-classify-hf/benchmark-card.png matches metrics.json and leaderboard.json.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.check:
        errors = verify_benchmark_card()
        if errors:
            for err in errors:
                log.error("%s", err)
            return 1
        log.info("benchmark-card.png is current.")
        return 0

    meta = render_benchmark_card()
    log.info(
        "Rendered %s (%s, digest=%s).",
        OUTPUT_PNG.relative_to(REPO_ROOT),
        meta[PNG_META_TAG],
        meta[PNG_META_CARD_DIGEST][:12],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
