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
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, PngImagePlugin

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

_CHROME_CANDIDATES: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
)


def _format_license(raw: str) -> tuple[str, str]:
    normalized = raw.strip().lower()
    if normalized == "apache-2.0":
        return "Apache-2.0", "badge-apache"
    if normalized == "mit":
        return "MIT", "badge-mit"
    if "nc" in normalized:
        return raw.upper(), "badge-nc"
    return raw.upper(), "badge-cc"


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
    if pct <= 75.0:
        return "fpr-high"
    return "fpr-crit"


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


def render_html(payload: dict[str, Any]) -> str:
    """Render the 1600x900 HTML benchmark card from ``payload``."""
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

        tr_class = ' class="hero"' if row["is_hero"] else ""
        row_blocks.append(
            "\n".join(
                [
                    f"        <tr{tr_class}>",
                    "          <td>",
                    f'            <div class="model-name">{html.escape(row["model_id"])}</div>',
                    '            <div class="model-meta">',
                    f'              <span class="badge {lic_class}">{html.escape(lic_label)}</span>',
                    f"              <span>{row['weights_mb']} MB &bull; {cpu_str} &bull; {meta_tail}</span>",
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
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1600px;
    height: 900px;
    overflow: hidden;
    background: #0b0f17;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    width: 1600px;
    height: 900px;
    padding: 44px 54px 36px 54px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background:
      radial-gradient(900px 460px at 14% -8%, rgba(16, 185, 129, 0.14), transparent 65%),
      radial-gradient(760px 420px at 92% 108%, rgba(239, 68, 68, 0.12), transparent 60%),
      linear-gradient(180deg, #0d121c 0%, #090d14 100%);
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 28px;
  }}
  .title-block h1 {{
    font-size: 40px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.12;
    color: #ffffff;
  }}
  .title-block h1 .accent {{ color: #f87171; }}
  .title-block p {{
    margin-top: 10px;
    font-size: 18px;
    color: #9aa7b8;
    font-weight: 450;
  }}
  .pill {{
    flex-shrink: 0;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #6ee7b7;
    padding: 10px 18px;
    border-radius: 12px;
    text-align: right;
  }}
  .pill .big {{ font-size: 16px; font-weight: 700; color: #a7f3d0; }}
  .pill .sub {{ font-size: 13px; color: #6ee7b7; margin-top: 2px; opacity: 0.9; }}
  .card {{
    background: rgba(17, 24, 39, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 18px 24px 16px 24px;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
  }}
  table {{ width: 100%; border-collapse: separate; border-spacing: 0 8px; }}
  thead th {{
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    padding: 4px 10px 8px 10px;
    text-align: center;
    vertical-align: bottom;
  }}
  thead th.left {{ text-align: left; padding-left: 14px; }}
  thead th.right {{ text-align: right; padding-right: 14px; }}
  .th-sub {{
    display: block;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.02em;
    text-transform: none;
    color: #64748b;
    margin-top: 2px;
  }}
  tbody tr {{ background: rgba(15, 23, 42, 0.65); }}
  tbody tr td {{
    padding: 11px 10px;
    vertical-align: middle;
    border-top: 1px solid rgba(148, 163, 184, 0.09);
    border-bottom: 1px solid rgba(148, 163, 184, 0.09);
  }}
  tbody tr td:first-child {{
    border-left: 1px solid rgba(148, 163, 184, 0.09);
    border-top-left-radius: 11px;
    border-bottom-left-radius: 11px;
    padding-left: 16px;
  }}
  tbody tr td:last-child {{
    border-right: 1px solid rgba(148, 163, 184, 0.09);
    border-top-right-radius: 11px;
    border-bottom-right-radius: 11px;
    padding-right: 16px;
  }}
  tbody tr.hero {{
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.18) 0%, rgba(16, 185, 129, 0.08) 100%);
  }}
  tbody tr.hero td {{
    border-top: 1.5px solid rgba(52, 211, 153, 0.55);
    border-bottom: 1.5px solid rgba(52, 211, 153, 0.55);
    padding-top: 14px;
    padding-bottom: 14px;
  }}
  tbody tr.hero td:first-child {{ border-left: 4px solid #10b981; }}
  tbody tr.hero td:last-child {{ border-right: 1.5px solid rgba(52, 211, 153, 0.55); }}
  .model-name {{
    font-size: 16px;
    font-weight: 700;
    color: #f8fafc;
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  }}
  tr.hero .model-name {{ font-size: 17px; color: #ffffff; }}
  .model-meta {{
    margin-top: 3px;
    font-size: 12.5px;
    color: #94a3b8;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .badge {{
    display: inline-block;
    padding: 1px 7px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
  }}
  .badge-apache {{ background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.35); }}
  .badge-mit {{ background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.3); }}
  .badge-nc {{ background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.3); }}
  .badge-cc {{ background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.25); }}
  .cell {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 82px;
    height: 36px;
    border-radius: 8px;
    font-size: 16px;
    font-weight: 750;
    font-variant-numeric: tabular-nums;
  }}
  .fpr-zero {{ background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }}
  .fpr-low {{ background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.32); }}
  .fpr-med {{ background: rgba(249, 115, 22, 0.22); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.4); }}
  .fpr-high {{ background: rgba(239, 68, 68, 0.26); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.5); }}
  .fpr-crit {{ background: rgba(220, 38, 38, 0.42); color: #fecaca; border: 1px solid rgba(248, 113, 113, 0.65); }}
  .num-col {{ text-align: center; }}
  .recall-col {{ text-align: right; }}
  .recall-val {{
    font-size: 17px;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: #e2e8f0;
  }}
  tr.hero .recall-val {{ color: #6ee7b7; }}
  .recall-sub {{ font-size: 11.5px; color: #94a3b8; margin-top: 2px; }}
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 24px;
    font-size: 12.5px;
    color: #8b9bb0;
    padding: 0 4px;
    white-space: nowrap;
  }}
  .footer strong {{ color: #cbd5e1; font-weight: 600; }}
  .footer .links {{
    font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    font-size: 12.5px;
    color: #7dd3fc;
    white-space: nowrap;
  }}
</style>
</head>
<body>
<div class="canvas">
  <div class="header">
    <div class="title-block">
      <h1>
        <span class="accent">{payload["failing_detectors"]} of {payload["total_detectors"]}</span>
        open AI image detectors fail on real non-AI traps
      </h1>
      <p>
        False-positive rate on {payload["non_ai_count"]} real non-AI images ({per_slice} per slice)
        &bull; lower is better &bull; reproducible {total_images}-image benchmark
      </p>
    </div>
    <div class="pill">
      <div class="big">raiw-source-classify {html.escape(payload["release_tag"])}</div>
      <div class="sub">
        {payload["raiw_weights_mb_rounded"]} MB &bull; CPU ONNX &bull; no PyTorch
        &bull; {payload["provider_count"]} providers + version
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
    <div class="links">
      github.com/wiltodelta/raiw-source-classify &bull;
      hf.co/spaces/wiltodelta/ai-image-detector-leaderboard
    </div>
  </div>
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
    raise RuntimeError("Headless Chrome/Chromium is required to render benchmark-card.png.")


def render_benchmark_card(
    output_path: Path = OUTPUT_PNG,
    metrics_path: Path = METRICS_PATH,
    leaderboard_path: Path = LEADERBOARD_PATH,
) -> dict[str, str]:
    """Render ``benchmark-card.png`` and stamp its ``tEXt`` freshness metadata."""
    payload = build_card_payload(metrics_path=metrics_path, leaderboard_path=leaderboard_path)
    digest = compute_card_digest(payload)
    html_text = render_html(payload)
    chrome = _find_chrome()

    with tempfile.TemporaryDirectory(prefix="raiw-bench-card-") as tmpdir:
        tmp = Path(tmpdir)
        html_file = tmp / "benchmark_card.html"
        raw_png = tmp / "raw.png"
        html_file.write_text(html_text, encoding="utf-8")

        subprocess.run(  # noqa: S603
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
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
        meta.add_text(PNG_META_TAG, payload["release_tag"])
        meta.add_text(PNG_META_ARTIFACT_SHA, payload["artifact_sha256"])
        meta.add_text(PNG_META_CARD_DIGEST, digest)

        with Image.open(raw_png) as img:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path, format="PNG", pnginfo=meta, optimize=True)

    return {
        PNG_META_TAG: payload["release_tag"],
        PNG_META_ARTIFACT_SHA: payload["artifact_sha256"],
        PNG_META_CARD_DIGEST: digest,
    }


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
