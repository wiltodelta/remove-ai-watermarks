"""Drift guards for text-rewriter Hugging Face, Space, and GitHub release surfaces."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_text_rewriter_card as card_renderer  # noqa: E402

HF_DIR = REPO_ROOT / "docs" / "text-rewriter-hf"
SPACE_DIR = REPO_ROOT / "docs" / "text-rewriter-space"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "publish-text-rewriter-hf.yml"


def _load_metrics() -> dict[str, Any]:
    return json.loads((HF_DIR / "metrics.json").read_text(encoding="utf-8"))


def _base_model_label(base_model: str) -> str:
    """Convert ``google/gemma-4-12B-it`` into ``Gemma-4-12B``."""
    slug = base_model.split("/")[-1].removesuffix("-it")
    return slug[:1].upper() + slug[1:]


def test_humanizer_card_png_matches_metrics_json() -> None:
    errors = card_renderer.verify_humanizer_card()
    assert errors == [], "\n".join(errors)


def test_humanizer_card_detector_catches_stale_metrics(tmp_path: Path) -> None:
    metrics = _load_metrics()
    metrics["checkpoint_tag"] = "stale-checkpoint-v0"
    stale_metrics = tmp_path / "metrics.json"
    stale_metrics.write_text(json.dumps(metrics), encoding="utf-8")

    errors = card_renderer.verify_humanizer_card(
        png_path=HF_DIR / "humanizer-card.png",
        metrics_path=stale_metrics,
    )
    assert errors, "verify_humanizer_card() must fail when metrics.json changes"


def test_text_rewriter_surfaces_match_current_metrics() -> None:
    metrics = _load_metrics()
    model_id = str(metrics["model_id"])
    checkpoint_tag = str(metrics["checkpoint_tag"])
    base_label = _base_model_label(str(metrics["base_model"]))
    gguf_q4_gib = f"{float(metrics['quantized_sizes_gib']['gguf_q4_k_m']):.1f} GiB"

    model_card = (HF_DIR / "README.md").read_text(encoding="utf-8")
    assert model_id in model_card
    assert checkpoint_tag in model_card

    space_readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert model_id in space_readme
    assert checkpoint_tag in space_readme
    assert gguf_q4_gib in space_readme

    space_app = (SPACE_DIR / "app.py").read_text(encoding="utf-8")
    assert f'MODEL_ID = "{model_id}"' in space_app
    assert checkpoint_tag in space_app
    assert base_label in space_app
    assert gguf_q4_gib in space_app

    website_copy = json.loads((HF_DIR / "website-content.json").read_text(encoding="utf-8"))
    assert "legacy compact 4B" not in str(website_copy.get("requirements", ""))
    assert base_label in str(website_copy.get("intro", ""))

    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"AI Text Humanizer (`{base_label}`" in root_readme

    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "3.91 GiB" not in workflow
    assert '"GGUF-README.md", "README.md", "wiltodelta/raiw-text-rewriter-12b-GGUF"' not in workflow
    assert f'base_repo = "{model_id}"' in workflow
    assert "raiw-text-rewriter-12b-GGUF" not in model_card
    assert "raiw-text-rewriter-12b-GGUF" not in space_readme
