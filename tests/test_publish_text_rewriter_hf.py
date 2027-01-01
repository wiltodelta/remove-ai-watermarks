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
BENCH_DATASET_DIR = REPO_ROOT / "docs" / "ai-text-humanizer-bench-dataset"
LEADERBOARD_DIR = REPO_ROOT / "docs" / "ai-text-humanizer-leaderboard"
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
    assert f"AI Text Humanizer** (`{base_label}`" in root_readme
    assert "ai-text-humanizer-leaderboard" in root_readme

    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "3.91 GiB" not in workflow
    assert '"GGUF-README.md", "README.md", "wiltodelta/raiw-text-rewriter-12b-GGUF"' not in workflow
    assert f'base_repo = "{model_id}"' in workflow
    assert "wiltodelta/ai-text-humanizer-bench" in workflow
    assert "wiltodelta/ai-text-humanizer-leaderboard" in workflow
    assert "raiw-text-rewriter-12b-GGUF" not in model_card
    assert "raiw-text-rewriter-12b-GGUF" not in space_readme
    assert "wiltodelta/ai-text-humanizer-bench" in model_card
    assert "wiltodelta/ai-text-humanizer-leaderboard" in model_card
    assert "ollama run wiltodelta/ai-text-humanizer" in model_card
    assert "ollama run wiltodelta/ai-text-humanizer" in space_app
    assert "ollama run wiltodelta/ai-text-humanizer" in root_readme
    for card_4b in (
        HF_DIR / "4b" / "README.md",
        HF_DIR / "4b" / "quantized" / "GGUF-README.md",
        HF_DIR / "4b" / "quantized" / "MLX-README.md",
    ):
        text_4b = card_4b.read_text(encoding="utf-8")
        assert "wiltodelta/ai-text-humanizer-bench" in text_4b
        assert "wiltodelta/ai-text-humanizer-leaderboard" in text_4b
        assert "https://raiw.cc" in text_4b
        assert "https://github.com/wiltodelta/ai-text-humanizer" in text_4b
    for card_12b in (
        HF_DIR / "README.md",
        HF_DIR / "quantized" / "GGUF-README.md",
        HF_DIR / "quantized" / "MLX-README.md",
    ):
        text_12b = card_12b.read_text(encoding="utf-8")
        assert "https://raiw.cc" in text_12b
        assert "https://huggingface.co/spaces/wiltodelta/ai-text-humanizer" in text_12b
    assert "wiltodelta/raiw-text-rewriter-4b-GGUF" in space_readme
    assert "@spaces.GPU(duration=120)" in space_app
    assert 'delete_patterns=["style.css"]' in workflow
    for quantized_file in sorted(HF_DIR.rglob("quantized/*")):
        if quantized_file.is_file():
            rel = quantized_file.relative_to(REPO_ROOT).as_posix()
            assert f'"{rel}"' in workflow, f"{rel} missing from {WORKFLOW_PATH.name}"


def test_text_humanizer_benchmark_dataset_and_leaderboard_match_metrics() -> None:
    metrics = _load_metrics()
    model_id = str(metrics["model_id"])
    checkpoint_tag = str(metrics["checkpoint_tag"])
    h2h = metrics["evaluation_1shot_v11_h2h_28"]
    gz = metrics["evaluation_1shot_gptzero_v11_12_real_long"]
    api = metrics["evaluation_api_mode_18_doc"]

    jsonl_rows = [
        json.loads(line)
        for line in (BENCH_DATASET_DIR / "data" / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ds_row = next(r for r in jsonl_rows if r["checkpoint_tag"] == checkpoint_tag)
    assert ds_row["model_id"] == model_id
    assert ds_row["gptzero_human_count"] == gz["human_count"]
    assert ds_row["strict_human_nli_num_count"] == gz["human_and_both"]
    assert ds_row["non_en_nli_min"] == h2h["non_en_nli_min"]
    assert ds_row["en12_num_exact"] == h2h["en12_num_exact"]
    assert ds_row["api_num_exact_docs"] == api["num_exact_docs"]

    lb = json.loads((LEADERBOARD_DIR / "data" / "leaderboard.json").read_text(encoding="utf-8"))
    assert lb["flagship_model_id"] == model_id
    assert lb["flagship_checkpoint"] == checkpoint_tag
    assert len(lb["results"]) == len(jsonl_rows)
    by_tag = {r["checkpoint_tag"]: r for r in lb["results"]}
    for ds_item in jsonl_rows:
        lb_item = by_tag[ds_item["checkpoint_tag"]]
        assert lb_item["model_id"] == ds_item["model_id"]
        assert lb_item["gptzero_human_count"] == ds_item["gptzero_human_count"]
        assert lb_item["strict_pass_count"] == ds_item["strict_human_nli_num_count"]
        assert lb_item["non_en_nli_min"] == ds_item["non_en_nli_min"]
        assert lb_item["en12_num_exact"] == ds_item["en12_num_exact"]
        assert lb_item["api_fact_fail"] == ds_item["api_fact_fail_candidates"]

    lb_readme = (LEADERBOARD_DIR / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in lb_readme
    for line in lb_readme.splitlines():
        if line.startswith("short_description:"):
            desc = line.split(":", 1)[1].strip().strip('"')
            assert len(desc) <= 60, f"short_description too long ({len(desc)} > 60): {desc!r}"
            break
    else:
        raise AssertionError("Missing short_description in leaderboard Space README.md")
