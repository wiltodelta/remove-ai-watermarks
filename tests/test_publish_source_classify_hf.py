"""Local staging checks for the source-classifier Hub publisher."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import publish_source_classify_hf as publish  # noqa: E402


def test_hub_ids_match_the_runtime_loader() -> None:
    # The workflow runs this script with --no-project, so it cannot import the package constants.
    from remove_ai_watermarks.source_classify import (
        CONFIG_FILE,
        GITHUB_WEIGHTS_REPO,
        GITHUB_WEIGHTS_TAG,
        MODEL_FILE,
        WEIGHTS_REPO,
    )

    assert publish.HUB_REPO == WEIGHTS_REPO
    assert publish.GITHUB_REPO == GITHUB_WEIGHTS_REPO
    assert publish.GITHUB_DEFAULT_RELEASE_TAG == GITHUB_WEIGHTS_TAG
    assert publish.CONFIG_FILE == CONFIG_FILE
    assert publish.MODEL_FILE == MODEL_FILE
    assert "multi-provider-source-v6.npz" not in publish.RETIRED_FILES
    assert "multi-provider-source-v7.npz" not in publish.RETIRED_FILES
    assert "multi-provider-source-v8.npz" not in publish.RETIRED_FILES
    assert "wiltodelta/raiw-photo-classify" in publish.RETIRED_HUB_REPOS


def test_stage_release_copies_public_artifacts_and_synthesizes_config(tmp_path: Path) -> None:
    from remove_ai_watermarks.source_classify import (
        ALL_PROVIDER_CLASSES,
        FEATURE_DIM_V4,
        MODEL_FILE,
        MODEL_SCHEMA,
        MODEL_SHA256,
    )

    source = tmp_path / "source"
    source.mkdir()
    (source / publish.MODEL_FILE).write_bytes(b"weights")
    destination = tmp_path / "stage"
    publish.stage_release(destination, source)
    assert sorted(path.name for path in destination.iterdir()) == sorted(publish.PUBLIC_FILES)

    config = json.loads((destination / publish.CONFIG_FILE).read_text(encoding="utf-8"))
    assert config["model_type"] == "raiw-source-classify"
    assert config["schema"] == MODEL_SCHEMA
    assert config["artifact_file"] == MODEL_FILE
    assert config["artifact_sha256"] == MODEL_SHA256
    assert config["feature_dimension"] == FEATURE_DIM_V4
    assert config["providers"] == list(ALL_PROVIDER_CLASSES)
    assert config["abstain_label"] == "unknown"


def test_stage_release_requires_the_model(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=re.escape(publish.MODEL_FILE)):
        publish.stage_release(tmp_path / "stage", tmp_path)


def test_card_matches_the_metrics_manifest() -> None:
    from remove_ai_watermarks.source_classify import GITHUB_WEIGHTS_TAG, MODEL_FILE, MODEL_SCHEMA, MODEL_SHA256

    metrics = json.loads((publish.CARD_DIR / "metrics.json").read_text(encoding="utf-8"))
    card = (publish.CARD_DIR / "README.md").read_text(encoding="utf-8")
    assert metrics["schema"] == MODEL_SCHEMA
    assert metrics["artifact_file"] == MODEL_FILE
    assert metrics["artifact_sha256"] == MODEL_SHA256
    assert metrics["github_release_tag"] == GITHUB_WEIGHTS_TAG
    assert MODEL_FILE in card
    assert metrics["artifact_sha256"] in card


def test_publish_uploads_allowlist_and_deletes_retired_hub_repos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import types

    import huggingface_hub

    created: list[tuple[str, str, bool, bool]] = []
    uploads: list[dict[str, object]] = []
    deleted: list[tuple[str, str, bool]] = []

    class FakeApi:
        def __init__(self, *, token: str) -> None:
            assert token == "tok"

        def create_repo(self, repo_id: str, *, repo_type: str, exist_ok: bool, private: bool) -> None:
            created.append((repo_id, repo_type, exist_ok, private))

        def upload_folder(self, **kwargs: object) -> object:
            uploads.append(kwargs)
            return types.SimpleNamespace(oid="abc123")

        def delete_repo(self, repo_id: str, *, repo_type: str, missing_ok: bool) -> None:
            deleted.append((repo_id, repo_type, missing_ok))

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)

    rev = publish.publish(tmp_path, token="tok", message="msg")
    assert rev == "abc123"
    expected_repos = [publish.HUB_REPO, *publish.HUB_ALIAS_REPOS]
    assert created == [(repo, "model", True, False) for repo in expected_repos]
    assert len(uploads) == len(expected_repos)
    assert [u["repo_id"] for u in uploads] == expected_repos
    assert all(u["allow_patterns"] == list(publish.PUBLIC_FILES) for u in uploads)
    assert ("wiltodelta/raiw-photo-classify", "model", True) in deleted


def test_stage_release_includes_standalone_scripts_and_colab_notebook() -> None:
    assert {"website-content.json", "infer.py", "benchmark.py", "demo.ipynb"} <= set(publish.TRACKED_CARD_FILES)
    assert all((publish.CARD_DIR / name).is_file() for name in publish.TRACKED_CARD_FILES)


def test_published_scripts_and_notebook_require_v8_compatible_package_floor() -> None:
    floor_re = re.compile(r"remove-ai-watermarks\[source-classify\]>=(\d+)\.(\d+)\.(\d+)")
    for rel_name in ("benchmark.py", "infer.py", "demo.ipynb"):
        content = (publish.CARD_DIR / rel_name).read_text(encoding="utf-8")
        match = floor_re.search(content)
        assert match is not None, f"Missing package floor in {rel_name}"
        ver = tuple(int(part) for part in match.groups())
        assert ver >= (0, 64, 0), f"{rel_name} floor {ver} predates v8 runtime (0.64.0)"


def test_publish_dry_run_performs_zero_hub_mutations_and_revision_out_records_oid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import huggingface_hub

    class ForbiddenApi:
        def __init__(self, **_kwargs: object) -> None:
            raise AssertionError("HfApi must not be instantiated during --dry-run")

    monkeypatch.setattr(huggingface_hub, "HfApi", ForbiddenApi)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    src_dir = tmp_path / "weights"
    src_dir.mkdir()
    (src_dir / publish.MODEL_FILE).write_bytes(b"weights")
    rev_file = tmp_path / "rev.txt"

    rc = publish.main(["--src", str(src_dir), "--revision-out", str(rev_file), "--dry-run"])
    assert rc == 0
    assert not rev_file.exists()


def test_stage_github_repo_strips_frontmatter_and_excludes_binary_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess

    import yaml

    gh_stage = tmp_path / "gh_stage"
    rc_stage_only = publish.main(["--stage-github-only", str(gh_stage), "--github-release-tag", "v8"])
    assert rc_stage_only == 0
    staged_rels = sorted(p.relative_to(gh_stage).as_posix() for p in gh_stage.rglob("*") if p.is_file())
    assert staged_rels == sorted(publish.GITHUB_TRACKED_FILES)
    assert publish.MODEL_FILE not in staged_rels

    readme = (gh_stage / "README.md").read_text(encoding="utf-8")
    assert not readme.startswith("---")
    assert readme.startswith("# RAIW multi-provider source-pipeline classifier")
    assert "(benchmark-card.png)" not in readme
    assert f"(https://raw.githubusercontent.com/{publish.GITHUB_REPO}/main/benchmark-card.png)" in readme
    for heading in publish.WEBSITE_SECTIONS:
        assert heading in readme

    config = json.loads((gh_stage / publish.CONFIG_FILE).read_text(encoding="utf-8"))
    assert config["github_repo"] == publish.GITHUB_REPO
    assert config["github_release_tag"] == "v8"
    assert "Apache License" in (gh_stage / "LICENSE").read_text(encoding="utf-8")
    assert "*.npz" in (gh_stage / ".gitignore").read_text(encoding="utf-8")

    sync_wf = yaml.safe_load((gh_stage / publish.GITHUB_WORKFLOW_REL).read_text(encoding="utf-8"))
    assert sync_wf["permissions"]["contents"] == "write"
    assert {"push", "schedule", "workflow_dispatch"} <= set(sync_wf[True])

    parent_wf = yaml.safe_load(
        (publish.REPO_ROOT / ".github/workflows/publish-source-classify-hf.yml").read_text(encoding="utf-8")
    )
    assert {"push", "workflow_dispatch"} <= set(parent_wf[True])
    assert "docs/source-classify-hf/**" in parent_wf[True]["push"]["paths"]

    # Dry-run with --target both must not spawn any external git/gh commands.
    def forbid_run(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("subprocess.run must not be called during --dry-run")

    monkeypatch.setattr(subprocess, "run", forbid_run)
    src_dir = tmp_path / "weights"
    src_dir.mkdir()
    weights_path = src_dir / publish.MODEL_FILE
    weights_path.write_bytes(b"unverified-weights")
    gh_rev_file = tmp_path / "gh_rev.txt"

    rc_both = publish.main(
        [
            "--src",
            str(src_dir),
            "--target",
            "both",
            "--github-revision-out",
            str(gh_rev_file),
            "--dry-run",
        ]
    )
    assert rc_both == 0
    assert not gh_rev_file.exists()

    # Non-dry-run publish_github must reject SHA-256 mismatch before calling any external CLI.
    with pytest.raises(SystemExit, match="SHA-256 hash mismatch"):
        publish.publish_github(gh_stage, weights_path, release_tag="v8", message="msg", dry_run=False)

    # SSH deploy-key mode must push over git@github.com without requiring local weights or calling `gh`.
    called_cmds: list[list[str]] = []

    def fake_ssh_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        called_cmds.append(list(cmd))
        assert cmd[0] == "git", f"SSH deploy-key mode must not invoke {cmd[0]}"
        env_arg = kwargs.get("env")
        assert isinstance(env_arg, dict)
        assert "GIT_SSH_COMMAND" in env_arg
        assert "synthetic-ed25519-key" not in " ".join(cmd)
        if cmd[:2] == ["git", "clone"]:
            assert cmd[-2] == f"git@github.com:{publish.GITHUB_REPO}.git"
            target_repo = Path(cmd[-1])
            (target_repo / ".git").mkdir(parents=True)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 0, "M  README.md\n", "")
        if cmd[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd, 0, "deadbeef1234567\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_ssh_run)
    returned_sha = publish.publish_github(
        gh_stage,
        None,
        release_tag="v8",
        message="sync",
        deploy_key="synthetic-ed25519-key",
        dry_run=False,
    )
    assert returned_sha == "deadbeef1234567"
    assert any(c[:2] == ["git", "push"] for c in called_cmds)

    # `--sync-github-checkout` must preserve `.git` while removing stale files/dirs.
    existing_checkout = tmp_path / "checkout_sync"
    (existing_checkout / ".git").mkdir(parents=True)
    (existing_checkout / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (existing_checkout / "stale_dir").mkdir()
    (existing_checkout / "stale_dir" / "old.txt").write_text("stale", encoding="utf-8")
    assert publish.main(["--sync-github-checkout", str(existing_checkout)]) == 0
    assert (existing_checkout / ".git" / "HEAD").is_file()
    assert not (existing_checkout / "stale_dir").exists()
    assert (existing_checkout / publish.GITHUB_WORKFLOW_REL).is_file()


def test_website_content_matches_personal_website_visitor_copy_contract(tmp_path: Path) -> None:
    publish.validate_website_contract(publish.CARD_DIR)
    bad_dir = tmp_path / "bad_card"
    bad_dir.mkdir()
    (bad_dir / "README.md").write_text((publish.CARD_DIR / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
    copy = json.loads((publish.CARD_DIR / "website-content.json").read_text(encoding="utf-8"))
    (bad_dir / "website-content.json").write_text(
        json.dumps({**copy, "intro": "Run `pip install remove-ai-watermarks`"}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match=r"website-content\.json"):
        publish.validate_website_contract(bad_dir)


def _load_module(name: str, path: Path) -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_standalone_infer_script_inspects_weights_and_classifies_images(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from PIL import Image

    sc_mod = _load_module("raiw_test_source_classify", Path(__file__).with_name("test_source_classify.py"))
    sc_mod.install_stub_ort_if_missing(monkeypatch)
    infer_mod = _load_module("raiw_hf_infer", publish.CARD_DIR / "infer.py")

    weights = sc_mod._write_synthetic_v7_npz(
        tmp_path / "synthetic_v7.npz",
        det_winner="openai",
        attr_winner="openai",
        det_score=-2.0,
        det_threshold=2.0,
        syn_threshold=0.5,
    )
    summary = infer_mod.inspect_weights(weights)
    assert summary["schema"] == "multi-provider-source-v7"
    assert summary["feature_dim"] == 512
    assert len(summary["providers"]) == 10
    assert summary["abstain_label"] == "unknown"
    assert summary["watermark_truth"] == "unknown"
    assert summary["synthetic_threshold"] == 0.5
    assert summary["vit_onnx_size_bytes"] > 64
    assert "openai" in summary["version_subfamilies"]

    sample_img = tmp_path / "gradient.png"
    y, x = np.ogrid[:320, :320]
    arr = np.stack(
        (
            (x * 3 + y * 5) % 256,
            np.broadcast_to((x * 7) % 256, (320, 320)),
            np.broadcast_to((y * 11) % 256, (320, 320)),
        ),
        axis=-1,
    ).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(sample_img)

    exit_inspect = infer_mod.main(["--inspect-weights", "--weights", str(weights), "--json"])
    assert exit_inspect == 0

    rows = infer_mod.classify_targets([sample_img], weights_path=weights)
    assert len(rows) == 1
    assert rows[0]["label"] == "unknown"
    assert rows[0]["reason"] == "abstained"
    assert rows[0]["synthetic_detected"] is True
    assert rows[0]["watermark_truth"] == "unknown"


def test_demo_notebook_is_valid_nbformat_and_compiles_cleanly() -> None:
    nb_path = publish.CARD_DIR / "demo.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 4

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3
    for idx, cell in enumerate(code_cells):
        assert cell.get("outputs") == []
        source_lines = [line for line in cell["source"] if not line.lstrip().startswith(("%", "!"))]
        compile("".join(source_lines), f"demo.ipynb#cell-{idx}", "exec")


def test_standalone_benchmark_script_summarizes_and_formats_metrics() -> None:
    bench_mod = _load_module("raiw_hf_benchmark", publish.CARD_DIR / "benchmark.py")
    samples = [
        bench_mod.SampleItem(
            sha256="a" * 64,
            category="ui_screenshot",
            expected_provider=None,
            container_format="PNG",
            width=1024,
            height=768,
            raw_bytes=b"",
            regime="non_ai",
        ),
        bench_mod.SampleItem(
            sha256="b" * 64,
            category="native_flux",
            expected_provider="flux",
            container_format="PNG",
            width=1024,
            height=1024,
            raw_bytes=b"",
            regime="native",
        ),
        bench_mod.SampleItem(
            sha256="c" * 64,
            category="ai_openai",
            expected_provider="openai",
            container_format="JPEG",
            width=1024,
            height=1024,
            raw_bytes=b"",
            regime="arena",
        ),
    ]
    preds = [
        {"pred_ai": False, "pred_provider": None},
        {"pred_ai": True, "pred_provider": "flux"},
        {"pred_ai": False, "pred_provider": None},
    ]
    summary = bench_mod._summarize_predictions(
        model_id="wiltodelta/raiw-source-classify",
        revision="deadbeef",
        runtime="NumPy + OpenCV (CPU)",
        weights_mb=15.52,
        license_id="apache-2.0",
        median_cpu_ms=500.0,
        samples=samples,
        preds=preds,
    )
    assert summary["non_ai_fpr_pct"] == 0.0
    assert summary["native_ai"]["recall_pct"] == 100.0
    assert summary["native_ai"]["provider_attribution_pct"] == 100.0
    assert summary["arena_ai"]["recall_pct"] == 0.0
    assert summary["ai_recall_pct"] == 50.0
    assert summary["precision_pct"] == 100.0
    assert summary["provider_attribution_pct"] == 50.0
    md = bench_mod.format_markdown_table([summary])
    assert "`wiltodelta/raiw-source-classify`" in md
    assert "0.0% (0/1)" in md
    assert "Native AI Recall (`1`)" in md
    assert "Arena AI Recall (`1`)" in md


_RELEASE_READS = {("gh", "release", "view")}


def _reject_writes(monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int) -> list[tuple[str, ...]]:
    import subprocess

    seen: list[tuple[str, ...]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        key = tuple(command[:3])
        seen.append(key)
        assert key in _RELEASE_READS, f"dry run executed a write: {key}"
        return subprocess.CompletedProcess(command, returncode, stdout, "")

    def no_download(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("dry run downloaded weights")

    monkeypatch.setattr(publish, "_run_checked", run)
    monkeypatch.setattr(publish, "_download_verified_weights_for_release", no_download)
    return seen


@pytest.mark.parametrize(
    ("stdout", "returncode", "planned"),
    [
        ("", 1, {"create"}),
        ('{"assets": [], "body": "old", "isPrerelease": true, "name": "old"}', 0, {"edit", "upload"}),
    ],
)
def test_ensure_release_dry_run_only_reads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stdout: str, returncode: int, planned: set[str]
) -> None:
    seen = _reject_writes(monkeypatch, stdout, returncode)
    with caplog.at_level("INFO"):
        assert publish.main(["--ensure-github-release", "--dry-run"]) == 0
    assert seen == [("gh", "release", "view")]
    logged = re.findall(r"dry-run: gh release (\w+)", caplog.text)
    assert set(logged) == planned


def test_sync_checkout_dry_run_changes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _reject_writes(monkeypatch, "", 1)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "mine.txt").write_text("keep", encoding="utf-8")
    missing = tmp_path / "absent"

    assert publish.main(["--sync-github-checkout", str(checkout), "--dry-run"]) == 0
    assert publish.main(["--sync-github-checkout", str(missing), "--dry-run"]) == 0

    assert [path.name for path in checkout.iterdir()] == ["mine.txt"]
    assert not missing.exists()


def test_single_purpose_modes_cannot_be_combined(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        publish.main(["--ensure-github-release", "--sync-github-checkout", str(tmp_path), "--dry-run"])
    assert exit_info.value.code == 2


@pytest.mark.parametrize(
    ("status", "changed", "success"),
    [
        (200, False, True),
        (200, True, False),
        (404, True, True),
        (503, False, False),
    ],
)
def test_pypi_version_guard(tmp_path: Path, status: int, changed: bool, success: bool) -> None:
    import os
    import shutil
    import subprocess

    import yaml

    bash = shutil.which("bash")
    if not bash or sys.platform == "win32":
        pytest.skip("The publishing workflow runs on Linux")
    publish.stage_github_repo(tmp_path)
    workflow = yaml.safe_load((tmp_path / publish.GITHUB_PYPI_WORKFLOW_REL).read_text())
    check = next(step["run"] for step in workflow["jobs"]["publish"]["steps"] if step.get("id") == "check")
    package = tmp_path / "raiw_source_classify"
    shutil.copytree(package, tmp_path / "wheel" / package.name)
    if changed:
        (package / "__init__.py").write_text("# changed")
    output = tmp_path / "output"
    stubs = f'curl() {{ echo {status}; }}\nuv() {{ cp -R wheel/raiw_source_classify "$target/"; }}\n'
    result = subprocess.run(  # noqa: S603 - local workflow with network commands stubbed
        [bash, "-c", stubs + check],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        env={**os.environ, "GITHUB_OUTPUT": str(output), "RUNNER_TEMP": str(tmp_path)},
    )
    assert (result.returncode == 0) == success, result.stderr
    if success:
        assert f"already_published={str(status == 200).lower()}" in output.read_text()


def test_staged_github_repo_runs_standalone_without_remove_ai_watermarks(tmp_path: Path) -> None:
    import subprocess
    import tomllib

    import yaml

    gh_stage = tmp_path / "gh_stage"
    publish.stage_github_repo(gh_stage, github_release_tag="v10")

    pyproject = tomllib.loads((gh_stage / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "raiw-source-classify"
    assert pyproject["project"]["license"] == "Apache-2.0"
    assert all("remove-ai-watermarks" not in dep for dep in pyproject["project"]["dependencies"])
    assert "raiw-source-classify" in pyproject["project"]["scripts"]
    assert "raiw-source-classify-server" in pyproject["project"]["scripts"]

    docker_wf = yaml.safe_load((gh_stage / ".github/workflows/docker.yml").read_text(encoding="utf-8"))
    assert docker_wf["permissions"]["packages"] == "write"
    assert "raiw-source-classify-server" in (gh_stage / "Dockerfile").read_text(encoding="utf-8")

    pypi_wf = yaml.safe_load((gh_stage / ".github/workflows/pypi.yml").read_text(encoding="utf-8"))
    assert pypi_wf["permissions"]["id-token"] == "write"
    assert any("uv publish" in str(step.get("run", "")) for step in pypi_wf["jobs"]["publish"]["steps"])

    replicate_wf = yaml.safe_load((gh_stage / ".github/workflows/replicate.yml").read_text(encoding="utf-8"))
    replicate_on = replicate_wf.get("on", replicate_wf.get(True))
    assert replicate_on["release"]["types"] == ["published"]
    assert any(
        "cog push r8.im/wiltodelta/ai-image-detector" in str(step.get("run", ""))
        for step in replicate_wf["jobs"]["cog-push"]["steps"]
    )

    # Every staged Python file inside raiw_source_classify must be free of remove_ai_watermarks imports.
    for py_file in (gh_stage / "raiw_source_classify").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(?:from|import)\s+remove_ai_watermarks\b", text, re.MULTILINE), str(py_file)

    # Verify standalone import, ModelHubMixin API, and HTTP server in a fresh interpreter with
    # remove_ai_watermarks explicitly blocked from import.
    probe = """
import io, json, sys, threading, urllib.request
from pathlib import Path
from PIL import Image

class _BlockRAIW:
    def find_spec(self, fullname, path, target=None):
        if fullname == "remove_ai_watermarks" or fullname.startswith("remove_ai_watermarks."):
            raise ImportError("remove_ai_watermarks is intentionally blocked in standalone mode")
        return None

sys.meta_path.insert(0, _BlockRAIW())
sys.path.insert(0, sys.argv[1])

import raiw_source_classify as rsc
from raiw_source_classify import SourceClassifier, server

assert hasattr(SourceClassifier, "from_pretrained")
assert rsc.MODEL_FILE.endswith(".npz")
assert len(rsc.ALL_PROVIDER_CLASSES) == 10

# Exercise the 512-d physics feature stack with remove_ai_watermarks blocked.
import numpy as np
from raiw_source_classify._internal.source_features_v4 import extract_v4_features
sample_img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8), mode="RGB")
feats = extract_v4_features(sample_img)
assert feats is not None and feats.shape == (rsc.FEATURE_DIM_V4,)

# Exercise the real byte decoder before stubbing inference. Tiny images need no model.
tiny = io.BytesIO()
Image.new("RGB", (1, 1)).save(tiny, format="PNG")
SourceClassifier().classify(tiny.getvalue(), return_heatmap=True)

# Compare the actual decoded pixels, including JPEG compression, without loading weights.
from unittest.mock import patch
def pixels(image, **kwargs):
    return image.size, image.mode, image.tobytes(), kwargs["return_heatmap"]

with patch.object(rsc, "classify_source", pixels):
    classifier = SourceClassifier()
    for fmt in ("PNG", "JPEG"):
        encoded = io.BytesIO()
        sample_img.save(encoded, format=fmt)
        with Image.open(io.BytesIO(encoded.getvalue())) as decoded:
            expected = classifier.classify(decoded, return_heatmap=True)
        assert classifier.classify(encoded.getvalue(), return_heatmap=True) == expected, fmt

# Stub classify_source on the server to test both raw, multipart, heatmap, batch, and CLI paths.
fake = rsc.SourceClassification(
    label="unknown",
    confidence=0.99,
    margins={},
    thresholds={},
    reason="abstained",
    version_subfamily=None,
    fine_subfamily=None,
    pooled_scores={},
    synthetic_detected=False,
    synthetic_probability=0.01,
)
fake_hm = rsc.SourceClassification(
    label="openai",
    confidence=0.95,
    margins={},
    thresholds={},
    reason="classified",
    version_subfamily="openai:gpt_image_1_5",
    fine_subfamily=None,
    pooled_scores={},
    synthetic_detected=True,
    synthetic_probability=0.98,
    patch_heatmap=[[0.9]],
    suspicious_regions=[{"x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5, "score": 0.9, "mean_score": 0.9}],
)
def _stub_classify(img, weights_path=None, return_heatmap=False):
    return fake_hm if return_heatmap else fake


rsc.source_classify.classify_source = _stub_classify
rsc.classify_source = rsc.source_classify.classify_source
rsc.resolve_weights_path = lambda weights_path=None: Path(sys.argv[1]) / "pyproject.toml"
SourceClassifier.classify = lambda self, img, *, return_heatmap=False: fake_hm if return_heatmap else fake

# Verify examples exist and compile cleanly.
for rel in ("examples/filter_hf_dataset.py", "examples/fiftyone_tagger.py"):
    ex_path = Path(sys.argv[1]) / rel
    assert ex_path.is_file(), f"missing {rel}"
    compile(ex_path.read_text(encoding="utf-8"), str(ex_path), "exec")

# Verify classify_batch and CLI scan --recursive --workers --out (.jsonl and .csv).
import tempfile
from raiw_source_classify import cli as rsc_cli

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    sub = td_path / "nested"
    sub.mkdir()
    img1 = td_path / "a.png"
    img2 = sub / "b.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img1)
    Image.new("RGB", (64, 64), (40, 50, 60)).save(img2)

    clf = SourceClassifier()
    batch = clf.classify_batch([img1, img2], max_workers=2, return_heatmap=True)
    assert len(batch) == 2
    assert all(r.patch_heatmap == [[0.9]] for r in batch)

    out_jsonl = td_path / "report.jsonl"
    rc = rsc_cli.main(["scan", str(td_path), "--recursive", "--workers", "2", "--heatmap", "--out", str(out_jsonl)])
    assert rc == 0
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert all("patch_heatmap" in row and "suspicious_regions" in row for row in lines)

    out_csv = td_path / "report.csv"
    rc_csv = rsc_cli.main(["scan", str(td_path), "--recursive", "--only-synthetic", "--heatmap", "--out", str(out_csv)])
    assert rc_csv == 0
    assert len(out_csv.read_text(encoding="utf-8").splitlines()) == 3

srv = server.create_server("127.0.0.1", 0)
port = srv.server_address[1]
thread = threading.Thread(target=srv.serve_forever, daemon=True)
thread.start()
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
        health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["watermark_truth"] == "unknown"

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 130, 140)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/classify",
        data=png_bytes,
        headers={"Content-Type": "image/png"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        raw_out = json.loads(resp.read().decode("utf-8"))
        assert raw_out["label"] == "unknown"
        assert raw_out["synthetic_detected"] is False
        assert "patch_heatmap" not in raw_out

    hm_req = urllib.request.Request(
        f"http://127.0.0.1:{port}/classify?heatmap=true",
        data=png_bytes,
        headers={"Content-Type": "image/png"},
        method="POST",
    )
    with urllib.request.urlopen(hm_req, timeout=5) as resp:
        hm_out = json.loads(resp.read().decode("utf-8"))
        assert hm_out["patch_heatmap"] == [[0.9]]
        assert len(hm_out["suspicious_regions"]) == 1

    boundary = "----raiwtestboundary"
    mp_body = (
        f"--{boundary}\\r\\n"
        'Content-Disposition: form-data; name="file"; filename="test.png"\\r\\n'
        "Content-Type: image/png\\r\\n\\r\\n"
    ).encode("utf-8") + png_bytes + f"\\r\\n--{boundary}--\\r\\n".encode("utf-8")
    mp_req = urllib.request.Request(
        f"http://127.0.0.1:{port}/classify",
        data=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(mp_req, timeout=5) as resp:
        mp_out = json.loads(resp.read().decode("utf-8"))
        assert mp_out["label"] == "unknown"
        assert mp_out["watermark_truth"] == "unknown"
finally:
    srv.shutdown()
    srv.server_close()
"""
    proc = subprocess.run(  # noqa: S603 - runs current python with constant test probe
        [sys.executable, "-B", "-c", probe, str(gh_stage)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"standalone probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_staged_hf_bundle_loads_with_transformers_pipeline_and_preserves_pixels(
    tmp_path: Path,
) -> None:
    import types

    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from PIL import Image

    src = tmp_path / "weights"
    src.mkdir()
    (src / publish.MODEL_FILE).write_bytes(b"weights")
    stage = tmp_path / "hf_stage"
    publish.stage_release(stage, src)

    config_json = json.loads((stage / publish.CONFIG_FILE).read_text(encoding="utf-8"))
    assert config_json["library_name"] == "transformers"
    assert config_json["runtime"] == "onnxruntime"
    assert set(config_json["auto_map"]) == {
        "AutoConfig",
        "AutoImageProcessor",
        "AutoModelForImageClassification",
    }
    assert config_json["id2label"] == {"0": "human", "1": "ai"}

    cfg = transformers.AutoConfig.from_pretrained(str(stage), trust_remote_code=True)
    assert cfg.model_type == "raiw-source-classify"
    assert cfg.artifact_file == publish.MODEL_FILE

    detector = transformers.pipeline(
        "image-classification",
        model=str(stage),
        trust_remote_code=True,
    )
    model = detector.model
    assert model.weights_path == stage / publish.MODEL_FILE

    seen: list[tuple[tuple[int, int], tuple[int, int, int], Path | None]] = []

    def fake_classify(image: Image.Image, *, weights_path: Path | None = None) -> object:
        px = image.getpixel((0, 0))
        seen.append((image.size, (int(px[0]), int(px[1]), int(px[2])), weights_path))
        return types.SimpleNamespace(
            label="openai",
            version_subfamily="openai:gpt_image_1_5",
            synthetic_detected=True,
            synthetic_probability=0.9125,
        )

    modeling_mod = sys.modules[model.__class__.__module__]
    orig_loader = modeling_mod._load_classify_fn
    modeling_mod._load_classify_fn = lambda: fake_classify
    try:
        img = Image.new("RGB", (73, 41), (12, 34, 56))
        preds = detector(img)
        by_label = {item["label"]: item["score"] for item in preds}
        assert by_label["ai"] == pytest.approx(0.9125, abs=1e-5)
        assert by_label["human"] == pytest.approx(0.0875, abs=1e-5)
        assert seen == [((73, 41), (12, 34, 56), stage / publish.MODEL_FILE)]

        full = model.classify_source(img)
        assert full.label == "openai"
        assert full.version_subfamily == "openai:gpt_image_1_5"
    finally:
        modeling_mod._load_classify_fn = orig_loader


def test_staged_github_repo_includes_valid_replicate_cog_files(tmp_path: Path) -> None:
    import ast

    import yaml

    gh_stage = tmp_path / "gh_stage"
    publish.stage_github_repo(gh_stage)

    cog_cfg = yaml.safe_load((gh_stage / "cog.yaml").read_text(encoding="utf-8"))
    assert cog_cfg["predict"] == "predict.py:Predictor"
    assert cog_cfg["build"]["gpu"] is False

    tree = ast.parse((gh_stage / "predict.py").read_text(encoding="utf-8"))
    predictor_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Predictor")
    methods = {node.name for node in predictor_cls.body if isinstance(node, ast.FunctionDef)}
    assert {"setup", "predict"} <= methods


def test_source_classify_release_surfaces_stay_aligned_with_standalone_version() -> None:
    import tomllib

    import yaml

    pyproject = tomllib.loads((publish.GITHUB_TEMPLATE_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(pyproject["project"]["version"])
    space_reqs = (publish.REPO_ROOT / "docs" / "source-classify-space" / "requirements.txt").read_text(encoding="utf-8")
    assert f"raiw-source-classify>={version}" in space_reqs

    init_src = (publish.GITHUB_TEMPLATE_DIR / "raiw_source_classify" / "__init__.py").read_text(encoding="utf-8")
    assert '_package_version("raiw-source-classify")' in init_src
    assert f'__version__ = "{version}"' in init_src

    fo_yml = (publish.GITHUB_TEMPLATE_DIR / "fiftyone_plugin" / "fiftyone.yml").read_text(encoding="utf-8")
    fo_meta = yaml.safe_load(fo_yml)
    assert str(fo_meta["version"]) == version
    assert "classify_ai_image_source" in fo_meta["operators"]

    action_meta = yaml.safe_load((publish.GITHUB_TEMPLATE_DIR / "action.yml").read_text(encoding="utf-8"))
    assert len(str(action_meta["description"])) < 125
    assert action_meta["runs"]["using"] == "composite"
    assert {"paths", "fail-on-ai", "json-output"} <= set(action_meta["inputs"])
    assert {"scanned-count", "ai-count"} <= set(action_meta["outputs"])

    lb_js = (publish.REPO_ROOT / "docs" / "ai-image-detector-leaderboard" / "app.js").read_text(encoding="utf-8")
    assert "buildBadgeMarkdown" in lb_js
    assert "copy-badge-btn" in lb_js

    bench_jsonl = (publish.REPO_ROOT / "docs" / "ai-image-detector-bench-dataset" / "data" / "slices.jsonl").read_text(
        encoding="utf-8"
    )
    bench_rows = [json.loads(line) for line in bench_jsonl.splitlines() if line.strip()]
    assert len(bench_rows) == 12
    assert sum(int(row["limit"]) for row in bench_rows) == 578
    bench_py = (publish.CARD_DIR / "benchmark.py").read_text(encoding="utf-8")
    for row in bench_rows:
        assert row["dataset_id"] in bench_py
        assert row["revision"] in bench_py
    card_md = (publish.CARD_DIR / "README.md").read_text(encoding="utf-8")
    assert "wiltodelta/ai-image-detector-false-positives-bench" in card_md

    for drift_path in (
        publish.CARD_DIR / "demo.ipynb",
        publish.REPO_ROOT / "docs" / "source-classify-space" / "README.md",
        publish.REPO_ROOT / "docs" / "source-classify-space" / "app.py",
    ):
        text = drift_path.read_text(encoding="utf-8")
        assert not re.search(r"multi-provider-source-v\d+", text), f"Hardcoded version tag in {drift_path}"
        assert not re.search(r"\b\d+\.\d+\s*MB\b", text), f"Hardcoded exact MB size in {drift_path}"

    for wf_name in ("pypi.yml", "replicate.yml"):
        raw = (publish.GITHUB_TEMPLATE_DIR / wf_name).read_text(encoding="utf-8")
        wf = yaml.safe_load(raw)
        assert isinstance(wf, dict)
        triggers = wf.get("on", wf.get(True))
        assert isinstance(triggers, dict), f"{wf_name} must declare workflow triggers"
        assert "push" in triggers, f"{wf_name} must trigger on push to main"
        assert "main" in triggers["push"]["branches"]
        if wf_name == "pypi.yml":
            assert "pypi.org/pypi/raiw-source-classify/" in raw


def test_benchmark_card_png_matches_metrics_and_leaderboard(tmp_path: Path) -> None:
    from PIL import Image

    import scripts.render_source_classify_benchmark_card as card

    assert card.verify_benchmark_card() == []

    stale_png = tmp_path / "stale-card.png"
    Image.new("RGB", (16, 16), (0, 0, 0)).save(stale_png, format="PNG")
    errors = card.verify_benchmark_card(png_path=stale_png)
    assert any(card.PNG_META_TAG in err for err in errors)
    assert any(card.PNG_META_CARD_DIGEST in err for err in errors)
