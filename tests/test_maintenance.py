"""The maintenance gate stays deterministic on commits and enforces fix-aware security on releases."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "maintain.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(os.name != "posix" or BASH is None, reason="The maintenance entry point requires Bash")


def _uv_audit_json(vulns: list[dict[str, object]]) -> str:
    return json.dumps(
        {
            "schema": {"version": "preview"},
            "summary": {"audited_packages": 10, "vulnerabilities": len(vulns), "adverse_statuses": 0},
            "vulnerabilities": vulns,
            "adverse_statuses": [],
        }
    )


@pytest.mark.parametrize(
    ("scanner_output", "scanner_status", "expect_nonzero"),
    [
        (_uv_audit_json([]), 0, False),
        (
            _uv_audit_json(
                [
                    {
                        "dependency": {"name": "pillow", "version": "13.0.0"},
                        "id": "GHSA-rr9w-vmjp-9cg9",
                        "fix_versions": [],
                    }
                ]
            ),
            1,
            False,
        ),
        (
            _uv_audit_json(
                [
                    {
                        "dependency": {"name": "pypdf", "version": "7.0.0"},
                        "id": "GHSA-vxwm-8m4v-3m2w",
                        "fix_versions": ["7.2.0"],
                    }
                ]
            ),
            1,
            True,
        ),
        ("Scanner failed before producing a verdict", 2, True),
    ],
)
def test_release_gate_enforces_fix_aware_security(tmp_path, scanner_output, scanner_status, expect_nonzero):
    commands = tmp_path / "commands.log"
    stub_home = tmp_path / "empty-home"
    stub_home.mkdir()
    uv_stub = tmp_path / "uv"
    uv_stub.write_text(
        "#!/bin/sh\n"
        'printf "uv %s\\n" "$*" >> "$GATE_TEST_COMMANDS"\n'
        'if [ "$1" = audit ]; then\n'
        '    printf "%s\\n" "$GATE_TEST_OUTPUT"\n'
        '    exit "$GATE_TEST_STATUS"\n'
        "fi\n"
    )
    uv_stub.chmod(0o755)

    assert BASH is not None
    result = subprocess.run(  # noqa: S603 -- fixed repository script, isolated command stubs
        [BASH, str(GATE), "--release"],
        cwd=tmp_path,
        env={
            **os.environ,
            "HOME": str(stub_home),
            "PATH": str(tmp_path) + os.pathsep + os.environ.get("PATH", ""),
            "GATE_TEST_COMMANDS": str(commands),
            "GATE_TEST_OUTPUT": scanner_output,
            "GATE_TEST_STATUS": str(scanner_status),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    calls = commands.read_text().splitlines()
    assert calls[0] == "uv sync --all-extras"
    assert "uv run python scripts/sync_c2pa_soft_bindings.py --check" in calls
    assert "uv audit --locked --output-format json" in calls
    if expect_nonzero:
        assert result.returncode != 0
    else:
        assert result.returncode == 0


def test_commit_gate_stays_fast_and_offline_friendly(tmp_path, monkeypatch):
    # Model a clean commit even when the outer release gate has changed the lockfile.
    monkeypatch.delenv("GATE_RELEASE", raising=False)
    stub_home = tmp_path / "empty-home"
    stub_home.mkdir()
    git_stub = tmp_path / "git"
    git_stub.write_text('#!/bin/sh\n[ "$1" = diff ] && [ "$2" = --quiet ]\n')
    git_stub.chmod(0o755)
    commands = tmp_path / "commands.log"
    uv_stub = tmp_path / "uv"
    uv_stub.write_text('#!/bin/sh\nprintf "uv %s\\n" "$*" >> "$GATE_TEST_COMMANDS"\n')
    uv_stub.chmod(0o755)

    assert BASH is not None
    result = subprocess.run(  # noqa: S603 -- fixed repository script, isolated command stubs
        [BASH, str(GATE)],
        cwd=tmp_path,
        env={
            **os.environ,
            "HOME": str(stub_home),
            "PATH": str(tmp_path) + os.pathsep + os.environ.get("PATH", ""),
            "GATE_TEST_COMMANDS": str(commands),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    calls = commands.read_text().splitlines()
    assert calls[0] == "uv sync --frozen --all-extras"
    assert not any("sync_c2pa_soft_bindings" in call for call in calls)
    assert not any(call.startswith("uv audit") for call in calls)


def test_ci_runs_fix_aware_security_scan_unweakened():
    workflow = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    job = workflow["jobs"]["security"]
    runs = "\n".join(step["run"] for step in job["steps"] if "run" in step)
    assert "uv" in runs
    assert "--output-format" in runs
    assert "fix_versions" in runs
    assert "--ignore" not in runs
    assert not job.get("continue-on-error")
    assert not any(step.get("continue-on-error") for step in job["steps"])
