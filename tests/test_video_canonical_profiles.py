"""Contract tests for canonical non-experimental Wan 2.1, Seedance, and video message surfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from click.testing import CliRunner

import remove_ai_watermarks as raiw
from remove_ai_watermarks import integration, mcp_server, video
from remove_ai_watermarks import video_wan as wan
from remove_ai_watermarks.cli import main
from remove_ai_watermarks.video_invisible import RegenerationMetrics

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _metrics() -> RegenerationMetrics:
    return RegenerationMetrics(frames=6, fps=12.0, width=64, height=48, psnr_db=32.0, temporal_residual_ratio=0.98)


def test_canonical_profile_constants_and_cli_help_hide_legacy_experimental_suffixes() -> None:
    assert video.VIDEO_INVISIBLE_PROFILES == ("auto", "synthid", "seedance", "wan21-synthid", "wan21-seedance")
    assert video._normalize_video_profile("seedance-experimental") == "seedance"
    assert video._normalize_video_profile("wan21-synthid-experimental") == "wan21-synthid"
    assert video._normalize_video_profile("wan21-seedance-experimental") == "wan21-seedance"

    runner = CliRunner()
    for subcmd in (["video", "invisible", "--help"], ["video", "all", "--help"], ["video", "batch", "--help"]):
        res = runner.invoke(main, subcmd)
        assert res.exit_code == 0, res.output
        assert "-experimental" not in res.output

    op = next(item for item in integration.operation_catalog() if item["id"] == "cli_video_invisible")
    prof_param = next(p for p in op["parameters"] if p["name"] == "profile")
    assert prof_param["schema"]["enum"] == ["auto", "synthid", "seedance", "wan21-synthid", "wan21-seedance"]


def test_auto_resolution_and_public_result_types_are_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert hasattr(raiw, "VideoWanResult")
    assert hasattr(raiw, "VideoSeedanceResult")
    assert raiw.VideoWanExperimentalResult is raiw.VideoWanResult
    assert raiw.VideoSeedanceExperimentalResult is raiw.VideoSeedanceResult

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

    monkeypatch.setattr(wan, "can_run_wan_on_source", lambda *_a, **_k: True)
    resolved_wan_veo = video._resolve_video_invisible_profile(
        "auto",
        src,
        device="cuda",
        quality="delivery",
        noise_std=video.DEFAULT_VIDEO_SYNTHID_NOISE_STD,
        long_side=video.DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
        fps=video.DEFAULT_VIDEO_SYNTHID_FPS,
        batch_size=4,
        seed=0,
        model=video.DEFAULT_VIDEO_SYNTHID_VAE,
        temporal_stabilize=True,
        detected_metadata={"issuer": "Google LLC"},
    )
    assert resolved_wan_veo == "wan21-synthid"

    resolved_wan_sd = video._resolve_video_invisible_profile(
        "auto",
        src,
        device="cuda",
        quality="delivery",
        noise_std=video.DEFAULT_VIDEO_SYNTHID_NOISE_STD,
        long_side=video.DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
        fps=video.DEFAULT_VIDEO_SYNTHID_FPS,
        batch_size=4,
        seed=0,
        model=video.DEFAULT_VIDEO_SYNTHID_VAE,
        temporal_stabilize=True,
        visible_mark="seedance",
    )
    assert resolved_wan_sd == "wan21-seedance"

    monkeypatch.setattr(wan, "can_run_wan_on_source", lambda *_a, **_k: False)
    resolved_cpu_sd = video._resolve_video_invisible_profile(
        "auto",
        src,
        device="cpu",
        quality="delivery",
        noise_std=video.DEFAULT_VIDEO_SYNTHID_NOISE_STD,
        long_side=video.DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
        fps=video.DEFAULT_VIDEO_SYNTHID_FPS,
        batch_size=4,
        seed=0,
        model=video.DEFAULT_VIDEO_SYNTHID_VAE,
        temporal_stabilize=True,
        visible_mark="seedance",
    )
    assert resolved_cpu_sd == "seedance"

    wan_res = raiw.VideoWanResult(
        source=src,
        output=tmp_path / "out.mp4",
        noise_std=0.38,
        metrics=_metrics(),
        remaining_metadata={},
    )
    assert wan_res.profile == "wan21-synthid"
    assert wan_res.experimental is False

    sd_res = raiw.VideoSeedanceResult(
        source=src,
        output=tmp_path / "out_sd.mp4",
        noise_std=0.0,
        metrics=_metrics(),
        remaining_metadata={},
    )
    assert sd_res.profile == "seedance"
    assert sd_res.experimental is False


def test_silent_legacy_aliases_still_work_in_cli_and_python_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "owned.mp4"
    src.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    out = tmp_path / "clean.mp4"

    seen_profiles: list[str] = []

    def _fake_inv(_s: Path, target: Path | None, **kwargs: object) -> video.VideoInvisibleResult:
        seen_profiles.append(str(kwargs["profile"]))
        dst = target or out
        dst.write_bytes(src.read_bytes())
        return raiw.VideoWanResult(
            source=_s,
            output=dst,
            noise_std=0.38,
            metrics=_metrics(),
            remaining_metadata={},
            profile="wan21-synthid",
        )

    monkeypatch.setattr(video, "remove_video_invisible", _fake_inv)
    res = CliRunner().invoke(
        main,
        ["video", "invisible", str(src), "-o", str(out), "--profile", "wan21-synthid-experimental"],
    )
    assert res.exit_code == 0, res.output
    assert seen_profiles == ["wan21-synthid"]
    assert "CUDA 3D Wan 2.1 SynthID profile" in res.output


def test_mcp_video_message_tools_are_non_experimental() -> None:
    for tool_name in ("video_message_identify", "video_message_remove"):
        tool = next(t for t in mcp_server.TOOLS if t["name"] == tool_name)
        assert "experimental" not in tool["description"].lower()
