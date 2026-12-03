"""Regression coverage for default SynthID audio cleaning on video SynthID paths."""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner

from remove_ai_watermarks import audio, video, video_audio, video_invisible
from remove_ai_watermarks import video_wan as wan
from remove_ai_watermarks.cli import main
from remove_ai_watermarks.video_invisible import RegenerationMetrics, VideoVaeRuntime


def _mp4_with_audio(tmp_path: Path, name: str = "veo.mp4") -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    source = tmp_path / name
    subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=12:duration=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    return source


def _stub_2d_vae_runtime() -> VideoVaeRuntime:
    torch = pytest.importorskip("torch")

    class _FakeDist:
        def __init__(self, t):
            self._t = t

        def mode(self):
            return self._t

    class _FakeVae:
        dtype = torch.float32
        config = SimpleNamespace(scaling_factor=0.18215)

        def enable_tiling(self) -> None:
            pass

        def disable_tiling(self) -> None:
            pass

        def encode(self, x):
            return SimpleNamespace(latent_dist=_FakeDist(x[:, :, ::8, ::8]))

        def decode(self, z):
            up = torch.nn.functional.interpolate(z, scale_factor=8, mode="bilinear", align_corners=False)
            return SimpleNamespace(sample=up[:, :3])

    return VideoVaeRuntime(
        model=video_invisible.DEFAULT_VIDEO_SYNTHID_VAE,
        requested_device="cpu",
        resolved_device="cpu",
        vae=_FakeVae(),
        scaling_factor=0.18215,
    )


def _stub_wan_runtime() -> wan.VideoWanRuntime:
    class _IdentityPipe:
        def __call__(self, **kwargs):
            stacked = np.stack([np.asarray(img, dtype=np.uint8) for img in kwargs["video"]], axis=0)
            return SimpleNamespace(frames=[stacked])

    return wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=_IdentityPipe(),
        prompt_embeds="CACHED",
    )


def _install_audio_spy(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    seen_vendors: list[str | None] = []
    monkeypatch.setattr(audio.audio_io, "is_available", lambda: True)
    monkeypatch.setattr(audio.audio_spectral, "is_available", lambda: True)
    monkeypatch.setattr(audio.audio_dac, "is_available", lambda: True)
    monkeypatch.setattr(video_audio, "preflight_video_audio_workload", lambda *_, **__: ())

    def _fake_all_streams(src: Path, dst: Path, **kwargs: object) -> video_audio.VideoAudioMultiStreamResult:
        vendor = kwargs.get("vendor")
        seen_vendors.append(str(vendor) if vendor is not None else None)
        if vendor == "google":
            shutil.copyfile(src, dst)
            return video_audio.VideoAudioMultiStreamResult(
                source=src,
                output=dst,
                streams=(),
                processed_ordinals=(0,),
                unchanged_streams=(0,),
                verified_removed=None,
                skipped=False,
                quality_passed=True,
            )
        return video_audio.VideoAudioMultiStreamResult(
            source=src,
            output=None,
            streams=(),
            processed_ordinals=(),
            unchanged_streams=(0, 1),
            verified_removed=None,
            skipped=True,
            quality_passed=None,
        )

    monkeypatch.setattr(video_audio, "remove_video_audio_all_streams", _fake_all_streams)
    return seen_vendors


def test_diffusion_extra_includes_scipy_for_audio_dac() -> None:
    repo = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    diffusion_deps = pyproject["project"]["optional-dependencies"]["diffusion"]
    assert any(dep.startswith("scipy") for dep in diffusion_deps)


def test_remove_video_all_invisible_needs_a_named_model_without_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _mp4_with_audio(tmp_path)
    rt = _stub_2d_vae_runtime()
    seen_vendors = _install_audio_spy(monkeypatch)
    monkeypatch.setattr(wan, "can_run_wan_on_source", lambda *_a, **_k: False)

    # 1. Default include_invisible=True with omitted include_audio_invisible and profile='auto'
    #    leaves the pixels and audio of a clip whose model nobody named unchanged.
    out_auto = tmp_path / "veo_all_default.mp4"
    res_auto = video.remove_video_all(
        source,
        out_auto,
        include_invisible=True,
        device="cpu",
        temporal_stabilize=False,
        _invisible_runtime=rt,
    )
    assert seen_vendors == []
    assert res_auto.invisible_removed is False
    assert res_auto.audio.stream_action == "copied_if_present"

    #    Naming the model runs both stages.
    res_named = video.remove_video_all(
        source,
        tmp_path / "veo_all_named.mp4",
        include_invisible=True,
        invisible_profile="synthid",
        device="cpu",
        temporal_stabilize=False,
        _invisible_runtime=rt,
    )
    assert seen_vendors == ["google"]
    assert res_named.audio.stream_action == "processed"
    assert res_named.audio_processed_streams == (0,)

    # 2. Explicit include_audio_invisible=True (boolean True) with synthid profile also routes vendor='google'.
    seen_vendors.clear()
    out_true = tmp_path / "veo_all_true.mp4"
    res_true = video.remove_video_all(
        source,
        out_true,
        include_invisible=True,
        invisible_profile="synthid",
        include_audio_invisible=True,
        device="cpu",
        temporal_stabilize=False,
        _invisible_runtime=rt,
    )
    assert seen_vendors == ["google"]
    assert res_true.audio.stream_action == "processed"

    # 3. Explicit include_audio_invisible=False opts out of audio processing.
    seen_vendors.clear()
    out_opt_out = tmp_path / "veo_all_no_audio.mp4"
    res_opt_out = video.remove_video_all(
        source,
        out_opt_out,
        include_invisible=True,
        invisible_profile="synthid",
        include_audio_invisible=False,
        device="cpu",
        temporal_stabilize=False,
        _invisible_runtime=rt,
    )
    assert seen_vendors == []
    assert res_opt_out.audio.stream_action == "copied_if_present"

    # 4. Seedance profile does not infer Google SynthID audio.
    seen_vendors.clear()
    out_seedance = tmp_path / "seedance_all_default.mp4"
    res_seedance = video.remove_video_all(
        source,
        out_seedance,
        include_invisible=True,
        invisible_profile="seedance",
        device="cpu",
        _invisible_runtime=rt,
    )
    assert seen_vendors == []
    assert res_seedance.audio.stream_action == "copied_if_present"


def test_remove_video_invisible_cleans_synthid_audio_by_default_and_respects_opt_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _mp4_with_audio(tmp_path)
    rt_vae = _stub_2d_vae_runtime()
    rt_wan = _stub_wan_runtime()
    seen_vendors = _install_audio_spy(monkeypatch)

    # 1. Standalone 2D SynthID cleans audio by default.
    out_2d = tmp_path / "inv_2d.mp4"
    res_2d = video.remove_video_invisible(
        source,
        out_2d,
        profile="synthid",
        device="cpu",
        temporal_stabilize=False,
        _runtime=rt_vae,
    )
    assert seen_vendors == ["google"]
    assert res_2d.audio.stream_action == "processed"
    assert res_2d.audio_processed_streams == (0,)

    # 2. Standalone 3D Wan SynthID cleans audio by default.
    seen_vendors.clear()
    out_wan = tmp_path / "inv_wan.mp4"
    res_wan = video.remove_video_invisible(
        source,
        out_wan,
        profile="wan21-synthid-experimental",
        device="cuda",
        _runtime=rt_wan,
    )
    assert seen_vendors == ["google"]
    assert res_wan.audio.stream_action == "processed"
    assert res_wan.audio_processed_streams == (0,)

    # 3. Seedance leaves clean non-Google audio copied unchanged.
    seen_vendors.clear()
    out_sd = tmp_path / "inv_seedance.mp4"
    res_sd = video.remove_video_invisible(
        source,
        out_sd,
        profile="seedance",
        device="cpu",
        _runtime=rt_vae,
    )
    assert seen_vendors == []
    assert res_sd.audio.stream_action == "copied_if_present"

    # 4. Explicit include_audio_invisible=False skips audio stage completely.
    seen_vendors.clear()
    out_skip = tmp_path / "inv_no_audio.mp4"
    res_skip = video.remove_video_invisible(
        source,
        out_skip,
        profile="synthid",
        include_audio_invisible=False,
        device="cpu",
        temporal_stabilize=False,
        _runtime=rt_vae,
    )
    assert seen_vendors == []
    assert res_skip.audio.stream_action == "copied_if_present"


def test_cli_video_invisible_and_video_all_forward_audio_cleaning_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _mp4_with_audio(tmp_path)
    runner = CliRunner()

    inv_calls: list[dict[str, object]] = []

    def _fake_inv(src: Path, dst: Path | None, **kwargs: object) -> video.VideoInvisibleResult:
        inv_calls.append(kwargs)
        target = dst or tmp_path / "inv_out.mp4"
        shutil.copyfile(src, target)
        return video.VideoInvisibleResult(
            source=src,
            output=target,
            noise_std=0.06,
            metrics=RegenerationMetrics(12, 12.0, 64, 48, 32.0, 1.0),
            remaining_metadata={},
            audio_status=video.VideoAudioStatus(
                stream_action="processed" if kwargs.get("include_audio_invisible", "auto") else "copied_if_present",
                watermark_status="unverified",
            ),
            audio_processed_streams=(0,) if kwargs.get("include_audio_invisible", "auto") else (),
        )

    monkeypatch.setattr(video, "remove_video_invisible", _fake_inv)

    res_cli_inv = runner.invoke(main, ["video", "invisible", str(source), "-o", str(tmp_path / "cli_inv.mp4")])
    assert res_cli_inv.exit_code == 0, res_cli_inv.output
    assert "processed audio stream(s) 0" in res_cli_inv.output

    res_cli_inv_off = runner.invoke(
        main,
        ["video", "invisible", str(source), "-o", str(tmp_path / "cli_inv_off.mp4"), "--no-audio-invisible"],
    )
    assert res_cli_inv_off.exit_code == 0, res_cli_inv_off.output
    assert inv_calls[-1].get("include_audio_invisible") is False
    assert "source audio copied unchanged" in res_cli_inv_off.output

    all_calls: list[dict[str, object]] = []

    def _fake_all(src: Path, dst: Path | None, **kwargs: object) -> video.VideoAllResult:
        all_calls.append(kwargs)
        target = dst or tmp_path / "all_out.mp4"
        shutil.copyfile(src, target)
        return video.VideoAllResult(
            source=src,
            output=target,
            visible_mark=None,
            total_frames=12,
            visible_detected_frames=0,
            visible_removed_frames=0,
            detected_metadata={},
            remaining_metadata={},
            invisible_removed=bool(kwargs.get("include_invisible")),
            audio_status=video.VideoAudioStatus(stream_action="processed", watermark_status="unverified"),
            audio_processed_streams=(0,),
        )

    monkeypatch.setattr(video, "remove_video_all", _fake_all)
    res_cli_all = runner.invoke(
        main,
        ["video", "all", str(source), "-o", str(tmp_path / "cli_all.mp4"), "--invisible"],
    )
    assert res_cli_all.exit_code == 0, res_cli_all.output
    assert all_calls[-1]["include_audio_invisible"] is None
    assert "processed audio stream(s) 0" in res_cli_all.output


def test_video_audio_preserves_nonzero_start_pts_aac_priming_elst(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    source = tmp_path / "offset_audio.mp4"
    subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=12:duration=1",
            "-itsoffset",
            "2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=32000:duration=1.2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    out = tmp_path / "offset_audio_clean.mp4"
    res = video_audio.remove_video_audio(source, out, stream=0, force=True, verify=False, method="spectral")
    assert res.output == out
    assert res.source_audio_start == res.output_audio_start
    assert res.quality_passed is True
