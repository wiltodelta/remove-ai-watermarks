"""Unit coverage for experimental CUDA 3D Wan 2.1 video diffusion profiles."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

import remove_ai_watermarks as raiw
from remove_ai_watermarks import video
from remove_ai_watermarks import video_wan as wan
from remove_ai_watermarks.video_encoding import VideoEncodeProfile, probe_video_timestamps
from remove_ai_watermarks.video_invisible import RegenerationMetrics

if TYPE_CHECKING:
    from pathlib import Path


def _metrics() -> RegenerationMetrics:
    return RegenerationMetrics(frames=6, fps=12.0, width=70, height=50, psnr_db=31.0, temporal_residual_ratio=0.98)


def _source_mp4(
    tmp_path: Path,
    *,
    width: int = 70,
    height: int = 50,
    frames: int = 6,
    suffix: str = ".mp4",
    audio_codec: str = "aac",
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    source = tmp_path / f"source{suffix}"
    duration = frames / 12.0
    subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate=12:duration={duration:.3f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=32000:duration={duration:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            audio_codec,
            str(source),
        ],
        check=True,
    )
    return source


def test_cuda_device_guard_rejects_non_cuda_and_missing_gpu(monkeypatch):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="device='auto', 'cuda', or 'mps'"):
        wan.resolve_wan_device("cpu")
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    assert wan.resolve_wan_device("mps") == "mps"
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS is unavailable"):
        wan.resolve_wan_device("mps")
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA GPU"):
        wan.resolve_wan_device("auto")


def test_pad_and_run_wan_enforces_16px_spatial_and_4k_plus_1_temporal_grid(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(wan, "anchor_low_freq_color", lambda _src, cand: cand)
    calls = []

    class FakePipe:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            video_frames = kwargs["video"]
            # Must satisfy 16-px spatial multiples and (T - 1) % 4 == 0
            assert kwargs["height"] % 16 == 0
            assert kwargs["width"] % 16 == 0
            assert (len(video_frames) - 1) % 4 == 0
            stacked = np.stack([np.asarray(img, dtype=np.float32) / 255.0 for img in video_frames], axis=0)
            return SimpleNamespace(frames=[stacked])

    runtime = wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=FakePipe(),
    )
    # 6 frames (not 4k+1 -> pads to 9), 50x70 BGR (pads to 64x80)
    rng = np.random.default_rng(11)
    frames_bgr = [rng.integers(10, 240, size=(50, 70, 3), dtype=np.uint8) for _ in range(6)]
    out_bgr = wan._pad_and_run_wan(frames_bgr, runtime, strength=0.12, seed=42)

    assert len(calls) == 1
    assert calls[0]["height"] == 64
    assert calls[0]["width"] == 80
    assert len(calls[0]["video"]) == 9
    assert calls[0]["strength"] == pytest.approx(0.12)
    assert out_bgr.shape == (6, 50, 70, 3)
    np.testing.assert_array_equal(out_bgr, np.stack(frames_bgr, axis=0))


@pytest.mark.parametrize("profile", ["wan21-synthid-experimental", "wan21-seedance-experimental"])
@pytest.mark.parametrize("quality", ["delivery", "master"])
def test_complete_wan_pipeline_preserves_timestamps_audio_and_geometry(tmp_path, monkeypatch, profile, quality):
    pytest.importorskip("torch")
    source = _source_mp4(tmp_path, width=70, height=50, frames=6)
    timestamps = probe_video_timestamps(source)
    assert len(timestamps) == 6

    class IdentityPipe:
        def __call__(self, **kwargs):
            stacked = np.stack([np.asarray(img, dtype=np.uint8) for img in kwargs["video"]], axis=0)
            return SimpleNamespace(frames=[stacked])

    runtime = wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=IdentityPipe(),
    )
    monkeypatch.setattr(wan, "load_video_wan_runtime", lambda **_: pytest.fail("Injected runtime must be reused"))
    output = tmp_path / f"out_{profile}_{quality}.mp4"
    result = raiw.remove_video_invisible(
        source,
        output,
        profile=profile,  # type: ignore[arg-type]
        quality=quality,  # type: ignore[arg-type]
        seed=7,
        device="cuda",
        _runtime=runtime,
    )
    assert isinstance(result, raiw.VideoWanExperimentalResult)
    assert result.profile == profile
    assert result.experimental is True
    assert result.quality == quality
    assert result.noise_std == pytest.approx(
        wan.WAN21_SYNTHID_STRENGTH if profile == "wan21-synthid-experimental" else wan.WAN21_SEEDANCE_STRENGTH
    )
    assert probe_video_timestamps(output) == timestamps
    assert (result.width, result.height) == (70, 50)
    assert result.total_frames == 6
    assert result.remaining_metadata == {}
    assert not list(tmp_path.glob("wan21-experimental-*"))


def test_validation_rejects_hdr_odd_dims_wrong_runtime_and_2d_vae_flags(tmp_path, monkeypatch):
    source = tmp_path / "owned.mp4"
    source.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    output = tmp_path / "out.mp4"

    with pytest.raises(ValueError, match="2D VAE SynthID tuning options"):
        video.remove_video_all(
            source,
            output,
            include_invisible=True,
            invisible_profile="wan21-synthid-experimental",
            long_side=768,
        )
    other = tmp_path / "owned.wmv"
    other.write_bytes(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11")
    with pytest.raises(ValueError, match=r"Unsupported video format"):
        raiw.remove_video_wan_experimental(other)

    bad_runtime = wan.VideoWanRuntime(
        model="other/model",
        revision="deadbeef",
        resolved_device="cpu",
        pipe=None,
    )
    with pytest.raises(ValueError, match="pinned model and revision"):
        wan.regenerate_wan_experimental(source, output, runtime=bad_runtime)

    monkeypatch.setattr(wan, "probe_video_encode_profile", lambda _: VideoEncodeProfile(component_depth=10))
    with pytest.raises(ValueError, match="SDR 8-bit"):
        wan.regenerate_wan_experimental(source, output)


@pytest.mark.parametrize("profile", ["wan21-synthid-experimental", "wan21-seedance-experimental"])
def test_cli_routes_wan21_profiles_and_prints_experimental_label(tmp_path, monkeypatch, profile):
    from click.testing import CliRunner

    from remove_ai_watermarks.cli import main

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    output = tmp_path / "clean.mp4"
    calls = []

    def fake_invisible(*args, **kwargs):
        calls.append(kwargs)
        return raiw.VideoWanExperimentalResult(
            source=source,
            output=output,
            noise_std=0.38,
            metrics=_metrics(),
            remaining_metadata={},
            quality=kwargs["quality"],
            profile=profile,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(video, "remove_video_invisible", fake_invisible)
    res = CliRunner().invoke(
        main,
        [
            "video",
            "invisible",
            str(source),
            "-o",
            str(output),
            "--profile",
            profile,
            "--quality",
            "master",
            "--seed",
            "9",
        ],
    )
    assert res.exit_code == 0, res.output
    assert calls[0]["profile"] == profile.removesuffix("-experimental")
    assert calls[0]["quality"] == "master"
    assert calls[0]["seed"] == 9
    expected_label = (
        "3D Wan 2.1 SynthID profile" if profile == "wan21-synthid-experimental" else "3D Wan 2.1 Seedance profile"
    )
    assert expected_label in res.output
    assert "calibrated SynthID" not in res.output


def test_wan_batch_reuses_wan_runtime_across_supported_containers(tmp_path, monkeypatch):
    directory = tmp_path / "clips"
    directory.mkdir()
    payload = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    for name in ("a.mp4", "b.mov", "c.m4v"):
        (directory / name).write_bytes(payload)
    (directory / "d.webm").write_bytes(b"\x1a\x45\xdf\xa3\x87\x42\x82\x84webm")

    runtime = wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cuda",
        pipe="sentinel",
    )
    loaded, used = [], []

    monkeypatch.setattr(wan, "load_video_wan_runtime", lambda **kw: (loaded.append(kw), runtime)[1])
    monkeypatch.setattr(
        video,
        "remove_video_visible",
        lambda src, dst, **kw: video.VideoVisibleResult(src, None, None, 6, 0, 0, {}),
    )

    def fake_regen(src, dst, **kw):
        used.append(kw)
        dst.write_bytes(payload)
        return _metrics()

    monkeypatch.setattr(wan, "regenerate_wan_experimental", fake_regen)
    batch_res = video.remove_video_batch(
        directory,
        include_invisible=True,
        invisible_profile="wan21-seedance-experimental",
        invisible_quality="master",
        seed=5,
        device="cuda",
    )
    assert batch_res.processed == 4
    assert batch_res.failed == 0
    assert loaded == [{"device": "cuda"}]
    assert (
        used
        == [
            {
                "profile": "wan21-seedance",
                "device": "cuda",
                "quality": "master",
                "seed": 5,
                "chunk_frames": 193,
                "overlap_frames": 17,
                "runtime": runtime,
            }
        ]
        * 4
    )


def test_pad_and_run_wan_sliding_windows_crossfade_long_clips_smoothly(monkeypatch):
    calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(wan, "anchor_low_freq_color", lambda _src, cand: cand)

    class WindowPipe:
        def __call__(self, **kwargs):
            n_frames = len(kwargs["video"])
            assert (n_frames - 1) % 4 == 0
            val = 100.0 if not calls else 200.0
            calls.append((n_frames, kwargs["height"], kwargs["width"]))
            h, w = kwargs["height"], kwargs["width"]
            out = np.full((1, n_frames, h, w, 3), val / 255.0, dtype=np.float32)
            return SimpleNamespace(frames=out)

    runtime = wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=WindowPipe(),
    )
    frames = [np.zeros((30, 46, 3), dtype=np.uint8) for _ in range(30)]
    out = wan._pad_and_run_wan(
        frames,
        runtime,
        strength=0.38,
        seed=4,
        chunk_frames=21,
        overlap_frames=5,
    )
    assert out.shape == (30, 30, 46, 3)
    assert calls == [(21, 32, 48), (17, 32, 48)]  # second window has 14 frames -> padded to 17 (4*4+1)
    assert np.all(out[:16] == 100)
    overlap_vals = out[16:21, 0, 0, 0].astype(int)
    assert np.all((overlap_vals > 100) & (overlap_vals < 200))
    assert np.all(np.diff(overlap_vals) > 0)
    assert np.all(out[21:] == 200)

    with pytest.raises(ValueError, match="4k\\+1"):
        wan._pad_and_run_wan(frames, runtime, strength=0.38, seed=0, chunk_frames=20, overlap_frames=4)
    with pytest.raises(ValueError, match="overlap_frames"):
        wan._pad_and_run_wan(frames, runtime, strength=0.38, seed=0, chunk_frames=21, overlap_frames=21)


def test_auto_video_profile_routes_bytedance_and_google_across_cuda_and_cpu(tmp_path, monkeypatch):
    source = _source_mp4(tmp_path, width=64, height=48, frames=6)

    # 1. On CPU (no CUDA and no MPS): ByteDance -> seedance; Google -> synthid
    monkeypatch.setattr(wan, "is_available", lambda: True)
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    defaults = {
        "device": "auto",
        "quality": "delivery",
        "noise_std": video.DEFAULT_VIDEO_SYNTHID_NOISE_STD,
        "long_side": video.DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
        "fps": video.DEFAULT_VIDEO_SYNTHID_FPS,
        "batch_size": 4,
        "seed": 0,
        "model": video.DEFAULT_VIDEO_SYNTHID_VAE,
        "temporal_stabilize": True,
    }
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            **defaults,
            detected_metadata={"issuer": "ByteDance", "ai_tool": "Dreamina"},
        )
        == "seedance"
    )
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            **defaults,
            detected_metadata={"issuer": "Google LLC", "synthid_watermark": "present"},
        )
        == "synthid"
    )

    # 2. On Apple Silicon MPS with >= 16 GiB RAM: routes to wan21-*; < 16 GiB falls back to 2D
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(wan, "_system_ram_below", lambda _limit: False)
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            **defaults,
            detected_metadata={"issuer": "ByteDance", "ai_tool": "Dreamina"},
        )
        == "wan21-seedance"
    )
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            **defaults,
            detected_metadata={"issuer": "Google LLC", "synthid_watermark": "present"},
        )
        == "wan21-synthid"
    )
    monkeypatch.setattr(wan, "_system_ram_below", lambda _limit: True)
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            **defaults,
            detected_metadata={"issuer": "Google LLC", "synthid_watermark": "present"},
        )
        == "synthid"
    )
    monkeypatch.setattr(wan, "_system_ram_below", lambda _limit: False)

    # 3. On CUDA: ByteDance -> wan21-seedance; Google -> wan21-synthid
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=0: SimpleNamespace(total_memory=24 * 1024**3, major=8),
    )
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            **defaults,
            detected_metadata={"issuer": "BytePlus (ByteDance)"},
        )
        == "wan21-seedance"
    )
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            **defaults,
            detected_metadata={"issuer": "Google LLC"},
        )
        == "wan21-synthid"
    )


def test_wan_preflight_budget_bf16_guard_and_strength_field(tmp_path, monkeypatch):
    import torch

    source = _source_mp4(tmp_path, width=64, height=48, frames=6)
    output = tmp_path / "out.mp4"

    # 1. Native NVIDIA BF16 capability check (rejects emulation-only and ROCm HIP)
    monkeypatch.setattr(wan, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=0: SimpleNamespace(total_memory=24 * 1024**3, major=8),
    )
    seen_emulation_args = []

    def fake_bf16(*, including_emulation=True):
        seen_emulation_args.append(including_emulation)
        return bool(including_emulation)  # True with emulation, False for native hardware!

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake_bf16)
    with pytest.raises(RuntimeError, match="BF16"):
        wan.resolve_wan_device("auto")
    assert seen_emulation_args == [False]
    assert wan.can_run_wan_on_source(source, device="auto") is False

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    monkeypatch.setattr(torch.version, "hip", "6.1.0", raising=False)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        wan.resolve_wan_device("auto")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)

    # 2. High-res (8K) and 1080p clips are accepted (1080p-guided restoration removes artificial >4K/duration caps)
    monkeypatch.setattr(
        wan,
        "validate_experimental_mp4_source",
        lambda *_a, **_k: (7680, 4320, 24.0, tuple(range(10000))),
    )
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=True) is True
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=False) is True

    monkeypatch.setattr(
        wan,
        "validate_experimental_mp4_source",
        lambda *_a, **_k: (1920, 1080, 24.0, tuple(range(10))),
    )
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=True) is True
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=False) is True

    # 8 GiB VRAM satisfies auto floor, while < 8 GiB skips Wan under auto
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=0: SimpleNamespace(total_memory=8 * 1024**3, major=8),
    )
    monkeypatch.setattr(
        wan,
        "validate_experimental_mp4_source",
        lambda *_a, **_k: (1280, 720, 24.0, tuple(range(10))),
    )
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=True) is True
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=0: SimpleNamespace(total_memory=6 * 1024**3, major=8),
    )
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=True) is False

    # Apple Silicon MPS works for both explicit wan21-* and --profile auto when host RAM >= 16 GiB.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(wan, "_system_ram_below", lambda _limit: False)
    assert wan.resolve_wan_device("auto") == "mps"
    assert wan.can_run_wan_on_source(source, device="mps", for_auto=False) is True
    assert wan.can_run_wan_on_source(source, device="mps", for_auto=True) is True
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=True) is True
    monkeypatch.setattr(wan, "_system_ram_below", lambda _limit: True)
    assert wan.can_run_wan_on_source(source, device="mps", for_auto=False) is True
    assert wan.can_run_wan_on_source(source, device="mps", for_auto=True) is False
    assert wan.can_run_wan_on_source(source, device="auto", for_auto=True) is False
    monkeypatch.setattr(wan, "_system_ram_below", lambda _limit: False)
    assert wan._effective_window_schedule(193, 17, width=1920, height=1080, resolved_device="cuda") == (81, 17)
    assert wan._effective_window_schedule(193, 17, width=1280, height=720, resolved_device="mps") == (17, 5)
    assert wan._effective_window_schedule(193, 17, width=1280, height=720, resolved_device="cuda") == (193, 17)

    # Unknown component_depth=None must be rejected by validate_experimental_mp4_source
    from remove_ai_watermarks import video_seedance

    with pytest.raises(ValueError, match="SDR 8-bit"):
        video_seedance.validate_experimental_mp4_source(
            source,
            label="Experimental Wan 2.1 processing",
            encode_profile=VideoEncodeProfile(component_depth=None),
        )

    # 3. VideoWanExperimentalResult exposes explicit strength alongside compatibility noise_std
    res = raiw.VideoWanExperimentalResult(
        source=source,
        output=output,
        noise_std=0.12,
        metrics=_metrics(),
        remaining_metadata={},
        quality="delivery",
        profile="wan21-seedance-experimental",
    )
    assert res.strength == pytest.approx(0.12)
    assert res.noise_std == pytest.approx(0.12)


@pytest.mark.parametrize("frame_count", [192, 193, 194, 370])
def test_stream_wan_windows_matches_batch_math_and_bounds_live_frames(frame_count):
    pytest.importorskip("torch")
    live_frames = 0
    peak_live_frames = 0

    class DeterministicPipe:
        def __call__(self, **kwargs):
            # Uses cached prompt_embeds when supplied on runtime
            assert "prompt_embeds" in kwargs
            assert kwargs["prompt_embeds"] == "CACHED_EMBEDS"
            assert kwargs.get("prompt") is None
            n_frames = len(kwargs["video"])
            h, w = kwargs["height"], kwargs["width"]
            arr = np.stack([np.asarray(img, dtype=np.float32) / 255.0 for img in kwargs["video"]], axis=0)
            # Deterministic position-dependent perturbation so window overlap math is exercised nontrivial
            offset = ((np.arange(n_frames, dtype=np.float32) % 7) / 255.0)[:, None, None, None]
            return SimpleNamespace(frames=[np.clip(arr + offset, 0.0, 1.0).reshape(n_frames, h, w, 3)])

    runtime = wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=DeterministicPipe(),
        prompt_embeds="CACHED_EMBEDS",
    )
    rng = np.random.default_rng(frame_count)
    raw = [rng.integers(5, 240, size=(16, 32, 3), dtype=np.uint8) for _ in range(frame_count)]

    # Reference batch evaluation across 193/17 schedule
    orig_t = len(raw)
    orig_h, orig_w = raw[0].shape[:2]
    if orig_t <= 193:
        expected = wan._run_wan_window(raw, runtime, strength=0.38, seed=11, orig_h=orig_h, orig_w=orig_w)
    else:
        expected = np.empty((orig_t, orig_h, orig_w, 3), dtype=np.uint8)
        fade_in = (0.5 - 0.5 * np.cos(np.pi * np.arange(1, 18, dtype=np.float32) / 18.0))[:, None, None, None]
        fade_out = 1.0 - fade_in
        prev_end = 0
        w_idx = 0
        while prev_end < orig_t:
            start = 0 if w_idx == 0 else prev_end - 17
            end = min(orig_t, start + 193)
            curr = wan._run_wan_window(
                raw[start:end], runtime, strength=0.38, seed=11 + w_idx, orig_h=orig_h, orig_w=orig_w
            )
            if w_idx == 0:
                expected[:end] = curr
            else:
                blended = (
                    expected[start:prev_end].astype(np.float32) * fade_out + curr[:17].astype(np.float32) * fade_in
                )
                expected[start:prev_end] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
                expected[prev_end:end] = curr[17:]
            prev_end = end
            w_idx += 1

    def tracked_source():
        nonlocal live_frames, peak_live_frames
        for frame in raw:
            live_frames += 1
            peak_live_frames = max(peak_live_frames, live_frames)
            yield frame

    streamed = []
    for out_frame in wan._stream_wan_windows(
        tracked_source(),
        runtime,
        strength=0.38,
        seed=11,
        chunk_frames=193,
        overlap_frames=17,
    ):
        streamed.append(out_frame)
        live_frames -= 1

    got = np.stack(streamed, axis=0)
    np.testing.assert_array_equal(got, expected)
    assert peak_live_frames <= 193 + 18


@pytest.mark.parametrize(
    ("suffix", "audio_codec"),
    [
        (".mov", "pcm_s16le"),
        (".m4v", "aac"),
    ],
)
def test_wan_supports_mov_pcm_and_m4v_aac_containers_end_to_end(tmp_path, monkeypatch, suffix, audio_codec):
    pytest.importorskip("torch")
    source = _source_mp4(tmp_path, width=64, height=48, frames=5, suffix=suffix, audio_codec=audio_codec)

    class IdentityPipe:
        def __call__(self, **kwargs):
            imgs = kwargs["video"]
            stacked = np.stack([np.asarray(img, dtype=np.float32) / 255.0 for img in imgs], axis=0)
            return SimpleNamespace(frames=[stacked])

    runtime = wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=IdentityPipe(),
        prompt_embeds="CACHED",
    )

    assert wan.can_run_wan_on_source(source, device="auto", runtime=runtime, for_auto=True) is True
    assert (
        video._resolve_video_invisible_profile(
            "auto",
            source,
            device="auto",
            quality="delivery",
            noise_std=video.DEFAULT_VIDEO_SYNTHID_NOISE_STD,
            long_side=video.DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
            fps=video.DEFAULT_VIDEO_SYNTHID_FPS,
            batch_size=4,
            seed=0,
            model=video.DEFAULT_VIDEO_SYNTHID_VAE,
            temporal_stabilize=True,
            detected_metadata={"issuer": "Google LLC"},
            runtime=runtime,
        )
        == "wan21-synthid"
    )

    out_direct = tmp_path / f"direct_out{suffix}"
    res = video.remove_video_wan_experimental(
        source,
        out_direct,
        profile="wan21-synthid-experimental",
        quality="master",
        _runtime=runtime,
    )
    assert res.output == out_direct
    assert out_direct.is_file()
    assert probe_video_timestamps(out_direct) == pytest.approx(probe_video_timestamps(source), abs=1e-3)

    out_all = tmp_path / f"all_out{suffix}"
    res_all = video.remove_video_all(
        source,
        out_all,
        include_invisible=True,
        invisible_profile="wan21-synthid-experimental",
        invisible_quality="delivery",
        _invisible_runtime=runtime,
    )
    assert res_all.output == out_all
    assert res_all.invisible_profile == "wan21-synthid"
    assert out_all.is_file()


def test_chunked_sdpa_matches_unchunked_attention() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    gen = torch.Generator().manual_seed(7)
    q = torch.randn((1, 25, 4, 16), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 30, 4, 16), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 30, 4, 16), generator=gen, dtype=torch.float32)
    mask = torch.zeros((1, 1, 25, 30), dtype=torch.float32)
    mask[..., :, -5:] = -1e4

    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    ).transpose(1, 2)
    got_chunked = wan._chunked_sdpa(q, k, v, attn_mask=mask, chunk_size=8)
    got_full = wan._chunked_sdpa(q, k, v, attn_mask=mask, chunk_size=64)

    torch.testing.assert_close(got_chunked, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_full, expected, atol=1e-5, rtol=1e-5)


def test_load_video_wan_runtime_mps_configures_fp16_tiled_vae_and_chunked_attention(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")

    recorded: dict[str, object] = {}

    class FakeVae:
        def enable_tiling(self, **kwargs):
            recorded["tiling"] = kwargs

        def enable_slicing(self):
            recorded["slicing"] = True

    class FakeTransformer:
        def set_attn_processor(self, processor):
            recorded["attn_processor"] = processor

    class FakePipe:
        scheduler = SimpleNamespace(config={"flow_shift": 1.0})
        transformer = FakeTransformer()

        def to(self, device):
            recorded["pipe_to"] = device
            return self

        def set_progress_bar_config(self, **_kwargs):
            pass

    def fake_vae_from_pretrained(*_args, **kwargs):
        recorded["vae_dtype"] = kwargs["torch_dtype"]
        return FakeVae()

    def fake_pipe_from_pretrained(*_args, **kwargs):
        recorded["pipe_dtype"] = kwargs["torch_dtype"]
        return FakePipe()

    cache_file = tmp_path / "cached_prompt.pt"
    cache_file.write_bytes(b"placeholder")
    monkeypatch.setattr(wan, "is_available", lambda: True)
    monkeypatch.setattr(wan, "resolve_wan_device", lambda _d: "mps")
    monkeypatch.setattr(wan, "_wan_prompt_cache_path", lambda: cache_file)
    monkeypatch.setattr(wan, "_load_prompt_payload", lambda *_a, **_k: "CACHED_PROMPTS")
    monkeypatch.setattr(
        "diffusers.models.autoencoders.autoencoder_kl_wan.AutoencoderKLWan.from_pretrained",
        fake_vae_from_pretrained,
    )
    monkeypatch.setattr(
        "diffusers.pipelines.wan.pipeline_wan_video2video.WanVideoToVideoPipeline.from_pretrained",
        fake_pipe_from_pretrained,
    )
    monkeypatch.setattr(
        "diffusers.schedulers.scheduling_unipc_multistep.UniPCMultistepScheduler.from_config",
        lambda cfg, **kw: SimpleNamespace(config={**cfg, **kw}),
    )

    runtime = wan.load_video_wan_runtime(device="mps", local_files_only=True)
    assert runtime.resolved_device == "mps"
    assert recorded["vae_dtype"] == torch.float16
    assert recorded["pipe_dtype"] == torch.float16
    assert recorded["tiling"] == {
        "tile_sample_min_height": wan.WAN21_MPS_VAE_TILE_SIZE,
        "tile_sample_min_width": wan.WAN21_MPS_VAE_TILE_SIZE,
        "tile_sample_stride_height": wan.WAN21_MPS_VAE_TILE_STRIDE,
        "tile_sample_stride_width": wan.WAN21_MPS_VAE_TILE_STRIDE,
    }
    assert recorded["slicing"] is True
    assert isinstance(recorded["attn_processor"], wan._ChunkedMpsWanAttnProcessor)
    assert recorded["attn_processor"].chunk_size == wan.WAN21_MPS_ATTN_CHUNK_SIZE


def test_run_wan_window_anchors_low_freq_color_at_native_resolution() -> None:
    pytest.importorskip("torch")

    class BiasedPipe:
        def __call__(self, **kwargs):
            stacked = np.stack([np.asarray(img, dtype=np.float32) / 255.0 for img in kwargs["video"]], axis=0)
            # Inject a strong warm RGB drift (reduce B, increase R) mimicking Wan 2.1 color shift
            biased = stacked.copy()
            biased[..., 0] = np.clip(biased[..., 0] + 0.12, 0.0, 1.0)  # R
            biased[..., 2] = np.clip(biased[..., 2] - 0.12, 0.0, 1.0)  # B
            return SimpleNamespace(frames=[biased])

    runtime = wan.VideoWanRuntime(
        model=wan.WAN21_MODEL_ID,
        revision=wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=BiasedPipe(),
    )
    rng = np.random.default_rng(19)
    # Realistic bounded texture around mid-gray so Lab->sRGB stays inside gamut
    frames_bgr = [rng.integers(95, 160, size=(64, 80, 3), dtype=np.uint8) for _ in range(5)]
    out_bgr = wan._run_wan_window(frames_bgr, runtime, strength=0.20, seed=0, orig_h=64, orig_w=80)

    src_mean = np.mean(np.stack(frames_bgr, axis=0).astype(np.float32), axis=(0, 1, 2))
    out_mean = np.mean(out_bgr.astype(np.float32), axis=(0, 1, 2))
    # Without anchoring, R and B drift by ~30.6 levels; anchoring pulls mean drift well under 5 levels.
    assert np.max(np.abs(out_mean - src_mean)) < 5.0


def test_shipped_wan21_synthid_profile_matches_certified_oracle_manifest() -> None:
    import csv
    import hashlib
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    manifest = repo / "data" / "evaluations" / "video-wan-oracle.csv"
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    assert rows
    positive_controls: set[str] = set()
    certified: set[tuple[str, str, str, float, int, float, float]] = set()
    multi_window_sources: set[str] = set()
    for row in rows:
        carrier = repo / row["source_path"]
        assert carrier.is_file(), f"Untracked or missing source_path: {row['source_path']}"
        assert hashlib.sha256(carrier.read_bytes()).hexdigest() == row["source_sha256"]
        if row["profile"] == "silent_h264_control" and row["output_verdict"] == "detected":
            positive_controls.add(row["source_sha256"])
        if (
            row["profile"] in {"wan21-synthid", "wan21-synthid-experimental"}
            and row["output_verdict"] == "not_detected"
            and row["strength"]
        ):
            chunk_frames = int(row["chunk_frames"])
            certified.add(
                (
                    row["source_sha256"],
                    row["model"],
                    row["revision"],
                    float(row["strength"]),
                    int(row["steps"]),
                    float(row["flow_shift"]),
                    float(row["guidance_scale"]),
                )
            )
            if int(row["source_frames"]) > chunk_frames:
                multi_window_sources.add(row["source_sha256"])

    matched_configs = {
        tuple(cfg) for src_sha, *cfg in certified if src_sha in positive_controls and src_sha in multi_window_sources
    }
    shipped = (
        wan.WAN21_MODEL_ID,
        wan.WAN21_MODEL_REVISION,
        wan.WAN21_SYNTHID_STRENGTH,
        wan.WAN21_INFERENCE_STEPS,
        wan.WAN21_FLOW_SHIFT,
        wan.WAN21_GUIDANCE_SCALE,
    )
    assert shipped in matched_configs
    assert (*shipped[:2], round(wan.WAN21_SYNTHID_STRENGTH - 0.05, 2), *shipped[3:]) not in matched_configs


@pytest.mark.parametrize("high_depth", [False, True])
@pytest.mark.parametrize("upscale_and_restore_texture", [False, True])
def test_torch_wan_postprocess_matches_cpu_reference(high_depth: bool, upscale_and_restore_texture: bool):
    torch = pytest.importorskip("torch")
    import cv2

    from remove_ai_watermarks.video_seedance import _restore_texture
    from remove_ai_watermarks.video_temporal import anchor_low_freq_color

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    orig_h, orig_w = 144, 256
    peak = 65535.0 if high_depth else 255.0
    dtype = np.uint16 if high_depth else np.uint8

    yy, xx = np.mgrid[0:orig_h, 0:orig_w].astype(np.float32)
    base = np.stack(
        [
            np.clip(0.15 + 0.6 * (xx / orig_w) + 0.08 * np.sin(xx / 6.0), 0.0, 1.0),
            np.clip(0.12 + 0.55 * (yy / orig_h) + 0.09 * np.cos(yy / 8.0), 0.0, 1.0),
            np.clip(0.25 + 0.4 * ((xx + yy) / (orig_w + orig_h)), 0.0, 1.0),
        ],
        axis=-1,
    )
    src_frames = [
        np.clip(np.rint(np.clip(base + idx * 0.02, 0.0, 1.0) * peak), 0, peak).astype(dtype) for idx in range(3)
    ]
    # Simulate a slightly color-shifted diffusion output at guide or native geometry.
    shifted = [
        np.clip(np.rint(np.clip(base + 0.06 - idx * 0.01, 0.0, 1.0) * peak), 0, peak).astype(dtype) for idx in range(3)
    ]
    if upscale_and_restore_texture:
        work_h, work_w = 72, 128
        cropped = np.stack(
            [cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_AREA) for frame in shifted],
            axis=0,
        )
        expected = np.stack(
            [
                _restore_texture(
                    src,
                    anchor_low_freq_color(src, cv2.resize(cand, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)),
                )
                for src, cand in zip(src_frames, cropped, strict=True)
            ],
            axis=0,
        )
    else:
        cropped = np.stack(shifted, axis=0)
        expected = np.stack(
            [anchor_low_freq_color(src, cand) for src, cand in zip(src_frames, cropped, strict=True)],
            axis=0,
        )

    got = wan._postprocess_wan_window_torch(
        src_frames,
        cropped,
        upscale_and_restore_texture=upscale_and_restore_texture,
        device=device,
    )
    assert got.shape == expected.shape
    assert got.dtype == dtype
    mae_norm = float(np.mean(np.abs(got.astype(np.float32) - expected.astype(np.float32)))) / peak
    assert mae_norm < 0.004


@pytest.mark.parametrize("high_depth", [False, True])
def test_torch_wan_downscale_matches_cv2_area(high_depth: bool):
    torch = pytest.importorskip("torch")
    import cv2

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    peak = 65535.0 if high_depth else 255.0
    dtype = np.uint16 if high_depth else np.uint8
    rng = np.random.default_rng(19)
    frames = [rng.integers(0, int(peak) + 1, size=(144, 256, 3), dtype=dtype) for _ in range(3)]
    expected = [cv2.resize(f, (128, 72), interpolation=cv2.INTER_AREA) for f in frames]
    got = wan._downscale_wan_window_torch(frames, work_w=128, work_h=72, device=device)
    assert len(got) == len(expected)
    for g, e in zip(got, expected, strict=True):
        assert g.shape == e.shape
        assert g.dtype == dtype
        mae_norm = float(np.mean(np.abs(g.astype(np.float32) - e.astype(np.float32)))) / peak
        assert mae_norm < 0.003
