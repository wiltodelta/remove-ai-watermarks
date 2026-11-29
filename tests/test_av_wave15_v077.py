"""Regression tests for v0.77 Audio/Video performance optimizations and format coverage."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

import remove_ai_watermarks as raiw
from remove_ai_watermarks import audio, region_eraser, video, video_invisible, video_seedance, video_temporal
from remove_ai_watermarks._internal import audioseal
from remove_ai_watermarks.video_encoding import probe_video_timestamps
from remove_ai_watermarks.video_visible import scan_video_marks

if TYPE_CHECKING:
    from pathlib import Path


def _vfr_mp4(tmp_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    source = tmp_path / "vfr_source.mp4"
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
            "-vf",
            "settb=1/1000,setpts=N*80+mod(N\\,2)*25+2000",
            "-fps_mode",
            "vfr",
            "-enc_time_base",
            "1/1000",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    return source


def _stub_2d_vae_runtime() -> video_invisible.VideoVaeRuntime:
    import torch

    class _FakeDist:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        def mode(self) -> torch.Tensor:
            return self._t

    class _FakeVae:
        dtype = torch.float32
        config = SimpleNamespace(scaling_factor=0.18215)

        def enable_tiling(self) -> None:
            pass

        def disable_tiling(self) -> None:
            pass

        def encode(self, x: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(latent_dist=_FakeDist(x[:, :, ::8, ::8]))

        def decode(self, z: torch.Tensor) -> SimpleNamespace:
            up = torch.nn.functional.interpolate(z, scale_factor=8, mode="bilinear", align_corners=False)
            return SimpleNamespace(sample=up[:, :3])

    return video_invisible.VideoVaeRuntime(
        model=video_invisible.DEFAULT_VIDEO_SYNTHID_VAE,
        requested_device="cpu",
        resolved_device="cpu",
        vae=_FakeVae(),
        scaling_factor=0.18215,
    )


def test_synthid_2d_preserves_vfr_nonzero_start_and_terminal_duration(tmp_path: Path) -> None:
    source = _vfr_mp4(tmp_path)
    expected_ts = probe_video_timestamps(source)
    assert expected_ts[0] == pytest.approx(2.0)
    assert float(np.ptp(np.diff(expected_ts))) > 0.01

    output = tmp_path / "vfr_synthid_out.mp4"
    rt = _stub_2d_vae_runtime()
    res = raiw.remove_video_invisible(source, output, profile="synthid", device="cpu", _runtime=rt)
    assert res.total_frames == len(expected_ts) == 12
    assert probe_video_timestamps(output) == expected_ts
    src_dur = float(video_seedance._clock(source)["streams"][0]["duration"])
    out_dur = float(video_seedance._clock(output)["streams"][0]["duration"])
    assert out_dur == pytest.approx(src_dur, abs=2e-6)


def test_video_invisible_compute_metrics_false_skips_optical_flow_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _vfr_mp4(tmp_path)
    output = tmp_path / "fast_synthid.mp4"
    rt = _stub_2d_vae_runtime()

    monkeypatch.setattr(
        video_invisible,
        "_backward_map",
        lambda *_, **__: pytest.fail("_backward_map must not run when compute_metrics=False"),
    )
    monkeypatch.setattr(
        video_invisible,
        "_motion_residual",
        lambda *_, **__: pytest.fail("_motion_residual must not run when compute_metrics=False"),
    )
    metrics = video_invisible.regenerate_video_candidate(
        source,
        output,
        device="cpu",
        runtime=rt,
        temporal_stabilize=False,
        compute_metrics=False,
    )
    assert metrics.frames == 12
    assert output.exists()

    seen_compute_metrics: list[bool] = []
    orig_regen = video_invisible.regenerate_video_candidate

    def _spy_regen(*args, **kwargs):
        seen_compute_metrics.append(kwargs.get("compute_metrics", True))
        return orig_regen(*args, **{**kwargs, "temporal_stabilize": False})

    monkeypatch.setattr(video_invisible, "regenerate_video_candidate", _spy_regen)
    out_all = tmp_path / "all_fast.mp4"
    video.remove_video_all(
        source,
        out_all,
        include_invisible=True,
        invisible_profile="synthid",
        device="cpu",
        temporal_stabilize=False,
        _invisible_runtime=rt,
    )
    assert seen_compute_metrics == [False]


def test_seedance_delivery_single_pass_and_encoder_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _vfr_mp4(tmp_path)
    output = tmp_path / "seedance_fast.mp4"
    rt = _stub_2d_vae_runtime()

    encoder_starts = 0
    seen_encoders: list[str] = []
    orig_start = video_seedance.start_raw_video_encoder
    orig_raw_cmd = video_seedance.raw_video_command

    def _spy_start(cmd):
        nonlocal encoder_starts
        encoder_starts += 1
        return orig_start(cmd)

    def _spy_cmd(*args, **kwargs):
        seen_encoders.append(kwargs.get("encoder", "software"))
        return orig_raw_cmd(*args, **kwargs)

    monkeypatch.setattr(video_seedance, "start_raw_video_encoder", _spy_start)
    monkeypatch.setattr(video_seedance, "raw_video_command", _spy_cmd)
    monkeypatch.setattr(
        video_seedance,
        "_measure",
        lambda *_, **__: pytest.fail("_measure must be skipped when compute_metrics=False"),
    )

    metrics = video_seedance.regenerate_seedance_experimental(
        source,
        output,
        device="cpu",
        quality="delivery",
        runtime=rt,
        encoder="nvenc",
        compute_metrics=False,
    )
    assert metrics.frames == 12
    assert encoder_starts == 1
    assert seen_encoders == ["nvenc"]
    assert probe_video_timestamps(output) == probe_video_timestamps(source)


def test_erase_cv2_crops_to_mask_bbox_and_preserves_unmasked_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[1000:1040, 1760:1860] = 255

    inpaint_shapes: list[tuple[int, ...]] = []
    orig_inpaint = cv2.inpaint

    def _spy_inpaint(src, inpaint_mask, radius, flags):
        inpaint_shapes.append(src.shape)
        return orig_inpaint(src, inpaint_mask, radius, flags)

    monkeypatch.setattr(cv2, "inpaint", _spy_inpaint)
    out = region_eraser.erase_cv2(image, mask, radius=6)
    assert len(inpaint_shapes) == 1
    assert inpaint_shapes[0][0] < 200
    assert inpaint_shapes[0][1] < 300
    assert np.array_equal(out[mask == 0], image[mask == 0])


def test_stationary_visible_mark_skips_redundant_farneback_on_static_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(11)
    bg = rng.integers(30, 220, size=(720, 1280, 3), dtype=np.uint8)
    mask = np.zeros((720, 1280), dtype=np.uint8)
    mask[640:685, 1120:1240] = 255
    cleaned_a = bg.copy()
    cleaned_b = bg.copy()
    cleaned_a[mask > 0] = 100
    cleaned_b[mask > 0] = 120

    monkeypatch.setattr(
        cv2,
        "calcOpticalFlowFarneback",
        lambda *_, **__: pytest.fail("Farneback must not run on static overlapping stationary masks"),
    )
    rec_frame, rem_mask = video_temporal.recover_unobscured_background(
        bg,
        mask,
        [(bg.copy(), mask.copy()), (bg.copy(), mask.copy())],
    )
    assert np.array_equal(rem_mask, mask)
    assert np.array_equal(rec_frame, bg)

    stab = video_temporal.stabilize_filled_frame_bidirectional(
        bg,
        cleaned_a,
        mask,
        previous=(bg.copy(), cleaned_b, mask.copy()),
        nxt=(bg.copy(), cleaned_b, mask.copy()),
    )
    assert float(stab[mask > 0].mean()) > 105.0


def test_scan_video_marks_frame_stride_and_precomputed_scans_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _vfr_mp4(tmp_path)
    calls = 0
    from remove_ai_watermarks import video_visible as vv

    orig_seedance = vv.detect_seedance_frame

    def _spy_seedance(frame, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_seedance(frame, *args, **kwargs)

    monkeypatch.setattr(vv, "detect_seedance_frame", _spy_seedance)
    scans = scan_video_marks(source, ("seedance",), collect_timestamps=False, frame_stride=4)
    assert len(scans["seedance"].detections) == 12
    assert calls == 3

    monkeypatch.setattr(
        video,
        "_scan_or_probe_video_marks",
        lambda *_, **__: pytest.fail("_scan_or_probe_video_marks must be skipped when _scans is supplied"),
    )
    res = video.remove_video_visible(source, tmp_path / "noop.mp4", mark="seedance", _scans=scans)
    assert res.output is None
    assert res.total_frames == 12


def test_audioseal_batched_scan_early_exit_and_before_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(19)
    windows = [rng.standard_normal(16000).astype(np.float32) * 0.05 for _ in range(5)]
    windows.append(rng.standard_normal(8000).astype(np.float32) * 0.05)

    det = audioseal.load_pinned_detector()
    expected = [audioseal.read(det, w) for w in windows]
    batched = audioseal.read_batch(det, windows, batch_size=4)
    assert len(batched) == len(expected)
    for left, right in zip(expected, batched, strict=True):
        assert left.mean_detect_prob == pytest.approx(right.mean_detect_prob, abs=1e-5)
        assert left.decoded_bits == right.decoded_bits

    # Verify early-exit on candidate post-verification and public `before=` reuse:
    from tests.test_audio import _source as _make_audio_source

    wav_src = _make_audio_source(tmp_path, frames=16000 * 10, rate=16000)
    read_calls = 0

    def _always_positive_read(_model, samples):
        nonlocal read_calls
        read_calls += 1
        return audioseal.AudioSealReading(0.95, 0.95, (1,) * 16)

    monkeypatch.setattr(audio.audioseal, "read", _always_positive_read)
    monkeypatch.setattr(audio.audioseal, "read_batch", lambda m, ws, **_: [_always_positive_read(m, w) for w in ws])
    before_rep = audio.identify_audio(wav_src, scheme="audioseal")
    assert before_rep.watermark_status == "detected"

    orig_identify = audio.identify_audio
    monkeypatch.setattr(
        audio,
        "identify_audio",
        lambda path, **kw: (
            pytest.fail("identify_audio must not re-run on source when before= is supplied")
            if Path(path).resolve() == wav_src.resolve()
            else orig_identify(path, **kw)
        ),
    )
    from pathlib import Path

    read_calls = 0
    with pytest.raises(audio.AudioVerificationIncomplete):
        audio.remove_audio_invisible(
            wav_src,
            tmp_path / "out.wav",
            scheme="audioseal",
            method="spectral",
            before=before_rep,
        )
    # 10s clip must abort post-verification after the first mini-batch (<= 8 windows).
    assert 1 <= read_calls <= 8


@pytest.mark.parametrize("ext", [".avi", ".flv"])
def test_video_audio_supports_avi_and_flv_containers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str) -> None:
    from remove_ai_watermarks.video_audio import remove_video_audio
    from tests.test_audio import _source as _make_audio_source
    from tests.test_audio import _spectral_detector

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required")
    _spectral_detector(monkeypatch)
    aud = _make_audio_source(tmp_path, frames=44100, rate=44100)
    src = tmp_path / f"marked{ext}"
    acodec = "pcm_s16le" if ext == ".avi" else "aac"
    subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=12:duration=1",
            "-i",
            str(aud),
            "-c:v",
            "libx264",
            "-c:a",
            acodec,
            str(src),
        ],
        check=True,
    )
    out = tmp_path / f"cleaned{ext}"
    res = remove_video_audio(src, out, stream=0)
    assert res.verified_removed is True
    assert res.quality_passed is True
    assert res.unchanged_streams == (0,)
    assert out.exists()


def test_remove_video_all_include_audio_invisible_auto_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _vfr_mp4(tmp_path)
    rt = _stub_2d_vae_runtime()

    seen_vendors: list[str | None] = []
    from remove_ai_watermarks import video_audio

    monkeypatch.setattr(audio.audio_dac, "is_available", lambda: True)
    monkeypatch.setattr(video_audio, "preflight_video_audio_workload", lambda *_, **__: ())

    def _fake_all_streams(src, dst, **kwargs):
        seen_vendors.append(kwargs.get("vendor"))
        shutil.copyfile(src, dst)
        return video_audio.VideoAudioMultiStreamResult(
            source=src,
            output=dst if kwargs.get("vendor") == "google" else None,
            streams=(),
            processed_ordinals=(0,) if kwargs.get("vendor") == "google" else (),
            unchanged_streams=(0,),
            verified_removed=None,
            skipped=kwargs.get("vendor") != "google",
            quality_passed=True if kwargs.get("vendor") == "google" else None,
        )

    monkeypatch.setattr(video_audio, "remove_video_audio_all_streams", _fake_all_streams)

    out_veo = tmp_path / "veo_auto_audio.mp4"
    res_veo = video.remove_video_all(
        source,
        out_veo,
        include_invisible=True,
        invisible_profile="synthid",
        include_audio_invisible="auto",
        device="cpu",
        temporal_stabilize=False,
        _invisible_runtime=rt,
    )
    assert seen_vendors == ["google"]
    assert res_veo.audio_processed_streams == (0,)

    seen_vendors.clear()
    out_seedance = tmp_path / "seedance_auto_audio.mp4"
    res_seedance = video.remove_video_all(
        source,
        out_seedance,
        include_invisible=True,
        invisible_profile="seedance",
        include_audio_invisible="auto",
        device="cpu",
        _invisible_runtime=rt,
    )
    assert seen_vendors == [None]
    assert res_seedance.audio_processed_streams == ()

    # Graceful fallback when scipy/audio stack is absent in auto mode:
    monkeypatch.setattr(audio.audio_spectral, "is_available", lambda: False)
    out_no_scipy = tmp_path / "no_scipy_auto.mp4"
    res_no_scipy = video.remove_video_all(
        source,
        out_no_scipy,
        include_invisible=False,
        include_audio_invisible="auto",
    )
    assert res_no_scipy.output == out_no_scipy
    assert res_no_scipy.audio.stream_action == "copied_if_present"
