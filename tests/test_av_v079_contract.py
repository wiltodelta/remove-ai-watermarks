"""Contract tests for Veo frame/audio validation, Seedance packet identity, and standalone audio outcomes."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner

import remove_ai_watermarks as raiw
from remove_ai_watermarks import audio, cli, metadata, video_audio, video_invisible, video_seedance, video_wan
from remove_ai_watermarks._internal import audio_dac, audio_io, audioseal, perth, wavmark
from remove_ai_watermarks.video_encoding import probe_video_timestamps

REPO = Path(__file__).resolve().parents[1]
VEO_ORIGINAL = REPO / "data/fixtures/visible/veo/provider-original.mp4"
SEEDANCE_ORIGINAL = REPO / "data/fixtures/provenance/dreamina-seedance-2-mini.mp4"


def _require_video_tools() -> tuple[str, str]:
    try:
        from remove_ai_watermarks.video_tools import require_video_tool

        return require_video_tool("ffmpeg"), require_video_tool("ffprobe")
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            pytest.skip("ffmpeg and ffprobe are required")
        return ffmpeg, ffprobe


def _audio_packet_digests(path: Path) -> list[str]:
    av = pytest.importorskip("av")
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        assert len(audio_streams) == 1
        return [
            hashlib.sha256(bytes(pkt)).hexdigest()
            for pkt in container.demux(audio_streams[0])
            if pkt.dts is not None and pkt.size > 0
        ]


def _stub_2d_vae_runtime() -> video_invisible.VideoVaeRuntime:
    torch = pytest.importorskip("torch")

    class _FakeDist:
        def __init__(self, tensor):
            self._tensor = tensor

        def mode(self):
            return self._tensor

    class _FakeVae:
        dtype = torch.float32
        config = SimpleNamespace(scaling_factor=0.18215)

        def enable_tiling(self) -> None:
            pass

        def disable_tiling(self) -> None:
            pass

        def encode(self, x):
            return SimpleNamespace(latent_dist=_FakeDist(x[:, :, ::8, ::8] * 0.99))

        def decode(self, z):
            up = torch.nn.functional.interpolate(z, scale_factor=8, mode="bilinear", align_corners=False)
            return SimpleNamespace(sample=up[:, :3])

    return video_invisible.VideoVaeRuntime(
        model=video_invisible.DEFAULT_VIDEO_SYNTHID_VAE,
        requested_device="cpu",
        resolved_device="cpu",
        vae=_FakeVae(),
        scaling_factor=0.18215,
    )


def _trim_subclip(source: Path, target: Path, *, duration_s: float = 0.5) -> Path:
    ffmpeg, _ = _require_video_tools()
    subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-t",
            f"{duration_s:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(target),
        ],
        check=True,
    )
    return target


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    import wave

    arr = np.asarray(samples, dtype=np.float32)
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    channels = 1 if arr.ndim == 1 else arr.shape[1]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _harmonic_carrier(sample_rate: int = 16000, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(sample_rate * seconds), dtype=np.float32) / float(sample_rate)
    carrier = (
        0.22 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 440.0 * t + 0.3)
        + 0.09 * np.sin(2.0 * np.pi * 880.0 * t + 0.7)
        + 0.05 * np.sin(2.0 * np.pi * 1760.0 * t)
    )
    envelope = 0.75 + 0.25 * np.sin(2.0 * np.pi * 3.0 * t)
    return (carrier * envelope).astype(np.float32)


def test_veo_cleared_original_and_metadata_stripped_separate_frame_and_audio_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_video_tools()
    pytest.importorskip("av")
    if not audioseal.is_available():
        pytest.skip("audioseal required")

    # 1. Separate frame + audio provenance inspection on cleared Veo original vs metadata-stripped copy.
    orig_report = raiw.identify_video(
        VEO_ORIGINAL,
        check_visible=False,
        check_audio=True,
        audio_scheme="audioseal",
    )
    assert orig_report.is_ai_generated is True
    assert orig_report.platform == "Google (Gemini / Imagen)"
    assert any("SynthID" in hint for hint in orig_report.invisible_watermark_hints)
    assert any("SynthID" in caveat for caveat in orig_report.caveats)
    assert len(orig_report.audio_streams) == 1
    assert orig_report.audio_streams[0].watermark_status == "not_detected"

    stripped_full = tmp_path / "veo_stripped.mp4"
    strip_res = raiw.remove_video_metadata(VEO_ORIGINAL, stripped_full)
    assert strip_res.remaining == {}
    video_audio._verify_packets(VEO_ORIGINAL, stripped_full, 0)
    video_audio._verify_packets(VEO_ORIGINAL, stripped_full, 1)

    stripped_report = raiw.identify_video(
        stripped_full,
        check_visible=False,
        check_audio=True,
        audio_scheme="audioseal",
    )
    assert stripped_report.metadata_markers == {}
    assert stripped_report.is_ai_generated is None
    assert stripped_report.audio_streams[0].watermark_status == "not_detected"

    # 2. Separate frame + audio regeneration on a metadata-stripped Veo subclip (explicit profile='synthid').
    stripped_short = _trim_subclip(stripped_full, tmp_path / "veo_stripped_short.mp4", duration_s=0.35)
    assert metadata.get_ai_metadata(stripped_short) == {}
    before_audio_digests = _audio_packet_digests(stripped_short)
    before_ts = probe_video_timestamps(stripped_short)

    monkeypatch.setattr(audio_dac, "is_available", lambda: True)
    monkeypatch.setattr(
        audio_dac,
        "resynthesize",
        lambda samples, sr, **_: (np.asarray(samples, dtype=np.float32) * 0.985).astype(np.float32),
    )

    out_stripped = tmp_path / "veo_stripped_cleaned.mp4"
    with patch.object(
        video_audio,
        "preflight_video_audio_workload",
        wraps=video_audio.preflight_video_audio_workload,
    ) as spy_pre:
        cleaned = raiw.remove_video_all(
            stripped_short,
            out_stripped,
            include_invisible=True,
            invisible_profile="synthid",
            include_audio_invisible="auto",
            device="cpu",
            temporal_stabilize=False,
            _invisible_runtime=_stub_2d_vae_runtime(),
        )
        # include_audio_invisible='auto' on SynthID skips unnecessary public-decoder preflight.
        assert spy_pre.call_count == 0

    assert cleaned.remaining_metadata == {}
    assert cleaned.invisible_profile == "synthid"
    assert cleaned.visual_invisible_action == "regenerated"
    assert cleaned.audio_processed_streams == (0,)
    assert cleaned.audio.stream_action == "processed"
    # Local runtimes must record SynthID audio scrubbing as unverified rather than claiming local SynthID detection.
    assert cleaned.audio.watermark_status == "unverified"
    assert cleaned.audio_verification_scope == ()
    assert cleaned.audio_quality_passed is True
    assert _audio_packet_digests(out_stripped) != before_audio_digests
    after_ts = probe_video_timestamps(out_stripped)
    assert len(after_ts) == len(before_ts)


def test_seedance_regeneration_keeps_clean_audio_packets_byte_identical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_video_tools()
    pytest.importorskip("av")
    monkeypatch.setattr(video_seedance, "is_available", lambda: True)

    # SEEDANCE_ORIGINAL has audio on stream 0 (44.1 kHz stereo AAC) and video on stream 1.
    seedance_short = _trim_subclip(SEEDANCE_ORIGINAL, tmp_path / "seedance_short.mp4", duration_s=0.35)
    before_digests = _audio_packet_digests(seedance_short)
    assert len(before_digests) > 0

    out_all = tmp_path / "seedance_all_clean.mp4"
    res_all = raiw.remove_video_all(
        seedance_short,
        out_all,
        include_invisible=True,
        invisible_profile="seedance",
        device="cpu",
        _invisible_runtime=_stub_2d_vae_runtime(),
    )
    assert res_all.invisible_profile == "seedance"
    assert res_all.visual_invisible_action == "regenerated"
    assert res_all.audio_processed_streams == ()
    assert res_all.audio.stream_action == "copied_if_present"
    assert _audio_packet_digests(out_all) == before_digests
    video_audio._verify_packets(seedance_short, out_all, 1, output_index=1)

    out_direct = tmp_path / "seedance_direct_clean.mp4"
    res_direct = raiw.remove_video_seedance(
        seedance_short,
        out_direct,
        device="cpu",
        _runtime=_stub_2d_vae_runtime(),
    )
    assert res_direct.profile == "seedance"
    assert res_direct.audio.stream_action == "copied_if_present"
    assert _audio_packet_digests(out_direct) == before_digests
    video_audio._verify_packets(seedance_short, out_direct, 1, output_index=1)


def test_standalone_audio_public_decoders_and_distinct_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_video_tools()
    if not audio_io.is_available() or not audioseal.is_available():
        pytest.skip("audio runtime and audioseal required")

    carrier = _harmonic_carrier(sample_rate=16000, seconds=1.2)
    clean_wav = _write_pcm16_wav(tmp_path / "clean.wav", carrier, 16000)

    # Bound auto-scan in unit tests to pinned local AudioSeal + deterministic WavMark/Perth adapters
    # so CI runs offline in < 3 s while exercising every public-decoder contract.
    wm_marked_path = tmp_path / "wavmark_pos.wav"
    perth_marked_path = tmp_path / "perth_pos.wav"
    monkeypatch.setattr(wavmark, "is_available", lambda: True)
    monkeypatch.setattr(wavmark, "load_model", lambda: "wm_stub")
    monkeypatch.setattr(
        wavmark,
        "read",
        lambda _m, s: (
            wavmark.WavMarkReading(wavmark.MESSAGE, (0,))
            if float(np.max(np.abs(s))) > 0.62
            else wavmark.WavMarkReading(None, ())
        ),
    )
    neg_ov = wavmark.WavMarkSignatureReading((0,), (0,) * 32, "64656661", 18, 1.0)
    monkeypatch.setattr(wavmark, "read_openvoice_default", lambda *_: (neg_ov, (neg_ov,)))
    monkeypatch.setattr(perth, "is_available", lambda: True)
    monkeypatch.setattr(perth, "load_model", lambda: "perth_stub")
    monkeypatch.setattr(
        perth,
        "read",
        lambda _m, s: perth.PerthReading(0.88 if 0.54 < float(np.max(np.abs(s))) <= 0.60 else 0.05),
    )
    monkeypatch.setattr(audio.audio_codec, "is_available", lambda: True)
    monkeypatch.setattr(
        audio.audio_codec,
        "resynthesize_chunks",
        lambda chunks, *_a, **_k: (carrier[: len(c)].reshape(c.shape).astype(np.float32) * 0.96 for c in chunks),
    )

    # 1. Clean control under Auto: neither detected nor regenerated across AudioSeal + WavMark + Perth v1.
    skip_inv = raiw.remove_audio_invisible(clean_wav, tmp_path / "skip.wav", scheme="auto")
    assert skip_inv.skipped is True
    assert skip_inv.source_detected is False
    assert skip_inv.regenerated is False
    assert skip_inv.waveform_action == "skipped"
    assert skip_inv.verified_removed is None
    assert skip_inv.removal_outcome == "skipped"
    assert skip_inv.resolved_vendor is None

    clean_all = raiw.remove_audio_all(clean_wav, tmp_path / "preserved.wav", include_invisible=True, scheme="auto")
    assert clean_all.invisible_applied is False
    assert clean_all.source_detected is False
    assert clean_all.regenerated is False
    assert clean_all.waveform_action == "preserved"
    assert clean_all.verified_removed is None
    assert clean_all.removal_outcome == "preserved"

    transcoded_all = raiw.remove_audio_all(
        clean_wav,
        tmp_path / "preserved.flac",
        include_invisible=True,
        scheme="auto",
    )
    assert transcoded_all.waveform_action == "transcoded"
    assert transcoded_all.removal_outcome == "preserved"

    meta_only = raiw.remove_audio_all(clean_wav, tmp_path / "meta_only.wav", include_invisible=False)
    assert meta_only.waveform_action == "preserved"
    assert meta_only.removal_outcome == "metadata_only"

    # 2. Positive AudioSeal control (real pinned AudioSeal generator + detector + spectral filter):
    generator, _detector = audioseal.load_pinned_models()
    as_samples = audioseal.embed(generator, carrier, (1, 0, 1, 1) * 4)
    as_wav = _write_pcm16_wav(tmp_path / "audioseal_pos.wav", as_samples, 16000)
    as_out = tmp_path / "audioseal_clean.wav"
    as_res = raiw.remove_audio_all(as_wav, as_out, include_invisible=True, scheme="audioseal")
    assert as_res.source_detected is True
    assert as_res.regenerated is True
    assert as_res.waveform_action == "regenerated"
    assert as_res.verified_removed is True
    assert as_res.removal_outcome == "verified_removed"
    assert raiw.identify_audio(as_out, scheme="audioseal").watermark_status == "not_detected"

    cli_res = CliRunner().invoke(
        cli.main,
        [
            "audio",
            "all",
            str(as_wav),
            "-o",
            str(tmp_path / "cli_clean.wav"),
            "--invisible",
            "--scheme",
            "audioseal",
            "--json",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    cli_payload = json.loads(cli_res.output)
    assert cli_payload["source_detected"] is True
    assert cli_payload["regenerated"] is True
    assert cli_payload["verified_removed"] is True
    assert cli_payload["removal_outcome"] == "verified_removed"

    # 3. Positive WavMark control (reusing WavMarkReading + OpenVoice framing + EnCodec route):
    wm_carrier = carrier * (0.68 / float(np.max(np.abs(carrier))))
    _write_pcm16_wav(wm_marked_path, wm_carrier, 16000)
    wm_out = tmp_path / "wavmark_clean.wav"
    wm_res = raiw.remove_audio_all(wm_marked_path, wm_out, include_invisible=True, scheme="wavmark")
    assert wm_res.source_detected is True
    assert wm_res.regenerated is True
    assert wm_res.verified_removed is True
    assert wm_res.removal_outcome == "verified_removed"
    assert wm_res.invisible_result is not None
    assert wm_res.invisible_result.method == "encodec"

    # 4. Positive Perth v1 control (reusing PerthReading + spectral route):
    perth_carrier = carrier * (0.57 / float(np.max(np.abs(carrier))))
    _write_pcm16_wav(perth_marked_path, perth_carrier, 16000)
    monkeypatch.setattr(
        audio.audio_spectral,
        "filter_audio_chunks",
        lambda chunks, _sr: ((np.asarray(c, dtype=np.float32) * 0.80).astype(np.float32) for c in chunks),
    )
    perth_out = tmp_path / "perth_clean.wav"
    perth_res = raiw.remove_audio_all(perth_marked_path, perth_out, include_invisible=True, scheme="perth")
    assert perth_res.source_detected is True
    assert perth_res.regenerated is True
    assert perth_res.verified_removed is True
    assert perth_res.removal_outcome == "verified_removed"
    assert perth_res.invisible_result is not None
    assert perth_res.invisible_result.method == "spectral"

    # 5. Retained outcome when allow_positive=True and post-check stays positive.
    monkeypatch.setattr(audio.audio_spectral, "filter_audio_chunks", lambda chunks, _sr: chunks)
    retained = raiw.remove_audio_invisible(
        as_wav,
        tmp_path / "retained.wav",
        method="spectral",
        scheme="audioseal",
        allow_positive=True,
    )
    assert retained.source_detected is True
    assert retained.regenerated is True
    assert retained.verified_removed is False
    assert retained.removal_outcome == "retained"


def test_standalone_audio_google_elevenlabs_suno_udio_auto_and_vendor_hints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_video_tools()
    if not audio_io.is_available():
        pytest.skip("audio runtime required")

    # Verify C2PA & metadata vendor identification for all four target generators.
    from remove_ai_watermarks._internal.constants import C2PA_AI_VENDORS, C2PA_IDENTITY_AI_ORGS

    assert any(v.issuer == b"Udio" and v.org == "Udio" and v.asserts_ai for v in C2PA_AI_VENDORS)
    assert "Udio" in C2PA_IDENTITY_AI_ORGS
    assert audio._audio_metadata_vendor({"synthid_watermark": "Google SynthID"}) == "google_synthid"
    assert audio._audio_metadata_vendor({"issuer": "Eleven Labs"}) == "elevenlabs"
    assert audio._audio_metadata_vendor({"issuer": "Suno Inc"}) == "suno"
    assert audio._audio_metadata_vendor({"issuer": "Udio"}) == "udio"

    carrier_44k = _harmonic_carrier(sample_rate=44100, seconds=1.2)
    stripped_wav = _write_pcm16_wav(tmp_path / "stripped_44k.wav", carrier_44k, 44100)

    dac_calls: list[dict[str, object]] = []
    monkeypatch.setattr(audio_dac, "is_available", lambda: True)

    def _fast_dac(samples: np.ndarray, sr: int, **kwargs: object) -> np.ndarray:
        dac_calls.append({"sr": sr, **kwargs})
        return (np.asarray(samples, dtype=np.float32) * 0.99).astype(np.float32)

    monkeypatch.setattr(audio_dac, "resynthesize", _fast_dac)

    # A) Metadata-stripped files with explicit generator hints: all 4 regenerate via 44.1 kHz DAC + 14 kHz HF guard,
    #    reporting regenerated=True, source_detected=False, verified_removed=None,
    #    and removal_outcome='regenerated_unverified'.
    for target_vendor in ("google", "elevenlabs", "suno", "udio"):
        dac_calls.clear()
        out_path = tmp_path / f"hint_{target_vendor}.wav"
        res = raiw.remove_audio_all(
            stripped_wav,
            out_path,
            vendor=target_vendor,
            verify=False,
        )
        assert res.resolved_vendor == target_vendor
        assert res.invisible_applied is True
        assert res.source_detected is False
        assert res.regenerated is True
        assert res.waveform_action == "regenerated"
        assert res.verified_removed is None
        assert res.removal_outcome == "regenerated_unverified"
        assert res.invisible_result is not None
        assert res.invisible_result.method == "dac"
        assert dac_calls
        assert dac_calls[0].get("preserve_hf_hz") == 14000.0

    # B) Auto (no vendor hint) with pre-strip metadata:
    #    - Google and ElevenLabs have oracle-certified DAC scrubbing -> auto-regenerated.
    #    - Suno and Udio have no public/oracle waveform verifier -> metadata stripped and waveform preserved.
    from dataclasses import replace

    checked_scheme = "audioseal" if audioseal.is_available() else "auto"
    base_report = raiw.identify_audio(
        stripped_wav,
        check_invisible=audioseal.is_available(),
        scheme=checked_scheme,
    )
    for meta_markers, expected_vendor, expect_auto_regen in (
        ({"issuer": "Google LLC", "synthid_watermark": "Google SynthID"}, "google", True),
        ({"issuer": "Eleven Labs", "claim_generator": "ElevenLabs"}, "elevenlabs", True),
        ({"issuer": "Suno Inc", "audio_generator": "Suno"}, "suno", False),
        ({"issuer": "Udio", "claim_generator": "Udio"}, "udio", False),
    ):
        seeded_before = replace(base_report, metadata_markers=meta_markers)
        out_auto = tmp_path / f"auto_{expected_vendor}.wav"
        res_auto = raiw.remove_audio_all(
            stripped_wav,
            out_auto,
            include_invisible=True,
            verify=audioseal.is_available(),
            allow_unverified=not audioseal.is_available() and expect_auto_regen,
            scheme=checked_scheme,
            before=seeded_before,
        )
        assert res_auto.resolved_vendor == expected_vendor
        assert res_auto.source_detected is False
        if not expect_auto_regen:
            assert audio.should_auto_scrub_audio(seeded_before, method="auto", explicit_vendor=None) is False
            assert res_auto.regenerated is False
            assert res_auto.waveform_action == "preserved"
            assert res_auto.verified_removed is None
            assert res_auto.removal_outcome == "preserved"
        else:
            assert audio.should_auto_scrub_audio(seeded_before, method="auto", explicit_vendor=None) is True
            assert res_auto.regenerated is True
            assert res_auto.waveform_action == "regenerated"
            assert res_auto.verified_removed is None
            assert res_auto.removal_outcome == "regenerated_unverified"


def test_wan21_vfr_timestamps_nonzero_start_and_audio_retention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffmpeg, _ = _require_video_tools()
    pytest.importorskip("av")
    pytest.importorskip("torch")

    vfr_mkv = tmp_path / "vfr_source.mkv"
    subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=12:duration=0.5",
            "-itsoffset",
            "1.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=0.5",
            "-vf",
            "settb=1/1000,setpts=N*80+mod(N\\,2)*25+1500",
            "-fps_mode",
            "vfr",
            "-enc_time_base",
            "1/1000",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "flac",
            str(vfr_mkv),
        ],
        check=True,
    )
    expected_ts = probe_video_timestamps(vfr_mkv)
    expected_audio = _audio_packet_digests(vfr_mkv)
    assert expected_ts[0] >= 1.49

    class _WanPipe:
        def __call__(self, **kwargs: object) -> SimpleNamespace:
            imgs = kwargs["video"]  # type: ignore[index]
            stacked = np.stack(
                [np.clip(np.asarray(img, dtype=np.float32) / 255.0 + 1.0 / 255.0, 0.0, 1.0) for img in imgs],  # type: ignore[attr-defined]
                axis=0,
            )
            return SimpleNamespace(frames=[stacked])

    fake_wan_rt = video_wan.VideoWanRuntime(
        model=video_wan.WAN21_MODEL_ID,
        revision=video_wan.WAN21_MODEL_REVISION,
        resolved_device="cpu",
        pipe=_WanPipe(),
        prompt_embeds="CACHED",
    )

    out_mkv = tmp_path / "vfr_wan_clean.mkv"
    res = raiw.remove_video_all(
        vfr_mkv,
        out_mkv,
        include_invisible=True,
        invisible_profile="wan21-seedance",
        device="cuda",
        _invisible_runtime=fake_wan_rt,
    )
    assert res.output.suffix == ".mkv"
    assert res.invisible_profile == "wan21-seedance"
    assert res.visual_invisible_action == "regenerated"
    assert res.audio.stream_action == "copied_if_present"
    actual_ts = probe_video_timestamps(out_mkv)
    assert np.allclose(actual_ts, expected_ts, atol=2e-3)
    assert _audio_packet_digests(out_mkv) == expected_audio
