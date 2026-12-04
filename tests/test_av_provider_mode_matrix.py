"""Regression tests for AV provenance parity, Producer.ai SynthID, chunked DAC/SNAC, and 3-mode matrix."""

from __future__ import annotations

import json
import shutil
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from click.testing import CliRunner

from remove_ai_watermarks import audio, video
from remove_ai_watermarks._internal import audio_dac, audio_io
from remove_ai_watermarks._internal.constants import AUDIO_VENDORS, VIDEO_VISIBLE_MARKS
from remove_ai_watermarks.cli import main
from remove_ai_watermarks.image_io import imread
from remove_ai_watermarks.video_visible import (
    VISIBLE_MARK_POLICIES,
    contradicts_video_provenance,
    detect_higgsfield_frame,
    detect_jimeng_pill_frame,
    detect_wan_frame,
)
from scripts import media_removal_benchmark as bench

if TYPE_CHECKING:
    from pathlib import Path


def _dummy_stream(sample_rate: int = 44100, channels: int = 2) -> audio_io.AudioStreamInfo:
    return audio_io.AudioStreamInfo(
        index=0,
        sample_rate=sample_rate,
        channels=channels,
        codec="mp3",
        start_time=Fraction(0),
        duration=Fraction(1),
        format_name="mp3",
        channel_layout="stereo" if channels == 2 else "mono",
        sample_fmt="fltp",
        bits_per_raw_sample=None,
    )


def test_audio_provenance_report_aligns_platform_vendor_and_neutral_c2pa(tmp_path: Path) -> None:
    stream = _dummy_stream()
    p = tmp_path / "sample.mp3"
    p.write_bytes(b"placeholder")

    # 1. Producer.ai C2PA -> platform="Google Flow Music", resolved_vendor="producer", certified Auto scrub
    prod_markers = {
        "c2pa_manifest": "C2PA manifest store",
        "issuer": "Producer.ai",
        "claim_generator": "producer_ai",
        "source_type": "trainedAlgorithmicMedia",
    }
    prod_rep = audio.AudioProvenanceReport(p, "sha", stream, prod_markers, "unverified", (), ())
    assert prod_rep.is_ai_generated is True
    assert prod_rep.confidence == "high"
    assert prod_rep.has_ai_metadata is True
    assert prod_rep.platform == "Google Flow Music"
    assert prod_rep.resolved_vendor == "producer"
    assert "producer" in AUDIO_VENDORS
    assert "producer" in audio.CERTIFIED_AUTO_AUDIO_VENDORS
    if audio_dac.is_available():
        assert audio.should_auto_scrub_audio(prod_rep, method="auto", explicit_vendor=None) is True
        assert audio.adaptive_auto_profiles("auto", prod_rep)[0] == "dac"

    # 2. Suno fingerprint marker -> AI generated, platform="Suno", resolved_vendor="suno"
    suno_rep = audio.AudioProvenanceReport(p, "sha", stream, {"audio_generator": "Suno"}, "not_detected", (), ())
    assert suno_rep.is_ai_generated is True
    assert suno_rep.confidence == "high"
    assert suno_rep.platform == "Suno"
    assert suno_rep.resolved_vendor == "suno"
    assert audio.should_auto_scrub_audio(suno_rep, method="auto", explicit_vendor=None) is False

    # 3. Google SynthID C2PA -> resolved_vendor="google", platform="Google (Gemini / Imagen)"
    google_markers = {
        "c2pa_manifest": "C2PA manifest store",
        "issuer": "Google LLC",
        "claim_generator": "c2pa-rs",
        "source_type": "trainedAlgorithmicMedia",
        "synthid_watermark": "SynthID (Google)",
    }
    google_rep = audio.AudioProvenanceReport(p, "sha", stream, google_markers, "not_detected", (), ())
    assert google_rep.is_ai_generated is True
    assert google_rep.platform == "Google (Gemini / Imagen)"
    assert google_rep.resolved_vendor == "google"

    # 4. Neutral transport C2PA (e.g. Anthropic Files "opened, com.anthropic.claude.provided") -> NOT AI generated
    neutral_markers = {
        "c2pa_manifest": "C2PA manifest store",
        "issuer": "Anthropic Claude",
        "claim_generator": "Anthropic Files",
        "actions": "opened, com.anthropic.claude.provided",
    }
    neutral_rep = audio.AudioProvenanceReport(p, "sha", stream, neutral_markers, "not_detected", (), ())
    assert neutral_rep.has_ai_metadata is True
    assert neutral_rep.is_ai_generated is None
    assert neutral_rep.confidence == "unknown"
    assert neutral_rep.platform is None
    assert neutral_rep.resolved_vendor is None

    # 5. Clean / metadata-free file with no public detection -> unknown (never clean)
    clean_rep = audio.AudioProvenanceReport(p, "sha", stream, {}, "not_detected", (), ())
    assert clean_rep.has_ai_metadata is False
    assert clean_rep.is_ai_generated is None
    assert clean_rep.confidence == "unknown"
    assert clean_rep.platform is None
    assert clean_rep.resolved_vendor is None


def test_cli_audio_identify_outputs_platform_and_resolved_vendor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg/ffprobe required")
    import soundfile as sf

    wav = tmp_path / "prod.wav"
    sf.write(wav, np.zeros(8000, dtype=np.float32), 16000)
    monkeypatch.setattr(
        "remove_ai_watermarks.audio.metadata.get_ai_metadata",
        lambda _p: {
            "c2pa_manifest": "C2PA manifest store",
            "issuer": "Producer.ai",
            "claim_generator": "producer_ai",
            "source_type": "trainedAlgorithmicMedia",
        },
    )
    runner = CliRunner()
    res_json = runner.invoke(main, ["audio", "identify", str(wav), "--no-invisible", "--json"])
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["is_ai_generated"] is True
    assert payload["platform"] == "Google Flow Music"
    assert payload["resolved_vendor"] == "producer"
    assert payload["has_ai_metadata"] is True

    res_human = runner.invoke(main, ["identify", str(wav), "--no-visible"])
    assert res_human.exit_code == 0, res_human.output
    assert "Platform: Google Flow Music" in res_human.output
    assert "Resolved vendor: producer" in res_human.output


def test_run_chunked_model_stem_exact_identity_and_single_pass_boundary() -> None:
    calls: list[int] = []

    def identity_window(win: np.ndarray) -> np.ndarray:
        calls.append(int(win.shape[0]))
        return win.copy()

    # <= max_single_pass_frames runs in one exact call
    short = np.linspace(-0.5, 0.5, 512 * 10, dtype=np.float32)
    out_short = audio_dac.run_chunked_model_stem(
        short,
        hop=512,
        max_single_pass_frames=512 * 12,
        core_hops=4,
        context_hops=2,
        run_window=identity_window,
        label="DAC",
    )
    assert calls == [512 * 10]
    assert np.array_equal(out_short, short)

    # > max_single_pass_frames splits into hop-aligned overlapped chunks with C1 crossfade partition of unity
    calls.clear()
    long_stem = np.sin(np.linspace(0.0, 40.0, 512 * 25, dtype=np.float32)).astype(np.float32)
    out_long = audio_dac.run_chunked_model_stem(
        long_stem,
        hop=512,
        max_single_pass_frames=512 * 12,
        core_hops=8,
        context_hops=2,
        run_window=identity_window,
        label="DAC",
    )
    assert len(calls) == 4
    assert all(c % 512 == 0 for c in calls)
    assert out_long.shape == long_stem.shape
    assert np.allclose(out_long, long_stem, atol=1e-6)

    # Discrepant adjacent windows must C1-crossfade smoothly rather than click at core_start
    win_idx = 0

    def stepped_window(win: np.ndarray) -> np.ndarray:
        nonlocal win_idx
        val = float(win_idx)
        win_idx += 1
        return np.full(win.shape, val, dtype=np.float32)

    stepped_out = audio_dac.run_chunked_model_stem(
        np.zeros(512 * 25, dtype=np.float32),
        hop=512,
        max_single_pass_frames=512 * 12,
        core_hops=8,
        context_hops=2,
        run_window=stepped_window,
        label="DAC",
    )
    assert float(np.max(np.abs(np.diff(stepped_out)))) < 0.01


def test_wan_and_jimeng_pill_video_frame_detectors_clear_strong_floors_on_provider_rasters() -> None:
    repo = bench.REPO
    wan_img = imread(str(repo / "data/fixtures/visible/wan/provider-original.png"))
    assert wan_img is not None
    wan_loc = detect_wan_frame(wan_img)
    assert wan_loc.confidence >= max(VISIBLE_MARK_POLICIES["wan"].strong_floor, 0.55)

    jp_img = imread(str(repo / "data/fixtures/visible/jimeng_pill/provider-published-example.jpg"))
    assert jp_img is not None
    jp_loc = detect_jimeng_pill_frame(jp_img)
    assert jp_loc.confidence >= VISIBLE_MARK_POLICIES["jimeng_pill"].strong_floor

    hf_img = imread(str(repo / "data/fixtures/visible/higgsfield/example.png"))
    assert hf_img is not None
    hf_loc = detect_higgsfield_frame(hf_img)
    assert hf_loc.confidence >= VISIBLE_MARK_POLICIES["higgsfield"].strong_floor


def test_higgsfield_models_happyhorse_intone_flux3_and_motion_control(tmp_path: Path) -> None:
    repo = bench.REPO
    assert "higgsfield" in VIDEO_VISIBLE_MARKS

    # 1. FLUX 3 Video & FLUX 3 Video Edit: C2PA ai_tool + ai_disclosure ("FLUX.3") + Black Forest Labs platform
    for rel in (
        "data/captures/2026-09/higgsfield/flux-3-video.mp4",
        "data/captures/2026-09/higgsfield/edit-flux-3.mp4",
    ):
        rep_flux = video.identify_video(repo / rel, check_visible=False)
        assert rep_flux.is_ai_generated is True
        assert rep_flux.platform == "Black Forest Labs (FLUX)"
        assert rep_flux.metadata_markers.get("ai_tool") == "FLUX.3"
        assert rep_flux.metadata_markers.get("ai_disclosure") == "FLUX.3"

    # 2. Happy Horse 1.0: Alibaba Tongyi TC260 attribution
    rep_hh = video.identify_video(repo / "data/fixtures/provenance/higgsfield-happyhorse.mp4", check_visible=False)
    assert rep_hh.is_ai_generated is True
    assert rep_hh.platform == "Alibaba Tongyi (Wan, HappyHorse)"

    # 3. Higgsfield Intone C2PA attribution + non-veto of HIGGSFIELD AI overlay across third-party provenance
    intone_markers = {
        "c2pa_manifest": "C2PA manifest store",
        "claim_generator": "Higgsfield Intone",
        "source_type": "trainedAlgorithmicMedia",
    }
    intone_aud = audio.AudioProvenanceReport(
        tmp_path / "intone.mp4", "sha", _dummy_stream(), intone_markers, "unverified", (), ()
    )
    assert intone_aud.is_ai_generated is True
    assert intone_aud.platform == "Higgsfield AI"
    assert contradicts_video_provenance("higgsfield", rep_flux.metadata_markers) is False
    assert contradicts_video_provenance("higgsfield", rep_hh.metadata_markers) is False

    # 4. Higgsfield visible video mark detection & removal + Genjutsu Motion Control clean passthrough
    hf_vid_rep = video.identify_video(repo / "data/fixtures/visible/higgsfield/example.mp4", check_visible=True)
    assert hf_vid_rep.visible_mark == "higgsfield"
    assert hf_vid_rep.platform == "Higgsfield AI"
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        clean_hf = tmp_path / "hf_clean.mp4"
        vis_res = video.remove_video_visible(
            repo / "data/fixtures/visible/higgsfield/example.mp4",
            clean_hf,
            mark="higgsfield",
        )
        assert vis_res.mark == "higgsfield"
        assert vis_res.removed_frames > 0
        assert video.identify_video(clean_hf, check_visible=True).visible_mark is None

        genjutsu = repo / "data/fixtures/provenance/higgsfield-genjutsu-motion-control.mp4"
        mc_out = tmp_path / "genjutsu_clean.mp4"
        mc_res = video.remove_video_all(genjutsu, mc_out)
        assert mc_res.visible_mark is None
        assert genjutsu.read_bytes() == mc_out.read_bytes()


def test_provider_matrix_markdown_formatter_renders_all_three_modes() -> None:
    dummy_report = {
        "schema_version": 2,
        "mode": "provider_matrix",
        "counts": {"total": 3, "passed": 3, "failed": 0, "unavailable": 0},
        "by_mode": {
            "video_and_audio": {"total": 1, "passed": 1, "failed": 0},
            "video_only": {"total": 1, "passed": 1, "failed": 0},
            "audio_only": {"total": 1, "passed": 1, "failed": 0},
        },
        "results": [
            {
                "case_id": "av-1",
                "mode": "video_and_audio",
                "provider": "Google Veo 3.1",
                "metadata_state": "intact_auto",
                "status": "passed",
                "detail": "ok",
                "elapsed_seconds": 1.2,
            },
            {
                "case_id": "vid-1",
                "mode": "video_only",
                "provider": "Runway Gen-4.5",
                "metadata_state": "intact_auto",
                "status": "passed",
                "detail": "ok",
                "elapsed_seconds": 0.4,
            },
            {
                "case_id": "aud-1",
                "mode": "audio_only",
                "provider": "Producer.ai",
                "metadata_state": "intact_auto",
                "status": "passed",
                "detail": "ok",
                "elapsed_seconds": 0.8,
            },
        ],
    }
    md = bench.format_provider_matrix_markdown(dummy_report)
    assert "`video_and_audio`" in md
    assert "`video_only`" in md
    assert "`audio_only`" in md
    assert "Producer.ai" in md


def test_builtin_invisible_watermark_routing_across_audio_video_and_soft_bindings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = _dummy_stream()
    p = tmp_path / "track.mp3"
    p.write_bytes(b"placeholder")

    # 1. All expanded audio generator cohorts resolve cleanly and pick expected profile ladders
    expected_new = {"mirelo", "inworld", "bytedance", "amazon", "xai", "alibaba", "minimax"}
    assert expected_new.issubset(set(AUDIO_VENDORS))

    inworld_rep = audio.AudioProvenanceReport(
        p,
        "sha",
        stream,
        {
            "c2pa_manifest": "C2PA manifest store",
            "issuer": "Inworld AI",
            "claim_generator": "Inworld AI",
            "source_type": "trainedAlgorithmicMedia",
        },
        "unverified",
        (),
        (),
    )
    assert inworld_rep.is_ai_generated is True
    assert inworld_rep.platform == "Inworld AI"
    assert inworld_rep.resolved_vendor == "inworld"
    assert "Inworld TTS Watermark" in inworld_rep.invisible_watermark_hints

    mirelo_rep = audio.AudioProvenanceReport(
        p,
        "sha",
        stream,
        {
            "c2pa_manifest": "C2PA manifest store",
            "issuer": "Mirelo AI",
            "claim_generator": "Mirelo",
            "source_type": "trainedAlgorithmicMedia",
        },
        "not_detected",
        (),
        (),
    )
    assert mirelo_rep.is_ai_generated is True
    assert mirelo_rep.platform == "Mirelo"
    assert mirelo_rep.resolved_vendor == "mirelo"
    assert audio.adaptive_auto_profiles("auto", mirelo_rep) == ("spectral", "combined")
    assert audio.should_auto_scrub_audio(mirelo_rep, method="auto", explicit_vendor=None) is False

    xai_profs = audio.adaptive_auto_profiles("auto", mirelo_rep, vendor="xai")
    expected_xai = ("spectral", "dac", "combined") if audio_dac.is_available() else ("spectral", "combined")
    assert xai_profs == expected_xai
    expected_prop = ("dac", "encodec", "combined") if audio_dac.is_available() else ("encodec", "combined")
    for v_key in ("inworld", "bytedance", "amazon", "alibaba", "minimax"):
        profs = audio.adaptive_auto_profiles("auto", mirelo_rep, vendor=v_key)
        assert profs == expected_prop

    # 2. C2PA proprietary watermark soft-binding vs fingerprint soft-binding on AI-claimed audio
    hiermark_rep = audio.AudioProvenanceReport(
        p,
        "sha",
        stream,
        {
            "c2pa_manifest": "C2PA manifest store",
            "issuer": "Adobe",
            "source_type": "trainedAlgorithmicMedia",
            "soft_binding_algorithm": "com.adobe.hiermark.A",
        },
        "not_detected",
        (),
        (),
    )
    assert any("HierMark" in h for h in hiermark_rep.invisible_watermark_hints)
    if audio_dac.is_available():
        assert audio.should_auto_scrub_audio(hiermark_rep, method="auto", explicit_vendor=None) is True
        assert audio.adaptive_auto_profiles("auto", hiermark_rep)[0] == "dac"

    # Fingerprint soft-binding ("com.originalpictures.chromaprint.1") must NEVER trigger auto waveform regeneration
    fp_rep = audio.AudioProvenanceReport(
        p,
        "sha",
        stream,
        {
            "c2pa_manifest": "C2PA manifest store",
            "issuer": "Original Pictures",
            "source_type": "trainedAlgorithmicMedia",
            "soft_binding_algorithm": "com.originalpictures.chromaprint.1",
        },
        "not_detected",
        (),
        (),
    )
    assert audio.should_auto_scrub_audio(fp_rep, method="auto", explicit_vendor=None) is False

    # Non-AI human recording with ownership soft-binding watermark must NOT become AI-generated or auto-scrubbed
    human_wm_rep = audio.AudioProvenanceReport(
        p,
        "sha",
        stream,
        {
            "c2pa_manifest": "C2PA manifest store",
            "issuer": "Unregistered Camera",
            "soft_binding_algorithm": "com.digimarc.validate.1",
        },
        "not_detected",
        (),
        (),
    )
    assert human_wm_rep.is_ai_generated is None
    assert audio.should_auto_scrub_audio(human_wm_rep, method="auto", explicit_vendor=None) is False

    # 3. Video invisible target cohorts & blind VideoSeal presence wiring in identify_video
    assert video.video_invisible_target_cohort({}, explicit_vendor="microsoft") == "declared_watermark"
    assert video.video_invisible_target_cohort({}, explicit_vendor="amazon") == "declared_watermark"
    assert video.video_invisible_target_cohort({}, explicit_vendor="bfl") == "declared_watermark"
    assert video.video_invisible_target_cohort({}, explicit_vendor="bytedance") == "seedance"
    meta_vid_markers = {
        "c2pa_manifest": "C2PA manifest store",
        "issuer": "Meta Platforms, Inc.",
        "source_type": "trainedAlgorithmicMedia",
    }
    assert video.video_invisible_target_cohort(meta_vid_markers) == "meta"

    from remove_ai_watermarks import video_messages

    fake_vs = video_messages.VideoWatermarkPresenceReport(
        source=bench.REPO / "data/fixtures/provenance/higgsfield-genjutsu-motion-control.mp4",
        sha256="deadbeef",
        scheme="videoseal",
        status="detected",
        frames=24,
        mean_presence_prob=0.96,
        bit_sign_consistency=0.91,
        decoded_hex="ab" * 32,
        caveats=(),
    )
    monkeypatch.setattr(video_messages, "detect_video_watermark_presence", lambda *_a, **_k: fake_vs)
    vid_rep = video.identify_video(
        bench.REPO / "data/fixtures/provenance/higgsfield-genjutsu-motion-control.mp4",
        check_visible=False,
        check_invisible=True,
        invisible_scheme="auto",
    )
    assert vid_rep.invisible_watermark_status == "detected"
    assert vid_rep.is_ai_generated is True
    assert vid_rep.confidence == "high"
    assert vid_rep.recommended_recipe is not None
    assert "--invisible" in vid_rep.recommended_recipe

    # 4. Tampered C2PA audio never resolves a vendor or triggers auto-scrub; OpenAI fallback marker resolves openai
    tampered_producer = {
        "c2pa_manifest": "C2PA manifest store (4107 bytes)",
        "claim_generator": "producer_ai",
        "issuer": "Producer.ai",
        "source_type": "trainedAlgorithmicMedia (AI-generated)",
        "c2pa_integrity": "invalid",
    }
    assert audio.audio_metadata_vendor(tampered_producer) is None
    assert audio.has_certified_auto_audio_target(tampered_producer) is False

    openai_fallback = {"synthid_watermark": "present according to OpenAI provenance"}
    assert audio.audio_metadata_vendor(openai_fallback) == "openai"
