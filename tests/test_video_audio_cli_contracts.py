"""Regression tests for the 0.81.0 video-audio route, CLI, and delivery review."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from remove_ai_watermarks import audio, cli, video, video_audio
from remove_ai_watermarks import video_wan as wan
from remove_ai_watermarks.video_invisible import RegenerationMetrics
from remove_ai_watermarks.video_tools import require_video_tool
from tests.test_video_synthid_audio import _install_audio_spy, _mp4_with_audio, _stub_2d_vae_runtime

GOOGLE = {
    "issuer": "Google LLC",
    "source_type": "trainedAlgorithmicMedia",
    "synthid_watermark": "present according to Google LLC provenance",
}
KLING = {"c2pa_manifest": "store", "claim_generator": "Kling AI", "source_type": "trainedAlgorithmicMedia"}
UNMAPPED = {"c2pa_manifest": "store", "claim_generator": "SomeNewMaker", "source_type": "trainedAlgorithmicMedia"}
TRUSTMARK = {"c2pa_manifest": "store", "soft_binding_algorithm": "com.adobe.trustmark.P"}
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg required")


def _ffmpeg(*args: object) -> None:
    subprocess.run([require_video_tool("ffmpeg"), "-v", "error", "-y", *map(str, args)], check=True)  # noqa: S603


def _tracks(tmp_path: Path, layout: str, name: str = "src.mkv", *, chapters: bool = False) -> Path:
    """Write ``layout`` (v, a, s); audio ordinal N is a tone at 300 * (N + 1) Hz."""
    subs = tmp_path / "subs.srt"
    subs.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n")
    inputs: list[object] = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=12:duration=1", "-i", subs]
    maps: list[object] = []
    count = 0
    for kind in layout:
        if kind == "a":
            freq = 300 * (count + 1)
            inputs += ["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=16000:duration=1"]
            maps += ["-map", f"{count + 2}:a"]
            count += 1
        else:
            maps += ["-map", "0:v" if kind == "v" else "1:s"]
    if chapters:
        meta = tmp_path / "chapters.txt"
        meta.write_text(";FFMETADATA1\ntitle=kept\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=500\ntitle=one\n")
        inputs += ["-f", "ffmetadata", "-i", meta]
        maps += ["-map_metadata", count + 2]
    source = tmp_path / name
    _ffmpeg(*inputs, *maps, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-c:s", "srt", source)
    return source


def _tone(path: Path, ordinal: int) -> int:
    """Return the loudest frequency of one audio ordinal, in Hz."""
    raw = subprocess.run(  # noqa: S603
        [
            shutil.which("ffmpeg"),
            *("-v", "error", "-i", str(path), "-map", f"0:a:{ordinal}"),
            *("-ac", "1", "-ar", "16000", "-f", "f32le", "-"),
        ],
        check=True,
        capture_output=True,
    ).stdout
    samples = np.frombuffer(raw, dtype=np.float32)
    return round(float(np.argmax(np.abs(np.fft.rfft(samples)))) * 16000 / len(samples))


def _quiet_decoders(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    for backend in (audio.audioseal, audio.wavmark, audio.perth, audio.silentcipher):
        monkeypatch.setattr(backend, "is_available", lambda: False)
    calls: list[tuple[int, ...]] = []
    monkeypatch.setattr(audio.audio_dac, "is_available", lambda: True)
    monkeypatch.setattr(
        audio.audio_dac,
        "resynthesize",
        lambda samples, *_a, **_k: calls.append(samples.shape) or (samples * 0.95),
    )
    return calls


def _route_spy(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Record every delivery call's keyword arguments and publish a copy."""
    calls: list[dict[str, object]] = []
    _install_audio_spy(monkeypatch)
    monkeypatch.setattr(wan, "can_run_wan_on_source", lambda *_a, **_k: False)

    def deliver(src: Path, dst: Path, **kwargs: object) -> video_audio.VideoAudioMultiStreamResult:
        calls.append(kwargs)
        shutil.copyfile(src, dst)
        return video_audio.VideoAudioMultiStreamResult(src, dst, (), (0,), (0,), True, False, quality_passed=True)

    monkeypatch.setattr(video_audio, "remove_video_audio_all_streams", deliver)
    return calls


def _run(entry: str, source: Path, output: Path, monkeypatch: pytest.MonkeyPatch, meta: dict[str, str], **kwargs):
    """Run one public entry point with stubbed pixels and fixed source metadata."""
    from remove_ai_watermarks import metadata

    original = metadata.get_ai_metadata
    monkeypatch.setattr(
        metadata, "get_ai_metadata", lambda p: dict(meta) if Path(p).name == source.name else original(p)
    )
    if entry == "invisible":
        return video.remove_video_invisible(
            source, output, device="cpu", temporal_stabilize=False, _runtime=_stub_2d_vae_runtime(), **kwargs
        )
    if "profile" in kwargs:
        kwargs["invisible_profile"] = kwargs.pop("profile")
    if entry == "batch":
        from remove_ai_watermarks import video_invisible

        monkeypatch.setattr(video_invisible, "load_video_vae_runtime", lambda **_k: _stub_2d_vae_runtime())
        res = video.remove_video_batch(
            source.parent, output.parent, include_invisible=True, device="cpu", temporal_stabilize=False, **kwargs
        )
        assert res.failed == 0, res.items
        return res.items[0]
    return video.remove_video_all(
        source,
        output,
        include_invisible=True,
        device="cpu",
        temporal_stabilize=False,
        _invisible_runtime=_stub_2d_vae_runtime(),
        **kwargs,
    )


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    source = _mp4_with_audio(tmp_path / "in")
    return source, tmp_path / "out" / source.name


# c30-05, d-02


@pytest.mark.parametrize("entry", ["invisible", "all", "batch"])
@pytest.mark.parametrize("meta", [{}, KLING, UNMAPPED, TRUSTMARK])
def test_auto_profile_never_infers_google_audio_from_other_provenance(tmp_path, monkeypatch, entry, meta):
    calls = _route_spy(monkeypatch)
    source, output = _paths(tmp_path)
    result = _run(entry, source, output, monkeypatch, meta, allow_unknown_source=True)
    assert calls == []
    assert result.audio.stream_action == "copied_if_present"


@pytest.mark.parametrize("entry", ["invisible", "all", "batch"])
@pytest.mark.parametrize(
    ("meta", "kwargs"), [(GOOGLE, {}), (KLING, {"profile": "synthid"})], ids=["google", "explicit"]
)
def test_google_audio_route_is_kept_for_evidence_and_explicit_profile(tmp_path, monkeypatch, entry, meta, kwargs):
    calls = _route_spy(monkeypatch)
    source, output = _paths(tmp_path)
    result = _run(entry, source, output, monkeypatch, meta, **kwargs)
    assert [(c["vendor"], c["verify"], c["allow_unverified"]) for c in calls] == [("google", False, True)]
    assert result.audio.stream_action == "processed"
    assert result.audio.watermark_status == "unverified"


@pytest.mark.parametrize("mark", ["generic_ai_label", "tiktok_ai", "runway", "kling"])
def test_non_google_visible_mark_vetoes_the_inferred_route(mark):
    assert video._has_google_synthid_audio(GOOGLE, (), synthid_profile_applied=True)
    assert not video._has_google_synthid_audio({}, (), synthid_profile_applied=True)
    assert not video._has_google_synthid_audio({}, (mark,), synthid_profile_applied=True)
    assert video._has_google_synthid_audio(GOOGLE, (mark,), synthid_profile_applied=True)
    assert video._has_google_synthid_audio({}, ("veo", mark))


# c30-04


@pytest.mark.parametrize("entry", ["invisible", "all", "batch"])
def test_explicit_audio_opt_out_wins_over_a_named_vendor(tmp_path, monkeypatch, entry):
    calls = _route_spy(monkeypatch)
    source, output = _paths(tmp_path)
    result = _run(entry, source, output, monkeypatch, GOOGLE, include_audio_invisible=False, audio_vendor="google")
    assert calls == []
    assert result.audio.stream_action == "copied_if_present"


@needs_ffmpeg
@pytest.mark.parametrize(
    "args",
    [
        ["video", "all", "--no-audio-invisible", "--audio-vendor", "google"],
        ["all", "--preset", "lossless-fast", "--vendor", "google"],
    ],
)
def test_cli_audio_opt_out_keeps_the_source_packets(tmp_path, monkeypatch, args):
    dac_calls = _quiet_decoders(monkeypatch)
    source, output = _mp4_with_audio(tmp_path), tmp_path / "clean.mp4"
    result = CliRunner().invoke(cli.main, [*args, str(source), "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert dac_calls == []
    assert "audio (auto)" not in result.output
    video_audio.verify_stream_packets(source, output, 1)


# d-03


@needs_ffmpeg
def test_inferred_vendor_leaves_several_unselected_tracks_alone(tmp_path, monkeypatch):
    dac_calls = _quiet_decoders(monkeypatch)
    source = _tracks(tmp_path, "vaa")
    skipped = video_audio.remove_video_audio_all_streams(source, tmp_path / "no.mkv", _metadata_markers=GOOGLE)
    assert skipped.skipped
    assert dac_calls == []
    assert video_audio.INFERRED_MULTI_TRACK_CAVEAT in skipped.caveats

    chosen = video_audio.remove_video_audio_all_streams(
        source, tmp_path / "one.mkv", _metadata_markers=GOOGLE, streams=(1,)
    )
    assert chosen.processed_ordinals == (1,)
    assert chosen.caveats[0].startswith("Every selected audio track is processed")
    assert video_audio.INFERRED_MULTI_TRACK_CAVEAT not in chosen.caveats


@needs_ffmpeg
@pytest.mark.parametrize("entry", ["invisible", "all"])
@pytest.mark.parametrize("profile", ["auto", "synthid"])
def test_video_entry_points_copy_several_tracks_unless_selected(tmp_path, monkeypatch, entry, profile):
    dac_calls = _quiet_decoders(monkeypatch)
    monkeypatch.setattr(wan, "can_run_wan_on_source", lambda *_a, **_k: False)
    source = _tracks(tmp_path, "vaa")
    result = _run(entry, source, tmp_path / "copied.mkv", monkeypatch, GOOGLE, profile=profile)
    assert dac_calls == []
    assert result.audio.stream_action == "copied_if_present"
    assert result.audio.watermark_status == "unverified"
    assert result.audio.caveats == (video_audio.INFERRED_MULTI_TRACK_CAVEAT,)

    result = _run(entry, source, tmp_path / "one.mkv", monkeypatch, GOOGLE, profile=profile, audio_streams=(1,))
    assert len(dac_calls) == 1
    assert result.audio_processed_streams == (1,)
    assert result.audio.caveats == ()


# d-01


@needs_ffmpeg
@pytest.mark.parametrize(("layout", "ordinal"), [("vasaa", 1), ("av", 0), ("avaa", 2)])
def test_reused_preflight_reports_follow_the_remuxed_stream_index(tmp_path, monkeypatch, layout, ordinal):
    dac_calls = _quiet_decoders(monkeypatch)
    source, staged, output = _tracks(tmp_path, layout), tmp_path / "staged.mkv", tmp_path / "out.mkv"
    _ffmpeg("-i", source, "-map", "0:v", "-map", "0:a", "-c", "copy", staged)
    befores = video_audio.preflight_video_audio_workload(source, _metadata_markers=GOOGLE)
    dst = video_audio.stream_inventory(staged)
    rebound = video._reuse_preflight_audio_reports(source, staged, befores, dst)
    assert rebound is not None
    assert [r.stream.index for r in rebound] == [s["index"] for s in dst if s["codec_type"] == "audio"]
    result = video_audio.remove_video_audio_all_streams(
        staged, output, streams=(ordinal,), allow_unverified=True, _befores=rebound, _metadata_markers=GOOGLE
    )
    assert result.processed_ordinals == (ordinal,)
    assert len(dac_calls) == 1
    tracks = layout.count("a")
    assert [_tone(output, o) for o in range(tracks)] == [300 * (o + 1) for o in range(tracks)]


# d-11


def test_explicit_audio_verify_is_honored_and_stays_unverified(tmp_path, monkeypatch):
    calls = _route_spy(monkeypatch)
    source, output = _paths(tmp_path)
    preflight: list[dict[str, object]] = []
    monkeypatch.setattr(video_audio, "preflight_video_audio_workload", lambda *_a, **k: preflight.append(k) or ())
    result = _run("all", source, output, monkeypatch, GOOGLE, audio_verify=True, include_audio_invisible="auto")
    assert [(c["vendor"], c["verify"]) for c in calls] == [("google", True)]
    assert [(k["vendor"], k["verify"]) for k in preflight] == [("google", True)]
    # The public decoders read clean, which proves nothing about SynthID.
    assert result.audio.watermark_status == "unverified"


# c10-src-27, d-10


@pytest.mark.parametrize("entry", ["invisible", "all"])
def test_bad_stream_ordinal_fails_before_the_pixel_stage(tmp_path, monkeypatch, entry):
    _route_spy(monkeypatch)
    source, output = _paths(tmp_path)

    def no_pixels(*_a, **_k):
        pytest.fail("pixel stage ran")

    monkeypatch.setattr("remove_ai_watermarks.video_invisible.regenerate_video_candidate", no_pixels)
    with pytest.raises(ValueError, match="ordinal 99 is out of range"):
        _run(entry, source, output, monkeypatch, {}, audio_streams=(99,), allow_unknown_source=True)


def test_preflight_runs_for_a_method_that_leaves_the_google_route(tmp_path, monkeypatch):
    calls = _route_spy(monkeypatch)
    source, output = _paths(tmp_path)
    preflight: list[dict[str, object]] = []
    monkeypatch.setattr(video_audio, "preflight_video_audio_workload", lambda *_a, **k: preflight.append(k) or ())
    _run("all", source, output, monkeypatch, GOOGLE, audio_method="spectral", include_audio_invisible="auto")
    assert [(k["method"], k["vendor"], k["verify"]) for k in preflight] == [("spectral", None, True)]
    assert [(c["method"], c["vendor"], c["verify"]) for c in calls] == [("spectral", None, True)]


def test_dac_availability_is_decided_once(tmp_path, monkeypatch):
    calls = _route_spy(monkeypatch)
    source, output = _paths(tmp_path)
    seen: list[object] = []
    monkeypatch.setattr(video, "_streams_support_dac_scrub", lambda s, o=None: seen.append((s, o)) or True)
    _run("all", source, output, monkeypatch, GOOGLE, audio_streams=(0,))
    assert len(seen) == 2
    # Delivery reuses the source probe instead of asking again about the staged file.
    assert seen[0][0] is seen[1][0]
    assert seen[0][1] == seen[1][1] == (0,)
    assert calls[0]["vendor"] == "google"


@needs_ffmpeg
def test_preflight_surfaces_an_inspection_failure_that_delivery_would_hit(tmp_path, monkeypatch):
    _quiet_decoders(monkeypatch)
    source = _tracks(tmp_path, "va")

    def broken(*_a, **_k):
        raise RuntimeError("decoder crashed")

    monkeypatch.setattr(audio, "identify_audio", broken)
    with pytest.raises(RuntimeError, match="decoder crashed"):
        video_audio.preflight_video_audio_workload(source, allow_unverified=True)


# d-07


def test_legacy_seedance_profile_keeps_its_reported_name(tmp_path, monkeypatch):
    from remove_ai_watermarks.video_seedance import SEEDANCE_EXPERIMENTAL_PROFILE

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    metrics = RegenerationMetrics(1, 24.0, 64, 48, 40.0, 1.0)
    monkeypatch.setattr(
        video,
        "remove_video_seedance",
        lambda s, o, **_k: video.VideoSeedanceResult(
            source=s, output=o, noise_std=0.0, metrics=metrics, remaining_metadata={}
        ),
    )
    names = {}
    for profile in ("seedance-experimental", "seedance"):
        names[profile] = video.remove_video_invisible(
            source, tmp_path / f"{profile}.mp4", profile=profile, include_audio_invisible=False
        ).profile
    assert names == {"seedance-experimental": SEEDANCE_EXPERIMENTAL_PROFILE, "seedance": "seedance"}


# d-08


def test_batch_summary_reports_each_audio_status(tmp_path, monkeypatch):
    def item(name: str, action: str, status: str):
        return video.VideoBatchItem(
            Path(name), Path(name), "all", True, None, False, audio_status=video.VideoAudioStatus(action, status)
        )

    items = (
        item("a", "processed", "detected"),
        item("b", "processed", "not_detected"),
        item("c", "processed", "unverified"),
        item("d", "copied_if_present", "unverified"),
    )
    monkeypatch.setattr(
        video, "remove_video_batch", lambda *_a, **_k: video.VideoBatchResult(tmp_path, tmp_path, items)
    )
    out = CliRunner().invoke(cli.main, ["video", "batch", str(tmp_path), "--audio-invisible"]).output
    flat = " ".join(out.split())
    for status in ("DETECTED", "NOT_DETECTED", "UNVERIFIED"):
        assert f"Audio watermark: {status}; processed audio stream(s) on 1 file(s)" in flat
    assert "Audio watermark: UNVERIFIED; source audio copied unchanged if present on 1 file(s)" in flat


# e-06, e-07, e-16

CAPCUT = {"app_aigc": "App AIGC disclosure (ByteDance CapCut AI)"}


def _resolved(markers: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(wan, "can_run_wan_on_source", lambda *_a, **_k: False)
    return video._resolve_video_invisible_profile(
        "auto",
        Path("clip.mp4"),
        device="cpu",
        quality="delivery",
        noise_std=video.DEFAULT_VIDEO_SYNTHID_NOISE_STD,
        long_side=video.DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
        fps=None,
        batch_size=4,
        seed=0,
        model=video.DEFAULT_VIDEO_SYNTHID_VAE,
        temporal_stabilize=True,
        detected_metadata=markers,
    )


def test_synthid_wins_over_capcut(monkeypatch):
    both = {**GOOGLE, **CAPCUT}
    assert video.video_invisible_target_cohort(both) == "synthid"
    assert _resolved(both, monkeypatch) == "synthid"
    assert video.video_invisible_target_cohort(CAPCUT) == "seedance"
    assert _resolved(CAPCUT, monkeypatch) == "seedance"


def test_capcut_audio_and_text_flags_are_not_pixel_evidence(monkeypatch):
    from remove_ai_watermarks.metadata import CAPCUT_NONVISUAL_SUFFIX

    for value in (
        f"App AIGC disclosure (ByteDance CapCut AI{CAPCUT_NONVISUAL_SUFFIX})",
        f"App AIGC disclosure (ByteDance CapCut AI){CAPCUT_NONVISUAL_SUFFIX}",
    ):
        markers = {"app_aigc": value}
        assert video.video_invisible_target_cohort(markers) is None
        assert _resolved(markers, monkeypatch) == "synthid"
        assert video._platform_from_video_metadata(markers) is not None
        # It is still another vendor's AI disclosure, so no Google audio is inferred.
        assert not video._has_google_synthid_audio(markers, synthid_profile_applied=True)


def test_capcut_recipe_needs_an_ai_claim_and_yields_to_synthid():
    neutral = {"c2pa_manifest": "store", "claim_generator": "CapCut/8.4.0 c2pa-rs/0.36.0"}

    def recipe(markers: dict[str, str], mark: str | None = None) -> str | None:
        return video._recommend_video_recipe(
            markers=markers,
            selected_mark=mark,
            claims_ai=video._video_markers_claim_ai(markers),
            invisible_hints=video._video_invisible_watermark_hints(markers),
            audio_streams=(),
        )

    assert recipe(neutral) is None
    assert "CapCut" in (recipe({**neutral, "source_type": "trainedAlgorithmicMedia"}) or "")
    assert "CapCut" in (recipe({}, "seedance") or "")
    assert "CapCut" not in (recipe({**GOOGLE, **CAPCUT}) or "")


# c10-src-03


@needs_ffmpeg
def test_video_all_copies_a_clean_chaptered_mkv_byte_for_byte(tmp_path):
    source, output = _tracks(tmp_path, "va", chapters=True), tmp_path / "clean.mkv"
    result = video.remove_video_all(source, output)
    assert result.detected_metadata == result.remaining_metadata == {}
    assert output.read_bytes() == source.read_bytes()


def test_video_all_names_surviving_metadata_when_the_strip_stages_nothing(tmp_path, monkeypatch):
    source, output = _tracks(tmp_path, "va"), tmp_path / "clean.mkv"
    output.write_bytes(b"earlier output")
    markers = {"app_aigc": "synthetic"}
    monkeypatch.setattr("remove_ai_watermarks.metadata.get_ai_metadata", lambda *_: markers)
    monkeypatch.setattr("remove_ai_watermarks.metadata._strip_staged", lambda *_, **__: markers)
    with pytest.raises(RuntimeError, match="survived the complete pipeline"):
        video.remove_video_all(source, output, include_audio_invisible="auto")
    assert output.read_bytes() == b"earlier output"


# d-05


def test_cli_imports_when_click_choice_is_not_generic():
    code = (
        "import click\n"
        "def boom(cls, item): raise TypeError('type Choice is not subscriptable')\n"
        "click.Choice.__class_getitem__ = classmethod(boom)\n"
        "import remove_ai_watermarks.cli\n"
    )
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)  # noqa: S603
    assert done.returncode == 0, done.stderr


# c05-01, c05-02


@pytest.mark.parametrize("orientation", [2, 3, 4])
@pytest.mark.parametrize("command", ["erase", "visible"])
def test_cli_image_writers_keep_the_display_orientation(tmp_path, monkeypatch, command, orientation):
    from PIL import Image

    rng = np.random.default_rng(0)
    exif = Image.Exif()
    exif[0x0112] = orientation
    source, output = tmp_path / "in.jpg", tmp_path / "out.jpg"
    Image.fromarray(cv2.GaussianBlur(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8), (0, 0), 6)).save(
        source, exif=exif
    )
    if command == "erase":
        args = ["erase", str(source), "--region", "4,4,10,10", "--backend", "cv2", "-o", str(output)]
        result = CliRunner().invoke(cli.main, args)
        assert result.exit_code == 0, result.output
    else:
        # Both commands publish through this one writer.
        cli._write_output_or_exit(output, cv2.imread(str(source), cv2.IMREAD_UNCHANGED), None, display_source=source)
    with Image.open(output) as written:
        assert written.getexif().get(0x0112) == orientation


def test_audio_metadata_json_remove_writes_the_clean_file(tmp_path, monkeypatch):
    source, output = tmp_path / "in.wav", tmp_path / "out.wav"
    source.write_bytes(b"RIFF")
    removed = SimpleNamespace(called=False)

    def remove(src, out, **_k):
        removed.called = True
        Path(out).write_bytes(b"clean")
        return audio.AudioMetadataResult(source=src, output=out, detected={"k": "v"}, remaining={})

    monkeypatch.setattr(audio, "inspect_audio_metadata", lambda p: audio.AudioMetadataReport(p, True, {"k": "v"}))
    monkeypatch.setattr(audio, "remove_audio_metadata", remove)
    args = ["audio", "metadata", str(source), "--check", "--json"]
    plain = CliRunner().invoke(cli.main, args)
    assert json.loads(plain.output)["markers"] == {"k": "v"}
    assert not removed.called
    result = CliRunner().invoke(cli.main, [*args, "--remove", "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["remaining"] == {}
    assert removed.called
    assert output.exists()
