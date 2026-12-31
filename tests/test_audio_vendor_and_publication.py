"""Regressions for audio vendor names, tonal gaps, benchmark verdicts, and publication."""

from __future__ import annotations

import shutil
import subprocess
import sys
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from remove_ai_watermarks import audio, metadata
from remove_ai_watermarks._internal import audio_io, audioseal

RATE = 16_000
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg required")


def _tone(seconds: float, freq: float = 3000.0, rate: int = RATE, amplitude: float = 0.125) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _noise(seconds: float, rate: int = RATE) -> np.ndarray:
    return (0.1 * np.random.default_rng(0).standard_normal(int(seconds * rate))).astype(np.float32)


def _write_wav(path: Path, samples: np.ndarray, rate: int = RATE) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


# --- e-01: vendor names ------------------------------------------------------


@pytest.mark.parametrize(
    ("markers", "expected"),
    [
        ({"ai_tool": "Google AI Studio", "synthid_watermark": "Google SynthID"}, "google_synthid"),
        ({"ai_tool": "Udio", "synthid_watermark": "Google SynthID"}, "google_synthid"),
        ({"issuer": "Google LLC", "ai_tool": "Google AI Studio", "ai_generated": "true"}, "google_synthid"),
        ({"issuer": "OpenAI", "ai_tool": "OpenAI Audio", "source_type": "trainedAlgorithmicMedia"}, "openai"),
        ({"audio_generator": "Example Studio"}, None),
        ({"claim_generator": "cartesian sunos audio"}, None),
        ({"issuer": "Udio"}, "udio"),
        ({"claim_generator": "Udio/1.0 c2pa-rs"}, "udio"),
        ({"claim_generator": "udio_v2"}, "udio"),
        ({"audio_generator": "Suno Studio"}, "suno"),
        ({"issuer": "Suno Inc"}, "suno"),
        ({"claim_generator": "SunoAI"}, "suno"),
        ({"claim_generator": "suno-v4"}, "suno"),
        ({"issuer": "Cartesia AI"}, "cartesia"),
        ({"issuer": "ElevenLabs"}, "elevenlabs"),
    ],
)
def test_vendor_names_match_whole_words_after_explicit_synthid(monkeypatch, markers, expected):
    from remove_ai_watermarks._internal import c2pa

    monkeypatch.setattr(c2pa, "markers_claim_ai", lambda m: bool({"ai_generated", "source_type"} & set(m)))
    assert audio._audio_metadata_vendor(markers) == expected


# --- e-02: verification outcome ----------------------------------------------


def _report(*detections: audio.AudioDetection) -> audio.AudioProvenanceReport:
    caveats = ("stationary tonal",) if any(d.status == "unverified" for d in detections) else ()
    return audio.AudioProvenanceReport(
        Path("x.wav"), "0" * 64, None, {}, audio._aggregate(detections), detections, caveats
    )


def _audioseal(*kinds: str, error: bool = False, start: int = 0) -> audio.AudioDetection:
    """One window per kind: n(egative), t(onal), p(ositive)."""
    readings = {
        "n": audioseal.AudioSealReading(0.0, 0.0, ()),
        "t": audioseal.AudioSealReading(0.0, 0.0, (), tonal_fraction=1.0, degenerate=True),
        "p": audioseal.AudioSealReading(0.9, 0.9, ()),
    }
    windows = tuple(
        audio._window_reading(start + i * RATE, start + (i + 1) * RATE, readings[k]) for i, k in enumerate(kinds)
    )
    if error:
        windows = (*windows, audio.AudioWindowReading(9 * RATE, 10 * RATE, None, "failed"))
    whole = audio._window_reading(0, len(kinds) * RATE, readings["t" if "t" in kinds else "n"])
    return audio.AudioDetection(
        "audioseal",
        0,
        audio._status(whole.reading, windows, (whole,)),
        whole.reading,
        windows,
        None,
        RATE,
        (whole,),
    )


def _other(status: str, scheme: str = "wavmark") -> audio.AudioDetection:
    return audio.AudioDetection(scheme, 0, status, None, ())


@pytest.mark.parametrize("scheme", ["wavmark", "perth"])
def test_preexisting_tonal_gap_does_not_veto_a_cleaned_scheme(scheme):
    before = _report(_audioseal("n", "t"), _other("detected", scheme))
    after = _report(_audioseal("n", "t"), _other("not_detected", scheme))

    assert audio.verification_outcome(before, after) is True
    # The gap stays visible and the file is never called fully negative.
    assert after.watermark_status == "unverified"
    assert after.caveats
    assert audio.verification_failure_reason(after) == audioseal.TONAL_UNVERIFIED_REASON


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        # A gap the source did not have, at another time, or next to a failed check.
        ((_audioseal("n", "n"), _other("detected")), (_audioseal("n", "t"), _other("not_detected")), None),
        ((_audioseal("t", "n"), _other("detected")), (_audioseal("n", "t"), _other("not_detected")), None),
        ((_audioseal("n", "t"), _other("detected")), (_audioseal("n", "t", error=True), _other("not_detected")), None),
        ((_audioseal("n", "t"), _other("detected")), (_other("unverified", "audioseal"), _other("not_detected")), None),
        # The source-positive check itself must be negative.
        ((_audioseal("n", "t"), _other("detected")), (_audioseal("n", "t"), _other("unverified")), None),
        ((_audioseal("n", "t"), _other("detected")), (_audioseal("n", "t"),), None),
        ((_audioseal("p", "t"),), (_audioseal("n", "t"),), None),
        # A gap entry beside a positive entry of the same check does not excuse it.
        ((_audioseal("n", "t"), _audioseal("p", "t")), (_audioseal("n", "t"),), None),
        # Any positive after processing rejects.
        ((_audioseal("n", "t"), _other("detected")), (_audioseal("p", "t"), _other("not_detected")), False),
        ((_audioseal("n", "t"), _other("detected")), (_audioseal("n", "t"), _other("detected")), False),
    ],
)
def test_other_unverified_or_positive_checks_still_reject(before, after, expected):
    assert audio.verification_outcome(_report(*before), _report(*after)) is expected


# --- e-03 / e-04: tonal mask -------------------------------------------------


@pytest.mark.parametrize("offset", [0.1, -0.5, 1e-4])
def test_constant_offset_is_silence_not_a_tone(offset):
    assert not audioseal.tonal_mask(np.full(2 * RATE, offset, dtype=np.float32)).any()


def test_resampled_offset_ripple_is_not_a_tone():
    signal = pytest.importorskip("scipy.signal")
    prepared = signal.resample_poly(np.full(2 * 44_100, 0.1, dtype=np.float32), 160, 441).astype(np.float32)
    assert not audioseal.tonal_mask(prepared).any()


@pytest.mark.parametrize("freq", [50.0, 60.0, 3000.0])
@pytest.mark.parametrize("offset", [0.0, 0.1])
def test_hum_and_offset_tones_stay_masked(freq, offset):
    assert audioseal.tonal_mask(_tone(2.0, freq=freq, amplitude=0.05) + np.float32(offset)).all()


@pytest.mark.parametrize("native_rate", [16_000, 24_000, 48_000])
def test_evidence_floor_counts_mask_samples_at_every_clock(native_rate):
    mask = np.ones(RATE, dtype=bool)
    mask[: int(0.15 * RATE)] = False
    short = audioseal._reading_from_probs(np.full(native_rate, 0.9), mask, ())
    assert short.degenerate is True

    mask[: int(0.30 * RATE)] = False
    assert audioseal._reading_from_probs(np.full(native_rate, 0.9), mask, ()).degenerate is False


@ffmpeg
def test_batch_failure_fallback_keeps_the_shared_mask(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    seen: list[tuple[int, int | None]] = []

    def failing_batch(*_args, **_kwargs):
        raise RuntimeError("batched inference failed")

    def fake_read(_detector, samples, *, mask=None):
        seen.append((len(samples), None if mask is None else len(mask)))
        return audioseal.AudioSealReading(0.0, 0.0, ())

    monkeypatch.setattr(audio.audioseal, "is_available", lambda: True)
    monkeypatch.setattr(audio.audioseal, "load_pinned_detector", object)
    monkeypatch.setattr(audio.audioseal, "read_batch", failing_batch)
    monkeypatch.setattr(audio.audioseal, "read", fake_read)
    path = tmp_path / "noise.wav"
    _write_wav(path, _noise(2.0, 48_000), 48_000)

    audio.identify_audio(path, scheme="audioseal")

    assert {n for n, _ in seen} >= {RATE, 48_000}
    assert all(mask_len is not None for _, mask_len in seen)
    assert {m for n, m in seen if n == 48_000} == {RATE}


# --- e-05: benchmark adapter -------------------------------------------------


def _scripts(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(SCRIPTS), *sys.path])


def test_benchmark_does_not_record_a_tone_as_not_detected(monkeypatch):
    _scripts(monkeypatch)
    import audioseal_oracle
    import watermark_benchmark as bench

    monkeypatch.setattr(bench, "_audioseal_detector", object)
    adapter = bench.default_adapters()["audioseal"]
    tonal = audioseal.AudioSealReading(0.0, 0.0, (), tonal_fraction=1.0, degenerate=True)

    def outcome(reading):
        monkeypatch.setattr(audioseal_oracle, "read", lambda *_a, **_k: reading)
        monkeypatch.setattr(
            audioseal_oracle, "detect_sample_array", lambda *_a: reading.label if reading.detected else None
        )
        return adapter.detect(Path("x"), np.zeros(8, dtype=np.float32))

    unverified = outcome(tonal)
    assert unverified.status == "error"
    assert unverified.error == audioseal.TONAL_UNVERIFIED_REASON
    assert bench._removal_record("removed", unverified)["status"] == "unmeasured"
    assert outcome(replace(tonal, frac_above_threshold=0.1, tonal_fraction=0.4, degenerate=False)).status == "error"
    assert outcome(audioseal.AudioSealReading(0.0, 0.0, ())).status == "not_detected"
    positive = outcome(audioseal.AudioSealReading(0.9, 0.9, (1, 0)))
    assert (positive.status, positive.label) == ("detected", "10")


# --- c23-01: external multistream verdict ------------------------------------


@ffmpeg
@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (("detected", "detected"), ("not_detected", "not_detected"), True),
        (("detected", "not_detected"), ("not_detected", "not_detected"), True),
        (("detected", "detected"), ("not_detected", "unverified"), None),
        (("detected", "unverified"), ("not_detected", "not_detected"), None),
        (("detected", "not_detected"), ("not_detected", "unverified"), None),
        (("detected", "not_detected"), ("not_detected", "detected"), False),
        (("not_detected", "not_detected"), ("not_detected", "not_detected"), None),
    ],
)
def test_external_multistream_needs_every_marked_stream_verified(tmp_path, monkeypatch, before, after, expected):
    _scripts(monkeypatch)
    import media_removal_benchmark as bench

    source, external = tmp_path / "source.wav", tmp_path / "ext"
    external.mkdir()
    _write_wav(source, _noise(1.0))
    _write_wav(external / "case.wav", 0.99 * _noise(1.0))

    def identify(path, *, stream, scheme):
        status = (before if Path(path) == source else after)[stream]
        return SimpleNamespace(watermark_status=status, detections=(_other(status),), stream=None)

    monkeypatch.setattr(bench.audio, "identify_audio", identify)
    monkeypatch.setattr(
        bench.video_audio, "stream_inventory", lambda _p: [{"index": i, "codec_type": "audio"} for i in range(2)]
    )
    monkeypatch.setattr(bench, "measure_fidelity", lambda *_a, **_k: audio.AudioFidelity(*_fidelity_args()))
    monkeypatch.setattr(bench, "audio_quality_passed", lambda *_a, **_k: True)
    monkeypatch.setattr(bench, "_try_perceptual_metrics", lambda *_a, **_k: (None, None))
    case = bench.RemovalBenchmarkCase(**_case_fields(bench, source))

    record = bench.evaluate_external_output_case(case, external)

    assert record["verified_removed"] is expected, record
    assert record["status"] == ("passed" if expected is True else "failed")
    assert record["per_stream_verification"]["1"]["after"] == after[1]


def _fidelity_args():
    import dataclasses

    return [0.0 for f in dataclasses.fields(audio.AudioFidelity) if f.default is dataclasses.MISSING]


def _case_fields(bench, source):
    import dataclasses

    values = {
        "case_id": "case",
        "surface": "video_audio_all_streams",
        "scheme": "wavmark",
        "method": "encodec",
        "source_path": source,
        "source_sha256": bench.sha256_file(source),
        "output_suffix": ".wav",
        "expected_outcome": "verified_removed",
    }
    for field in dataclasses.fields(bench.RemovalBenchmarkCase):
        if (
            field.name not in values
            and field.default is dataclasses.MISSING
            and field.default_factory is dataclasses.MISSING
        ):
            values[field.name] = None
    return values


# --- c04-01: publication -----------------------------------------------------


def _tagged_mp3(path: Path, **tags: str) -> Path:
    pairs = [item for key, value in tags.items() for item in ("-metadata", f"{key}={value}")]
    subprocess.run(  # noqa: S603 - Fixed local fixture encoder, no shell.
        [
            *(audio_io.require_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i"),
            *("sine=frequency=220:sample_rate=44100:duration=1", "-c:a", "libmp3lame", *pairs, str(path)),
        ],
        check=True,
    )
    return path


SUNO = "Made with Suno; created=2026-05-01T12:00:00Z; id=12345678-1234-5678-9abc-123456789abc"


@ffmpeg
def test_clean_tagged_input_is_copied_byte_for_byte(tmp_path, monkeypatch):
    for backend in (audio.audioseal, audio.wavmark, audio.perth, audio.silentcipher):
        monkeypatch.setattr(backend, "is_available", lambda: False)
    source = _tagged_mp3(tmp_path / "clean.mp3", title="Song", artist="Somebody")

    for index, include_invisible in enumerate((False, True)):
        target = tmp_path / f"out{index}.mp3"
        result = audio.remove_audio_all(source, target, include_invisible=include_invisible)
        assert result.output == target
        assert target.read_bytes() == source.read_bytes()

    stripped = audio.remove_audio_metadata(source, tmp_path / "stripped.mp3", keep_standard=False)
    assert b"Somebody" not in stripped.output.read_bytes()


@ffmpeg
def test_surviving_metadata_never_replaces_an_existing_output(tmp_path, monkeypatch):
    for backend in (audio.audioseal, audio.wavmark, audio.perth, audio.silentcipher):
        monkeypatch.setattr(backend, "is_available", lambda: False)
    source = _tagged_mp3(tmp_path / "suno.mp3", comment=SUNO)
    assert metadata.get_ai_metadata(source)
    monkeypatch.setattr(metadata, "remove_ai_metadata", lambda src, out, **_kw: Path(shutil.copyfile(src, out)))
    monkeypatch.setattr(audio.audio_io, "write_audio", lambda _info, out, _chunks: shutil.copyfile(source, out))

    for name in ("existing.mp3", "existing.flac"):
        target = tmp_path / "out" / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"keep me")
        with pytest.raises(RuntimeError, match="AI metadata remains"):
            audio.remove_audio_all(source, target, include_invisible=True)
        assert target.read_bytes() == b"keep me"
    with pytest.raises(RuntimeError, match="AI metadata remains"):
        audio.remove_audio_metadata(source, tmp_path / "out" / "new.mp3")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["existing.flac", "existing.mp3"]
