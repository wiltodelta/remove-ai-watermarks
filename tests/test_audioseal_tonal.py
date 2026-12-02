"""Stationary tonal audio is not AudioSeal evidence in either direction."""

from __future__ import annotations

import shutil
import wave

import numpy as np
import pytest

RATE = 16_000


def _tone(seconds: float, freq: float = 3000.0, rate: int = RATE, amplitude: float = 0.125) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _square(seconds: float, freq: float = 440.0, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.5 * np.sign(np.sin(2 * np.pi * freq * t))).astype(np.float32)


def _noise(seconds: float, rate: int = RATE, seed: int = 0) -> np.ndarray:
    return (0.1 * np.random.default_rng(seed).standard_normal(int(seconds * rate))).astype(np.float32)


def _held_note(seconds: float, rate: int = RATE) -> np.ndarray:
    """A decaying harmonic note: tonal like a tone, but not stationary."""
    t = np.arange(int(seconds * rate)) / rate
    note = sum(np.sin(2 * np.pi * 330 * k * t) / k for k in (1, 2, 3))
    return (0.3 * np.exp(-1.5 * t) * note).astype(np.float32)


def _write_wav(path, samples: np.ndarray, rate: int = RATE) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


class _AlwaysFires:
    """Stands in for the public detector, which reads unmarked tones as marked."""

    def __call__(self, wav, sample_rate):
        import torch

        probs = torch.full((wav.shape[0], wav.shape[-1]), 0.9)
        return torch.stack((1 - probs, probs), dim=1), torch.ones((wav.shape[0], 16))


def test_spectral_concentration_separates_tones_from_noise_and_handles_silence():
    from remove_ai_watermarks._internal.audioseal import TONAL_MIN_CONCENTRATION, spectral_concentration

    assert spectral_concentration(_tone(1.0)) > 0.999
    assert spectral_concentration(_square(1.0)) >= TONAL_MIN_CONCENTRATION
    assert spectral_concentration(_noise(1.0)) < 0.2
    with np.errstate(all="raise"):
        assert spectral_concentration(np.zeros(RATE, dtype=np.float32)) == 0.0


@pytest.mark.parametrize("signal", [_tone(2.0), _tone(2.0, freq=220.0), _square(2.0)])
def test_tonal_mask_covers_stationary_periodic_audio(signal):
    from remove_ai_watermarks._internal.audioseal import tonal_mask

    assert tonal_mask(signal).all()


@pytest.mark.parametrize(
    "signal",
    [np.zeros(2 * RATE, dtype=np.float32), _noise(2.0), _held_note(2.0), _tone(0.2)],
    ids=["silence", "noise", "decaying-note", "too-short"],
)
def test_tonal_mask_leaves_silence_noise_and_music_like_notes_assessable(signal):
    from remove_ai_watermarks._internal.audioseal import tonal_mask

    with np.errstate(all="raise"):
        assert not tonal_mask(signal).any()


def test_concentrated_but_unsteady_note_is_not_tonal():
    from remove_ai_watermarks._internal.audioseal import TONAL_MIN_CONCENTRATION, spectral_concentration, tonal_mask

    # As concentrated as a tone; only its changing envelope keeps it assessable.
    note = _held_note(2.0)
    assert spectral_concentration(note) >= TONAL_MIN_CONCENTRATION
    assert not tonal_mask(note).any()


def test_tonal_mask_is_local_to_the_tone():
    from remove_ai_watermarks._internal.audioseal import tonal_mask

    mask = tonal_mask(np.concatenate((_noise(1.0), _tone(1.0), _noise(1.0, seed=1))))
    assert not mask[: RATE - 1024].any()
    assert mask[RATE : 2 * RATE].all()
    assert not mask[2 * RATE + 1024 :].any()


def test_tonal_mask_reaches_a_tone_cut_by_the_window_edge():
    from remove_ai_watermarks._internal.audioseal import tonal_mask

    mask = tonal_mask(np.concatenate((_noise(0.5), _tone(0.5))))
    assert mask[RATE // 2 :].all()
    assert not mask[: RATE // 2 - 1024].any()


def test_tonal_readings_are_not_detections():
    pytest.importorskip("torch")
    from remove_ai_watermarks._internal import audioseal

    tone = audioseal.read(_AlwaysFires(), _tone(4.0))
    assert tone.degenerate is True
    assert tone.detected is False
    assert tone.complete is False
    assert tone.tonal_fraction == 1.0

    mixed = audioseal.read(_AlwaysFires(), np.concatenate((_tone(2.0), _noise(2.0))))
    assert mixed.detected is True
    assert mixed.complete is False
    assert 0.4 < mixed.tonal_fraction < 0.6

    noise = audioseal.read(_AlwaysFires(), _noise(2.0))
    assert noise.detected is True
    assert noise.complete is True


ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg required")


def _patch_detector(monkeypatch):
    pytest.importorskip("torch")
    from remove_ai_watermarks import audio

    monkeypatch.setattr(audio.audioseal, "is_available", lambda: True)
    monkeypatch.setattr(audio.audioseal, "load_pinned_detector", _AlwaysFires)
    return audio


@ffmpeg
@pytest.mark.parametrize("rate", [16_000, 44_100, 48_000])
def test_pure_tone_is_unverified_not_detected(tmp_path, monkeypatch, rate):
    audio = _patch_detector(monkeypatch)
    path = tmp_path / "tone.wav"
    _write_wav(path, _tone(4.0, rate=rate), rate)

    report = audio.identify_audio(path, scheme="audioseal")

    assert report.watermark_status == "unverified"
    assert report.detections
    for det in report.detections:
        assert det.status == "unverified"
        assert det.inapplicable is False
        assert det.windows
        assert all(w.unverified and not w.inapplicable and w.error is None for w in det.windows)
        assert all(w.reading is not None and w.reading.tonal_fraction == 1.0 for w in det.windows)
    assert {d.decoder_sample_rate for d in report.detections} == ({16_000, 48_000} if rate == 48_000 else {16_000})
    assert any("stationary tonal" in caveat for caveat in report.caveats)
    # Explained as tonal, not reported as a failed decoder check.
    assert audio.verification_failure_reason(report) == audio.audioseal.TONAL_UNVERIFIED_REASON


@ffmpeg
def test_auto_keeps_tonal_audioseal_checks_unverified(tmp_path, monkeypatch):
    from remove_ai_watermarks._internal import perth

    audio = _patch_detector(monkeypatch)
    monkeypatch.setattr(audio.wavmark, "is_available", lambda: False)
    monkeypatch.setattr(audio.perth, "is_available", lambda: True)
    monkeypatch.setattr(audio.perth, "load_model", object)
    monkeypatch.setattr(audio.perth, "read", lambda _m, _s: perth.PerthReading(0.0))
    path = tmp_path / "tone.wav"
    _write_wav(path, _tone(4.0))

    report = audio.identify_audio(path, scheme="auto")

    assert report.watermark_status == "unverified"
    assert any(d.scheme == "audioseal" and d.status == "unverified" for d in report.detections)


@ffmpeg
def test_mark_outside_the_tone_is_still_detected(tmp_path, monkeypatch):
    audio = _patch_detector(monkeypatch)
    path = tmp_path / "mixed.wav"
    _write_wav(path, np.concatenate((_tone(2.5), _noise(2.5))))

    report = audio.identify_audio(path, scheme="audioseal")

    assert report.watermark_status == "detected"
    (det,) = report.detections
    assert [w.reading is not None and w.reading.detected for w in det.windows][-2:] == [True, True]
    assert det.windows[0].unverified


@ffmpeg
def test_early_stop_ignores_tonal_windows(tmp_path, monkeypatch):
    audio = _patch_detector(monkeypatch)
    path = tmp_path / "tone.wav"
    _write_wav(path, _tone(3.0))

    report = audio.identify_audio(path, scheme="audioseal", _stop_on_detected=True)

    assert report.watermark_status == "unverified"
    assert all(len(d.windows) == 3 for d in report.detections)


def _pinned_weights_cached() -> bool:
    from remove_ai_watermarks._internal import audioseal

    if not audioseal.is_available():
        return False
    from huggingface_hub import try_to_load_from_cache

    return all(
        isinstance(
            try_to_load_from_cache(audioseal.HF_REPO, name, revision=audioseal.HF_REVISION),
            str,
        )
        for name in ("generator_base.pth", "detector_base.pth")
    )


@pytest.mark.skipif(not _pinned_weights_cached(), reason="requires cached pinned AudioSeal weights")
def test_public_detector_false_positive_on_tones_is_excluded():
    from remove_ai_watermarks._internal import audioseal

    generator, detector = audioseal.load_pinned_models()
    for tone in (_tone(4.0), _square(4.0)):
        (unmasked,) = audioseal.read_batch(detector, [tone], masks=[np.zeros(tone.size, dtype=bool)])
        assert unmasked.detected is True
        reading = audioseal.read(detector, tone)
        assert reading.degenerate is True
        assert reading.detected is False

    marked = audioseal.embed(generator, _noise(2.0), (1, 0) * 8)
    mixed = audioseal.read(detector, np.concatenate((_tone(2.0), marked)).astype(np.float32))
    assert mixed.detected is True
    assert mixed.complete is False


@ffmpeg
def test_per_window_fallback_also_excludes_tonal_windows(tmp_path, monkeypatch):
    audio = _patch_detector(monkeypatch)

    def failing_batch(*_args, **_kwargs):
        raise RuntimeError("batched inference failed")

    monkeypatch.setattr(audio.audioseal, "read_batch", failing_batch)
    path = tmp_path / "tone.wav"
    _write_wav(path, _tone(3.0))

    report = audio.identify_audio(path, scheme="audioseal")

    assert report.watermark_status == "unverified"
    (det,) = report.detections
    assert all(w.unverified for w in det.windows)
