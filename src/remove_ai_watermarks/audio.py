"""Audio provenance inspection and source-positive-gated spectral processing."""

from __future__ import annotations

import logging
import re
import shutil
from contextlib import closing
from dataclasses import dataclass, replace
from importlib import import_module
from math import gcd
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from remove_ai_watermarks import metadata
from remove_ai_watermarks._internal import (
    audio_codec,
    audio_dac,
    audio_io,
    audio_snac,
    audio_spectral,
    audioseal,
    perth,
    silentcipher,
    wavmark,
)
from remove_ai_watermarks._internal.audio_quality import (
    AudioFidelity,
    audio_quality_passed,
    measure_fidelity,
    sha256_file,
)
from remove_ai_watermarks._internal.utils import staged_sibling

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

    from numpy.typing import NDArray

from remove_ai_watermarks._internal.constants import (
    AUDIO_BANDWIDTHS_KBPS as AUDIO_BANDWIDTHS_KBPS,
)
from remove_ai_watermarks._internal.constants import (
    AUDIO_EXTENSIONS,
    AUDIO_LOSSY_OUTPUT_EXTENSIONS,
    AUDIO_METHODS,
    AUDIO_OUTPUT_EXTENSIONS,
    AUDIO_VENDORS,
    AUDIO_VOCODER_DEVICES,
    AudioDevice,
    AudioMethod,
    AudioProfile,
    AudioScheme,
    AudioVendor,
)
from remove_ai_watermarks._internal.constants import (
    AUDIO_PROFILES as AUDIO_PROFILES,
)
from remove_ai_watermarks._internal.constants import (
    AUDIO_SCHEMES as AUDIO_SCHEMES,
)

log = logging.getLogger(__name__)
AudioWatermarkStatus = Literal["detected", "not_detected", "unverified"]
AudioRemovalOutcome = Literal["verified_removed", "regenerated_unverified", "retained", "skipped"]
AudioAllOutcome = Literal["verified_removed", "regenerated_unverified", "retained", "preserved", "metadata_only"]
_NAMED_SCHEMES = ("audioseal", "wavmark", "perth", "silentcipher")
_AUTO_SCHEMES = ("audioseal", "wavmark", "perth")
_AUTO_PROFILES: dict[AudioScheme, tuple[AudioProfile, ...]] = {
    "audioseal": ("spectral", "combined"),
    "wavmark": ("encodec", "combined"),
    "perth": ("spectral", "combined"),
    "silentcipher": ("encodec", "combined"),
    "all": ("combined",),
    "auto": ("spectral", "combined"),
}
AudioModelReading = (
    audioseal.AudioSealReading
    | wavmark.WavMarkReading
    | wavmark.WavMarkSignatureReading
    | perth.PerthReading
    | silentcipher.SilentCipherReading
)
_MAX_WHOLE_SECONDS = 30
_MAX_WHOLE_VALUES = 16_000_000
_AUDIOSEAL_NATIVE_SAMPLE_RATES = (24_000, 48_000)


@dataclass(frozen=True)
class AudioWindowReading:
    """A decoder reading over native, half-open sample-frame bounds."""

    start_frame: int
    end_frame: int
    reading: AudioModelReading | None
    error: str | None = None
    inapplicable: bool = False
    # The reading is kept but is not evidence of absence: AudioSeal excluded a
    # stationary tonal span and the rest did not fire.
    unverified: bool = False


@dataclass(frozen=True)
class AudioDetection:
    """One compatible-model check, for a channel or the mono downmix."""

    scheme: str
    channel: int | Literal["mix"]
    status: AudioWatermarkStatus
    whole_clip: AudioModelReading | None
    windows: tuple[AudioWindowReading, ...]
    whole_clip_error: str | None = None
    decoder_sample_rate: int | None = None
    whole_segments: tuple[AudioWindowReading, ...] = ()
    inapplicable: bool = False


@dataclass(frozen=True)
class AudioProvenanceReport:
    """Metadata and named decoder evidence, without a general clean verdict."""

    source: Path
    sha256: str
    stream: audio_io.AudioStreamInfo
    metadata_markers: dict[str, str]
    watermark_status: AudioWatermarkStatus
    detections: tuple[AudioDetection, ...]
    caveats: tuple[str, ...]
    recommended_recipe: str | None = None
    is_ai_generated: Literal[True] | None = None
    confidence: Literal["high", "unknown"] = "unknown"
    platform: str | None = None
    has_ai_metadata: bool = False
    resolved_vendor: str | None = None
    invisible_watermark_hints: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        from remove_ai_watermarks._internal.c2pa import markers_claim_ai

        has_meta = bool(self.metadata_markers)
        claims_ai = markers_claim_ai(self.metadata_markers)
        vendor = self.resolved_vendor or _canonical_audio_vendor(None, self.metadata_markers)
        hints = self.invisible_watermark_hints or _audio_invisible_watermark_hints(self.metadata_markers, vendor=vendor)
        has_signal = claims_ai or self.watermark_status == "detected"
        is_ai: Literal[True] | None = True if (self.is_ai_generated or has_signal) else None
        conf: Literal["high", "unknown"] = "high" if is_ai else "unknown"
        plat = self.platform or (
            metadata.platform_from_container_metadata(self.metadata_markers) if claims_ai else None
        )
        object.__setattr__(self, "has_ai_metadata", has_meta)
        object.__setattr__(self, "is_ai_generated", is_ai)
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "platform", plat)
        object.__setattr__(self, "resolved_vendor", vendor)
        object.__setattr__(self, "invisible_watermark_hints", hints)


@dataclass(frozen=True)
class AudioMetadataReport:
    """AI metadata found in one supported audio container."""

    source: Path
    has_ai_metadata: bool
    markers: dict[str, str]


@dataclass(frozen=True)
class AudioMetadataResult:
    """Result of a verified metadata strip that preserves encoded audio."""

    source: Path
    output: Path
    detected: dict[str, str]
    remaining: dict[str, str]


def _canonical_audio_vendor(explicit_vendor: str | None, markers: dict[str, str]) -> str | None:
    if explicit_vendor is not None:
        return explicit_vendor
    meta_vendor = _audio_metadata_vendor(markers)
    if meta_vendor == "google_synthid":
        return "google"
    return meta_vendor


@dataclass(frozen=True)
class AudioRemovalResult:
    """A completed output or a no-target skip, with its verification scope."""

    source: Path
    output: Path | None
    frames_processed: int
    before: AudioProvenanceReport
    after: AudioProvenanceReport | None
    verified_removed: bool | None
    skipped: bool
    removed_markers: dict[str, str]
    method: str = "spectral"
    fidelity: AudioFidelity | None = None
    verification_scope: tuple[str, ...] = ()
    bandwidth_kbps: float | None = None
    vocoder_device: str | None = None
    quality_passed: bool | None = None
    resolved_vendor: str | None = None
    source_detected: bool = False
    regenerated: bool = False
    waveform_action: Literal["regenerated", "skipped"] = "skipped"
    removal_outcome: AudioRemovalOutcome = "skipped"

    def __post_init__(self) -> None:
        detected = self.before.watermark_status == "detected"
        regenerated = not self.skipped and self.output is not None
        action: Literal["regenerated", "skipped"] = "regenerated" if regenerated else "skipped"
        if not regenerated:
            outcome: AudioRemovalOutcome = "skipped"
        elif self.verified_removed is True:
            outcome = "verified_removed"
        elif self.verified_removed is False:
            outcome = "retained"
        else:
            outcome = "regenerated_unverified"
        vendor = self.resolved_vendor or self.before.resolved_vendor
        object.__setattr__(self, "resolved_vendor", vendor)
        object.__setattr__(self, "source_detected", detected)
        object.__setattr__(self, "regenerated", regenerated)
        object.__setattr__(self, "waveform_action", action)
        object.__setattr__(self, "removal_outcome", outcome)


@dataclass(frozen=True)
class AudioAllResult:
    """Result of verified AI metadata removal and optional audio-watermark processing."""

    source: Path
    output: Path
    detected_metadata: dict[str, str]
    remaining_metadata: dict[str, str]
    invisible_applied: bool
    invisible_result: AudioRemovalResult | None = None
    resolved_vendor: str | None = None
    source_detected: bool = False
    regenerated: bool = False
    waveform_action: Literal["regenerated", "transcoded", "preserved"] = "preserved"
    verified_removed: bool | None = None
    removal_outcome: AudioAllOutcome = "metadata_only"

    def __post_init__(self) -> None:
        inv = self.invisible_result
        regenerated = bool(self.invisible_applied and inv is not None and inv.regenerated)
        if regenerated and inv is not None and inv.removal_outcome != "skipped":
            action: Literal["regenerated", "transcoded", "preserved"] = "regenerated"
            outcome: AudioAllOutcome = inv.removal_outcome
            verified = inv.verified_removed
        elif inv is None:
            action = "preserved"
            outcome = "metadata_only"
            verified = None
        else:
            action = "transcoded" if self.source.suffix.lower() != self.output.suffix.lower() else "preserved"
            outcome = "preserved"
            verified = None
        vendor = (
            self.resolved_vendor
            or (inv.resolved_vendor if inv is not None else None)
            or _canonical_audio_vendor(None, self.detected_metadata)
        )
        detected = inv.source_detected if inv is not None else False
        object.__setattr__(self, "resolved_vendor", vendor)
        object.__setattr__(self, "source_detected", detected)
        object.__setattr__(self, "regenerated", regenerated)
        object.__setattr__(self, "waveform_action", action)
        object.__setattr__(self, "verified_removed", verified)
        object.__setattr__(self, "removal_outcome", outcome)


@dataclass(frozen=True)
class AudioBatchItem:
    """Outcome for one source in an audio batch."""

    source: Path
    output: Path | None
    mode: Literal["all", "metadata"]
    changed: bool
    invisible_applied: bool
    error: str | None = None


@dataclass(frozen=True)
class AudioBatchSummary:
    """Aggregate outcome for a sequential audio batch."""

    directory: Path
    output_directory: Path
    items: tuple[AudioBatchItem, ...]

    @property
    def processed(self) -> int:
        return sum(item.error is None for item in self.items)

    @property
    def failed(self) -> int:
        return sum(item.error is not None for item in self.items)

    @property
    def invisible_applied(self) -> int:
        return sum(item.invisible_applied for item in self.items)


class AudioVerificationIncomplete(RuntimeError):
    """The candidate retained a compatible mark or could not be fully checked."""

    def __init__(self, before: AudioProvenanceReport, after: AudioProvenanceReport, reason: str | None = None) -> None:
        self.before = before
        self.after = after
        message = "Audio watermark verification did not confirm removal; candidate was not published"
        super().__init__(message if reason is None else f"{message}. {reason}")


def _source(source: str | Path, stream: int) -> tuple[Path, audio_io.AudioStreamInfo]:
    path = Path(source).expanduser().resolve()
    info = audio_io.probe_audio(path, stream=stream)
    with path.open("rb") as handle:
        head = handle.read(12)
    # Apply existing structural walkers where available. Other audio formats
    # use ffprobe plus the decoder, rather than the image-format fallback.
    structured = {"wav", "mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm", "flv", "avi"}
    if structured.intersection(info.format_name.split(",")) and not head.startswith(b"RF64"):
        if reason := metadata.unreadable_reason(path):
            raise ValueError(f"cannot read {path.name}: {reason}")
    elif head.startswith(b"FORM") and len(head) == 12 and int.from_bytes(head[4:8], "big") + 8 > path.stat().st_size:
        raise ValueError(f"cannot read {path.name}: truncated AIFF container")
    return path, info


def _verified(window: AudioWindowReading) -> bool:
    return window.reading is not None and not window.unverified


def _status(
    whole: AudioModelReading | None,
    windows: tuple[AudioWindowReading, ...],
    whole_segments: tuple[AudioWindowReading, ...] = (),
) -> AudioWatermarkStatus:
    if (
        (whole is not None and whole.detected)
        or any(s.reading is not None and s.reading.detected for s in whole_segments)
        or any(w.reading is not None and w.reading.detected for w in windows)
    ):
        return "detected"
    whole_verified = (
        bool(whole_segments) and all(_verified(s) for s in whole_segments) if whole_segments else whole is not None
    )
    if whole_verified and windows and all(_verified(w) for w in windows):
        return "not_detected"
    return "unverified"


def _aggregate(detections: tuple[AudioDetection, ...]) -> AudioWatermarkStatus:
    if any(d.status == "detected" for d in detections):
        return "detected"
    if detections and all(d.status == "not_detected" for d in detections):
        return "not_detected"
    return "unverified"


def _model_samples(samples: NDArray[Any], sample_rate: int) -> NDArray[Any]:
    import numpy as np

    if sample_rate == audioseal.SAMPLE_RATE:
        return np.ascontiguousarray(samples, dtype=np.float32)
    factor = gcd(sample_rate, audioseal.SAMPLE_RATE)
    signal = import_module("scipy.signal")
    return np.asarray(
        signal.resample_poly(samples, audioseal.SAMPLE_RATE // factor, sample_rate // factor, axis=0), dtype=np.float32
    )


def _window_reading(
    start: int, end: int, reading: AudioModelReading | None, error: str | None = None, inapplicable: bool = False
) -> AudioWindowReading:
    """Build a decoder window, marking a kept reading that is not complete evidence."""
    unverified = reading is not None and not reading.assessable
    return AudioWindowReading(start, end, reading, error, inapplicable=inapplicable, unverified=unverified)


class _EarlyDetectedStop(Exception):
    """Internal signal to stop candidate post-verification on the first positive window."""


def _read_prepared_model(
    model: Any,
    prepared: NDArray[Any],
    raw_len: int,
    rate: int,
    scheme: str,
    *,
    tonal_mask: NDArray[Any] | None = None,
) -> tuple[AudioModelReading | None, str | None, bool]:
    if scheme in {"wavmark", "perth"} and len(prepared) < 16000:
        return None, "Audio is shorter than one complete model window", True
    try:
        if scheme == "audioseal" and tonal_mask is not None and accepts_kwarg(audioseal.read, "mask"):
            return audioseal.read(model, prepared, mask=tonal_mask), None, False
        decoder = {"audioseal": audioseal.read, "wavmark": wavmark.read, "perth": perth.read}[scheme]
        return decoder(model, prepared), None, False
    except RuntimeError as exc:
        log.warning(
            "Audio decoder check failed: scheme=%s sample_rate=%s sample_count=%s error=%s",
            scheme,
            rate,
            raw_len,
            exc,
        )
        return None, str(exc), False


def _read_model(
    model: Any, samples: NDArray[Any], rate: int, scheme: str, *, native_audioseal: bool = False
) -> tuple[AudioModelReading | None, str | None, bool]:
    if scheme == "silentcipher":
        try:
            return silentcipher.read(model, samples, sample_rate=rate), None, False
        except (RuntimeError, ValueError) as exc:
            log.warning(
                "SilentCipher check failed: scheme=%s sample_rate=%s sample_count=%s error=%s",
                scheme,
                rate,
                len(samples),
                exc,
            )
            return None, str(exc), False
    # AudioSeal 0.2 does not resample internally. Some encoders, including the
    # published LTX marker, stamp at the native sample clock instead of 16 kHz.
    prepared = samples if native_audioseal else _model_samples(samples, rate)
    return _read_prepared_model(model, prepared, len(samples), rate, scheme)


def _eval_openvoice_frames(
    model: Any,
    frames: NDArray[Any],
    info: audio_io.AudioStreamInfo,
) -> tuple[tuple[AudioDetection, ...], tuple[str, ...]]:
    channels: list[int | Literal["mix"]] = list(range(info.channels))
    if info.channels > 1:
        channels.append("mix")
    checks: list[AudioDetection] = []
    for channel in channels:
        mono = frames.mean(axis=1) if channel == "mix" else frames[:, channel]
        if len(mono) < wavmark.MIN_READ_SAMPLES:
            checks.append(
                AudioDetection(
                    "wavmark",
                    channel,
                    "unverified",
                    None,
                    (),
                    "Audio is shorter than one complete OpenVoice signature window",
                    info.sample_rate,
                    inapplicable=True,
                )
            )
            continue
        try:
            whole, fragments = wavmark.read_openvoice_default(model, mono)
        except (RuntimeError, ValueError) as exc:
            log.warning(
                "OpenVoice signature check failed: channel=%s sample_rate=%s sample_count=%s error=%s",
                channel,
                info.sample_rate,
                len(mono),
                exc,
            )
            checks.append(AudioDetection("wavmark", channel, "unverified", None, (), str(exc), info.sample_rate))
            continue
        windows = tuple(
            AudioWindowReading(item.start_samples[0], item.start_samples[0] + wavmark.MIN_READ_SAMPLES, item)
            for item in fragments
        )
        checks.append(
            AudioDetection(
                "wavmark", channel, _status(whole, windows), whole, windows, decoder_sample_rate=info.sample_rate
            )
        )
    notes = (
        "WavMark also checks the independently known OpenVoice default signature at its native sample offsets. "
        "Custom messages and shifted/resampled framing are outside this receiver. "
        "Provider identity and complete erasure remain unverified.",
        "Signature binomial tails are correlation diagnostics, not calibrated false-positive probabilities.",
    )
    return tuple(checks), notes


def _scan_audio(
    source: Path, info: audio_io.AudioStreamInfo, scheme: str
) -> tuple[tuple[AudioDetection, ...], tuple[str, ...]]:
    checks, notes = _scan_audio_multi(source, info, (scheme,))
    return checks, notes


_DEFAULT_SCAN_AUDIO = _scan_audio


def scan_openvoice_default(
    source: Path, info: audio_io.AudioStreamInfo
) -> tuple[tuple[AudioDetection, ...], tuple[str, ...]]:
    """Read only the OpenVoice prefix samples from ``source`` and evaluate the default signature."""
    import numpy as np

    model = wavmark.load_model()
    reader = audio_io.read_audio(source, info, chunk_frames=wavmark.OPENVOICE_PREFIX_SAMPLES)
    with closing(reader):
        frames = next(reader, np.empty((0, info.channels), dtype=np.float32))
    return _eval_openvoice_frames(model, frames, info)


_scan_openvoice_default = scan_openvoice_default


def _finalize_scheme_detections(
    scheme: str,
    *,
    native_audioseal: bool,
    info: audio_io.AudioStreamInfo,
    channels: list[int | Literal["mix"]],
    windows: dict[int | Literal["mix"], list[AudioWindowReading]],
    segments: dict[int | Literal["mix"], list[AudioWindowReading]],
) -> tuple[tuple[AudioDetection, ...], tuple[str, ...]]:
    multi_segment = False
    tonal = False
    detections: list[AudioDetection] = []
    for channel in channels:
        seg_tuple = tuple(segments[channel])
        if len(seg_tuple) > 1:
            multi_segment = True
        reading = next(
            (item.reading for item in seg_tuple if item.reading is not None and item.reading.detected),
            seg_tuple[0].reading if seg_tuple else None,
        )
        error = next((item.error for item in seg_tuple if item.error is not None), None)
        intervals = tuple(windows[channel])
        decoder_rate = None
        if scheme == "audioseal":
            decoder_rate = info.sample_rate if native_audioseal else audioseal.SAMPLE_RATE
        elif scheme == "silentcipher":
            decoder_rate = silentcipher.SAMPLE_RATE
        detections.append(
            AudioDetection(
                scheme,
                channel,
                _status(reading, intervals, seg_tuple),
                reading,
                intervals,
                error,
                decoder_rate,
                seg_tuple,
                inapplicable=bool(seg_tuple or intervals)
                and all(s.inapplicable for s in seg_tuple)
                and all(w.inapplicable for w in intervals),
            )
        )
        tonal = tonal or any(w.unverified for w in (*seg_tuple, *intervals))
    caveats = [
        f"{scheme} checks cover its pinned public model. "
        "Production-provider compatibility and general AI origin remain unverified."
    ]
    if scheme == "audioseal":
        caveats.append(
            "AudioSeal adds native-clock checks for calibrated 24 kHz and 48 kHz profiles alongside 16 kHz checks; "
            "other native clocks are outside this coverage. Each channel and clock is independent. "
            "A matching public-model mark does not identify LTX."
        )
    elif scheme == "silentcipher":
        caveats.append("SilentCipher checks use the pinned 44.1 kHz model, including for 16 kHz input audio.")
    if tonal:
        caveats.append(
            "AudioSeal readings exclude stationary tonal spans (pure tones, square or sawtooth waves), where the "
            "public detector fires on unmarked audio; checks covering those spans are unverified, not negative."
        )
    if multi_segment:
        caveats.append("Long-clip decoding used bounded overlapping segments alongside all sample windows.")
    if any(
        (not d.inapplicable) and (d.whole_clip_error or any(w.error and not w.inapplicable for w in d.windows))
        for d in detections
    ):
        caveats.append("Some decoder checks failed; those checks are unverified, not negative.")
    return tuple(detections), tuple(caveats)


class _WindowSegmentAccumulator:
    """Shared tail-padded window and bounded overlapping-segment feeder for one sample clock."""

    def __init__(
        self,
        *,
        channels: int,
        win_frames: int,
        max_seg_frames: int,
        on_window: Callable[[NDArray[Any], int, int], None],
        on_segment: Callable[[NDArray[Any] | None, int, int, bool], None],
    ) -> None:
        import numpy as np

        self._np = np
        self.win_frames = win_frames
        self.max_seg_frames = max_seg_frames
        self._on_window = on_window
        self._on_segment = on_segment
        self._prev = np.empty((0, channels), dtype=np.float32)
        self._count = 0
        self._seg_chunks: list[NDArray[Any]] = []
        self._seg_start = 0
        self._seg_len = 0
        self._win_count = 0
        self._single_bounds: tuple[int, int] | None = None
        self._seg_flushes = 0

    def _flush_segment(self) -> None:
        end_f = self._seg_start + self._seg_len
        reuse_single = (
            self._seg_flushes == 0 and self._win_count == 1 and self._single_bounds == (self._seg_start, end_f)
        )
        self._seg_flushes += 1
        if reuse_single:
            self._on_segment(None, self._seg_start, end_f, True)
            return
        block = self._seg_chunks[0] if len(self._seg_chunks) == 1 else self._np.concatenate(self._seg_chunks)
        self._on_segment(block, self._seg_start, end_f, False)

    def feed(self, frames: NDArray[Any]) -> None:
        window, start = frames, self._count
        if len(frames) < self.win_frames and len(self._prev):
            window = self._np.concatenate((self._prev[-(self.win_frames - len(frames)) :], frames))
            start = self._count + len(frames) - len(window)
        end = self._count + len(frames)
        if self._win_count == 0:
            self._single_bounds = (start, end)
        self._win_count += 1
        self._on_window(window, start, end)
        self._prev = frames
        self._count = end

        pending = frames
        while len(pending):
            if self._seg_len >= self.max_seg_frames:
                joined_seg = (
                    self._seg_chunks[0] if len(self._seg_chunks) == 1 else self._np.concatenate(self._seg_chunks)
                )
                self._seg_flushes += 1
                self._on_segment(joined_seg, self._seg_start, self._seg_start + len(joined_seg), False)
                overlap = joined_seg[-min(self.win_frames, max(0, self.max_seg_frames - 1), len(joined_seg)) :]
                self._seg_start = self._seg_start + len(joined_seg) - len(overlap)
                self._seg_chunks = [overlap] if len(overlap) else []
                self._seg_len = len(overlap)
            space = self.max_seg_frames - self._seg_len
            take = pending[:space]
            self._seg_chunks.append(take)
            self._seg_len += len(take)
            pending = pending[space:]

    def finish(self) -> None:
        if self._seg_len > 0:
            self._flush_segment()


def _scan_audio_multi(
    source: Path,
    info: audio_io.AudioStreamInfo,
    schemes: tuple[str, ...],
    *,
    _stop_on_detected: bool = False,
) -> tuple[tuple[AudioDetection, ...], tuple[str, ...]]:
    """Decode the audio stream once via ffmpeg and share resampled 16 kHz windows across active decoders."""
    import numpy as np

    if not schemes:
        return (), ()
    loaders = {
        "audioseal": audioseal.load_pinned_detector,
        "wavmark": wavmark.load_model,
        "perth": perth.load_model,
        "silentcipher": silentcipher.load_model,
    }
    models = {name: loaders[name]() for name in schemes}
    channels: list[int | Literal["mix"]] = list(range(info.channels))
    if info.channels > 1:
        channels.append("mix")

    one_sec_schemes = tuple(s for s in schemes if s != "silentcipher")
    has_audioseal = "audioseal" in one_sec_schemes
    other_1s_schemes = tuple(s for s in one_sec_schemes if s != "audioseal")
    has_native_audioseal = has_audioseal and info.sample_rate in _AUDIOSEAL_NATIVE_SAMPLE_RATES
    has_openvoice = "wavmark" in one_sec_schemes
    has_silentcipher = "silentcipher" in schemes

    clock_keys: list[tuple[str, bool]] = [(s, False) for s in one_sec_schemes]
    if has_native_audioseal:
        clock_keys.append(("audioseal", True))

    windows_1s: dict[tuple[str, bool], dict[int | Literal["mix"], list[AudioWindowReading]]] = {
        ck: {ch: [] for ch in channels} for ck in clock_keys
    }
    segments_1s: dict[tuple[str, bool], dict[int | Literal["mix"], list[AudioWindowReading]]] = {
        ck: {ch: [] for ch in channels} for ck in clock_keys
    }
    sc_windows: dict[int | Literal["mix"], list[AudioWindowReading]] = {ch: [] for ch in channels}
    sc_segments: dict[int | Literal["mix"], list[AudioWindowReading]] = {ch: [] for ch in channels}

    # Pending AudioSeal batch items:
    # (target_dict, clock_key, target_channels, start_f, end_f, raw_len, samples_1d, tonal_mask_16k)
    as_pending: list[
        tuple[
            dict[tuple[str, bool], dict[int | Literal["mix"], list[AudioWindowReading]]],
            tuple[str, bool],
            tuple[int | Literal["mix"], ...],
            int,
            int,
            int,
            NDArray[Any],
            NDArray[Any],
        ]
    ] = []

    def _flush_as_pending() -> None:
        if not as_pending:
            return
        batch_items = list(as_pending)
        as_pending.clear()
        try:
            readings = audioseal.read_batch(
                models["audioseal"], [it[6] for it in batch_items], batch_size=8, masks=[it[7] for it in batch_items]
            )
            for (target_d, ck, ch_list, s_f, e_f, _r_len, _arr, _mask), r in zip(batch_items, readings, strict=True):
                win_r = _window_reading(s_f, e_f, r)
                for ch in ch_list:
                    target_d[ck][ch].append(win_r)
                if _stop_on_detected and r.detected:
                    raise _EarlyDetectedStop
        except RuntimeError:
            for target_d, ck, ch_list, s_f, e_f, r_len, arr, mask in batch_items:
                r, err, inapp = _read_prepared_model(
                    models["audioseal"], arr, r_len, info.sample_rate, "audioseal", tonal_mask=mask
                )
                win_r = _window_reading(s_f, e_f, r, err, inapp)
                for ch in ch_list:
                    target_d[ck][ch].append(win_r)
                if _stop_on_detected and r is not None and r.detected:
                    raise _EarlyDetectedStop from None

    def _channel_groups(
        block: NDArray[Any],
    ) -> tuple[list[tuple[tuple[int | Literal["mix"], ...], NDArray[Any]]], NDArray[Any]]:
        if info.channels == 1:
            mono = block[:, 0]
            return ([((0,), mono)], _model_samples(mono[:, None], info.sample_rate))
        if info.channels == 2 and np.array_equal(block[:, 0], block[:, 1]):
            mono = block[:, 0]
            return ([((0, 1, "mix"), mono)], _model_samples(mono[:, None], info.sample_rate))
        cols = [block[:, idx] for idx in range(info.channels)]
        cols.append(block.mean(axis=1))
        mat = np.column_stack(cols)
        groups: list[tuple[tuple[int | Literal["mix"], ...], NDArray[Any]]] = [
            ((ch,), cols[pos]) for pos, ch in enumerate(channels)
        ]
        return groups, _model_samples(mat, info.sample_rate)

    def _eval_1s(
        target: dict[tuple[str, bool], dict[int | Literal["mix"], list[AudioWindowReading]]],
        block: NDArray[Any],
        start_f: int,
        end_f: int,
    ) -> None:
        groups, prep_mat = _channel_groups(block)
        raw_len = len(block)
        for pos, (ch_list, mono) in enumerate(groups):
            prep_16k = np.ascontiguousarray(prep_mat[:, pos], dtype=np.float32)
            for s in other_1s_schemes:
                r, err, inapp = _read_prepared_model(models[s], prep_16k, raw_len, info.sample_rate, s)
                win_r = _window_reading(start_f, end_f, r, err, inapp)
                for ch in ch_list:
                    target[(s, False)][ch].append(win_r)
                if _stop_on_detected and r is not None and r.detected:
                    raise _EarlyDetectedStop
            if has_audioseal:
                # One tonal mask per window, shared with the native-clock item of the same samples.
                tonal = audioseal.tonal_mask(prep_16k)
                as_pending.append((target, ("audioseal", False), ch_list, start_f, end_f, raw_len, prep_16k, tonal))
                if has_native_audioseal:
                    as_pending.append(
                        (
                            target,
                            ("audioseal", True),
                            ch_list,
                            start_f,
                            end_f,
                            raw_len,
                            np.ascontiguousarray(mono, dtype=np.float32),
                            tonal,
                        )
                    )
            if len(as_pending) >= (8 if not has_native_audioseal else 16):
                _flush_as_pending()
        if target is segments_1s:
            _flush_as_pending()

    def _on_1s_segment(block: NDArray[Any] | None, start_f: int, end_f: int, reuse_single: bool) -> None:
        _flush_as_pending()
        if reuse_single or block is None:
            for ck in clock_keys:
                for ch in channels:
                    segments_1s[ck][ch].append(windows_1s[ck][ch][0])
            return
        _eval_1s(segments_1s, block, start_f, end_f)

    def _eval_sc(
        target: dict[int | Literal["mix"], list[AudioWindowReading]],
        block: NDArray[Any],
        start_f: int,
        end_f: int,
    ) -> None:
        for ch in channels:
            mono = block.mean(axis=1) if ch == "mix" else block[:, ch]
            r, err, inapp = _read_model(models["silentcipher"], mono, info.sample_rate, "silentcipher")
            target[ch].append(_window_reading(start_f, end_f, r, err, inapp))
            if _stop_on_detected and r is not None and r.detected:
                raise _EarlyDetectedStop

    def _on_sc_segment(block: NDArray[Any] | None, start_f: int, end_f: int, reuse_single: bool) -> None:
        if reuse_single or block is None:
            for ch in channels:
                sc_segments[ch].append(sc_windows[ch][0])
            return
        _eval_sc(sc_segments, block, start_f, end_f)

    win_frames_1s = info.sample_rate
    acc_1s = (
        _WindowSegmentAccumulator(
            channels=info.channels,
            win_frames=win_frames_1s,
            max_seg_frames=min(
                _MAX_WHOLE_SECONDS * info.sample_rate,
                max(win_frames_1s, _MAX_WHOLE_VALUES // max(1, info.channels)),
            ),
            on_window=lambda w, s, e: _eval_1s(windows_1s, w, s, e),
            on_segment=_on_1s_segment,
        )
        if clock_keys
        else None
    )

    win_frames_sc = info.sample_rate * silentcipher.WINDOW_SECONDS
    acc_sc = (
        _WindowSegmentAccumulator(
            channels=info.channels,
            win_frames=win_frames_sc,
            max_seg_frames=min(
                _MAX_WHOLE_SECONDS * info.sample_rate,
                max(win_frames_sc, _MAX_WHOLE_VALUES // max(1, info.channels)),
            ),
            on_window=lambda w, s, e: _eval_sc(sc_windows, w, s, e),
            on_segment=_on_sc_segment,
        )
        if has_silentcipher
        else None
    )
    sc_buf: list[NDArray[Any]] = []
    sc_buf_len = 0

    ov_parts: list[NDArray[Any]] = []
    ov_len = 0

    read_chunk = win_frames_sc if (acc_sc is not None and acc_1s is None and not has_openvoice) else win_frames_1s
    early_stopped = False
    reader = audio_io.read_audio(source, info, chunk_frames=read_chunk)
    try:
        with closing(reader):
            for frames in reader:
                if not np.isfinite(frames).all():
                    raise ValueError("Audio input contains nonfinite samples")
                if has_openvoice and ov_len < wavmark.OPENVOICE_PREFIX_SAMPLES:
                    take_ov = frames[: wavmark.OPENVOICE_PREFIX_SAMPLES - ov_len]
                    ov_parts.append(take_ov)
                    ov_len += len(take_ov)

                if acc_1s is not None:
                    acc_1s.feed(frames)

                if acc_sc is not None:
                    if read_chunk == win_frames_sc:
                        acc_sc.feed(frames)
                    else:
                        rem_sc = frames
                        while len(rem_sc):
                            take_n = min(len(rem_sc), win_frames_sc - sc_buf_len)
                            sc_buf.append(rem_sc[:take_n])
                            sc_buf_len += take_n
                            rem_sc = rem_sc[take_n:]
                            if sc_buf_len == win_frames_sc:
                                acc_sc.feed(np.concatenate(sc_buf) if len(sc_buf) > 1 else sc_buf[0])
                                sc_buf = []
                                sc_buf_len = 0

        if acc_1s is not None:
            acc_1s.finish()
        _flush_as_pending()

        if acc_sc is not None:
            if sc_buf_len > 0:
                acc_sc.feed(np.concatenate(sc_buf) if len(sc_buf) > 1 else sc_buf[0])
            acc_sc.finish()
    except _EarlyDetectedStop:
        early_stopped = True
        as_pending.clear()

    all_detections: list[AudioDetection] = []
    all_caveats: list[str] = []
    for s in schemes:
        if s == "silentcipher":
            dets, notes = _finalize_scheme_detections(
                "silentcipher",
                native_audioseal=False,
                info=info,
                channels=channels,
                windows=sc_windows,
                segments=sc_segments,
            )
            all_detections.extend(dets)
            all_caveats.extend(notes)
            continue
        dets, notes = _finalize_scheme_detections(
            s,
            native_audioseal=False,
            info=info,
            channels=channels,
            windows=windows_1s[(s, False)],
            segments=segments_1s[(s, False)],
        )
        if s == "audioseal" and has_native_audioseal:
            nat_dets, nat_notes = _finalize_scheme_detections(
                "audioseal",
                native_audioseal=True,
                info=info,
                channels=channels,
                windows=windows_1s[("audioseal", True)],
                segments=segments_1s[("audioseal", True)],
            )
            dets = (*dets, *nat_dets)
            notes = tuple(dict.fromkeys((*notes, *nat_notes)))
        elif s == "wavmark" and not early_stopped:
            ov_arr = (
                np.concatenate(ov_parts)
                if len(ov_parts) > 1
                else (ov_parts[0] if ov_parts else np.empty((0, info.channels), dtype=np.float32))
            )
            sig_dets, sig_notes = _eval_openvoice_frames(models["wavmark"], ov_arr, info)
            dets = (*dets, *sig_dets)
            notes = (*notes, *sig_notes)
        all_detections.extend(dets)
        all_caveats.extend(notes)
    return tuple(all_detections), tuple(all_caveats)


_SHORT_AUDIO_VENDOR_RE = re.compile(r"(?<![^\W_])(cartesia|inworld|mirelo|suno|udio)(?:ai)?\d*(?![^\W_])")


def _audio_soft_binding_entries(markers: dict[str, str]) -> tuple[Any, ...]:
    if not markers or not (alg := markers.get("soft_binding_algorithm")):
        return ()
    from remove_ai_watermarks._internal.c2pa import soft_binding_registry_entries_in

    return soft_binding_registry_entries_in(alg.encode())


def _has_proprietary_audio_soft_binding_watermark(markers: dict[str, str]) -> bool:
    """Return True when AI-claiming C2PA declares a non-public watermark soft binding (never a fingerprint)."""
    from remove_ai_watermarks._internal.c2pa import markers_claim_ai

    if not markers_claim_ai(markers):
        return False
    entries = _audio_soft_binding_entries(markers)
    watermark_algs = [e.algorithm.casefold() for e in entries if e.kind == "watermark"]
    if not watermark_algs:
        return False
    public_tokens = ("audioseal", "wavmark", "perth", "silentcipher")
    return any(not any(tok in alg for tok in public_tokens) for alg in watermark_algs)


_AUDIO_VENDOR_WATERMARK_HINTS: dict[str, str] = {
    "google": "SynthID",
    "google_synthid": "SynthID",
    "producer": "SynthID",
    "elevenlabs": "ElevenLabs Audio Watermark",
    "cartesia": "Cartesia Sonic Watermark",
    "inworld": "Inworld TTS Watermark",
    "mirelo": "AudioSeal (Mirelo)",
    "amazon": "Amazon Nova Sonic Watermark",
}


def _audio_invisible_watermark_hints(
    markers: dict[str, str],
    *,
    vendor: str | None = None,
) -> tuple[str, ...]:
    """Name metadata-declared audio watermark schemes and policy hints without decoding samples."""
    if not markers:
        return ()
    from remove_ai_watermarks._internal.c2pa import c2pa_watermark_soft_binding_hints

    hints = c2pa_watermark_soft_binding_hints(markers)
    eff_vendor = _audio_metadata_vendor(markers) if vendor is None else vendor
    if eff_vendor is not None and (vendor_hint := _AUDIO_VENDOR_WATERMARK_HINTS.get(eff_vendor)):
        hints.add(vendor_hint)
    return tuple(sorted(hints))


AudioMetadataVendor = Literal[
    "elevenlabs",
    "google_synthid",
    "producer",
    "cartesia",
    "mirelo",
    "inworld",
    "bytedance",
    "amazon",
    "xai",
    "alibaba",
    "minimax",
    "meta",
    "microsoft",
    "resemble",
    "openai",
    "suno",
    "udio",
]

_UNCONDITIONAL_AUDIO_VENDOR_TOKENS: tuple[tuple[tuple[str, ...], AudioMetadataVendor], ...] = (
    (("elevenlabs", "eleven labs"), "elevenlabs"),
    (("producer.ai", "producer_ai", "google flow music"), "producer"),
    (("resemble", "chatterbox"), "resemble"),
    (("vibevoice", "vibe voice"), "microsoft"),
    (("seed audio", "seed-tts", "seed_audio", "byteplus", "volcengine", "dreamina"), "bytedance"),
    (("cosyvoice", "cozyvoice", "qwen audio", "qwen-tts", "alibaba", "tongyi"), "alibaba"),
    (("minimax", "hailuo", "speech-02"), "minimax"),
)

_CLAIMS_AI_AUDIO_VENDOR_TOKENS: tuple[tuple[tuple[str, ...], AudioMetadataVendor], ...] = (
    (("amazon", "bedrock", "nova sonic"), "amazon"),
    (("xai", "grok"), "xai"),
    (("meta platforms", "meta ai", "meta_ai", "meta media foundation", "muse video", "muse audio"), "meta"),
    (("openai",), "openai"),
    (("microsoft",), "microsoft"),
)

_TC260_AUDIO_VENDORS: dict[str, AudioMetadataVendor] = {
    "ByteDance": "bytedance",
    "Alibaba": "alibaba",
    "MiniMax": "minimax",
}


def _audio_metadata_vendor(markers: dict[str, str]) -> AudioMetadataVendor | None:
    """Identify AI-audio waveform vendors from pre-strip C2PA, TC260, or container metadata.

    An explicit Google SynthID marker wins over generator and editor names.
    Invalid C2PA credentials never resolve a C2PA-backed vendor.
    """
    if not markers:
        return None
    from remove_ai_watermarks._internal.c2pa import c2pa_info_has_invalid_credential, markers_claim_ai
    from remove_ai_watermarks._internal.constants import SYNTHID_EDIT_SIGNERS
    from remove_ai_watermarks._internal.tc260_producers import producer_for_code

    c2pa = {} if c2pa_info_has_invalid_credential(markers) else markers
    identity_text = " ".join(
        (
            c2pa.get("claim_generator", ""),
            c2pa.get("issuer", ""),
            c2pa.get("ai_tool", ""),
            c2pa.get("ai_disclosure", ""),
            markers.get("audio_generator", ""),
            markers.get("app_aigc", ""),
        )
    ).casefold()
    synthid_marker = c2pa.get("synthid_watermark", "").casefold()
    soft_binding_text = f"{c2pa.get('soft_binding_algorithm', '')} {c2pa.get('soft_binding', '')}".casefold()
    if "google" in synthid_marker or ("google" in soft_binding_text and "synthid" in soft_binding_text):
        return "google_synthid"
    # Whole words only: "udio" is inside "audio" and "studio". A trailing "AI"
    # ("SunoAI") and digits ("Suno4") are part of the same name.
    if (name := _SHORT_AUDIO_VENDOR_RE.search(identity_text)) is not None:
        return cast('Literal["cartesia", "inworld", "mirelo", "suno", "udio"]', name[1])
    for tokens, vendor in _UNCONDITIONAL_AUDIO_VENDOR_TOKENS:
        if any(t in identity_text for t in tokens):
            return vendor
    if "audioseal" in soft_binding_text:
        return "mirelo"
    if "perth" in soft_binding_text:
        return "resemble"
    if "wavmark" in soft_binding_text:
        return "microsoft"
    claims_ai = markers_claim_ai(markers)
    if claims_ai:
        if "xai_signature" in markers:
            return "xai"
        for tokens, vendor in _CLAIMS_AI_AUDIO_VENDOR_TOKENS:
            if any(t in identity_text for t in tokens):
                return vendor
        if "openai" in synthid_marker:
            return "openai"
    tc260_row = producer_for_code(markers.get("aigc_producer", ""))
    if tc260_row is not None and (tc_vendor := _TC260_AUDIO_VENDORS.get(tc260_row.vendor)):
        return tc_vendor
    has_google_identity = "google" in identity_text and not any(
        signer.decode("utf-8", errors="ignore").casefold() in identity_text for signer in SYNTHID_EDIT_SIGNERS
    )
    if has_google_identity and (synthid_marker or claims_ai):
        return "google_synthid"
    return None


audio_metadata_vendor = _audio_metadata_vendor

_CERTIFIED_AUTO_AUDIO_VENDORS: frozenset[str] = frozenset(
    {"google", "google_synthid", "elevenlabs", "producer", "meta"}
)
CERTIFIED_AUTO_AUDIO_VENDORS = _CERTIFIED_AUTO_AUDIO_VENDORS


def has_certified_auto_audio_target(
    markers: dict[str, str],
    *,
    vendor: str | None = None,
    watermark_status: AudioWatermarkStatus = "unverified",
) -> bool:
    """Return True when metadata names a certified auto-scrub audio vendor or proprietary watermark soft binding."""
    eff_vendor = _audio_metadata_vendor(markers) if vendor is None else vendor
    if eff_vendor in _CERTIFIED_AUTO_AUDIO_VENDORS:
        return True
    return watermark_status != "detected" and _has_proprietary_audio_soft_binding_watermark(markers)


def _can_use_dac(info: audio_io.AudioStreamInfo) -> bool:
    return (_is_mono_or_stereo(info) or _is_tagged_surround(info)) and audio_dac.is_available()


def should_auto_scrub_audio(
    before: AudioProvenanceReport,
    *,
    method: AudioMethod,
    explicit_vendor: str | None,
) -> bool:
    """Return True when provenance identifies a certified vendor or declared proprietary soft-binding watermark."""
    if method != "auto" or explicit_vendor is not None:
        return False
    if not has_certified_auto_audio_target(
        before.metadata_markers,
        vendor=before.resolved_vendor,
        watermark_status=before.watermark_status,
    ):
        return False
    return _can_use_dac(before.stream)


def resolve_audio_device(
    requested: AudioDevice,
    method: AudioProfile,
) -> Literal["cpu", "mps", "cuda"]:
    """Resolve ``auto`` to the fastest verified accelerator for neural audio codecs."""
    if requested != "auto":
        return requested
    if method == "spectral":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if method in {"dac", "snac"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        return "cpu"
    return "cpu"


def _recommend_audio_recipe(
    source: Path,
    *,
    info: audio_io.AudioStreamInfo,
    watermark_status: AudioWatermarkStatus,
    claims_ai: bool,
    vendor: str | None,
) -> str | None:
    """Suggest an explicit read-only audio cleaning command without claiming hidden marks exist."""
    in_ext = source.suffix.lower() or ".wav"
    out_ext = in_ext if in_ext in AUDIO_OUTPUT_EXTENSIONS else ".wav"
    is_synthid_vendor = vendor in {"google", "producer"} and _is_mono_or_stereo(info)
    if vendor == "elevenlabs" or is_synthid_vendor:
        method = "auto" if vendor == "elevenlabs" else "dac"
        perm = "" if watermark_status == "detected" else " --allow-unverified"
        return f"remove-ai-watermarks audio all input{in_ext} -o clean{out_ext} --invisible --method {method}{perm}"
    if watermark_status == "detected":
        return f"remove-ai-watermarks audio all input{in_ext} -o clean{out_ext} --invisible"
    if claims_ai:
        return f"remove-ai-watermarks audio metadata input{in_ext} --remove -o clean{in_ext}"
    return None


def identify_audio(
    source: str | Path,
    *,
    check_invisible: bool = True,
    stream: int = 0,
    scheme: AudioScheme = "audioseal",
    _metadata_markers: dict[str, str] | None = None,
    _stop_on_detected: bool = False,
) -> AudioProvenanceReport:
    """Inspect one audio track; missing decoders remain explicitly unverified.

    Track selection uses a zero-based audio ordinal. Channel checks and, for
    multichannel sources, a mono downmix are separate. Whole-clip decoding is
    bounded; skipping it never becomes a complete negative verdict. ``scheme="auto"``
    scans every installed compatible decoder without requiring absent optional extras.
    """
    if scheme not in _AUTO_PROFILES:
        raise ValueError("Audio scheme must be audioseal, wavmark, perth, silentcipher, all, or auto")
    path, info = _source(source, stream)
    digest = sha256_file(path)
    markers = dict(_metadata_markers) if _metadata_markers is not None else metadata.get_ai_metadata(path)
    detections: tuple[AudioDetection, ...] = ()
    caveats: list[str] = []
    availability = {
        "audioseal": audioseal.is_available,
        "wavmark": wavmark.is_available,
        "perth": perth.is_available,
        "silentcipher": silentcipher.is_available,
    }
    extras = {
        "audioseal": "audio-detect",
        "wavmark": "audio-wavmark",
        "perth": "audio-perth",
        "silentcipher": "audio-silentcipher",
    }
    if not check_invisible:
        caveats.append("Audio watermark decoding was skipped.")
    elif not audio_io.is_available() or not audio_spectral.is_available():
        caveats.append("Audio sample processing is unavailable; install remove-ai-watermarks[audio] and ffmpeg.")
    else:
        if scheme == "all":
            requested: tuple[str, ...] = _NAMED_SCHEMES
        elif scheme == "auto":
            sb_text = f"{markers.get('soft_binding_algorithm', '')} {markers.get('soft_binding', '')}".casefold()
            requested = (*_AUTO_SCHEMES, "silentcipher") if "silentcipher" in sb_text else _AUTO_SCHEMES
        else:
            requested = (scheme,)
        skipped_auto: list[str] = []
        active_names: list[str] = []
        by_scheme: dict[str, list[AudioDetection]] = {}
        for name in requested:
            if not availability[name]():
                if scheme == "auto":
                    skipped_auto.append(name)
                else:
                    caveats.append(f"{name} decoding is unavailable; install remove-ai-watermarks[{extras[name]}].")
                    if len(requested) > 1:
                        by_scheme[name] = [AudioDetection(name, 0, "unverified", None, ())]
                continue
            active_names.append(name)
        if _scan_audio is _DEFAULT_SCAN_AUDIO:
            checks, notes = _scan_audio_multi(path, info, tuple(active_names), _stop_on_detected=_stop_on_detected)
            for det in checks:
                by_scheme.setdefault(det.scheme, []).append(det)
            caveats.extend(notes)
        else:
            for name in active_names:
                checks, notes = _scan_audio(path, info, name)
                by_scheme[name] = list(checks)
                caveats.extend(notes)
        found = [det for name in requested for det in by_scheme.get(name, ())]
        if scheme == "auto":
            if len(skipped_auto) == len(requested):
                caveats.append("audioseal decoding is unavailable; install remove-ai-watermarks[audio-detect].")
            elif skipped_auto:
                caveats.append(
                    f"Auto audio inspection skipped uninstalled optional decoders: {', '.join(skipped_auto)}."
                )
            if any(not d.inapplicable for d in found):
                if any(d.inapplicable for d in found):
                    caveats.append(
                        "Auto audio inspection skipped checks whose minimum window (16000 samples / one second) "
                        "exceeds the clip duration."
                    )
                found = [d for d in found if not d.inapplicable]
        detections = tuple(found)
    if sha256_file(path) != digest:
        raise RuntimeError("Audio source changed during inspection")
    status = _aggregate(detections)
    from remove_ai_watermarks._internal.c2pa import markers_claim_ai

    claims_ai = markers_claim_ai(markers)
    vendor = _canonical_audio_vendor(None, markers)
    hints = _audio_invisible_watermark_hints(markers, vendor=vendor)
    if not claims_ai and status != "detected" and ("issuer" in markers or "actions" in markers):
        caveats.append(
            f"A C2PA manifest signed by {markers.get('issuer', 'an unregistered signer')} records "
            f"{markers.get('actions', 'no actions')} and no AI claim; "
            "that is unknown, not proof that the audio is clean."
        )
    recipe = _recommend_audio_recipe(
        path,
        info=info,
        watermark_status=status,
        claims_ai=claims_ai,
        vendor=vendor,
    )
    return AudioProvenanceReport(
        path,
        digest,
        info,
        markers,
        status,
        detections,
        tuple(caveats),
        recipe,
        resolved_vendor=vendor,
        invisible_watermark_hints=hints,
    )


def accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return whether ``fn`` accepts ``name`` either explicitly or via ``**kwargs``."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def clear_audio_model_caches() -> None:
    """Clear in-process caches of neural audio codecs and watermark detectors without running GC."""
    for mod in (audio_dac, audio_snac, audio_codec, audioseal, wavmark, perth, silentcipher):
        clear_fn = getattr(mod, "clear_model_cache", None)
        if callable(clear_fn):
            clear_fn()


def release_audio_models() -> None:
    """Release cached neural audio codecs and watermark detectors from CPU/GPU memory."""
    from remove_ai_watermarks._internal.utils import empty_accelerator_cache

    clear_audio_model_caches()
    empty_accelerator_cache()


def _missing_decoder_reason(report: AudioProvenanceReport) -> str | None:
    missing = [caveat for caveat in report.caveats if "decoding is unavailable; install " in caveat]
    return "; ".join(missing) if missing else None


def verification_failure_reason(report: AudioProvenanceReport) -> str | None:
    """Return a concise diagnostic when post-processing audio verification is incomplete."""
    if missing := _missing_decoder_reason(report):
        return missing
    if any(
        (not d.inapplicable)
        and (
            d.whole_clip_error
            or any(s.error and not s.inapplicable for s in d.whole_segments)
            or any(w.error and not w.inapplicable for w in d.windows)
        )
        for d in report.detections
    ):
        return "One or more audio decoder checks failed during output verification."
    if any(w.unverified for d in report.detections for w in (*d.whole_segments, *d.windows)):
        return audioseal.TONAL_UNVERIFIED_REASON
    return None


def _tonal_gap_bounds(detection: AudioDetection) -> set[tuple[str, int, int]]:
    return {
        (kind, item.start_frame, item.end_frame)
        for kind, items in (("whole", detection.whole_segments), ("window", detection.windows))
        for item in items
        if item.unverified
    }


def _is_preexisting_tonal_gap(before: list[AudioDetection], after: AudioDetection) -> bool:
    """Whether ``after`` is unverified only in tonal AudioSeal spans already unverified in the source."""
    if after.scheme != "audioseal" or not after.windows or not after.whole_segments or after.whole_clip_error:
        return False
    if not all(item.reading is not None for item in (*after.whole_segments, *after.windows)):
        return False
    return any(
        source.status == "unverified" and _tonal_gap_bounds(after) <= _tonal_gap_bounds(source) for source in before
    )


def verification_outcome(before: AudioProvenanceReport, after: AudioProvenanceReport) -> bool | None:
    """Return True only when every source-positive check has complete negative output coverage.

    Checks that were not source-positive must be negative too, except an AudioSeal
    check left open only by tonal spans that were already unverified in the source.
    ``after.watermark_status`` then stays ``unverified`` with its tonal caveat.
    """
    if after.watermark_status == "detected" or any(d.status == "detected" for d in after.detections):
        return False
    if before.watermark_status != "detected":
        return None
    before_by_key: dict[tuple[str, int | Literal["mix"], int | None], list[AudioDetection]] = {}
    for det in before.detections:
        before_by_key.setdefault((det.scheme, det.channel, det.decoder_sample_rate), []).append(det)
    applicable_after = [d for d in after.detections if not d.inapplicable]
    open_checks = [d for d in applicable_after if d.status != "not_detected"]
    if not applicable_after or (after.watermark_status != "not_detected" and not open_checks):
        return None
    if not all(
        _is_preexisting_tonal_gap(before_by_key.get((d.scheme, d.channel, d.decoder_sample_rate), []), d)
        for d in open_checks
    ):
        return None
    after_by_key: dict[tuple[str, int | Literal["mix"], int | None], list[AudioDetection]] = {}
    for det in applicable_after:
        after_by_key.setdefault((det.scheme, det.channel, det.decoder_sample_rate), []).append(det)
    source_positives = [d for d in before.detections if d.status == "detected"]
    if not source_positives:
        return None
    for pos in source_positives:
        matched = after_by_key.get((pos.scheme, pos.channel, pos.decoder_sample_rate))
        if not matched or any(item.status != "not_detected" for item in matched):
            return None
    return True


def _require_base_audio_runtime(method: str) -> None:
    if not audio_io.is_available() or not audio_spectral.is_available():
        extra = "audio-codec" if method in {"dac", "snac"} else "audio"
        raise ImportError(f"Audio processing requires 'remove-ai-watermarks[{extra}]' and ffmpeg")


def require_audio_profile_runtime(method: AudioProfile) -> None:
    """Ensure runtime dependencies for a concrete audio processing profile are installed."""
    if method in {"encodec", "combined"} and not audio_codec.is_available():
        raise ImportError("Neural audio processing requires remove-ai-watermarks[audio-codec]")
    if method == "dac" and not audio_dac.is_available():
        raise ImportError("DAC processing requires remove-ai-watermarks[audio-codec]")
    if method == "snac" and not audio_snac.is_available():
        raise ImportError("SNAC processing requires remove-ai-watermarks[audio-codec]")
    _require_base_audio_runtime(method)


_SURROUND_51_LAYOUTS: frozenset[str] = frozenset({"5.1", "5.1(side)"})
_SURROUND_71_LAYOUTS: frozenset[str] = frozenset({"7.1", "7.1(wide)", "7.1(wide-side)"})
_RAW_CODEC_PROFILES: frozenset[str] = frozenset({"dac", "snac"})


def _is_mono_or_stereo(info: audio_io.AudioStreamInfo) -> bool:
    return info.channel_layout in {"mono", "stereo"} and info.channels in (1, 2)


def _is_tagged_surround(info: audio_io.AudioStreamInfo) -> bool:
    return (info.channels == 6 and info.channel_layout in _SURROUND_51_LAYOUTS) or (
        info.channels == 8 and info.channel_layout in _SURROUND_71_LAYOUTS
    )


def can_dac_scrub_stream_layout(channels: int, channel_layout: str | None) -> bool:
    """Return True when channel count/layout is supported by DAC mono/stereo/tagged-surround scrubbing."""
    eff_layout = channel_layout or {1: "mono", 2: "stereo"}.get(channels)
    supported = (
        (channels in (1, 2) and eff_layout in {"mono", "stereo"})
        or (channels == 6 and eff_layout in _SURROUND_51_LAYOUTS)
        or (channels == 8 and eff_layout in _SURROUND_71_LAYOUTS)
    )
    return supported and audio_dac.is_available()


def validate_audio_stream_for_profile(info: audio_io.AudioStreamInfo, method: AudioProfile) -> None:
    """Validate channel layout for a selected audio profile."""
    if method in {"dac", "snac"}:
        label = "DAC" if method == "dac" else "SNAC"
        if not (_is_mono_or_stereo(info) or _is_tagged_surround(info)):
            raise ValueError(f"{label} requires a mono or stereo (or tagged 5.1/7.1) channel layout")


def normalize_audio_vendor(vendor: str | None) -> str | None:
    if vendor in (None, "auto"):
        return None
    if vendor not in AUDIO_VENDORS:
        expected = ", ".join(AUDIO_VENDORS)
        raise ValueError(f"Audio vendor must be one of: {expected}")
    return vendor


_normalize_audio_vendor = normalize_audio_vendor


def adaptive_auto_profiles(
    scheme: AudioScheme,
    before: AudioProvenanceReport,
    *,
    vendor: str | None = None,
) -> tuple[AudioProfile, ...]:
    """Select minimal-distortion candidate profiles matched to detected schemes and vendor cohorts."""
    explicit_vendor = _normalize_audio_vendor(vendor)
    resolved_vendor = explicit_vendor or before.resolved_vendor
    can_use_dac = _can_use_dac(before.stream)
    if resolved_vendor is not None:
        if resolved_vendor in {"google", "producer"}:
            return ("dac", "combined") if can_use_dac else ("dac",)
        if resolved_vendor in {
            "elevenlabs",
            "suno",
            "udio",
            "openai",
            "cartesia",
            "microsoft",
            "inworld",
            "bytedance",
            "amazon",
            "alibaba",
            "minimax",
        }:
            return ("dac", "encodec", "combined") if can_use_dac else ("encodec", "combined")
        if resolved_vendor == "meta":
            # A public-decoder match can coexist with Meta's proprietary audio signal.
            fallback: AudioProfile = "spectral" if before.watermark_status == "detected" else "encodec"
            return ("dac", fallback, "combined") if can_use_dac else (fallback, "combined")
        if resolved_vendor == "xai":
            return ("spectral", "dac", "combined") if can_use_dac else ("spectral", "combined")
        # Mirelo's mark (and C2PA AudioSeal soft bindings) is public AudioSeal.
        if resolved_vendor == "mirelo":
            return _AUTO_PROFILES["audioseal"]
        if resolved_vendor == "resemble":
            return ("dac", "spectral", "combined") if can_use_dac else ("spectral", "combined")
    if before.watermark_status != "detected" and _has_proprietary_audio_soft_binding_watermark(before.metadata_markers):
        return ("dac", "encodec", "combined") if can_use_dac else ("encodec", "combined")
    if scheme not in {"all", "auto"} or before.watermark_status != "detected":
        return _AUTO_PROFILES[scheme]
    detected = {item.scheme for item in before.detections if item.status == "detected"}
    if detected and detected <= {"audioseal", "perth"}:
        return ("spectral", "combined")
    if detected and detected <= {"wavmark", "silentcipher"}:
        return ("encodec", "combined")
    return ("combined",)


def enforce_audio_publication_gates(
    before: AudioProvenanceReport,
    after: AudioProvenanceReport,
    *,
    verified: bool | None,
    quality_ok: bool,
    force: bool = False,
    allow_unverified: bool = False,
    allow_positive: bool = False,
    allow_quality_override: bool = False,
) -> None:
    """Enforce post-processing decoder verification and model-free audio integrity gates."""
    if (verified is False and not (force or allow_positive)) or (verified is None and not (force or allow_unverified)):
        raise AudioVerificationIncomplete(before, after, verification_failure_reason(after))
    if not (force or allow_quality_override) and not quality_ok:
        raise AudioVerificationIncomplete(before, after, "Delivered audio failed the minimum quality gate")


def validate_audio_arguments(
    *,
    method: AudioMethod,
    scheme: AudioScheme,
    verify: bool,
    force: bool,
    bandwidth_kbps: float,
    vocoder_device: AudioDevice,
    allow_unverified: bool = False,
    vendor: str | None = None,
) -> tuple[AudioProfile, ...]:
    """Validate public audio processing arguments without requiring audio runtime dependencies."""
    explicit_vendor = _normalize_audio_vendor(vendor)
    if not verify and not (force or allow_unverified or explicit_vendor is not None):
        raise ValueError("Disabling verification requires force=True or allow_unverified=True")
    if method not in AUDIO_METHODS:
        raise ValueError("Audio method must be auto, spectral, encodec, combined, dac, or snac")
    if vocoder_device not in AUDIO_VOCODER_DEVICES:
        raise ValueError("Vocoder device must be auto, cpu, mps, or cuda")
    if vocoder_device not in {"auto", "cpu"} and method == "spectral":
        raise ValueError("A non-CPU vocoder device requires method=dac, snac, encodec, combined, or auto")
    if scheme not in _AUTO_PROFILES:
        raise ValueError("Audio scheme must be audioseal, wavmark, perth, silentcipher, all, or auto")
    if method in {"auto", "encodec", "combined"} and bandwidth_kbps not in AUDIO_BANDWIDTHS_KBPS:
        raise ValueError("EnCodec bandwidth must be 6, 12, or 24 kbps")
    return _AUTO_PROFILES[scheme] if method == "auto" else (method,)


def resolve_audio_profiles(
    *,
    method: AudioMethod,
    scheme: AudioScheme,
    verify: bool,
    force: bool,
    bandwidth_kbps: float,
    vocoder_device: AudioDevice,
    allow_unverified: bool = False,
    vendor: str | None = None,
) -> tuple[AudioProfile, ...]:
    """Validate public audio processing arguments and return candidate profiles."""
    profiles = validate_audio_arguments(
        method=method,
        scheme=scheme,
        verify=verify,
        force=force,
        bandwidth_kbps=bandwidth_kbps,
        vocoder_device=vocoder_device,
        allow_unverified=allow_unverified,
        vendor=vendor,
    )
    _require_base_audio_runtime(method)
    return profiles


def remove_audio_invisible(
    source: str | Path,
    output: str | Path,
    *,
    force: bool = False,
    verify: bool = True,
    stream: int = 0,
    method: AudioMethod = "auto",
    bandwidth_kbps: float = 24.0,
    scheme: AudioScheme = "audioseal",
    vocoder_device: AudioDevice = "auto",
    allow_unverified: bool = False,
    allow_positive: bool = False,
    allow_quality_override: bool = False,
    vendor: AudioVendor | None = None,
    preserve_hf_hz: float | None = None,
    max_duration_seconds: float | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
    low_memory: bool = False,
    before: AudioProvenanceReport | None = None,
) -> AudioRemovalResult:
    """Process audio and publish only a fully checked negative by default.

    Auto chooses a model-specific first profile and falls back to combined
    processing only after local verification fails. Each attempt uses the same
    hash-bound source report. ``allow_unverified=True`` authorizes processing
    without a local source-positive decoder and publishing an unverified output
    while keeping positive-detection and quality gates active; ``allow_positive=True``
    permits a still-positive output; ``allow_quality_override=True`` overrides a
    failed integrity gate; ``force=True`` remains an alias enabling all three.
    Output files (.wav, .flac, .mp3, .m4a, .ogg, .oga, .opus, .aac, .mka)
    discard metadata and preserve channel geometry.
    Auto routes ElevenLabs and Google SynthID metadata to DAC (44.1 kHz,
    3-codebook, with default 14 kHz high-frequency preservation on >= 44.1 kHz
    tracks) and falls back to SNAC/EnCodec/spectral as configured. Codec
    reconstruction does not guarantee voice identity.
    """
    explicit_vendor = _normalize_audio_vendor(vendor)
    eff_allow_unverified = allow_unverified or explicit_vendor is not None
    profiles = resolve_audio_profiles(
        method=method,
        scheme=scheme,
        verify=verify,
        force=force,
        bandwidth_kbps=bandwidth_kbps,
        vocoder_device=vocoder_device,
        allow_unverified=eff_allow_unverified,
        vendor=vendor,
    )
    target, original = Path(output).expanduser(), Path(source).expanduser().resolve()
    if target.resolve() == original or (target.exists() and target.samefile(original)):
        raise ValueError("Audio output must differ from the source")
    if max_duration_seconds is not None and max_duration_seconds <= 0.0:
        raise ValueError("max_duration_seconds must be positive")
    if progress_callback is not None:
        progress_callback("identify", 0.1)
    try:
        if before is not None:
            if Path(before.source).expanduser().resolve() != original or sha256_file(original) != before.sha256:
                raise ValueError("Supplied AudioProvenanceReport does not match the audio source")
        else:
            before = identify_audio(source, check_invisible=verify, stream=stream, scheme=scheme)
        if (
            max_duration_seconds is not None
            and before.stream.duration is not None
            and float(before.stream.duration) > max_duration_seconds
        ):
            dur_s = float(before.stream.duration)
            raise ValueError(f"Audio duration {dur_s:.2f}s exceeds max_duration_seconds={max_duration_seconds:.2f}s")
        if method == "auto":
            profiles = adaptive_auto_profiles(scheme, before, vendor=explicit_vendor)
        resolved_vendor = explicit_vendor or before.resolved_vendor
        if should_auto_scrub_audio(before, method=method, explicit_vendor=explicit_vendor):
            eff_allow_unverified = True
        eff_unverified = force or eff_allow_unverified
        if not (eff_unverified or allow_positive) and before.watermark_status != "detected":
            if progress_callback is not None:
                progress_callback("complete", 1.0)
            profile = profiles[0]
            return AudioRemovalResult(
                before.source,
                None,
                0,
                before,
                None,
                None,
                True,
                {},
                method=profile,
                bandwidth_kbps=bandwidth_kbps if profile in {"encodec", "combined"} else None,
                vocoder_device=vocoder_device if profile != "spectral" else None,
                resolved_vendor=resolved_vendor,
            )
        if (
            not verify
            or before.watermark_status != "detected"
            or (not eff_unverified and _missing_decoder_reason(before))
        ):
            profiles = profiles[:1]
        last: AudioVerificationIncomplete | None = None
        for index, profile in enumerate(profiles):
            is_last = index == len(profiles) - 1
            if progress_callback is not None:
                progress_callback("resynthesize", 0.35 + 0.45 * (index / max(len(profiles), 1)))
            try:
                result = _remove_audio_profile(
                    source,
                    output,
                    force=force and is_last,
                    verify=verify,
                    stream=stream,
                    method=profile,
                    bandwidth_kbps=bandwidth_kbps,
                    scheme=scheme,
                    _before=before,
                    vocoder_device=vocoder_device,
                    allow_unverified=eff_allow_unverified and is_last,
                    allow_positive=allow_positive and is_last,
                    allow_quality_override=allow_quality_override and is_last,
                    preserve_hf_hz=preserve_hf_hz,
                )
                if resolved_vendor is not None and result.resolved_vendor != resolved_vendor:
                    result = replace(result, resolved_vendor=resolved_vendor)
                if progress_callback is not None:
                    progress_callback("complete", 1.0)
                return result
            except AudioVerificationIncomplete as exc:
                last = exc
            except ImportError as exc:
                if last is not None:
                    raise AudioVerificationIncomplete(
                        last.before, last.after, f"Automatic fallback unavailable: {exc}"
                    ) from exc
                raise
        if last is None:
            raise RuntimeError("No audio processing profile was attempted")
        raise last
    finally:
        if low_memory:
            release_audio_models()


def _remove_audio_profile(
    source: str | Path,
    output: str | Path,
    *,
    force: bool = False,
    verify: bool = True,
    stream: int = 0,
    method: AudioProfile = "spectral",
    bandwidth_kbps: float = 24.0,
    scheme: AudioScheme = "audioseal",
    _before: AudioProvenanceReport | None = None,
    _skip_post_verify: bool = False,
    vocoder_device: AudioDevice = "auto",
    allow_unverified: bool = False,
    allow_positive: bool = False,
    allow_quality_override: bool = False,
    preserve_hf_hz: float | None = None,
) -> AudioRemovalResult:
    """Apply the selected audio profile and verify the saved candidate.

    The default requires a compatible source-positive decoder and publishes
    only a fully negative result under that decoder. ``force=True`` permits
    an unverified or still-positive candidate; the result never labels that
    outcome as verified removal. ``verify=False`` requires explicit force or
    ``allow_unverified=True``.
    Output is WAV, FLAC, MP3, M4A, OGG, or Opus, with metadata discarded during
    fresh encoding.
    """
    eff_unverified = force or allow_unverified
    eff_positive = force or allow_positive
    if not verify and not eff_unverified:
        raise ValueError("Disabling verification requires force=True or allow_unverified=True")
    if method not in AUDIO_PROFILES:
        raise ValueError("Audio method must be spectral, encodec, combined, dac, or snac")
    neural = method in {"encodec", "combined"}
    if neural and bandwidth_kbps not in AUDIO_BANDWIDTHS_KBPS:
        raise ValueError("EnCodec bandwidth must be 6, 12, or 24 kbps")
    resolved_device = resolve_audio_device(vocoder_device, method)
    require_audio_profile_runtime(method)
    target = Path(output).expanduser()
    original = Path(source).expanduser().resolve()
    if target.resolve() == original or (target.exists() and target.samefile(original)):
        raise ValueError("Audio output must differ from the source")
    before = (
        _before if _before is not None else identify_audio(source, check_invisible=verify, stream=stream, scheme=scheme)
    )
    validate_audio_stream_for_profile(before.stream, method)
    if not (eff_unverified or eff_positive) and before.watermark_status != "detected":
        return AudioRemovalResult(
            before.source,
            None,
            0,
            before,
            None,
            None,
            True,
            {},
            method=method,
            bandwidth_kbps=bandwidth_kbps if neural else None,
            vocoder_device=resolved_device if method in _RAW_CODEC_PROFILES else None,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    source_exceeded_full_scale = False

    def inputs() -> Generator[NDArray[Any], None, None]:
        nonlocal count, source_exceeded_full_scale
        import numpy as np

        reader = audio_io.read_audio(before.source, before.stream, chunk_frames=before.stream.sample_rate * 8)
        try:
            for frames in reader:
                count += len(frames)
                if not source_exceeded_full_scale and frames.size and float(np.max(np.abs(frames))) > 1.0:
                    source_exceeded_full_scale = True
                yield frames
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()

    def _guard_full_scale(chunks: Iterator[NDArray[Any]]) -> Generator[NDArray[Any], None, None]:
        import numpy as np

        for chunk in chunks:
            arr = np.asarray(chunk, dtype=np.float32)
            if not source_exceeded_full_scale and arr.size:
                peak = float(np.max(np.abs(arr)))
                if bool(np.isfinite(peak)) and 0.9999 < peak <= 1.35:
                    arr = (arr * (0.9999 / peak)).astype(np.float32, copy=False)
            yield arr

    with staged_sibling(target) as staged:
        transformed: Iterator[NDArray[Any]] = inputs()
        if method in {"spectral", "combined"}:
            transformed = audio_spectral.filter_audio_chunks(transformed, before.stream.sample_rate)
        if neural:
            if _is_tagged_surround(before.stream):
                transformed = _encodec_surround_track(
                    transformed,
                    before.stream.sample_rate,
                    bandwidth_kbps=bandwidth_kbps,
                    device=resolved_device,
                )
            else:
                stereo_mode: Literal["independent", "ms"] = "ms" if before.stream.channels == 2 else "independent"
                if resolved_device == "cpu":
                    transformed = audio_codec.resynthesize_chunks(
                        transformed,
                        before.stream.sample_rate,
                        bandwidth_kbps=bandwidth_kbps,
                        stereo_mode=stereo_mode,
                    )
                else:
                    transformed = audio_codec.resynthesize_chunks(
                        transformed,
                        before.stream.sample_rate,
                        bandwidth_kbps=bandwidth_kbps,
                        stereo_mode=stereo_mode,
                        device=resolved_device,
                    )
        if method == "dac":
            transformed = _dac_full_track(
                transformed, before.stream.sample_rate, resolved_device, preserve_hf_hz=preserve_hf_hz
            )
        if method == "snac":
            transformed = _snac_full_track(
                transformed, before.stream.sample_rate, resolved_device, preserve_hf_hz=preserve_hf_hz
            )
        frames_written = audio_io.write_audio(
            before.stream,
            staged,
            _guard_full_scale(transformed),
            bitexact=method in _RAW_CODEC_PROFILES and staged.suffix.lower() == ".wav",
        )
        if frames_written != count:
            raise RuntimeError("Audio processing changed the decoded sample-frame count")
        if _skip_post_verify:
            if sha256_file(before.source) != before.sha256:
                raise RuntimeError("Audio source changed during processing")
            return AudioRemovalResult(
                before.source,
                target,
                frames_written,
                before,
                None,
                None,
                False,
                before.metadata_markers,
                method=method,
                bandwidth_kbps=bandwidth_kbps if neural else None,
                vocoder_device=resolved_device if method in _RAW_CODEC_PROFILES else None,
            )
        after_kwargs: dict[str, Any] = {"check_invisible": verify, "scheme": scheme}
        if accepts_kwarg(identify_audio, "_stop_on_detected"):
            after_kwargs["_stop_on_detected"] = not eff_positive
        after = identify_audio(staged, **after_kwargs)
        _require_no_ai_metadata(after.metadata_markers)
        verified = verification_outcome(before, after)
        enforce_audio_publication_gates(
            before,
            after,
            verified=verified,
            quality_ok=True,
            force=force,
            allow_unverified=allow_unverified,
            allow_positive=allow_positive,
            allow_quality_override=allow_quality_override,
        )
        fidelity = measure_fidelity(before.source, before.stream, staged)
        quality_ok = audio_quality_passed(fidelity, lossy=staged.suffix.lower() in AUDIO_LOSSY_OUTPUT_EXTENSIONS)
        enforce_audio_publication_gates(
            before,
            after,
            verified=verified,
            quality_ok=quality_ok,
            force=force,
            allow_unverified=allow_unverified,
            allow_positive=allow_positive,
            allow_quality_override=allow_quality_override,
        )
        if sha256_file(before.source) != before.sha256:
            raise RuntimeError("Audio source changed during processing")
    after = replace(after, source=target)
    scope = tuple(sorted({d.scheme for d in before.detections + after.detections}))
    return AudioRemovalResult(
        before.source,
        target,
        frames_written,
        before,
        after,
        verified,
        False,
        before.metadata_markers,
        fidelity=fidelity,
        method=method,
        bandwidth_kbps=bandwidth_kbps if neural else None,
        vocoder_device=resolved_device if method in _RAW_CODEC_PROFILES else None,
        verification_scope=scope,
        quality_passed=quality_ok,
    )


missing_decoder_reason = _missing_decoder_reason
remove_audio_profile = _remove_audio_profile


def _lowpass_lfe_channel(lfe: NDArray[Any], sample_rate: int) -> NDArray[Any]:
    """Strip out-of-band watermark energy (>120 Hz) from LFE while preserving subwoofer bass."""
    import numpy as np

    signal: Any = import_module("scipy.signal")
    arr = np.asarray(lfe, dtype=np.float64)
    if arr.shape[0] <= 16 or sample_rate <= 300:
        return arr.astype(np.float32)
    sos = np.asarray(signal.butter(4, 120.0, btype="lowpass", fs=sample_rate, output="sos"), dtype=np.float64)
    pad = min(3 * (2 * len(sos) + 1), arr.shape[0] - 1)
    filtered = np.asarray(signal.sosfiltfilt(sos, arr, axis=0, padlen=pad), dtype=np.float64)
    return filtered.astype(np.float32)


def _transform_surround_stems(
    samples: NDArray[Any],
    sample_rate: int,
    stem_fn: Callable[[NDArray[Any]], NDArray[Any]],
) -> NDArray[Any]:
    """Decompose 5.1 (6ch) or 7.1 (8ch) into FL/FR, FC, LFE (<120 Hz), and surround M/S pairs."""
    import numpy as np

    ch = samples.shape[1]
    if ch in (1, 2):
        return np.asarray(stem_fn(samples), dtype=np.float32)
    if ch not in (6, 8):
        raise ValueError("Surround stem decomposition requires 6 (5.1) or 8 (7.1) channels")
    fl_fr = np.asarray(stem_fn(samples[:, 0:2]), dtype=np.float32)
    fc = np.asarray(stem_fn(samples[:, 2:3]), dtype=np.float32)
    lfe = _lowpass_lfe_channel(samples[:, 3:4], sample_rate)
    sur1 = np.asarray(stem_fn(samples[:, 4:6]), dtype=np.float32)
    if ch == 6:
        return np.concatenate((fl_fr, fc, lfe, sur1), axis=1).astype(np.float32, copy=False)
    sur2 = np.asarray(stem_fn(samples[:, 6:8]), dtype=np.float32)
    return np.concatenate((fl_fr, fc, lfe, sur1, sur2), axis=1).astype(np.float32, copy=False)


def _encodec_surround_track(
    chunks: Iterator[NDArray[Any]],
    sample_rate: int,
    *,
    bandwidth_kbps: float,
    device: str = "cpu",
) -> Iterator[NDArray[Any]]:
    """Apply M/S EnCodec across tagged 5.1 or 7.1 surround stems."""

    def _stem(part: NDArray[Any]) -> NDArray[Any]:
        mode: Literal["independent", "ms"] = "ms" if part.shape[1] == 2 else "independent"
        if device == "cpu":
            return audio_codec.resynthesize(part, sample_rate, bandwidth_kbps=bandwidth_kbps, stereo_mode=mode)
        return audio_codec.resynthesize(
            part,
            sample_rate,
            bandwidth_kbps=bandwidth_kbps,
            stereo_mode=mode,
            device=device,
        )

    yield from _stream_neural_track(
        chunks,
        sample_rate,
        "EnCodec",
        lambda samples: _transform_surround_stems(samples, sample_rate, _stem),
        allow_surround=True,
    )


def _surround_codec_full_track(
    chunks: Iterator[NDArray[Any]],
    sample_rate: int,
    label: str,
    resynthesize_fn: Callable[..., Any],
    device: str = "cpu",
    *,
    preserve_hf_hz: float | None = None,
) -> Iterator[NDArray[Any]]:
    eff_hf = 14000.0 if (preserve_hf_hz is None and sample_rate >= 44100) else preserve_hf_hz

    def _stem(part: NDArray[Any]) -> NDArray[Any]:
        kwargs: dict[str, Any] = {"local_files_only": False}
        if device != "cpu":
            kwargs["device"] = device
        if eff_hf is not None:
            kwargs["preserve_hf_hz"] = eff_hf
        return resynthesize_fn(part, sample_rate, **kwargs)

    yield from _stream_neural_track(
        chunks,
        sample_rate,
        label,
        lambda samples: _transform_surround_stems(samples, sample_rate, _stem),
        allow_surround=True,
    )


def _dac_full_track(
    chunks: Iterator[NDArray[Any]],
    sample_rate: int,
    device: str = "cpu",
    *,
    preserve_hf_hz: float | None = None,
) -> Iterator[NDArray[Any]]:
    """Apply the 44.1 kHz DAC profile across mono, stereo, 5.1, or 7.1 tracks on the selected device."""
    yield from _surround_codec_full_track(
        chunks, sample_rate, "DAC", audio_dac.resynthesize, device, preserve_hf_hz=preserve_hf_hz
    )


def _snac_full_track(
    chunks: Iterator[NDArray[Any]],
    sample_rate: int,
    device: str = "cpu",
    *,
    preserve_hf_hz: float | None = None,
) -> Iterator[NDArray[Any]]:
    """Apply the 44.1 kHz multi-scale SNAC profile across mono, stereo, 5.1, or 7.1 tracks."""
    yield from _surround_codec_full_track(
        chunks, sample_rate, "SNAC", audio_snac.resynthesize, device, preserve_hf_hz=preserve_hf_hz
    )


def _stream_neural_track(
    chunks: Iterator[NDArray[Any]],
    sample_rate: int,
    label: str,
    transform: Callable[[NDArray[Any]], NDArray[Any]],
    *,
    allow_surround: bool = False,
) -> Iterator[NDArray[Any]]:
    """Run single-pass resynthesis up to 30 s, and raised-cosine overlap windows on longer audio."""
    from collections import deque

    import numpy as np

    allowed_channels = (1, 2, 6, 8) if allow_surround else (1, 2)
    pending: deque[NDArray[Any]] = deque()
    buffered_frames = 0
    channels: int | None = None
    eof = False

    def _pull_one() -> bool:
        nonlocal buffered_frames, channels, eof
        if eof:
            return False
        try:
            chunk = next(chunks)
        except StopIteration:
            eof = True
            return False
        if chunk.ndim != 2 or chunk.shape[1] not in allowed_channels:
            expected = "mono, stereo, 5.1, or 7.1" if allow_surround else "mono or stereo"
            raise ValueError(f"{label} processing requires {expected}")
        if channels is None:
            channels = int(chunk.shape[1])
        elif int(chunk.shape[1]) != channels:
            raise ValueError(f"{label} processing requires a constant channel count")
        if len(chunk):
            pending.append(np.asarray(chunk, dtype=np.float32))
            buffered_frames += len(chunk)
        return True

    def _pop_frames(target_frames: int) -> NDArray[Any]:
        nonlocal buffered_frames
        parts: list[NDArray[Any]] = []
        remaining = target_frames
        while remaining > 0 and pending:
            head = pending[0]
            if len(head) <= remaining:
                parts.append(pending.popleft())
                buffered_frames -= len(head)
                remaining -= len(head)
            else:
                parts.append(head[:remaining])
                pending[0] = head[remaining:]
                buffered_frames -= remaining
                remaining = 0
        return np.concatenate(parts, axis=0)

    try:
        if not _pull_one() or channels is None or buffered_frames == 0:
            raise ValueError(f"{label} requires nonempty audio")
        whole_limit = min(_MAX_WHOLE_SECONDS * sample_rate, max(1, _MAX_WHOLE_VALUES // channels))
        while buffered_frames <= whole_limit and _pull_one():
            pass

        if eof and buffered_frames <= whole_limit:
            yield np.asarray(transform(_pop_frames(buffered_frames)), dtype=np.float32)
            return

        window_frames = min(20 * sample_rate, max(4, whole_limit * 2 // 3))
        overlap_frames = max(1, min(2 * sample_rate, window_frames // 4))
        fade_in = (
            0.5 - 0.5 * np.cos(np.pi * np.arange(1, overlap_frames + 1, dtype=np.float32) / (overlap_frames + 1))
        )[:, None]
        fade_out = 1.0 - fade_in

        prev_tail: NDArray[Any] | None = None
        in_overlap: NDArray[Any] | None = None
        while True:
            need = window_frames + overlap_frames if in_overlap is None else window_frames
            while buffered_frames < need and _pull_one():
                pass
            if buffered_frames == 0:
                if prev_tail is not None:
                    yield prev_tail
                return
            step_in = _pop_frames(min(need, buffered_frames))
            win_in = step_in if in_overlap is None else np.concatenate((in_overlap, step_in), axis=0)
            win_out = np.asarray(transform(win_in), dtype=np.float32)
            if win_out.shape != win_in.shape:
                raise RuntimeError(f"{label} returned invalid window shape {win_out.shape}")
            if prev_tail is None:
                head = win_out
            else:
                blended = np.asarray(prev_tail * fade_out + win_out[:overlap_frames] * fade_in, dtype=np.float32)
                head = np.concatenate((blended, win_out[overlap_frames:]), axis=0)
            if eof and buffered_frames == 0:
                yield head
                return
            yield head[:-overlap_frames]
            prev_tail = win_out[-overlap_frames:]
            in_overlap = win_in[-overlap_frames:]
    finally:
        close = getattr(chunks, "close", None)
        if callable(close):
            close()


def _audio_source(source: str | Path) -> Path:
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Audio source must be a file: {path}")
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        supported = ", ".join(sorted(AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio format {path.suffix or '<none>'}; expected one of: {supported}")
    if (reason := metadata.unreadable_reason(path)) is not None:
        raise ValueError(f"Cannot read audio {path}: {reason}")
    return path


def _audio_metadata_output(source: Path, output: str | Path | None) -> Path:
    path = Path(output).expanduser() if output is not None else source.with_stem(source.stem + "_clean")
    if path.suffix.lower() != source.suffix.lower():
        raise ValueError(
            f"Audio metadata output container must match the source ({source.suffix}); "
            f"metadata removal does not change containers to {path.suffix or '<none>'}"
        )
    if path.resolve() == source.resolve() or (path.exists() and path.samefile(source)):
        raise ValueError("Audio metadata removal requires a distinct output path")
    return path


def inspect_audio_metadata(source: str | Path) -> AudioMetadataReport:
    """Inspect supported AI-provenance metadata in an audio container."""
    source_path = _audio_source(source)
    markers = metadata.get_ai_metadata(source_path)
    return AudioMetadataReport(
        source=source_path,
        has_ai_metadata=bool(markers),
        markers=markers,
    )


def remove_audio_metadata(
    source: str | Path,
    output: str | Path | None = None,
    *,
    keep_standard: bool = True,
    _detected_metadata: dict[str, str] | None = None,
) -> AudioMetadataResult:
    """Remove AI metadata from an audio container without re-encoding audio samples.

    The default output is ``<source_stem>_clean<source_suffix>``. A separate
    output path is required so the operation never overwrites the original file.
    A source without AI metadata is copied byte-for-byte unless ``keep_standard`` is
    off. Nothing is written to the output path when AI metadata survives.
    """
    source_path = _audio_source(source)
    output_path = _audio_metadata_output(source_path, output)
    detected = metadata.get_ai_metadata(source_path) if _detected_metadata is None else _detected_metadata
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with staged_sibling(output_path) as staged:
        if detected or not keep_standard:
            _, remaining = metadata.strip_and_verify(source_path, staged, keep_standard=keep_standard)
        else:
            shutil.copyfile(source_path, staged)
            remaining = metadata.get_ai_metadata(staged)
        _require_no_ai_metadata(remaining)
    return AudioMetadataResult(
        source=source_path,
        output=output_path,
        detected=detected,
        remaining=remaining,
    )


def _require_no_ai_metadata(remaining: dict[str, str]) -> None:
    if remaining:
        raise RuntimeError(f"AI metadata remains in the processed audio: {sorted(remaining)}")


def _transcode_clean_audio(source: Path, target: Path, *, stream: int = 0) -> None:
    """Write a metadata-free audio copy when output container differs from source."""
    info = audio_io.probe_audio(source, stream=stream)
    target.parent.mkdir(parents=True, exist_ok=True)
    with staged_sibling(target) as staged, closing(audio_io.read_audio(source, info)) as reader:
        audio_io.write_audio(info, staged, reader)
        _require_no_ai_metadata(metadata.get_ai_metadata(staged))


def remove_audio_all(
    source: str | Path,
    output: str | Path | None = None,
    *,
    include_invisible: bool = False,
    force: bool = False,
    verify: bool = True,
    stream: int = 0,
    method: AudioMethod = "auto",
    bandwidth_kbps: float = 24.0,
    scheme: AudioScheme = "auto",
    vocoder_device: AudioDevice = "auto",
    keep_standard: bool = True,
    allow_unverified: bool = False,
    allow_positive: bool = False,
    allow_quality_override: bool = False,
    vendor: AudioVendor | None = None,
    preserve_hf_hz: float | None = None,
    low_memory: bool = False,
    before: AudioProvenanceReport | None = None,
) -> AudioAllResult:
    """Remove AI metadata and optionally process compatible invisible audio watermarks.

    When ``include_invisible=False`` (default) and no explicit ``vendor`` cohort is
    supplied, strips AI metadata losslessly without re-encoding audio packets. Naming
    an explicit ``vendor`` cohort implies running the invisible waveform stage just
    like ``--vendor`` on images. When ``include_invisible=True``, inspects compatible
    audio watermark decoders (default ``scheme="auto"`` across installed public models)
    and removes detected marks; if no compatible source-positive mark is found and
    ``force=False``, falls back to lossless metadata stripping when the output container
    matches the source (or clean transcoding when an explicit cross-format output was
    requested), always delivering a metadata-clean output file.
    """
    source_path = _audio_source(source)
    explicit_vendor = _normalize_audio_vendor(vendor)
    if not (include_invisible or explicit_vendor is not None):
        meta_res = remove_audio_metadata(source_path, output, keep_standard=keep_standard)
        return AudioAllResult(
            source=source_path,
            output=meta_res.output,
            detected_metadata=meta_res.detected,
            remaining_metadata=meta_res.remaining,
            invisible_applied=False,
            invisible_result=None,
        )

    resolve_audio_profiles(
        method=method,
        scheme=scheme,
        verify=verify,
        force=force,
        bandwidth_kbps=bandwidth_kbps,
        vocoder_device=vocoder_device,
        allow_unverified=allow_unverified or explicit_vendor is not None,
        vendor=vendor,
    )
    if output is not None:
        target = Path(output).expanduser()
    elif source_path.suffix.lower() in AUDIO_OUTPUT_EXTENSIONS:
        target = source_path.with_stem(source_path.stem + "_clean")
    else:
        target = source_path.with_name(source_path.stem + "_clean.wav")
    if target.suffix.lower() not in AUDIO_OUTPUT_EXTENSIONS:
        supported = ", ".join(AUDIO_OUTPUT_EXTENSIONS)
        raise ValueError(f"Audio output format must be one of: {supported}")
    if target.resolve() == source_path.resolve() or (target.exists() and target.samefile(source_path)):
        raise ValueError("Audio output must differ from the source")

    inv_res = remove_audio_invisible(
        source_path,
        target,
        force=force,
        verify=verify,
        stream=stream,
        method=method,
        bandwidth_kbps=bandwidth_kbps,
        scheme=scheme,
        vocoder_device=vocoder_device,
        allow_unverified=allow_unverified,
        allow_positive=allow_positive,
        allow_quality_override=allow_quality_override,
        vendor=vendor,
        preserve_hf_hz=preserve_hf_hz,
        low_memory=low_memory,
        before=before,
    )
    detected_metadata = dict(inv_res.before.metadata_markers)
    if not inv_res.skipped and inv_res.output is not None:
        remaining = (
            dict(inv_res.after.metadata_markers)
            if inv_res.after is not None
            else metadata.get_ai_metadata(inv_res.output)
        )
        return AudioAllResult(
            source=source_path,
            output=inv_res.output,
            detected_metadata=detected_metadata,
            remaining_metadata=remaining,
            invisible_applied=True,
            invisible_result=inv_res,
        )

    if target.suffix.lower() == source_path.suffix.lower():
        meta_res = remove_audio_metadata(
            source_path,
            target,
            keep_standard=keep_standard,
            _detected_metadata=detected_metadata,
        )
        remaining = meta_res.remaining
        delivered = meta_res.output
    else:
        _transcode_clean_audio(source_path, target, stream=stream)
        remaining = {}
        delivered = target
    return AudioAllResult(
        source=source_path,
        output=delivered,
        detected_metadata=detected_metadata,
        remaining_metadata=remaining,
        invisible_applied=False,
        invisible_result=inv_res,
    )


def remove_audio_batch(
    directory: str | Path,
    output_directory: str | Path | None = None,
    *,
    mode: Literal["all", "metadata"] = "all",
    include_invisible: bool = False,
    force: bool = False,
    verify: bool = True,
    method: AudioMethod = "auto",
    bandwidth_kbps: float = 24.0,
    scheme: AudioScheme = "auto",
    vocoder_device: AudioDevice = "auto",
    keep_standard: bool = True,
    allow_unverified: bool = False,
    allow_positive: bool = False,
    allow_quality_override: bool = False,
    vendor: AudioVendor | None = None,
    low_memory: bool = False,
) -> AudioBatchSummary:
    """Process every supported audio file in one directory sequentially."""
    directory_path = Path(directory).expanduser()
    if not directory_path.exists():
        raise FileNotFoundError(f"Audio directory does not exist: {directory_path}")
    if not directory_path.is_dir():
        raise ValueError(f"Audio batch source must be a directory: {directory_path}")
    if mode not in {"all", "metadata"}:
        raise ValueError("Unsupported audio batch mode; expected all or metadata")
    explicit_vendor = _normalize_audio_vendor(vendor)
    eff_invisible = include_invisible or explicit_vendor is not None
    if eff_invisible and mode != "all":
        raise ValueError("The invisible audio stage is available only in all mode")
    if eff_invisible:
        resolve_audio_profiles(
            method=method,
            scheme=scheme,
            verify=verify,
            force=force,
            bandwidth_kbps=bandwidth_kbps,
            vocoder_device=vocoder_device,
            allow_unverified=allow_unverified or explicit_vendor is not None,
            vendor=vendor,
        )

    output_path = (
        Path(output_directory).expanduser()
        if output_directory is not None
        else directory_path.parent / f"{directory_path.name}_clean"
    )
    if output_path.resolve() == directory_path.resolve():
        raise ValueError("Audio batch output directory must differ from the source directory")

    sources = tuple(
        path
        for path in sorted(directory_path.iterdir(), key=lambda candidate: candidate.name.lower())
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if sources:
        output_path.mkdir(parents=True, exist_ok=True)
    items: list[AudioBatchItem] = []
    for source_path in sources:
        suffix = (
            source_path.suffix
            if (not eff_invisible or source_path.suffix.lower() in AUDIO_OUTPUT_EXTENSIONS)
            else ".wav"
        )
        item_output = output_path / f"{source_path.stem}{suffix}"
        try:
            if mode == "all":
                all_res = remove_audio_all(
                    source_path,
                    item_output,
                    include_invisible=eff_invisible,
                    force=force,
                    verify=verify,
                    method=method,
                    bandwidth_kbps=bandwidth_kbps,
                    scheme=scheme,
                    vocoder_device=vocoder_device,
                    keep_standard=keep_standard,
                    allow_unverified=allow_unverified,
                    allow_positive=allow_positive,
                    allow_quality_override=allow_quality_override,
                    vendor=vendor,
                    low_memory=low_memory,
                )
                if all_res.remaining_metadata:
                    raise RuntimeError(
                        f"{len(all_res.remaining_metadata)} AI metadata marker(s) survived audio cleaning"
                    )
                items.append(
                    AudioBatchItem(
                        source=source_path,
                        output=all_res.output,
                        mode=mode,
                        changed=bool(
                            all_res.detected_metadata or all_res.invisible_applied or suffix != source_path.suffix
                        ),
                        invisible_applied=all_res.invisible_applied,
                    )
                )
            else:
                meta_res = remove_audio_metadata(source_path, item_output, keep_standard=keep_standard)
                if meta_res.remaining:
                    raise RuntimeError(
                        f"{len(meta_res.remaining)} AI metadata marker(s) survived audio metadata removal"
                    )
                items.append(
                    AudioBatchItem(
                        source=source_path,
                        output=meta_res.output,
                        mode=mode,
                        changed=bool(meta_res.detected),
                        invisible_applied=False,
                    )
                )
        except Exception as exc:
            items.append(
                AudioBatchItem(
                    source=source_path,
                    output=None,
                    mode=mode,
                    changed=False,
                    invisible_applied=False,
                    error=str(exc),
                )
            )
    return AudioBatchSummary(
        directory=directory_path,
        output_directory=output_path,
        items=tuple(items),
    )
