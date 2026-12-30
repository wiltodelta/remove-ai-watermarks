"""Pinned open AudioSeal model helpers for optional runtime verification.

The shared reader exposes compatible-model watermark presence and payload bits,
not a proprietary Meta Content Seal or general AI-origin verdict. Generator
helpers remain internal and support controlled development fixtures.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

_MODEL_LOCK = RLock()

HF_REPO = "facebook/audioseal"
HF_REVISION = "3c19eba53390776cf2cc9ed5f6c9ac67ce72ecba"
GENERATOR_SHA256 = "7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748"
DETECTOR_SHA256 = "8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9"
SAMPLE_RATE = 16_000
N_BITS = 16
DETECTION_THRESHOLD = 0.5
MESSAGE_THRESHOLD = 0.5
GENERATOR_CARD = "audioseal_wm_16bits"
DETECTOR_CARD = "audioseal_detector_16bits"

# Stationary periodic input (pure tones, square or sawtooth waves, fixed chords)
# is outside the detector's training distribution: unmarked 220-3000 Hz sines
# and a 440 Hz square wave read as marked. Such spans carry no evidence either
# way and are excluded from the reading. A span qualifies when consecutive
# analysis frames keep the same energy and spectral shape and the span's summed
# frame power sits mostly in its strongest 1% of frequency bins (6 of 513).
# Stability is the discriminator: real music held notes are as concentrated
# but never stable for six frames. On those frame spectra sines measure at least
# 0.9999, square waves 0.90-0.94, a fixed triad 0.89, and sawtooth waves 0.78-0.80.
TONAL_FRAME_SAMPLES = 1024
TONAL_MIN_RUN_FRAMES = 10
# A run cut off by the start or end of the analyzed samples may be shorter, so a
# tone crossing a window boundary is still excluded on both sides of it.
TONAL_MIN_EDGE_RUN_FRAMES = 6
TONAL_MAX_ENERGY_SPREAD = 0.01
TONAL_MAX_SHAPE_DISTANCE = 5e-3
TONAL_TOP_BIN_SHARE = 0.01
TONAL_MIN_CONCENTRATION = 0.7
# Frames whose RMS around their own mean stays below this are silence or a bare
# DC offset. The detector does not fire on tones that quiet.
TONAL_MIN_FRAME_RMS = 1e-4
# Fewer remaining samples than this leave a reading without evidence.
TONAL_MIN_EVIDENCE_SAMPLES = SAMPLE_RATE // 4
TONAL_UNVERIFIED_REASON = (
    "AudioSeal cannot assess stationary tonal audio (pure tones, square or sawtooth waves); this span is unverified"
)


@dataclass(frozen=True)
class AudioSealReading:
    """Detector readings on one decoded mono sample array."""

    mean_detect_prob: float
    frac_above_threshold: float
    decoded_bits: tuple[int, ...]
    # Share of samples inside stationary tonal spans, excluded from the two
    # probabilities above; ``degenerate`` means too little audio remained.
    tonal_fraction: float = 0.0
    degenerate: bool = False

    @property
    def detected(self) -> bool:
        """The detector's own document decision rule at the default threshold."""
        return not self.degenerate and self.frac_above_threshold >= DETECTION_THRESHOLD

    @property
    def complete(self) -> bool:
        """Whether every sample was assessable, so a negative covers the whole input."""
        return self.tonal_fraction == 0.0

    @property
    def assessable(self) -> bool:
        """A positive, or a negative covering every sample; tonal spans leave a negative incomplete."""
        return self.detected or self.complete

    @property
    def label(self) -> str:
        return "".join(str(bit) for bit in self.decoded_bits)


def import_failure() -> ImportError | None:
    """Return the missing-dependency error, or None when the stack is present."""
    try:
        for name in ("audioseal", "huggingface_hub", "omegaconf", "torch"):
            import_module(name)
    except ImportError as exc:
        return exc
    return None


def available() -> bool:
    """Whether the audioseal stack is importable in this environment."""
    return import_failure() is None


def _load_pinned_model(kind: Literal["generator", "detector"], *, device: str = "cpu") -> Any:
    """Load generator and detector from the pinned, digest-verified revision."""
    if device not in {"cpu", "mps", "cuda"}:
        raise ValueError("AudioSeal device must be cpu, mps, or cuda")
    failure = import_failure()
    if failure is not None:
        raise RuntimeError("AudioSeal verification requires remove-ai-watermarks[audio-detect]") from failure

    import hashlib

    audioseal_pkg = import_module("audioseal")
    AudioSeal = audioseal_pkg.AudioSeal
    builder = import_module("audioseal.builder")
    loader = import_module("audioseal.loader")
    AudioSealDetectorConfig = loader.AudioSealDetectorConfig
    AudioSealWMConfig = loader.AudioSealWMConfig
    create_detector, create_generator = builder.create_detector, builder.create_generator
    convert_state_dict_for_scriptable_model = loader.convert_state_dict_for_scriptable_model
    load_model_checkpoint, load_state_dict = loader.load_model_checkpoint, loader.load_state_dict
    hf_hub_download = import_module("huggingface_hub").hf_hub_download
    OmegaConf = import_module("omegaconf").OmegaConf

    module_file = audioseal_pkg.__file__
    if module_file is None:
        raise RuntimeError("AudioSeal package has no model-card location")
    cards_dir = Path(module_file).parent / "cards"

    def sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def load(card_name: str, filename: str, cfg_type: Any, create: Any) -> Any:
        local = Path(hf_hub_download(HF_REPO, filename, revision=HF_REVISION))
        digest = sha256_file(local)
        expected = GENERATOR_SHA256 if "generator" in filename else DETECTOR_SHA256
        if digest != expected:
            raise RuntimeError(f"pinned checkpoint digest mismatch for {filename}: {digest} != {expected}")
        raw_config = OmegaConf.to_container(OmegaConf.load(cards_dir / f"{card_name}.yaml"))
        if not isinstance(raw_config, dict):
            raise RuntimeError(f"audioseal card {card_name} did not parse into a mapping")
        config_dict = cast("dict[str, Any]", raw_config)
        config_dict.pop("checkpoint")
        checkpoint = load_model_checkpoint(str(local))
        merged: dict[str, Any] = {**checkpoint.get("xp.cfg", {}), **config_dict}
        config = AudioSeal.parse_config(merged, cfg_type)
        raw = checkpoint.get("best_state", checkpoint.get("model", checkpoint))
        raw = convert_state_dict_for_scriptable_model(raw)
        model = create(config, device="cpu")
        load_state_dict(model, state_dict=raw)
        return model.to(device).train(False)

    if kind == "generator":
        return load(GENERATOR_CARD, "generator_base.pth", AudioSealWMConfig, create_generator)
    return load(DETECTOR_CARD, "detector_base.pth", AudioSealDetectorConfig, create_detector)


def load_pinned_models() -> tuple[Any, Any]:
    """Load the controlled-fixture generator and its compatible detector."""
    return _load_pinned_model("generator"), _load_pinned_model("detector")


@lru_cache(maxsize=4)
def load_pinned_detector(device: str = "cpu") -> Any:
    """Load only the detector needed by the runtime path."""
    return _load_pinned_model("detector", device=device)


def clear_model_cache() -> None:
    """Release the cached AudioSeal detector."""
    with _MODEL_LOCK:
        load_pinned_detector.cache_clear()


@contextmanager
def _eager() -> Generator[None, None, None]:
    """Restore backend settings after AudioSeal inference."""
    with _MODEL_LOCK:
        no_compile = import_module("audioseal.libs.moshi.utils.compile").no_compile
        # oneDNN cannot create the AudioSeal LSTM primitive on Apple silicon with torch 2.16.
        backend = (
            import_module("torch").backends.mkldnn.flags(enabled=False) if sys.platform == "darwin" else nullcontext()
        )
        with no_compile(), backend:
            yield


def is_available() -> bool:
    """Whether the optional compatible AudioSeal stack imports successfully."""
    return available()


def embed(generator: Any, samples: Any, message: Sequence[int]) -> Any:
    """Embed one fixed bit message into a float32 mono sample array."""
    torch = import_module("torch")

    wav = torch.from_numpy(samples).view(1, 1, -1)
    msg = torch.tensor([list(message)], dtype=torch.float32)
    with _eager(), torch.no_grad():
        marked = generator(wav, sample_rate=SAMPLE_RATE, alpha=1.0, message=msg)
    return marked.view(-1).numpy()


def spectral_concentration(samples: Any, *, top_share: float = TONAL_TOP_BIN_SHARE) -> float:
    """Share of Hann-windowed spectral power held by the strongest ``top_share`` of bins.

    Zero-energy input returns 0.0, so silence is never treated as tonal.
    """
    import numpy as np

    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    return _top_bin_share(np.abs(np.fft.rfft(arr * np.hanning(arr.size))) ** 2, top_share)


def _top_bin_share(power: Any, top_share: float = TONAL_TOP_BIN_SHARE) -> float:
    import numpy as np

    total = float(power.sum())
    if not total > 0.0:
        return 0.0
    top = max(1, int(np.ceil(top_share * power.size)))
    return float(np.partition(power, power.size - top)[power.size - top :].sum() / total)


def tonal_mask(samples: Any) -> Any:
    """Boolean per-sample mask of stationary tonal spans the detector cannot assess.

    Frames of ``TONAL_FRAME_SAMPLES`` join a run while each keeps the previous
    frame's Hann-windowed energy (relative spread) and normalized magnitude
    spectrum (cosine distance). Each frame's mean is removed first, and frames below
    ``TONAL_MIN_FRAME_RMS`` never join a run, so a DC offset is not a tone.
    A run of at least ``TONAL_MIN_RUN_FRAMES`` frames (``TONAL_MIN_EDGE_RUN_FRAMES`` when it touches either end of the
    input) whose every frame stays within the shape tolerance of the run mean,
    and whose summed frame power reaches ``TONAL_MIN_CONCENTRATION`` in its
    strongest ``TONAL_TOP_BIN_SHARE`` of bins, is masked together with one
    neighboring frame on each side to cover onsets and boundaries.
    """
    import numpy as np

    from remove_ai_watermarks._internal.audio_quality import stft_magnitudes

    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    mask = np.zeros(arr.size, dtype=bool)
    n = TONAL_FRAME_SAMPLES
    count = arr.size // n
    if count < TONAL_MIN_EDGE_RUN_FRAMES:
        return mask
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)
    frames = arr[: count * n].reshape(count, n)
    # The Hann-weighted mean cancels a constant offset without adding the
    # frame-to-frame error a plain mean gives low hum (a few cycles per frame).
    frames = frames - (frames @ window / window.sum())[:, None]
    mags = stft_magnitudes(frames.reshape(-1), n, n, window)
    energy = np.linalg.norm(mags, axis=1)
    alive = np.sqrt(np.mean(frames**2, axis=1)) >= TONAL_MIN_FRAME_RMS
    unit = np.zeros_like(mags)
    unit[alive] = mags[alive] / energy[alive, None]
    steady = (
        alive[:-1]
        & alive[1:]
        & (np.abs(energy[1:] - energy[:-1]) <= TONAL_MAX_ENERGY_SPREAD * np.maximum(energy[1:], energy[:-1]))
        & (1.0 - np.einsum("ij,ij->i", unit[1:], unit[:-1]) <= TONAL_MAX_SHAPE_DISTANCE)
    )
    start = 0
    while start < count:
        end = start
        while end < count - 1 and steady[end]:
            end += 1
        at_edge = start == 0 or end == count - 1
        if end - start + 1 >= (TONAL_MIN_EDGE_RUN_FRAMES if at_edge else TONAL_MIN_RUN_FRAMES):
            run = unit[start : end + 1]
            center = run.mean(axis=0)
            center /= np.linalg.norm(center)
            concentration = _top_bin_share((mags[start : end + 1] ** 2).sum(axis=0))
            if (
                float(np.max(1.0 - run @ center)) <= TONAL_MAX_SHAPE_DISTANCE
                and concentration >= TONAL_MIN_CONCENTRATION
            ):
                lo = max(0, start - 1) * n
                hi = arr.size if end + 2 >= count else (end + 2) * n
                mask[lo:hi] = True
        start = end + 1
    return mask


def _reading_from_probs(probs: Any, mask: Any, bits: tuple[int, ...]) -> AudioSealReading:
    """Summarize detector probabilities outside the tonal mask.

    The mask may come from a different sample clock or the detector output may be
    shorter than its input; positions map proportionally, and the evidence floor
    is counted in mask samples.
    """
    import numpy as np

    mask_size = mask.size
    if probs.size != mask_size:
        mask = mask[(np.arange(probs.size) * mask_size) // probs.size]
    kept = probs[~mask]
    remaining = round(kept.size * mask_size / probs.size)
    return AudioSealReading(
        mean_detect_prob=float(kept.mean()) if kept.size else 0.0,
        frac_above_threshold=float((kept > DETECTION_THRESHOLD).mean()) if kept.size else 0.0,
        decoded_bits=bits,
        tonal_fraction=float(mask.mean()),
        degenerate=bool(mask.any()) and remaining < TONAL_MIN_EVIDENCE_SAMPLES,
    )


def _read_batch_raw(
    detector: Any,
    windows: Sequence[Any],
    *,
    batch_size: int = 8,
    masks: Sequence[Any | None] | None = None,
) -> list[AudioSealReading]:
    import numpy as np

    torch = import_module("torch")
    by_length: dict[int, list[tuple[int, Any]]] = {}
    tonal: list[Any] = []
    for idx, window in enumerate(windows):
        arr = np.asarray(window, dtype=np.float32)
        if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
            raise ValueError("AudioSeal samples must be nonempty finite mono audio")
        given = masks[idx] if masks is not None else None
        tonal.append(tonal_mask(arr) if given is None else given)
        by_length.setdefault(int(arr.shape[0]), []).append((idx, np.ascontiguousarray(arr)))

    dev = "cpu"
    if hasattr(detector, "parameters"):
        first_param = next(detector.parameters(), None)
        if first_param is not None:
            dev = first_param.device

    readings: list[AudioSealReading | None] = [None] * len(windows)
    with _eager(), torch.inference_mode():
        for group in by_length.values():
            for start in range(0, len(group), batch_size):
                chunk = group[start : start + batch_size]
                batch_np = np.stack([item[1] for item in chunk], axis=0)
                wav = torch.from_numpy(batch_np).unsqueeze(1).to(dev)
                result, message = detector(wav, sample_rate=SAMPLE_RATE)
                probs_batch = result[:, 1, :].detach().cpu().numpy()
                msg_batch = message.detach().cpu().numpy()
                if not np.isfinite(probs_batch).all() or not np.isfinite(msg_batch).all():
                    raise RuntimeError("AudioSeal returned nonfinite detector values")
                for b_i, (orig_idx, _arr) in enumerate(chunk):
                    bits = tuple(int(bit) for bit in (msg_batch[b_i].reshape(-1) > MESSAGE_THRESHOLD).astype(int))
                    readings[orig_idx] = _reading_from_probs(probs_batch[b_i], tonal[orig_idx], bits)
    return [r for r in readings if r is not None]


def read(detector: Any, samples: Any, *, mask: Any | None = None) -> AudioSealReading:
    """Read detection probabilities and the decoded message from samples.

    ``mask`` optionally supplies the :func:`tonal_mask`, as in :func:`read_batch`.
    """
    return _read_batch_raw(detector, (samples,), batch_size=1, masks=(mask,))[0]


DEFAULT_READ = read


def read_batch(
    detector: Any,
    windows: Sequence[Any],
    *,
    batch_size: int = 8,
    masks: Sequence[Any | None] | None = None,
) -> list[AudioSealReading]:
    """Evaluate multiple mono sample arrays in bounded length-grouped mini-batches.

    ``masks`` optionally supplies each window's :func:`tonal_mask`, possibly from
    another sample clock of the same audio; ``None`` entries are computed here.
    """
    if not windows:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if masks is not None and len(masks) != len(windows):
        raise ValueError("masks must match windows")
    if read is not DEFAULT_READ:
        return [read(detector, window) for window in windows]
    return _read_batch_raw(detector, windows, batch_size=batch_size, masks=masks)


def window_bounds(total_samples: int, window_s: float, sample_rate: int) -> list[tuple[int, int]]:
    """Half-open sample bounds of fixed seconds-long windows over a signal.

    A trailing remainder shorter than ``window_s`` is its own final window, so
    interval reporting never silently drops a partial second.
    """
    if total_samples < 0:
        raise ValueError("total_samples must be non-negative")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    size = int(window_s * sample_rate)
    if size <= 0:
        raise ValueError("window_s is shorter than one sample")
    return [(start, min(start + size, total_samples)) for start in range(0, total_samples, size)]


def read_intervals(detector: Any, samples: Any, *, window_s: float = 1.0) -> list[AudioSealReading]:
    """Read one detection per fixed time window, oldest window first."""
    import numpy as np

    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    return [read(detector, array[start:end]) for start, end in window_bounds(array.shape[0], window_s, SAMPLE_RATE)]


def detect_sample_array(detector: Any, samples: Any) -> str | None:
    """Return the decoded message label when the detector fires, else None."""
    reading = read(detector, samples)
    return reading.label if reading.detected else None
