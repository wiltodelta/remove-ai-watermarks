#!/usr/bin/env python3
"""Run reproducible end-to-end audio and video watermark removal benchmarks.

Unlike ``scripts/watermark_benchmark.py`` (which evaluates static pre-saved
artifacts), this maintainer tool exercises the public removal pipelines
(``remove_audio_invisible``, ``remove_video_audio``, ``remove_video_message``)
across clean negative controls and marked positive inputs, binding source and
delivered digests alongside detector verdicts and delivered quality metrics.

    uv run python scripts/media_removal_benchmark.py --builtin-suite \\
        --work-dir /tmp/raiw-bench-work --output /tmp/raiw-bench-report.json \\
        --markdown /tmp/raiw-bench-report.md
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from remove_ai_watermarks import audio, video, video_audio, video_messages, video_quality  # noqa: E402
from remove_ai_watermarks._internal import audio_io  # noqa: E402
from remove_ai_watermarks._internal.audio_quality import (  # noqa: E402
    audio_quality_passed,
    compute_perceptual_metrics,
    measure_fidelity,
    sha256_file,
)
from remove_ai_watermarks._internal.constants import AUDIO_LOSSY_OUTPUT_EXTENSIONS  # noqa: E402
from remove_ai_watermarks._internal.schema import require_schema_version  # noqa: E402
from remove_ai_watermarks.video_tools import require_video_tool  # noqa: E402

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2
Surface = Literal[
    "audio_invisible",
    "video_audio",
    "video_audio_all_streams",
    "video_message",
    "video_all_4layer",
]
ExpectedOutcome = Literal["skipped_clean", "verified_removed", "control_stays_positive", "unverified"]
CaseRole = Literal["clean_control", "marked_control", "candidate"]


@dataclass(frozen=True)
class RemovalBenchmarkCase:
    """One immutable end-to-end removal benchmark case."""

    case_id: str
    surface: Surface
    scheme: str
    source_path: Path
    source_sha256: str
    output_suffix: str
    expected_outcome: ExpectedOutcome
    method: str = "auto"
    stream: int = 0
    reference_hex: str | None = None
    long_side: int = video_messages.DEFAULT_VIDEO_MESSAGE_LONG_SIDE
    device: str = "cpu"
    generation_id: str | None = None
    role: CaseRole = "candidate"
    bandwidth_kbps: float | None = None


def _ensure_new_file(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing benchmark output: {path}")


def load_manifest(manifest_path: Path) -> list[RemovalBenchmarkCase]:
    """Parse and validate a JSONL removal benchmark manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Removal benchmark manifest not found: {manifest_path}")
    base_dir = manifest_path.parent
    cases: list[RemovalBenchmarkCase] = []
    seen_ids: set[str] = set()
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        if not isinstance(payload, dict):
            raise ValueError(f"{manifest_path}:{line_no}: expected JSON object")
        require_schema_version(
            payload.get("schema_version"),
            contract=f"{manifest_path}:{line_no}",
            supported={1, SCHEMA_VERSION},
        )
        case_id = str(payload["case_id"])
        if case_id in seen_ids:
            raise ValueError(f"{manifest_path}:{line_no}: duplicate case_id {case_id!r}")
        seen_ids.add(case_id)
        surface = payload["surface"]
        if surface not in get_args(Surface):
            raise ValueError(f"{manifest_path}:{line_no}: unsupported surface {surface!r}")
        expected = payload["expected_outcome"]
        if expected not in get_args(ExpectedOutcome):
            raise ValueError(f"{manifest_path}:{line_no}: unsupported expected_outcome {expected!r}")
        role = str(payload.get("role", "candidate"))
        if role not in get_args(CaseRole):
            raise ValueError(f"{manifest_path}:{line_no}: unsupported role {role!r}")
        method = str(payload.get("method", "auto"))
        allowed_methods = video_messages.VIDEO_MESSAGE_METHODS if surface == "video_message" else audio.AUDIO_METHODS
        if method not in allowed_methods:
            raise ValueError(f"{manifest_path}:{line_no}: unsupported method {method!r} for surface {surface!r}")
        src = Path(payload["source_path"])
        if not src.is_absolute():
            src = (base_dir / src).resolve()
        gen_raw = payload.get("generation_id")
        bw_raw = payload.get("bandwidth_kbps")
        bw_kbps: float | None = None
        if bw_raw is not None:
            bw_kbps = float(bw_raw)
            if not math.isfinite(bw_kbps) or int(bw_kbps) not in audio.AUDIO_BANDWIDTHS_KBPS or bw_kbps != int(bw_kbps):
                raise ValueError(f"{manifest_path}:{line_no}: unsupported bandwidth_kbps {bw_raw!r}")
        cases.append(
            RemovalBenchmarkCase(
                case_id=case_id,
                surface=surface,
                scheme=str(payload["scheme"]),
                source_path=src,
                source_sha256=str(payload["source_sha256"]),
                output_suffix=str(payload["output_suffix"]),
                expected_outcome=expected,
                method=method,
                stream=int(payload.get("stream", 0)),
                reference_hex=payload.get("reference_hex"),
                long_side=int(payload.get("long_side", video_messages.DEFAULT_VIDEO_MESSAGE_LONG_SIDE)),
                device=str(payload.get("device", "cpu")),
                generation_id=str(gen_raw) if gen_raw is not None else None,
                role=role,  # type: ignore[arg-type]
                bandwidth_kbps=bw_kbps,
            )
        )
    if not cases:
        raise ValueError(f"Removal benchmark manifest is empty: {manifest_path}")
    return cases


def _synthetic_speechlike_carrier(sample_rate: int, seconds: float, *, seed: int) -> Any:
    import numpy as np

    rng = np.random.default_rng(seed)
    total = round(sample_rate * seconds)
    t = np.arange(total, dtype=np.float64) / sample_rate
    # Harmonic carrier with syllabic amplitude modulation across 150 Hz..3.4 kHz
    env = 0.55 + 0.35 * np.sin(2.0 * np.pi * 3.2 * t) * np.cos(2.0 * np.pi * 1.1 * t)
    f0 = 155.0 + 12.0 * np.sin(2.0 * np.pi * 0.7 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros_like(t)
    for k, amp in ((1, 0.45), (2, 0.28), (3, 0.18), (5, 0.12), (8, 0.10), (11, 0.07), (16, 0.05)):
        if k * 170.0 < 0.45 * sample_rate:
            sig += amp * np.sin(k * phase + float(rng.uniform(0.0, 2.0 * np.pi)))
    sig = env * sig + 0.008 * rng.standard_normal(total)
    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig = 0.42 * sig / peak
    return sig.astype(np.float32)


def _synthetic_music_stereo_carrier(sample_rate: int, seconds: float, *, seed: int) -> Any:
    """Synthesize a calibrated stereo polyphonic music progression (clean-negative verified)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    total = round(sample_rate * seconds)
    t = np.arange(total, dtype=np.float64) / sample_rate
    left = np.zeros_like(t)
    right = np.zeros_like(t)
    chords = ((220.0, 261.63, 329.63, 440.0), (196.0, 246.94, 293.66, 392.0), (261.63, 329.63, 392.0, 523.25))
    pans = ((0.75, 0.25), (0.35, 0.65), (0.65, 0.35), (0.25, 0.75))
    seg_len = total // len(chords)
    for seg_idx, freqs in enumerate(chords):
        sl = slice(seg_idx * seg_len, (seg_idx + 1) * seg_len if seg_idx < len(chords) - 1 else total)
        seg_t = t[sl] - float(t[sl][0])
        env = np.exp(-2.2 * seg_t) * (1.0 - np.exp(-60.0 * seg_t))
        for note_f, (pan_l, pan_r) in zip(freqs, pans, strict=True):
            vib = 1.0 + 0.008 * np.sin(2.0 * np.pi * float(rng.uniform(4.8, 6.2)) * seg_t)
            inst_phase = 2.0 * np.pi * np.cumsum(note_f * vib) / sample_rate
            note = np.zeros_like(seg_t)
            for h in range(1, 28):
                if note_f * h >= 0.44 * sample_rate:
                    break
                inharm = np.sqrt(1.0 + 0.0004 * h * h)
                note += (0.55 / (h**1.25)) * np.sin(h * inharm * inst_phase + float(rng.uniform(0.0, 2.0 * np.pi)))
            left[sl] += pan_l * env * note
            right[sl] += pan_r * env * note
        hat_env = np.exp(-28.0 * (seg_t % 0.5))
        left[sl] += 0.06 * hat_env * rng.standard_normal(len(seg_t))
        right[sl] += 0.06 * hat_env * rng.standard_normal(len(seg_t))
    stereo = np.column_stack((left, right)) + 0.012 * rng.standard_normal((total, 2))
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.0:
        stereo = 0.38 * stereo / peak
    return stereo.astype(np.float32)


STRICT_BUILTIN_REQUIRED_CASE_IDS: tuple[str, ...] = (
    "audioseal-mono-clean",
    "audioseal-mono-marked",
    "auto-scheme-audioseal-marked",
    "audioseal-lossy-m4a-marked",
    "audioseal-lossy-mp3-marked",
    "audioseal-stereo-marked",
    "audioseal-stereo-music-48k-clean",
    "audioseal-stereo-music-48k-marked",
    "audioseal-native48k-music-marked",
    "audioseal-long31s-marked",
    "audioseal-video-mp4-aac192k",
    "video-audio-multistream-marked",
    "wavmark-clean",
    "wavmark-marked",
    "wavmark-stereo-ms-marked",
    "perth-clean",
    "perth-marked-auto",
    "videoseal-clean",
    "videoseal-marked-auto",
    "video-all-4layer-marked",
)


def build_builtin_suite(work_dir: Path, *, strict: bool = False) -> Path:
    """Synthesize deterministic clean/marked audio and video fixtures and write manifest.jsonl."""
    import cv2
    import numpy as np
    import soundfile as sf

    from remove_ai_watermarks._internal import audio_dac, audio_snac, audioseal, perth, wavmark
    from remove_ai_watermarks.video_decode import open_video_capture
    from remove_ai_watermarks.video_encoding import (
        finish_raw_video_encoder,
        probe_video_encode_profile,
        raw_video_command,
        start_raw_video_encoder,
    )
    from scripts import videoseal_oracle

    fixtures_dir = work_dir / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    def add_row(
        case_id: str,
        surface: Surface,
        scheme: str,
        src_path: Path,
        output_suffix: str,
        expected: ExpectedOutcome,
        **extra: Any,
    ) -> None:
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "case_id": case_id,
                "surface": surface,
                "scheme": scheme,
                "source_path": str(src_path),
                "source_sha256": sha256_file(src_path),
                "output_suffix": output_suffix,
                "expected_outcome": expected,
                **extra,
            }
        )

    # 1. AudioSeal mono 16 kHz, stereo 16 kHz, long 31 s 16 kHz, and 3-stream MP4 AAC 192k
    gen: Any = None
    if audioseal.available():
        gen, _det = audioseal.load_pinned_models()
        msg_bits = [int(b) for b in "1011001111000101"]
        clean_mono = _synthetic_speechlike_carrier(16000, 3.0, seed=101)
        marked_mono = np.asarray(audioseal.embed(gen, clean_mono, msg_bits), dtype=np.float32)

        as_clean_p = fixtures_dir / "audioseal-mono-clean.wav"
        as_marked_p = fixtures_dir / "audioseal-mono-marked.wav"
        sf.write(as_clean_p, clean_mono, 16000, subtype="FLOAT")
        sf.write(as_marked_p, marked_mono, 16000, subtype="FLOAT")
        add_row("audioseal-mono-clean", "audio_invisible", "audioseal", as_clean_p, ".wav", "skipped_clean")
        add_row("audioseal-mono-marked", "audio_invisible", "audioseal", as_marked_p, ".wav", "verified_removed")
        add_row("auto-scheme-audioseal-marked", "audio_invisible", "auto", as_marked_p, ".wav", "verified_removed")
        add_row("audioseal-lossy-m4a-marked", "audio_invisible", "auto", as_marked_p, ".m4a", "verified_removed")
        add_row("audioseal-lossy-mp3-marked", "audio_invisible", "auto", as_marked_p, ".mp3", "verified_removed")

        clean_r = _synthetic_speechlike_carrier(16000, 3.0, seed=102)
        marked_r = np.asarray(audioseal.embed(gen, clean_r, msg_bits), dtype=np.float32)
        as_stereo_p = fixtures_dir / "audioseal-stereo-marked.wav"
        sf.write(as_stereo_p, np.column_stack((marked_mono, marked_r)), 16000, subtype="FLOAT")
        add_row("audioseal-stereo-marked", "audio_invisible", "audioseal", as_stereo_p, ".wav", "verified_removed")

        # 48 kHz stereo polyphonic music carrier pair (clean negative + marked positive across dual 16/48 kHz clocks)
        from remove_ai_watermarks._internal import audio_resampling

        music_48k = _synthetic_music_stereo_carrier(48000, 3.0, seed=104)
        as_music_clean_p = fixtures_dir / "audioseal-stereo-music-48k-clean.wav"
        sf.write(as_music_clean_p, music_48k, 48000, subtype="FLOAT")
        add_row(
            "audioseal-stereo-music-48k-clean",
            "audio_invisible",
            "audioseal",
            as_music_clean_p,
            ".wav",
            "skipped_clean",
            role="clean_control",
            generation_id="music-48k-104",
        )
        down_clock = audio_resampling.RationalClock(len(music_48k), 48000, 16000)
        music_16k = np.asarray(audio_resampling.forward(music_48k, down_clock), dtype=np.float32)
        wm_l_16k = np.asarray(audioseal.embed(gen, music_16k[:, 0], msg_bits), dtype=np.float32) - music_16k[:, 0]
        wm_r_16k = np.asarray(audioseal.embed(gen, music_16k[:, 1], msg_bits), dtype=np.float32) - music_16k[:, 1]
        wm_48k = np.asarray(
            audio_resampling.inverse(np.column_stack((wm_l_16k, wm_r_16k)), down_clock),
            dtype=np.float32,
        )
        music_marked_48k = np.clip(music_48k + wm_48k, -0.98, 0.98).astype(np.float32)
        as_music_p = fixtures_dir / "audioseal-stereo-music-48k-marked.wav"
        sf.write(as_music_p, music_marked_48k, 48000, subtype="FLOAT")
        add_row(
            "audioseal-stereo-music-48k-marked",
            "audio_invisible",
            "audioseal",
            as_music_p,
            ".wav",
            "verified_removed",
            generation_id="music-48k-104",
        )
        # Native-48 kHz AudioSeal (LTX-2 style, stamped directly without 16 kHz downsampling)
        native_l_48k = np.asarray(audioseal.embed(gen, music_48k[:, 0], msg_bits), dtype=np.float32)
        native_r_48k = np.asarray(audioseal.embed(gen, music_48k[:, 1], msg_bits), dtype=np.float32)
        native_marked_48k = np.clip(np.column_stack((native_l_48k, native_r_48k)), -0.98, 0.98).astype(np.float32)
        as_native48k_p = fixtures_dir / "audioseal-native48k-music-marked.wav"
        sf.write(as_native48k_p, native_marked_48k, 48000, subtype="FLOAT")
        add_row(
            "audioseal-native48k-music-marked",
            "audio_invisible",
            "audioseal",
            as_native48k_p,
            ".wav",
            "verified_removed",
            generation_id="music-48k-104",
        )

        # 31 s long clip (> 30 s whole-clip boundary)
        tile_clean = _synthetic_speechlike_carrier(16000, 4.0, seed=103)
        tile_marked = np.asarray(audioseal.embed(gen, tile_clean, msg_bits), dtype=np.float32)
        long_marked = np.tile(tile_marked, 8)[: 16000 * 31]
        as_long_p = fixtures_dir / "audioseal-31s-marked.wav"
        sf.write(as_long_p, long_marked, 16000, subtype="FLOAT")
        add_row("audioseal-long31s-marked", "audio_invisible", "audioseal", as_long_p, ".wav", "verified_removed")

        # 3-stream MOV container -> delivered MP4 AAC 192k on stream=1 (second audio track)
        ffmpeg_bin = require_video_tool("ffmpeg")
        src_mov = fixtures_dir / "audioseal-container-marked.mov"
        subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x1e293b:s=320x180:r=24:d=3.0",
                "-i",
                str(as_clean_p),
                "-i",
                str(as_marked_p),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "2:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "23",
                "-c:a:0",
                "aac",
                "-b:a:0",
                "192k",
                "-c:a:1",
                "pcm_f32le",
                "-metadata:s:a:0",
                "language=eng",
                "-metadata:s:a:1",
                "language=eng",
                str(src_mov),
            ],
            check=True,
        )
        add_row(
            "audioseal-video-mp4-aac192k",
            "video_audio",
            "audioseal",
            src_mov,
            ".mp4",
            "verified_removed",
            stream=1,
        )
        # Multi-stream container where BOTH audio tracks carry watermarks
        src_multi_mov = fixtures_dir / "audioseal-multistream-marked.mov"
        subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x0f172a:s=320x180:r=24:d=3.0",
                "-i",
                str(as_marked_p),
                "-i",
                str(as_stereo_p),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "2:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "23",
                "-c:a:0",
                "pcm_f32le",
                "-c:a:1",
                "pcm_f32le",
                "-metadata:s:a:0",
                "language=eng",
                "-metadata:s:a:1",
                "language=spa",
                str(src_multi_mov),
            ],
            check=True,
        )
        add_row(
            "video-audio-multistream-marked",
            "video_audio_all_streams",
            "auto",
            src_multi_mov,
            ".mp4",
            "verified_removed",
        )

    # 2. WavMark 16 kHz (mono + stereo Mid/Side EnCodec)
    if wavmark.available():
        wm_model = wavmark.load_model()
        wm_clean = _synthetic_speechlike_carrier(16000, 3.0, seed=201)
        wm_marked = np.asarray(wavmark.embed(wm_model, wm_clean), dtype=np.float32)
        wm_clean_p = fixtures_dir / "wavmark-clean.wav"
        wm_marked_p = fixtures_dir / "wavmark-marked.wav"
        sf.write(wm_clean_p, wm_clean, 16000, subtype="FLOAT")
        sf.write(wm_marked_p, wm_marked, 16000, subtype="FLOAT")
        add_row("wavmark-clean", "audio_invisible", "wavmark", wm_clean_p, ".wav", "skipped_clean")
        add_row("wavmark-marked", "audio_invisible", "wavmark", wm_marked_p, ".wav", "verified_removed")

        wm_clean_r = _synthetic_speechlike_carrier(16000, 3.0, seed=202)
        wm_marked_r = np.asarray(wavmark.embed(wm_model, wm_clean_r), dtype=np.float32)
        wm_stereo_p = fixtures_dir / "wavmark-stereo-marked.wav"
        sf.write(wm_stereo_p, np.column_stack((wm_marked, wm_marked_r)), 16000, subtype="FLOAT")
        add_row("wavmark-stereo-ms-marked", "audio_invisible", "wavmark", wm_stereo_p, ".wav", "verified_removed")

    # 3. Perth 16 kHz (both auto and DAC when cached)
    if perth.available():
        p_model = perth.load_model()
        p_clean = _synthetic_speechlike_carrier(16000, 3.0, seed=301)
        p_marked = np.asarray(perth.embed(p_model, p_clean), dtype=np.float32)
        p_clean_p = fixtures_dir / "perth-clean.wav"
        p_marked_p = fixtures_dir / "perth-marked.wav"
        sf.write(p_clean_p, p_clean, 16000, subtype="FLOAT")
        sf.write(p_marked_p, p_marked, 16000, subtype="FLOAT")
        add_row("perth-clean", "audio_invisible", "perth", p_clean_p, ".wav", "skipped_clean")
        add_row("perth-marked-auto", "audio_invisible", "perth", p_marked_p, ".wav", "verified_removed")
        if audio_dac.is_available():
            try:
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    repo_id=audio_dac.MODEL_REPOSITORY,
                    filename=audio_dac.CHECKPOINT_FILENAME,
                    revision=audio_dac.MODEL_REVISION,
                    local_files_only=True,
                )
                add_row(
                    "perth-marked-dac",
                    "audio_invisible",
                    "perth",
                    p_marked_p,
                    ".wav",
                    "verified_removed",
                    method="dac",
                )
                p_long_clean = _synthetic_speechlike_carrier(16000, 31.0, seed=303)
                p_long_marked = np.asarray(perth.embed(p_model, p_long_clean), dtype=np.float32)
                p_long_p = fixtures_dir / "perth-long31s-marked.wav"
                sf.write(p_long_p, p_long_marked, 16000, subtype="FLOAT")
                add_row(
                    "perth-long31s-windowed-dac",
                    "audio_invisible",
                    "perth",
                    p_long_p,
                    ".wav",
                    "verified_removed",
                    method="dac",
                )
                if gen is not None:
                    from remove_ai_watermarks._internal import audio_resampling

                    as33_l = np.asarray(
                        audioseal.embed(
                            gen,
                            _synthetic_speechlike_carrier(16000, 33.0, seed=311),
                            [int(b) for b in "1010110011110001"],
                        ),
                        dtype=np.float32,
                    )
                    as33_r = np.asarray(
                        audioseal.embed(
                            gen,
                            _synthetic_speechlike_carrier(16000, 33.0, seed=312),
                            [int(b) for b in "0101001100001110"],
                        ),
                        dtype=np.float32,
                    )
                    as33_16k = np.column_stack((as33_l, as33_r))
                    clock_44k = audio_resampling.RationalClock(len(as33_16k), 16000, 44100)
                    as33_44k = np.asarray(audio_resampling.forward(as33_16k, clock_44k), dtype=np.float32)
                    as33_p = fixtures_dir / "audioseal-long33s-stereo44k-marked.wav"
                    sf.write(as33_p, as33_44k, 44100, subtype="FLOAT")
                    add_row(
                        "audioseal-long33s-stereo44k-windowed-dac",
                        "audio_invisible",
                        "audioseal",
                        as33_p,
                        ".wav",
                        "verified_removed",
                        method="dac",
                    )
            except Exception:
                log.info("Skipping optional dac builtin cases because weights are not cached locally")
        if audio_snac.is_available():
            try:
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    repo_id=audio_snac.MODEL_REPOSITORY,
                    filename=audio_snac.CHECKPOINT_FILENAME,
                    revision=audio_snac.MODEL_REVISION,
                    local_files_only=True,
                )
                add_row(
                    "perth-marked-snac",
                    "audio_invisible",
                    "perth",
                    p_marked_p,
                    ".wav",
                    "verified_removed",
                    method="snac",
                )
                if (fixtures_dir / "audioseal-stereo-music-48k-marked.wav").is_file():
                    add_row(
                        "audioseal-stereo-music-48k-snac",
                        "audio_invisible",
                        "audioseal",
                        fixtures_dir / "audioseal-stereo-music-48k-marked.wav",
                        ".wav",
                        "verified_removed",
                        method="snac",
                        generation_id="music-48k-104",
                    )
            except Exception:
                log.info("Skipping optional snac builtin cases because weights are not cached locally")

    # 4. VideoSeal 36-frame 512x288 @ 12 fps MP4
    ref_fixture = REPO / "data/fixtures/visible/veo/provider-original.mp4"
    if videoseal_oracle.import_failure() is None and ref_fixture.is_file():
        vs_model = videoseal_oracle.load_model()
        msg_bits_256 = list(videoseal_oracle.message_bits(7))
        ref_hex = "".join(f"{sum(msg_bits_256[idx + k] << (7 - k) for k in range(8)):02x}" for idx in range(0, 256, 8))
        cap = open_video_capture(ref_fixture)
        frames_bgr: list[Any] = []
        try:
            while len(frames_bgr) < 36:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_bgr.append(cv2.resize(frame, (512, 288), interpolation=cv2.INTER_AREA))
        finally:
            cap.release()
        if len(frames_bgr) == 36:
            src_prof = probe_video_encode_profile(ref_fixture)

            def _write_mp4(bgr_seq: list[Any], dst: Path) -> None:
                proc = start_raw_video_encoder(
                    raw_video_command(dst, width=512, height=288, fps=12.0, crf=12, profile=src_prof)
                )
                for fr in bgr_seq:
                    proc.stdin.write(np.ascontiguousarray(fr).tobytes())
                finish_raw_video_encoder(proc, dst, operation="benchmark fixture encode")

            vs_clean_p = fixtures_dir / "videoseal-clean.mp4"
            vs_marked_p = fixtures_dir / "videoseal-marked.mp4"
            _write_mp4(frames_bgr, vs_clean_p)
            rgb_f32 = np.stack([f[:, :, ::-1] for f in frames_bgr]).astype(np.float32) / 255.0
            marked_rgb = np.clip(np.asarray(videoseal_oracle.embed(vs_model, rgb_f32, msg_bits_256)), 0.0, 1.0)
            marked_bgr = [np.ascontiguousarray(np.round(fr * 255.0).astype(np.uint8)[:, :, ::-1]) for fr in marked_rgb]
            _write_mp4(marked_bgr, vs_marked_p)
            dev = _auto_video_device()
            add_row(
                "videoseal-clean",
                "video_message",
                "videoseal",
                vs_clean_p,
                ".mp4",
                "skipped_clean",
                reference_hex=ref_hex,
                long_side=512,
                device=dev,
            )
            add_row(
                "videoseal-marked-auto",
                "video_message",
                "videoseal",
                vs_marked_p,
                ".mp4",
                "verified_removed",
                reference_hex=ref_hex,
                long_side=512,
                device=dev,
            )

            # 5. Unified 4-layer audiovisual clip (AI metadata + visible Kling + VideoSeal pixels + AudioSeal audio)
            kling_fixture = REPO / "data/fixtures/visible/kling/provider-original.mp4"
            if gen is not None and kling_fixture.is_file():
                k_cap = open_video_capture(kling_fixture)
                k_frames: list[Any] = []
                try:
                    while len(k_frames) < 24:
                        ok, frame = k_cap.read()
                        if not ok or frame is None:
                            break
                        k_frames.append(frame)
                finally:
                    k_cap.release()
                if len(k_frames) == 24:
                    kh, kw = k_frames[0].shape[:2]
                    k_prof = probe_video_encode_profile(kling_fixture)
                    k_rgb = np.stack([f[:, :, ::-1] for f in k_frames]).astype(np.float32) / 255.0
                    k_marked_rgb = np.clip(np.asarray(videoseal_oracle.embed(vs_model, k_rgb, msg_bits_256)), 0.0, 1.0)
                    k_marked_bgr = [
                        np.ascontiguousarray(np.round(fr * 255.0).astype(np.uint8)[:, :, ::-1]) for fr in k_marked_rgb
                    ]
                    raw_4l = fixtures_dir / "four-layer-video-only.mp4"
                    proc_4l = start_raw_video_encoder(
                        raw_video_command(raw_4l, width=kw, height=kh, fps=24.0, crf=12, profile=k_prof)
                    )
                    for fr in k_marked_bgr:
                        proc_4l.stdin.write(fr.tobytes())
                    finish_raw_video_encoder(proc_4l, raw_4l, operation="4-layer benchmark video encode")

                    aud_2s = _synthetic_speechlike_carrier(16000, 2.0, seed=401)
                    aud_2s_marked = np.asarray(
                        audioseal.embed(gen, aud_2s, [int(b) for b in "1011001111000101"]),
                        dtype=np.float32,
                    )
                    aud_4l_wav = fixtures_dir / "four-layer-audio.wav"
                    sf.write(aud_4l_wav, aud_2s_marked, 16000, subtype="FLOAT")

                    four_layer_mp4 = fixtures_dir / "video-all-4layer-marked.mp4"
                    aigc_decl = '{"Label":"1","ContentProducer":"kling"}'
                    subprocess.run(  # noqa: S603
                        [
                            require_video_tool("ffmpeg"),
                            "-v",
                            "error",
                            "-nostdin",
                            "-y",
                            "-i",
                            str(raw_4l),
                            "-i",
                            str(aud_4l_wav),
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a:0",
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "192k",
                            "-shortest",
                            "-movflags",
                            "use_metadata_tags",
                            "-metadata",
                            f"AIGC={aigc_decl}",
                            str(four_layer_mp4),
                        ],
                        check=True,
                    )
                    add_row(
                        "video-all-4layer-marked",
                        "video_all_4layer",
                        "auto",
                        four_layer_mp4,
                        ".mp4",
                        "verified_removed",
                        reference_hex=ref_hex,
                        device=dev,
                    )

    if strict:
        emitted_ids = {str(r["case_id"]) for r in rows}
        missing = [cid for cid in STRICT_BUILTIN_REQUIRED_CASE_IDS if cid not in emitted_ids]
        if missing:
            raise RuntimeError(f"--builtin-suite --strict missing required case(s): {', '.join(missing)}")

    manifest_path = work_dir / "manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")
    return manifest_path


def _auto_video_device() -> str:
    try:
        from remove_ai_watermarks.video_invisible import pick_device

        return pick_device("auto")
    except Exception:
        return "cpu"


def _output_sha256(res: Any) -> str | None:
    after_sha = getattr(getattr(res, "after", None), "sha256", None)
    if isinstance(after_sha, str) and after_sha:
        return after_sha
    out = getattr(res, "output", None)
    return sha256_file(out) if out and Path(out).is_file() else None


def _try_perceptual_metrics(
    source_path: Path,
    out_path: Path,
    *,
    stream: int = 0,
    skipped: bool = False,
    source_info: object = None,
    delivered_info: object = None,
) -> tuple[dict[str, float] | None, str | None]:
    if skipped or not out_path.is_file():
        return None, None
    try:
        src_info = (
            source_info
            if isinstance(source_info, audio_io.AudioStreamInfo)
            else audio_io.probe_audio(source_path, stream=stream)
        )
        deliv_info = delivered_info if isinstance(delivered_info, audio_io.AudioStreamInfo) else None
        return (
            asdict(
                compute_perceptual_metrics(
                    source_path,
                    src_info,
                    out_path,
                    stream=stream,
                    delivered_info=deliv_info,
                )
            ),
            None,
        )
    except Exception as exc:
        return None, str(exc)


def _case_base_record(case: RemovalBenchmarkCase, actual_sha: str) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "generation_id": case.generation_id,
        "role": case.role,
        "surface": case.surface,
        "scheme": case.scheme,
        "expected_outcome": case.expected_outcome,
        "source_sha256": actual_sha,
    }


def _verified_transition(before: str | None, after: str | None, *, pos: str, neg: str) -> bool | None:
    if before == pos and after == neg:
        return True
    return False if after == pos else None


def _normalize_video_quality(vq: dict[str, Any]) -> dict[str, Any]:
    out = dict(vq)
    if isinstance(out.get("source_psnr_db"), float) and math.isinf(out["source_psnr_db"]):
        out["lossless_pixels"] = True
    for key in ("source_psnr_db", "min_frame_psnr_db"):
        val = out.get(key)
        if isinstance(val, float) and math.isinf(val):
            out[key] = None
    return out


def _aggregate_before_status(statuses: list[object]) -> str:
    if statuses and all(st == "not_detected" for st in statuses):
        return "not_detected"
    if "detected" in statuses:
        return "detected"
    return "unverified"


def _resolve_external_output(case: RemovalBenchmarkCase, external_outputs_dir: Path) -> Path:
    for candidate in (
        external_outputs_dir / f"{case.case_id}{case.output_suffix}",
        external_outputs_dir / f"{case.case_id}-out{case.output_suffix}",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Case {case.case_id}: missing external output {external_outputs_dir / (case.case_id + case.output_suffix)}"
    )


def evaluate_external_output_case(
    case: RemovalBenchmarkCase,
    external_outputs_dir: Path,
    *,
    preverified_sha256: str | None = None,
    strict: bool = False,
    _source_cache: dict[tuple[Any, ...], Any] | None = None,
) -> dict[str, Any]:
    """Score a pre-generated external competitor output on the identical receiver + quality gates."""
    actual_sha = preverified_sha256 or sha256_file(case.source_path)
    started = time.monotonic()
    base = _case_base_record(case, actual_sha)
    try:
        ext_path = _resolve_external_output(case, external_outputs_dir)
    except FileNotFoundError as exc:
        return {**base, "status": "unavailable", "reason": str(exc), "elapsed_seconds": 0.0}

    try:
        if case.surface in {"audio_invisible", "video_audio"}:
            cache_key = ("audio", case.source_path, case.stream, case.scheme)
            if _source_cache is not None and cache_key in _source_cache:
                before_rep = _source_cache[cache_key]
            else:
                before_rep = audio.identify_audio(case.source_path, stream=case.stream, scheme=case.scheme)  # type: ignore[arg-type]
                if _source_cache is not None:
                    _source_cache[cache_key] = before_rep
            after_rep = audio.identify_audio(ext_path, stream=case.stream, scheme=case.scheme)  # type: ignore[arg-type]
            out_sha = getattr(after_rep, "sha256", None) or sha256_file(ext_path)
            fid = measure_fidelity(case.source_path, before_rep.stream, ext_path, stream=case.stream)
            lossy = ext_path.suffix.lower() in AUDIO_LOSSY_OUTPUT_EXTENSIONS or ext_path.suffix.lower() == ".mp4"
            q_ok = audio_quality_passed(fid, lossy=lossy)
            ver = (
                audio.verification_outcome(before_rep, after_rep)
                if hasattr(before_rep, "detections") and hasattr(after_rep, "detections")
                else _verified_transition(
                    before_rep.watermark_status,
                    after_rep.watermark_status,
                    pos="detected",
                    neg="not_detected",
                )
            )
            perc, perc_err = _try_perceptual_metrics(
                case.source_path,
                ext_path,
                stream=case.stream,
                source_info=before_rep.stream,
                delivered_info=after_rep.stream,
            )
            scoring_secs = round(time.monotonic() - started, 3)
            passed = _check_outcome(
                case.expected_outcome,
                skipped=False,
                verified_removed=ver,
                quality_passed=q_ok,
                before_status=before_rep.watermark_status,
                byte_identical=out_sha == actual_sha,
            ) and not (strict and perc_err is not None)
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": out_sha,
                "selected_method": "external",
                "before_status": before_rep.watermark_status,
                "after_status": after_rep.watermark_status,
                "skipped": False,
                "byte_identical": out_sha == actual_sha,
                "verified_removed": ver,
                "quality_passed": q_ok,
                "fidelity": asdict(fid),
                "perceptual": perc,
                **({"perceptual_error": perc_err} if perc_err else {}),
                "scoring_seconds": scoring_secs,
                "elapsed_seconds": scoring_secs,
            }

        if case.surface == "video_audio_all_streams":
            cache_key = ("video_audio_all_streams", case.source_path, case.scheme)
            if _source_cache is not None and cache_key in _source_cache:
                src_streams, befores_ext = _source_cache[cache_key]
            else:
                src_streams = [
                    s for s in video_audio.stream_inventory(case.source_path) if s.get("codec_type") == "audio"
                ]
                befores_ext = [
                    audio.identify_audio(case.source_path, stream=ord_idx, scheme=case.scheme)  # type: ignore[arg-type]
                    for ord_idx in range(len(src_streams))
                ]
                if _source_cache is not None:
                    _source_cache[cache_key] = (src_streams, befores_ext)
            ext_streams = [s for s in video_audio.stream_inventory(ext_path) if s.get("codec_type") == "audio"]
            if not src_streams or len(ext_streams) != len(src_streams):
                raise RuntimeError("External video_audio_all_streams output changed the audio stream count")
            out_sha = sha256_file(ext_path)
            lossy = ext_path.suffix.lower() in AUDIO_LOSSY_OUTPUT_EXTENSIONS or ext_path.suffix.lower() == ".mp4"
            per_stream_fidelity: dict[str, dict[str, Any]] = {}
            per_stream_perceptual: dict[str, dict[str, float]] = {}
            per_stream_errors: dict[str, str] = {}
            before_statuses = [r.watermark_status for r in befores_ext]
            after_statuses: list[str] = []
            verdicts: list[bool | None] = []
            all_q_ok = True
            for ord_idx, b_rep in enumerate(befores_ext):
                a_rep = audio.identify_audio(ext_path, stream=ord_idx, scheme=case.scheme)  # type: ignore[arg-type]
                verdicts.append(audio.verification_outcome(b_rep, a_rep))
                after_statuses.append(a_rep.watermark_status)
                s_fid = measure_fidelity(case.source_path, b_rep.stream, ext_path, stream=ord_idx)
                per_stream_fidelity[str(ord_idx)] = asdict(s_fid)
                if not audio_quality_passed(s_fid, lossy=lossy):
                    all_q_ok = False
                s_perc, s_err = _try_perceptual_metrics(
                    case.source_path,
                    ext_path,
                    stream=ord_idx,
                    source_info=b_rep.stream,
                    delivered_info=a_rep.stream,
                )
                if s_perc is not None:
                    per_stream_perceptual[str(ord_idx)] = s_perc
                if s_err is not None:
                    per_stream_errors[str(ord_idx)] = s_err
            vam_before = _aggregate_before_status(before_statuses)
            agg_ver: bool | None
            if any(v is False for v in verdicts):
                agg_ver = False
            elif any(status == "detected" for status in before_statuses) and all(
                verdict is True if before_status == "detected" else before_status == after_status == "not_detected"
                for verdict, before_status, after_status in zip(verdicts, before_statuses, after_statuses, strict=True)
            ):
                agg_ver = True
            else:
                agg_ver = None
            scoring_secs = round(time.monotonic() - started, 3)
            passed = _check_outcome(
                case.expected_outcome,
                skipped=False,
                verified_removed=agg_ver,
                quality_passed=all_q_ok,
                before_status=vam_before,
                byte_identical=out_sha == actual_sha,
            ) and not (strict and bool(per_stream_errors))
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": out_sha,
                "selected_method": "external",
                "before_status": vam_before,
                "processed_ordinals": list(range(len(src_streams))),
                "skipped": False,
                "byte_identical": out_sha == actual_sha,
                "verified_removed": agg_ver,
                "per_stream_verification": {
                    str(ord_idx): {"before": before_status, "after": after_status, "verified_removed": verdict}
                    for ord_idx, (before_status, after_status, verdict) in enumerate(
                        zip(before_statuses, after_statuses, verdicts, strict=True)
                    )
                },
                "quality_passed": all_q_ok,
                "fidelity": per_stream_fidelity.get("0"),
                "per_stream_fidelity": per_stream_fidelity,
                "perceptual": per_stream_perceptual.get("0"),
                "per_stream_perceptual": per_stream_perceptual,
                **({"perceptual_errors": per_stream_errors} if per_stream_errors else {}),
                "scoring_seconds": scoring_secs,
                "elapsed_seconds": scoring_secs,
            }

        if case.surface == "video_all_4layer":
            if not case.reference_hex:
                raise ValueError(f"Case {case.case_id}: video_all_4layer requires reference_hex")
            cache_key = ("video_all_4layer", case.source_path, case.reference_hex, case.scheme)
            if _source_cache is not None and cache_key in _source_cache:
                vid_before, msg_before, audio_before, src_geom = _source_cache[cache_key]
            else:
                vid_before = video.identify_video(case.source_path)
                msg_before = video_messages.identify_video_message(
                    case.source_path, reference_hex=case.reference_hex, scheme="videoseal"
                )
                audio_before = audio.identify_audio(case.source_path, scheme=case.scheme)  # type: ignore[arg-type]
                src_geom = video_quality.delivered_geometry(case.source_path)
                if _source_cache is not None:
                    _source_cache[cache_key] = (vid_before, msg_before, audio_before, src_geom)
            vid_after = video.identify_video(ext_path)
            msg_after = video_messages.identify_video_message(
                ext_path, reference_hex=case.reference_hex, scheme="videoseal"
            )
            audio_after = audio.identify_audio(ext_path, scheme=case.scheme)  # type: ignore[arg-type]
            out_sha = getattr(msg_after, "sha256", None) or sha256_file(ext_path)
            aud_fid = measure_fidelity(case.source_path, audio_before.stream, ext_path, stream=0)
            lossy_4l = ext_path.suffix.lower() in AUDIO_LOSSY_OUTPUT_EXTENSIONS or ext_path.suffix.lower() == ".mp4"
            aud_q_ok = audio_quality_passed(aud_fid, lossy=lossy_4l)
            vq_4l: dict[str, Any] | None = None
            vq_err: str | None = None
            try:
                vq_4l = _normalize_video_quality(
                    video_quality.measure_video_fidelity(
                        case.source_path, ext_path, source_geometry=src_geom, duration=None
                    )
                )
            except Exception as exc:
                vq_err = str(exc)
            perc_4l, perc_err_4l = _try_perceptual_metrics(
                case.source_path,
                ext_path,
                stream=0,
                source_info=audio_before.stream,
                delivered_info=audio_after.stream,
            )
            layers_ok = (
                vid_before.has_ai_metadata
                and vid_before.visible_mark is not None
                and msg_before.status == "matched"
                and audio_before.watermark_status == "detected"
                and not vid_after.has_ai_metadata
                and vid_after.visible_mark is None
                and msg_after.status == "not_matched"
                and audio_after.watermark_status == "not_detected"
            )
            q_passed = aud_q_ok and vq_err is None and video_quality.video_quality_passed(vq_4l)
            scoring_secs = round(time.monotonic() - started, 3)
            passed = (
                case.expected_outcome == "verified_removed"
                and layers_ok
                and q_passed
                and not (strict and perc_err_4l is not None)
            )
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": out_sha,
                "selected_method": "external",
                "visible_mark_removed": vid_before.visible_mark if vid_after.visible_mark is None else None,
                "metadata_cleared": not vid_after.has_ai_metadata,
                "pixel_message_before": msg_before.status,
                "pixel_message_after": msg_after.status,
                "audio_after": audio_after.watermark_status,
                "skipped": False,
                "verified_removed": layers_ok,
                "quality_passed": q_passed,
                "video_quality": vq_4l,
                "perceptual": perc_4l,
                **({"video_quality_error": vq_err} if vq_err else {}),
                **({"perceptual_error": perc_err_4l} if perc_err_4l else {}),
                "scoring_seconds": scoring_secs,
                "elapsed_seconds": scoring_secs,
            }

        if case.surface == "video_message":
            if not case.reference_hex:
                raise ValueError(f"Case {case.case_id}: video_message requires reference_hex")
            vm_key = ("video_message", case.source_path, case.reference_hex, case.scheme)
            if _source_cache is not None and vm_key in _source_cache:
                before_vm, src_geom = _source_cache[vm_key]
            else:
                before_vm = video_messages.identify_video_message(
                    case.source_path,
                    reference_hex=case.reference_hex,
                    scheme=case.scheme,  # type: ignore[arg-type]
                )
                src_geom = video_quality.delivered_geometry(case.source_path)
                if _source_cache is not None:
                    _source_cache[vm_key] = (before_vm, src_geom)
            after_vm = video_messages.identify_video_message(
                ext_path,
                reference_hex=case.reference_hex,
                scheme=case.scheme,  # type: ignore[arg-type]
            )
            out_sha = getattr(after_vm, "sha256", None) or sha256_file(ext_path)
            vq = _normalize_video_quality(
                video_quality.measure_video_fidelity(
                    case.source_path, ext_path, source_geometry=src_geom, duration=None
                )
            )
            profile = "codec" if case.method == "codec" else "vae"
            q_ok = video_messages._quality_passes(profile, vq)
            ver = _verified_transition(before_vm.status, after_vm.status, pos="matched", neg="not_matched")
            scoring_secs = round(time.monotonic() - started, 3)
            passed = _check_outcome(
                case.expected_outcome,
                skipped=False,
                verified_removed=ver,
                quality_passed=q_ok,
                before_status=before_vm.status,
                byte_identical=out_sha == actual_sha,
            )
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": out_sha,
                "selected_method": "external",
                "before_status": before_vm.status,
                "after_status": after_vm.status,
                "skipped": False,
                "byte_identical": out_sha == actual_sha,
                "verified_removed": ver,
                "quality_passed": q_ok,
                "quality": vq,
                "scoring_seconds": scoring_secs,
                "elapsed_seconds": scoring_secs,
            }
    except ImportError as exc:
        return {
            **base,
            "status": "unavailable",
            "reason": str(exc),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    except Exception as exc:
        return {
            **base,
            "status": "failed",
            "reason": str(exc),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    raise ValueError(f"External output comparison does not yet support surface {case.surface!r}")


def evaluate_removal_case(
    case: RemovalBenchmarkCase,
    output_dir: Path,
    *,
    preverified_sha256: str | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Verify source digest, execute the public removal API, and score outcome & quality."""
    if preverified_sha256 is not None:
        actual_sha = preverified_sha256
    else:
        if not case.source_path.is_file():
            raise FileNotFoundError(f"Case {case.case_id}: missing source {case.source_path}")
        actual_sha = sha256_file(case.source_path)
        if actual_sha != case.source_sha256:
            raise ValueError(f"Case {case.case_id}: source digest mismatch ({actual_sha} != {case.source_sha256})")

    out_path = output_dir / f"{case.case_id}-out{case.output_suffix}"
    out_path.unlink(missing_ok=True)
    started = time.monotonic()
    base = _case_base_record(case, actual_sha)

    try:
        if case.surface in {"audio_invisible", "video_audio"}:
            runner = (
                audio.remove_audio_invisible if case.surface == "audio_invisible" else video_audio.remove_video_audio
            )
            av_kwargs: dict[str, Any] = {
                "stream": case.stream,
                "method": case.method,
                "scheme": case.scheme,
            }
            if case.bandwidth_kbps is not None:
                av_kwargs["bandwidth_kbps"] = case.bandwidth_kbps
            res_av: Any = runner(
                case.source_path,
                out_path,
                **av_kwargs,
            )
            elapsed = time.monotonic() - started
            perc, perc_err = _try_perceptual_metrics(
                case.source_path,
                out_path,
                stream=case.stream,
                skipped=res_av.skipped,
                source_info=getattr(res_av.before, "stream", None),
                delivered_info=getattr(res_av.after, "stream", None) if res_av.after else None,
            )
            passed = _check_outcome(
                case.expected_outcome,
                skipped=res_av.skipped,
                verified_removed=res_av.verified_removed,
                quality_passed=res_av.quality_passed,
                before_status=res_av.before.watermark_status,
            ) and not (strict and not res_av.skipped and perc_err is not None)
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": _output_sha256(res_av),
                "selected_method": res_av.method,
                "before_status": res_av.before.watermark_status,
                "after_status": res_av.after.watermark_status if res_av.after else None,
                "skipped": res_av.skipped,
                "verified_removed": res_av.verified_removed,
                "quality_passed": res_av.quality_passed,
                **({"unchanged_streams": list(res_av.unchanged_streams)} if case.surface == "video_audio" else {}),
                "fidelity": asdict(res_av.fidelity) if res_av.fidelity else None,
                "perceptual": perc,
                **({"perceptual_error": perc_err} if perc_err else {}),
                "elapsed_seconds": round(elapsed, 3),
            }

        if case.surface == "video_audio_all_streams":
            vam_kwargs: dict[str, Any] = {
                "method": case.method,
                "scheme": case.scheme,
            }
            if case.bandwidth_kbps is not None:
                vam_kwargs["bandwidth_kbps"] = case.bandwidth_kbps
            res_vam = video_audio.remove_video_audio_all_streams(
                case.source_path,
                out_path,
                **vam_kwargs,
            )
            elapsed = time.monotonic() - started
            vam_befores = [getattr(getattr(s, "before", None), "watermark_status", None) for s in res_vam.streams]
            vam_before_status = _aggregate_before_status(vam_befores)
            per_stream_fidelity: dict[str, dict[str, Any]] = {}
            per_stream_perceptual: dict[str, dict[str, float]] = {}
            per_stream_errors: dict[str, str] = {}
            all_streams_q_ok = res_vam.quality_passed is True
            for ord_idx in res_vam.processed_ordinals:
                s_item = res_vam.streams[ord_idx] if 0 <= ord_idx < len(res_vam.streams) else None
                if s_item is None:
                    all_streams_q_ok = False
                    continue
                if getattr(s_item, "quality_passed", True) is False:
                    all_streams_q_ok = False
                if getattr(s_item, "fidelity", None) is not None:
                    per_stream_fidelity[str(ord_idx)] = asdict(s_item.fidelity)
                s_perc, s_err = _try_perceptual_metrics(
                    case.source_path,
                    out_path,
                    stream=ord_idx,
                    skipped=res_vam.skipped,
                    source_info=getattr(getattr(s_item, "before", None), "stream", None),
                    delivered_info=getattr(getattr(s_item, "after", None), "stream", None),
                )
                if s_perc is not None:
                    per_stream_perceptual[str(ord_idx)] = s_perc
                if s_err is not None:
                    per_stream_errors[str(ord_idx)] = s_err

            effective_q = all_streams_q_ok if not res_vam.skipped else res_vam.quality_passed
            passed = _check_outcome(
                case.expected_outcome,
                skipped=res_vam.skipped,
                verified_removed=res_vam.verified_removed,
                quality_passed=effective_q,
                before_status=vam_before_status,
            ) and not (strict and not res_vam.skipped and bool(per_stream_errors))
            first_fid = next((s.fidelity for s in res_vam.streams if s.fidelity is not None), None)
            methods = sorted({s.method for i, s in enumerate(res_vam.streams) if i in res_vam.processed_ordinals})
            last_idx = res_vam.processed_ordinals[-1] if res_vam.processed_ordinals else -1
            last_stream = res_vam.streams[last_idx] if 0 <= last_idx < len(res_vam.streams) else res_vam
            first_ord = res_vam.processed_ordinals[0] if res_vam.processed_ordinals else 0
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": _output_sha256(last_stream),
                "selected_method": "+".join(methods) if methods else "-",
                "before_status": vam_before_status,
                "processed_ordinals": list(res_vam.processed_ordinals),
                "unchanged_streams": list(res_vam.unchanged_streams),
                "skipped": res_vam.skipped,
                "verified_removed": res_vam.verified_removed,
                "quality_passed": effective_q,
                "fidelity": asdict(first_fid) if first_fid else None,
                "per_stream_fidelity": per_stream_fidelity,
                "perceptual": per_stream_perceptual.get(str(first_ord)),
                "per_stream_perceptual": per_stream_perceptual,
                **({"perceptual_errors": per_stream_errors} if per_stream_errors else {}),
                "elapsed_seconds": round(elapsed, 3),
            }

        if case.surface == "video_all_4layer":
            if not case.reference_hex:
                raise ValueError(f"Case {case.case_id}: video_all_4layer requires reference_hex")
            msg_before = video_messages.identify_video_message(
                case.source_path, reference_hex=case.reference_hex, scheme="videoseal"
            )
            res_4l = video.remove_video_all(
                case.source_path,
                out_path,
                include_invisible=True,
                invisible_profile="auto",
                long_side=case.long_side,
                device=case.device,
                temporal_stabilize=True,
                include_audio_invisible=True,
                audio_scheme=case.scheme,  # type: ignore[arg-type]
                audio_method=case.method,  # type: ignore[arg-type]
            )
            elapsed = time.monotonic() - started
            vid_after = video.identify_video(out_path)
            msg_after = video_messages.identify_video_message(
                out_path, reference_hex=case.reference_hex, scheme="videoseal"
            )
            audio_after = audio.identify_audio(out_path, scheme=case.scheme)  # type: ignore[arg-type]
            audio_after_status = audio_after.watermark_status
            vq_4l: dict[str, Any] | None = None
            vq_err: str | None = None
            try:
                src_geom = video_quality.delivered_geometry(case.source_path)
                vq_4l = video_quality.measure_video_fidelity(
                    case.source_path,
                    out_path,
                    source_geometry=src_geom,
                    duration=None,
                )
            except Exception as exc:
                vq_err = str(exc)
            perc_4l, perc_err_4l = _try_perceptual_metrics(
                case.source_path,
                out_path,
                stream=0,
                delivered_info=getattr(audio_after, "stream", None),
            )
            layers_ok = (
                msg_before.status == "matched"
                and bool(res_4l.detected_metadata)
                and not res_4l.remaining_metadata
                and res_4l.visible_mark is not None
                and res_4l.visible_removed_frames > 0
                and vid_after.visible_mark is None
                and not vid_after.has_ai_metadata
                and msg_after.status == "not_matched"
                and res_4l.audio.stream_action == "processed"
                and res_4l.audio.watermark_status == "not_detected"
                and audio_after_status == "not_detected"
            )
            if vq_4l is not None:
                vq_4l = _normalize_video_quality(vq_4l)
            q_passed = (
                getattr(res_4l, "audio_quality_passed", None) is True
                and vq_err is None
                and video_quality.video_quality_passed(vq_4l)
            )
            passed = (
                case.expected_outcome == "verified_removed"
                and layers_ok
                and q_passed
                and not (strict and perc_err_4l is not None)
            )
            visual_label = getattr(res_4l, "invisible_profile", None) or "vae"
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": getattr(msg_after, "sha256", None) or _output_sha256(res_4l),
                "selected_method": f"4-layer(meta+vis+{visual_label}+audio)",
                "visible_mark_removed": res_4l.visible_mark,
                "metadata_cleared": not res_4l.remaining_metadata,
                "pixel_message_before": msg_before.status,
                "pixel_message_after": msg_after.status,
                "audio_after": audio_after_status,
                "skipped": False,
                "verified_removed": layers_ok,
                "quality_passed": q_passed,
                "video_quality": vq_4l,
                "perceptual": perc_4l,
                **({"video_quality_error": vq_err} if vq_err else {}),
                **({"perceptual_error": perc_err_4l} if perc_err_4l else {}),
                "elapsed_seconds": round(elapsed, 3),
            }

        if case.surface == "video_message":
            if not case.reference_hex:
                raise ValueError(f"Case {case.case_id}: video_message requires reference_hex")
            res_vm = video_messages.remove_video_message(
                case.source_path,
                out_path,
                reference_hex=case.reference_hex,
                scheme=case.scheme,  # type: ignore[arg-type]
                method=case.method,  # type: ignore[arg-type]
                long_side=case.long_side,
                device=case.device,  # type: ignore[arg-type]
            )
            elapsed = time.monotonic() - started
            passed = _check_outcome(
                case.expected_outcome,
                skipped=res_vm.skipped,
                verified_removed=res_vm.verified_removed,
                quality_passed=res_vm.quality_passed,
                before_status=res_vm.before.status,
            )
            return {
                **base,
                "status": "passed" if passed else "failed",
                "output_sha256": _output_sha256(res_vm),
                "selected_method": res_vm.method,
                "noise_std": res_vm.noise_std,
                "before_status": res_vm.before.status,
                "after_status": res_vm.after.status if res_vm.after else None,
                "skipped": res_vm.skipped,
                "verified_removed": res_vm.verified_removed,
                "quality_passed": res_vm.quality_passed,
                "quality": dict(res_vm.quality) if res_vm.quality else None,
                "elapsed_seconds": round(elapsed, 3),
            }
    except ImportError as exc:
        return {
            **base,
            "status": "unavailable",
            "reason": str(exc),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    except (audio.AudioVerificationIncomplete, video_messages.VideoMessageVerificationIncomplete) as exc:
        return {
            **base,
            "status": "failed",
            "reason": str(exc),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    raise ValueError(f"Unsupported benchmark surface: {case.surface}")


def _check_outcome(
    expected: ExpectedOutcome,
    *,
    skipped: bool,
    verified_removed: bool | None,
    quality_passed: bool | None,
    before_status: str | None = None,
    byte_identical: bool = False,
) -> bool:
    if expected == "skipped_clean":
        return (
            (skipped is True or (byte_identical and quality_passed is True))
            and verified_removed is None
            and before_status in {"not_detected", "not_matched"}
        )
    if expected == "verified_removed":
        return skipped is False and verified_removed is True and quality_passed is True
    if expected == "control_stays_positive":
        return before_status in {"detected", "matched"} and (
            skipped is True or (skipped is False and verified_removed is False)
        )
    if expected == "unverified":
        return verified_removed is None and (skipped is True or quality_passed is True)
    return False


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Render a compact Markdown table summarizing all benchmark cases."""
    lines = [
        "# Audio and Video Removal Benchmark Summary",
        "",
        f"- Manifest SHA-256: `{report['manifest_sha256']}`",
        f"- Total cases: `{report['counts']['total']}` (`passed={report['counts']['passed']}`, "
        f"`failed={report['counts']['failed']}`, `unavailable={report['counts']['unavailable']}`)",
        "",
        "| Case | Surface | Scheme | Expected | Status | Method | Quality metric | Elapsed (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["results"]:
        metric = "-"
        if row.get("fidelity"):
            fid = row["fidelity"]
            snr = f"{fid['snr_db']:.2f} dB" if fid.get("snr_db") is not None else "n/a"
            rms_err = f"{fid['rms_error']:.4f}" if fid.get("rms_error") is not None else "n/a"
            metric = f"SNR {snr}, RMS err {rms_err}"
            perc = row.get("perceptual")
            if isinstance(perc, dict) and perc.get("mr_stft_loss") is not None:
                metric += f", MR-STFT {perc['mr_stft_loss']:.3f}, Mel {perc['mel_distance_db']:.2f} dB"
        elif row.get("quality") or row.get("video_quality"):
            q = row.get("quality") or row["video_quality"]
            psnr = f"{q['source_psnr_db']:.2f} dB" if q.get("source_psnr_db") is not None else "lossless"
            ssim = f"{q['source_ssim']:.4f}" if q.get("source_ssim") is not None else "n/a"
            metric = f"PSNR {psnr}, SSIM {ssim}"
            if q.get("source_color_ssim") is not None:
                metric += f", cSSIM {q['source_color_ssim']:.4f}"
        lines.append(
            f"| `{row['case_id']}` | `{row['surface']}` | `{row['scheme']}` | "
            f"`{row['expected_outcome']}` | `{row['status']}` | "
            f"`{row.get('selected_method') or '-'}` | {metric} | {row['elapsed_seconds']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def run_removal_benchmark(
    manifest_path: Path,
    *,
    work_dir: Path,
    output_json: Path,
    output_markdown: Path | None = None,
    external_outputs_dir: Path | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate all input digests up front, run removal cases, and save reports."""
    _ensure_new_file(output_json)
    if output_markdown is not None:
        _ensure_new_file(output_markdown)

    cases = load_manifest(manifest_path)
    if not cases:
        raise ValueError(f"Benchmark manifest {manifest_path} contains zero cases")

    # Pre-verify all source hashes before running any removal model
    checked_digests: dict[Path, str] = {}
    for case in cases:
        if not case.source_path.is_file():
            raise FileNotFoundError(f"Case {case.case_id}: missing source {case.source_path}")
        actual = checked_digests.setdefault(case.source_path, sha256_file(case.source_path))
        if actual != case.source_sha256:
            raise ValueError(f"Case {case.case_id}: source SHA-256 mismatch before benchmark start")

    if external_outputs_dir is not None:
        src_cache: dict[tuple[Any, ...], Any] = {}
        results = [
            evaluate_external_output_case(
                case,
                external_outputs_dir,
                preverified_sha256=case.source_sha256,
                strict=strict,
                _source_cache=src_cache,
            )
            for case in cases
        ]
    else:
        outputs_dir = work_dir / "delivered"
        outputs_dir.mkdir(parents=True, exist_ok=True)
        results = [
            evaluate_removal_case(
                case,
                outputs_dir,
                preverified_sha256=case.source_sha256,
                strict=strict,
            )
            for case in cases
        ]

    report = {
        "schema_version": SCHEMA_VERSION,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "mode": "external_comparator" if external_outputs_dir is not None else "self",
        "counts": _tally_counts(results),
        "results": results,
    }
    _write_benchmark_report(report, output_json, output_markdown, format_markdown_summary)
    return report


def _tally_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "passed"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "unavailable": sum(1 for r in results if r["status"] == "unavailable"),
    }


def _write_benchmark_report(
    report: dict[str, Any],
    output_json: Path,
    output_markdown: Path | None,
    markdown_formatter: Any,
) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_markdown is not None:
        output_markdown.parent.mkdir(parents=True, exist_ok=True)
        output_markdown.write_text(markdown_formatter(report), encoding="utf-8")


def _verify_copied_audio_packets(source: Path, output: Path) -> bool:
    """Verify compressed audio packets and PTS/DTS timing match across every audio stream."""
    src_aud = [s for s in video_audio.stream_inventory(source) if s.get("codec_type") == "audio"]
    dst_aud = [s for s in video_audio.stream_inventory(output) if s.get("codec_type") == "audio"]
    if len(src_aud) != len(dst_aud):
        return False
    for s_stream, d_stream in zip(src_aud, dst_aud, strict=True):
        video_audio.verify_stream_packets(source, output, int(s_stream["index"]), output_index=int(d_stream["index"]))
    return True


def _write_tagged_audio(
    dst: Path,
    samples: Any,
    sample_rate: int,
    *,
    c2pa_org: str | None = None,
    claim_generator: str | None = None,
    synthid_action: bool = False,
    suno_atom: bool = False,
) -> Path:
    """Encode audio via audio_io.write_audio and optionally sign a real C2PA manifest or Suno atom."""
    from datetime import UTC, datetime
    from fractions import Fraction

    channels = int(samples.shape[1]) if getattr(samples, "ndim", 1) == 2 else 1
    stub_info = audio_io.AudioStreamInfo(
        index=0,
        sample_rate=sample_rate,
        channels=channels,
        codec="pcm_f32le",
        start_time=Fraction(0),
        duration=Fraction(int(samples.shape[0]), sample_rate),
        channel_layout="stereo" if channels == 2 else "mono",
        sample_fmt="flt",
    )
    unsigned_dst = dst.parent / f".unsigned-{dst.name}" if (c2pa_org or suno_atom) else dst
    audio_io.write_audio(stub_info, unsigned_dst, [samples])
    if suno_atom:
        tagged_dst = dst.parent / f".suno-{dst.name}" if c2pa_org else dst
        subprocess.run(  # noqa: S603
            [
                require_video_tool("ffmpeg"),
                "-y",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(unsigned_dst),
                "-c",
                "copy",
                "-metadata",
                "comment=Made with Suno; created=2026-10-01T12:00:00Z; id=12345678-1234-5678-1234-567812345678",
                str(tagged_dst),
            ],
            check=True,
        )
        unsigned_dst.unlink(missing_ok=True)
        unsigned_dst = tagged_dst
    if not c2pa_org:
        return dst

    from c2pa import Builder, C2paSignerInfo, Context, Signer
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    key = ed25519.Ed25519PrivateKey.generate()
    subj = x509.Name(
        [
            x509.NameAttribute(x509.NameOID.ORGANIZATION_NAME, c2pa_org),
            x509.NameAttribute(x509.NameOID.COMMON_NAME, c2pa_org),
        ]
    )
    doc_oid = "1.3.6.1.5.5.7.3.36"
    cert = (
        x509.CertificateBuilder()
        .subject_name(subj)
        .issuer_name(subj)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(datetime(2020, 1, 1, tzinfo=UTC))
        .not_valid_after(datetime(2120, 1, 1, tzinfo=UTC))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, None, None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([x509.ObjectIdentifier(doc_oid)]), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
        .sign(key, None)
    )
    signer_info = C2paSignerInfo(
        "ed25519",
        cert.public_bytes(serialization.Encoding.PEM),
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
        None,
    )
    actions: list[dict[str, Any]] = [
        {
            "action": "c2pa.created",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            **({"description": "Watermarked with SynthID"} if synthid_action else {}),
        }
    ]
    manifest = {
        "claim_generator": claim_generator or c2pa_org,
        "assertions": [{"label": "c2pa.actions", "data": {"actions": actions}}],
    }
    mime = {".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".wav": "audio/wav"}[dst.suffix.lower()]
    with (
        Context.from_dict({"trust": {"trust_config": doc_oid}}) as ctx,
        Signer.from_info(signer_info) as signer,
        Builder(manifest, context=ctx) as builder,
        unsigned_dst.open("rb") as in_stream,
        dst.open("wb") as out_stream,
    ):
        builder.sign(signer, mime, in_stream, out_stream)
    unsigned_dst.unlink(missing_ok=True)
    return dst


def format_provider_matrix_markdown(report: dict[str, Any]) -> str:
    """Render Markdown summary for the 3-mode real-provider benchmark matrix."""
    lines = [
        "# Real-Provider 3-Mode Audio/Video Verification Matrix",
        "",
        f"- Total cases: `{report['counts']['total']}` (`passed={report['counts']['passed']}`, "
        f"`failed={report['counts']['failed']}`, `unavailable={report['counts']['unavailable']}`)",
        "",
        "| Mode | Case | Provider | Metadata state | Status | Detail | Elapsed (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["results"]:
        lines.append(
            f"| `{row['mode']}` | `{row['case_id']}` | `{row['provider']}` | "
            f"`{row['metadata_state']}` | `{row['status']}` | {row['detail']} | {row['elapsed_seconds']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _stamp_higgsfield_visible_video(src_mp4: Path, dst_mp4: Path) -> Path:
    """Stamp the free-tier HIGGSFIELD AI overlay onto ``src_mp4`` while preserving its audio and TC260/C2PA."""
    import cv2
    import numpy as np
    import render_visible_examples as rve

    from remove_ai_watermarks.video_decode import open_video_capture
    from remove_ai_watermarks.video_encoding import (
        VideoEncodeProfile,
        finish_raw_video_encoder,
        raw_video_command,
        start_raw_video_encoder,
    )
    from remove_ai_watermarks.video_visible import _template_sources

    tmpl = _template_sources()["higgsfield"]
    cap = open_video_capture(src_mp4)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x, y, tw, th = rve.higgsfield_video_box(w, h, tmpl.shape)
    alpha = cv2.resize(tmpl, (tw, th)).astype(np.float32) / 255.0

    vid_only = dst_mp4.parent / f".vid-{dst_mp4.name}"
    enc = start_raw_video_encoder(
        raw_video_command(vid_only, width=w, height=h, fps=fps, crf=16, profile=VideoEncodeProfile())
    )
    count = 0
    while count < 36:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        stamped = rve.composite_higgsfield_mark(frame, alpha, x, y, 248.0)
        if enc.stdin is None:
            raise RuntimeError("raw video encoder stdin unavailable")
        enc.stdin.write(stamped.tobytes())
        count += 1
    cap.release()
    finish_raw_video_encoder(enc, vid_only, operation="higgsfield stamp")
    subprocess.run(  # noqa: S603
        [
            require_video_tool("ffmpeg"),
            "-y",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(vid_only),
            "-i",
            str(src_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-map_metadata",
            "1",
            "-movflags",
            "use_metadata_tags",
            "-c",
            "copy",
            "-shortest",
            str(dst_mp4),
        ],
        check=True,
    )
    vid_only.unlink(missing_ok=True)
    return dst_mp4


def run_provider_mode_matrix(
    *,
    work_dir: Path,
    output_json: Path,
    output_markdown: Path | None = None,
) -> dict[str, Any]:
    """Verify (1) video+audio, (2) video-only, and (3) audio-only across intact & stripped metadata."""
    import numpy as np
    import soundfile as sf

    from remove_ai_watermarks._internal import audio_dac, audioseal, perth, wavmark
    from remove_ai_watermarks.video_encoding import (
        VideoEncodeProfile,
        finish_raw_video_encoder,
        probe_video_encode_profile,
        probe_video_timestamps,
        raw_video_command,
        start_raw_video_encoder,
    )

    _ensure_new_file(output_json)
    if output_markdown is not None:
        _ensure_new_file(output_markdown)

    stage_dir = work_dir / "provider_matrix"
    stage_dir.mkdir(parents=True, exist_ok=True)
    dev = _auto_video_device()
    aud_dev = audio.resolve_audio_device("auto", "dac")
    results: list[dict[str, Any]] = []

    def record_case(
        case_id: str,
        mode: Literal["video_and_audio", "video_only", "audio_only"],
        provider: str,
        metadata_state: Literal["intact_auto", "stripped_explicit", "clean_control"],
        fn: Any,
        *args: Any,
    ) -> None:
        t0 = time.monotonic()
        extra: dict[str, Any] = {}
        try:
            ok, detail, out_path = fn(*args)
            status = "passed" if ok else "failed"
            if out_path is not None and out_path.is_file():
                extra["output_sha256"] = sha256_file(out_path)
        except ImportError as exc:
            status, detail = "unavailable", str(exc)
        except Exception as exc:
            status, detail = "failed", f"{type(exc).__name__}: {exc}"
        if status != "passed":
            log.warning("Provider matrix case %s (%s): %s", case_id, status, detail)
        results.append(
            {
                "case_id": case_id,
                "mode": mode,
                "provider": provider,
                "metadata_state": metadata_state,
                "status": status,
                "detail": detail,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                **extra,
            }
        )

    # ── Mode 1: Video + Audio together ──────────────────────────────────────
    veo_orig = REPO / "data/fixtures/visible/veo/provider-original.mp4"

    def _m1_veo_auto() -> tuple[bool, str, Path]:
        out = stage_dir / "m1_veo_auto.mp4"
        res = video.remove_video_all(
            veo_orig,
            out,
            include_invisible=True,
            device=dev,
            audio_scheme="audioseal",
            audio_vocoder_device=aud_dev,
        )
        after = video.identify_video(out, check_visible=True)
        ok = (
            res.visible_mark == "veo"
            and res.visible_removed_frames > 0
            and res.invisible_profile == "synthid"
            and res.audio_processed_streams == (0,)
            and res.audio_quality_passed is True
            and not res.remaining_metadata
            and after.visible_mark is None
            and not after.has_ai_metadata
        )
        detail = f"mark={res.visible_mark}, profile={res.invisible_profile}, aud_streams={res.audio_processed_streams}"
        return ok, detail, out

    record_case("av-veo-auto", "video_and_audio", "Google Veo 3.1", "intact_auto", _m1_veo_auto)

    def _m1_veo_stripped() -> tuple[bool, str, Path]:
        stripped = stage_dir / "m1_veo_stripped_in.mp4"
        video.remove_video_metadata(veo_orig, stripped)
        out = stage_dir / "m1_veo_stripped_out.mp4"
        res = video.remove_video_all(
            stripped,
            out,
            mark="veo",
            include_invisible=True,
            invisible_profile="synthid",
            device=dev,
            include_audio_invisible=True,
            audio_vendor="google",
            audio_scheme="audioseal",
            audio_vocoder_device=aud_dev,
        )
        after = video.identify_video(out, check_visible=True)
        ok = (
            res.visible_mark == "veo"
            and res.invisible_profile == "synthid"
            and res.audio_processed_streams == (0,)
            and res.audio_quality_passed is True
            and after.visible_mark is None
        )
        return ok, f"stripped->veo+synthid+DAC, aud_streams={res.audio_processed_streams}", out

    record_case("av-veo-stripped-explicit", "video_and_audio", "Google Veo 3.1", "stripped_explicit", _m1_veo_stripped)

    seedance_orig = REPO / "data/captures/2026-09/dreamina/seedance-2-0.mp4"

    def _m1_seedance_auto() -> tuple[bool, str, Path]:
        out = stage_dir / "m1_seedance_auto.mp4"
        res = video.remove_video_all(seedance_orig, out, include_invisible=True, device=dev)
        aud_exact = _verify_copied_audio_packets(seedance_orig, out)
        after = video.identify_video(out, check_visible=True)
        ok = (
            res.visible_mark == "dreamina"
            and res.invisible_profile == "seedance"
            and res.audio_processed_streams == ()
            and aud_exact
            and after.visible_mark is None
            and not after.has_ai_metadata
        )
        return ok, f"profile={res.invisible_profile}, audio_packets_identical={aud_exact}", out

    record_case("av-seedance20-auto", "video_and_audio", "ByteDance Seedance 2.0", "intact_auto", _m1_seedance_auto)

    def _run_av_intact(
        name: str,
        src_rel: str,
        expected_vis: str | None,
        expected_plat: str | None,
        expected_tool: str | None = None,
    ) -> tuple[bool, str, Path]:
        sp = REPO / src_rel
        before_v = video.identify_video(sp, check_visible=expected_vis is not None)
        out = stage_dir / f"{name}.mp4"
        res = video.remove_video_all(sp, out)
        aud_exact = _verify_copied_audio_packets(sp, out)
        after = video.identify_video(out, check_visible=expected_vis is not None)
        ok = (
            before_v.is_ai_generated is True
            and (expected_plat is None or before_v.platform == expected_plat)
            and (expected_tool is None or before_v.metadata_markers.get("ai_tool") == expected_tool)
            and bool(res.detected_metadata)
            and not res.remaining_metadata
            and res.visible_mark == expected_vis
            and aud_exact
            and not after.has_ai_metadata
            and (expected_vis is None or after.visible_mark is None)
        )
        return ok, f"plat={before_v.platform}, vis={res.visible_mark}, aud_exact={aud_exact}", out

    for cid, prov, rel_p, exp_mark, exp_plat, exp_tool in (
        (
            "av-hailuo-auto",
            "MiniMax Hailuo 2.3",
            "data/fixtures/provenance/higgsfield-hailuo-2-3.mp4",
            None,
            "MiniMax Hailuo AI",
            None,
        ),
        (
            "av-happyhorse-auto",
            "HappyHorse 1.0 (Higgsfield)",
            "data/fixtures/provenance/higgsfield-happyhorse.mp4",
            None,
            "Alibaba Tongyi (Wan, HappyHorse)",
            None,
        ),
        (
            "av-flux3-video-auto",
            "Black Forest Labs FLUX 3 Video",
            "data/captures/2026-09/higgsfield/flux-3-video.mp4",
            None,
            "Black Forest Labs (FLUX)",
            "FLUX.3",
        ),
        (
            "av-flux3-edit-auto",
            "Black Forest Labs FLUX 3 Edit",
            "data/captures/2026-09/higgsfield/edit-flux-3.mp4",
            None,
            "Black Forest Labs (FLUX)",
            "FLUX.3",
        ),
        (
            "av-kling-o3-auto",
            "Kuaishou Kling O3",
            "data/captures/2026-09/runway/kling-o3-standard.mp4",
            None,
            "Kuaishou Kling AI",
            None,
        ),
        (
            "av-grok-video-auto",
            "xAI Grok Imagine Video",
            "data/fixtures/provenance/xai-grok-imagine-video.mp4",
            None,
            "xAI Grok Imagine",
            None,
        ),
        (
            "av-wan27-video-auto",
            "Alibaba Wan 2.7",
            "data/captures/2026-09/higgsfield/wan-2-7.mp4",
            None,
            "Alibaba Tongyi (Wan, HappyHorse)",
            None,
        ),
    ):
        record_case(
            cid,
            "video_and_audio",
            prov,
            "intact_auto",
            _run_av_intact,
            cid,
            rel_p,
            exp_mark,
            exp_plat,
            exp_tool,
        )

    def _m1_higgsfield_free_happyhorse() -> tuple[bool, str, Path]:
        stamped = _stamp_higgsfield_visible_video(
            REPO / "data/fixtures/provenance/higgsfield-happyhorse.mp4",
            stage_dir / "m1_hf_free_happyhorse_in.mp4",
        )
        out = stage_dir / "m1_hf_free_happyhorse_out.mp4"
        res = video.remove_video_all(stamped, out)
        aud_exact = _verify_copied_audio_packets(stamped, out)
        after = video.identify_video(out, check_visible=True)
        ok = (
            res.visible_mark == "higgsfield"
            and res.visible_removed_frames > 0
            and "aigc_label" in res.detected_metadata
            and not res.remaining_metadata
            and aud_exact
            and after.visible_mark is None
            and not after.has_ai_metadata
        )
        return ok, f"vis={res.visible_mark}, frames={res.visible_removed_frames}, aud_exact={aud_exact}", out

    record_case(
        "av-higgsfield-free-happyhorse",
        "video_and_audio",
        "Higgsfield Free Tier (HappyHorse + HIGGSFIELD AI)",
        "intact_auto",
        _m1_higgsfield_free_happyhorse,
    )

    def _run_clean_video_control(name: str, src_rel: str) -> tuple[bool, str, Path]:
        import filecmp

        sp = REPO / src_rel
        out = stage_dir / f"{name}.mp4"
        res = video.remove_video_all(sp, out)
        same_bytes = filecmp.cmp(sp, out, shallow=False)
        ok = not res.detected_metadata and res.visible_mark is None and res.audio_processed_streams == () and same_bytes
        return ok, f"byte_identical={same_bytes}", out

    for cid, prov, rel_p in (
        ("av-ltx25-clean-control", "Lightricks LTX 2.5 (clean)", "data/captures/2026-09/runway/ltx-2-5-fast.mp4"),
        (
            "av-genjutsu-motion-control-clean",
            "Higgsfield Genjutsu Motion Control (paid)",
            "data/fixtures/provenance/higgsfield-genjutsu-motion-control.mp4",
        ),
    ):
        record_case(cid, "video_and_audio", prov, "clean_control", _run_clean_video_control, cid, rel_p)

    # ── Mode 2: Video alone ─────────────────────────────────────────────────
    def _run_video_meta_only(name: str, src_rel: str) -> tuple[bool, str, Path]:
        sp = REPO / src_rel
        out = stage_dir / f"{name}.mp4"
        res = video.remove_video_metadata(sp, out)
        aud_ok = _verify_copied_audio_packets(sp, out)
        ok = bool(res.detected) and not res.remaining and aud_ok
        return ok, f"removed={sorted(res.detected)}, aud_preserved={aud_ok}", out

    for cid, prov, rel_p in (
        (
            "vid-kling-sei-metadata",
            "Kuaishou Kling 3.0 SEI+TC260",
            "data/fixtures/provenance/higgsfield-kling-3-0-turbo.mp4",
        ),
        ("vid-runway-gen45-metadata", "Runway Gen-4.5", "data/fixtures/provenance/runway-gen45-video.mp4"),
        (
            "vid-wan30-prime-metadata",
            "Alibaba Wan 3.0 Prime",
            "data/captures/2026-09/higgsfield/wan-3-0-prime.mp4",
        ),
        (
            "vid-happyhorse-metadata",
            "Alibaba HappyHorse 1.0",
            "data/fixtures/provenance/higgsfield-happyhorse.mp4",
        ),
    ):
        record_case(cid, "video_only", prov, "intact_auto", _run_video_meta_only, cid, rel_p)

    def _m2_veo_visible_only() -> tuple[bool, str, Path]:
        out = stage_dir / "m2_veo_visible_only.mp4"
        res = video.remove_video_visible(veo_orig, out, mark="auto")
        aud_ok = _verify_copied_audio_packets(veo_orig, out)
        after = video.identify_video(out, check_visible=True)
        ok = res.mark == "veo" and res.removed_frames > 0 and aud_ok and after.visible_mark is None
        return ok, f"removed_frames={res.removed_frames}, aud_packets_identical={aud_ok}", out

    record_case("vid-veo-visible-only", "video_only", "Google Veo 3.1", "intact_auto", _m2_veo_visible_only)

    def _m2_higgsfield_visible_only() -> tuple[bool, str, Path]:
        ex_hf = REPO / "data/fixtures/visible/higgsfield/example.mp4"
        out = stage_dir / "m2_higgsfield_visible_only.mp4"
        res = video.remove_video_visible(ex_hf, out, mark="auto")
        after = video.identify_video(out, check_visible=True)
        ok = res.mark == "higgsfield" and res.removed_frames > 0 and after.visible_mark is None
        return ok, f"mark={res.mark}, removed_frames={res.removed_frames}", out

    record_case(
        "vid-higgsfield-visible-only",
        "video_only",
        "Higgsfield Intone / Free Tier",
        "stripped_explicit",
        _m2_higgsfield_visible_only,
    )

    def _m2_vfr_visual_invisible_only() -> tuple[bool, str, Path]:
        raw_mp4 = stage_dir / "m2_vfr_raw.mp4"
        enc = start_raw_video_encoder(
            raw_video_command(raw_mp4, width=320, height=240, fps=24.0, crf=16, profile=VideoEncodeProfile())
        )
        rng = np.random.default_rng(77)
        base = rng.integers(40, 200, size=(240, 320, 3), dtype=np.uint8)
        if enc.stdin is None:
            raise RuntimeError("raw video encoder stdin unavailable")
        for idx in range(12):
            fr = np.clip(base.astype(np.int16) + idx * 2, 0, 255).astype(np.uint8)
            enc.stdin.write(fr.tobytes())
        finish_raw_video_encoder(enc, raw_mp4, operation="vfr raw encode")
        aud_wav = stage_dir / "m2_vfr_aud.wav"
        sf.write(aud_wav, _synthetic_music_stereo_carrier(48000, 1.2, seed=78), 48000, subtype="FLOAT")
        vfr_src = stage_dir / "m2_vfr_src.mp4"
        subprocess.run(  # noqa: S603
            [
                require_video_tool("ffmpeg"),
                "-y",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(raw_mp4),
                "-i",
                str(aud_wav),
                "-vf",
                "settb=1/1000,setpts=N*80+mod(N\\,2)*20",
                "-fps_mode",
                "vfr",
                "-enc_time_base",
                "1/1000",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(vfr_src),
            ],
            check=True,
        )
        pts_before = probe_video_timestamps(vfr_src)
        out = stage_dir / "m2_vfr_seedance_out.mp4"
        res = video.remove_video_invisible(
            vfr_src,
            out,
            profile="seedance",
            device=dev,
            include_audio_invisible=False,
        )
        pts_after = probe_video_timestamps(out)
        aud_ok = _verify_copied_audio_packets(vfr_src, out)
        deltas_b = [round(b - a, 4) for a, b in itertools.pairwise(pts_before)]
        deltas_a = [round(b - a, 4) for a, b in itertools.pairwise(pts_after)]
        vfr_preserved = len(set(deltas_b)) > 1 and len(pts_before) == len(pts_after) and deltas_b == deltas_a
        ok = res.profile == "seedance" and vfr_preserved and aud_ok
        return ok, f"vfr_preserved={vfr_preserved}, aud_packets_identical={aud_ok}", out

    record_case(
        "vid-vfr-seedance-visual-only",
        "video_only",
        "ByteDance Seedance (VFR)",
        "stripped_explicit",
        _m2_vfr_visual_invisible_only,
    )

    def _m2_hdr10bit_visible() -> tuple[bool, str, Path]:
        clip_10b = stage_dir / "m2_runway_10bit.mp4"
        ex_rw = REPO / "data/fixtures/visible/runway/example.mp4"
        subprocess.run(  # noqa: S603
            [
                require_video_tool("ffmpeg"),
                "-y",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(ex_rw),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p10le",
                "-crf",
                "14",
                str(clip_10b),
            ],
            check=True,
        )
        out = stage_dir / "m2_runway_10bit_clean.mp4"
        res = video.remove_video_visible(clip_10b, out, mark="runway")
        pix_fmt = probe_video_encode_profile(out).pixel_format
        after = video.identify_video(out, check_visible=True)
        ok = res.mark == "runway" and pix_fmt == "yuv420p10le" and after.visible_mark is None
        return ok, f"pix_fmt={pix_fmt}, mark_cleared={after.visible_mark is None}", out

    record_case(
        "vid-runway-10bit-visible",
        "video_only",
        "Runway Gen-4.5 (10-bit)",
        "stripped_explicit",
        _m2_hdr10bit_visible,
    )

    # ── Mode 3: Audio alone across modern vendors, Auto vs explicit vendor, & all 9 formats ─
    stereo_44k = _synthetic_music_stereo_carrier(44100, 2.2, seed=501)

    if audio_dac.is_available():

        def _run_cert_auto(
            vk: str,
            c2pa_org: str,
            claim_gen: str,
            synthid_act: bool,
            sfx: str,
        ) -> tuple[bool, str, Path]:
            src_f = _write_tagged_audio(
                stage_dir / f"m3_{vk}_in{sfx}",
                stereo_44k,
                44100,
                c2pa_org=c2pa_org,
                claim_generator=claim_gen,
                synthid_action=synthid_act,
            )
            before_rep = audio.identify_audio(src_f, scheme="audioseal")
            out_f = stage_dir / f"m3_{vk}_auto_out{sfx}"
            res = audio.remove_audio_all(
                src_f,
                out_f,
                include_invisible=True,
                scheme="audioseal",
                vocoder_device=aud_dev,
                before=before_rep,
            )
            ok = (
                before_rep.is_ai_generated is True
                and before_rep.resolved_vendor == vk
                and bool(res.detected_metadata)
                and not res.remaining_metadata
                and res.regenerated is True
                and res.resolved_vendor == vk
                and res.removal_outcome == "regenerated_unverified"
                and res.invisible_result is not None
                and res.invisible_result.method == "dac"
                and res.invisible_result.quality_passed is True
            )
            return ok, f"platform={before_rep.platform}, method=dac, c2pa_stripped=True", out_f

        for v_key, prov_label, org_name, claim_gen, is_synthid, ext in (
            ("google", "Google Lyria / Gemini Audio", "Google LLC", "Google C2PA Core Generator Library", True, ".mp3"),
            ("producer", "Producer.ai (Google SynthID)", "Producer.ai", "producer_ai", False, ".mp3"),
            ("elevenlabs", "ElevenLabs", "Eleven Labs", "ElevenLabs", False, ".m4a"),
        ):
            record_case(
                f"aud-{v_key}-auto",
                "audio_only",
                prov_label,
                "intact_auto",
                _run_cert_auto,
                v_key,
                org_name,
                claim_gen,
                is_synthid,
                ext,
            )

        stripped_src = stage_dir / "m3_stripped_shared_in.wav"
        sf.write(stripped_src, stereo_44k, 44100, subtype="FLOAT")
        stripped_before = audio.identify_audio(stripped_src, scheme="audioseal")

        def _run_stripped_vendor(vk: str, ext_out: str) -> tuple[bool, str, Path]:
            out_f = stage_dir / f"m3_stripped_{vk}_out{ext_out}"
            res = audio.remove_audio_all(
                stripped_src,
                out_f,
                vendor=vk,  # type: ignore[arg-type]
                scheme="audioseal",
                vocoder_device=aud_dev,
                before=stripped_before,
            )
            ok = (
                res.regenerated is True
                and res.resolved_vendor == vk
                and res.invisible_result is not None
                and res.invisible_result.quality_passed is True
                and not res.remaining_metadata
            )
            method_name = res.invisible_result.method if res.invisible_result else None
            return ok, f"vendor={vk}->{ext_out}, method={method_name}", out_f

        for v_key, prov_label, sfx in (
            ("google", "Google Audio (stripped)", ".wav"),
            ("producer", "Producer.ai (stripped)", ".flac"),
            ("elevenlabs", "ElevenLabs (stripped)", ".ogg"),
            ("suno", "Suno (stripped)", ".mp3"),
            ("udio", "Udio (stripped)", ".m4a"),
            ("openai", "OpenAI Audio (stripped)", ".opus"),
            ("cartesia", "Cartesia Sonic (stripped)", ".aac"),
            ("resemble", "Resemble AI (stripped)", ".mka"),
            ("microsoft", "Microsoft Audio (stripped)", ".oga"),
            ("mirelo", "Mirelo SFX (stripped)", ".wav"),
            ("inworld", "Inworld TTS (stripped)", ".mp3"),
            ("bytedance", "ByteDance Seed Audio (stripped)", ".m4a"),
            ("amazon", "Amazon Nova Sonic (stripped)", ".flac"),
            ("xai", "xAI Grok Voice (stripped)", ".ogg"),
            ("alibaba", "Alibaba Qwen/CosyVoice (stripped)", ".opus"),
            ("minimax", "MiniMax Speech-02 (stripped)", ".wav"),
        ):
            record_case(
                f"aud-{v_key}-stripped-{sfx.lstrip('.')}",
                "audio_only",
                prov_label,
                "stripped_explicit",
                _run_stripped_vendor,
                v_key,
                sfx,
            )

    def _m3_suno_intact_metadata_preserve() -> tuple[bool, str, Path]:
        src_f = _write_tagged_audio(stage_dir / "m3_suno_atom.mp3", stereo_44k, 44100, suno_atom=True)
        before_rep = audio.identify_audio(src_f, scheme="audioseal")
        out_f = stage_dir / "m3_suno_atom_clean.mp3"
        res = audio.remove_audio_all(src_f, out_f, include_invisible=True, scheme="audioseal", before=before_rep)
        ok = (
            before_rep.is_ai_generated is True
            and before_rep.platform == "Suno"
            and before_rep.resolved_vendor == "suno"
            and res.removal_outcome == "preserved"
            and not res.remaining_metadata
        )
        return ok, f"platform={before_rep.platform}, outcome={res.removal_outcome}, meta_stripped=True", out_f

    record_case(
        "aud-suno-fingerprint-auto",
        "audio_only",
        "Suno v4/v5",
        "intact_auto",
        _m3_suno_intact_metadata_preserve,
    )

    def _run_public_decoder_audio(
        scheme_key: str,
        seed_val: int,
        embed_fn: Any,
        use_all: bool,
    ) -> tuple[bool, str, Path]:
        sp = _synthetic_speechlike_carrier(16000, 2.5, seed=seed_val)
        marked = np.asarray(embed_fn(sp), dtype=np.float32)
        src_f = stage_dir / f"m3_{scheme_key}_in.wav"
        out_f = stage_dir / f"m3_{scheme_key}_out.wav"
        sf.write(src_f, marked, 16000, subtype="FLOAT")
        if use_all:
            res_all = audio.remove_audio_all(src_f, out_f, include_invisible=True, scheme=scheme_key)  # type: ignore[arg-type]
            ok = res_all.verified_removed is True and res_all.removal_outcome == "verified_removed"
            return ok, f"outcome={res_all.removal_outcome}, verified={res_all.verified_removed}", out_f
        res_inv = audio.remove_audio_invisible(src_f, out_f, scheme=scheme_key, vocoder_device=aud_dev)  # type: ignore[arg-type]
        ok = res_inv.verified_removed is True and res_inv.removal_outcome == "verified_removed"
        return ok, f"outcome={res_inv.removal_outcome}, method={res_inv.method}", out_f

    public_cases: tuple[tuple[str, str, str, bool, int, Any, bool], ...] = (
        (
            "aud-meta-audioseal-verified",
            "Meta AudioSeal / Mirelo SFX",
            "audioseal",
            audioseal.available(),
            601,
            lambda sp: audioseal.embed(audioseal.load_pinned_models()[0], sp, [int(b) for b in "1011001111000101"]),
            True,
        ),
        (
            "aud-microsoft-wavmark-verified",
            "Microsoft WavMark / VibeVoice",
            "wavmark",
            wavmark.available(),
            602,
            lambda sp: wavmark.embed(wavmark.load_model(), sp),
            False,
        ),
        (
            "aud-resemble-perth-verified",
            "Resemble Perth v1",
            "perth",
            perth.is_available(),
            603,
            lambda sp: perth.embed(perth.load_model(), sp),
            False,
        ),
    )
    for cid, prov, scheme_k, avail, seed_v, emb_fn, use_all_flag in public_cases:
        if avail:
            record_case(
                cid,
                "audio_only",
                prov,
                "stripped_explicit",
                _run_public_decoder_audio,
                scheme_k,
                seed_v,
                emb_fn,
                use_all_flag,
            )

    def _m3_clean_stereo_control() -> tuple[bool, str, Path]:
        src_f = stage_dir / "m3_clean_control.flac"
        out_f = stage_dir / "m3_clean_control_out.flac"
        sf.write(src_f, np.clip(stereo_44k, -0.95, 0.95), 44100, subtype="PCM_16")
        res = audio.remove_audio_all(src_f, out_f, include_invisible=True, scheme="audioseal")
        fid = measure_fidelity(src_f, audio_io.probe_audio(src_f, stream=0), out_f, stream=0)
        lossless_pcm = fid.max_abs_error == 0.0
        ok = res.regenerated is False and res.removal_outcome == "preserved" and lossless_pcm
        return ok, f"outcome={res.removal_outcome}, lossless_pcm={lossless_pcm}", out_f

    record_case(
        "aud-clean-stereo-control",
        "audio_only",
        "Clean Stereo Control",
        "clean_control",
        _m3_clean_stereo_control,
    )

    by_mode = {
        m: _tally_counts([r for r in results if r["mode"] == m])
        for m in ("video_and_audio", "video_only", "audio_only")
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "provider_matrix",
        "counts": _tally_counts(results),
        "by_mode": by_mode,
        "results": results,
    }
    _write_benchmark_report(report, output_json, output_markdown, format_provider_matrix_markdown)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="JSONL manifest of removal benchmark cases")
    group.add_argument(
        "--builtin-suite",
        action="store_true",
        help="synthesize deterministic local suite in --work-dir",
    )
    group.add_argument(
        "--provider-matrix",
        action="store_true",
        help="run real-provider 3-mode (video+audio, video-only, audio-only) matrix across metadata states",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="working directory for synthesized/delivered files",
    )
    parser.add_argument(
        "--external-outputs-dir",
        type=Path,
        default=None,
        help="score pre-generated external tool outputs (<case_id><suffix>) on identical receivers and quality gates",
    )
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path (never overwritten)")
    parser.add_argument("--markdown", type=Path, default=None, help="optional new Markdown summary path")
    parser.add_argument("--strict", action="store_true", help="exit nonzero if any case fails or is unavailable")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.provider_matrix:
        summary_label = "Provider 3-mode matrix"
        report = run_provider_mode_matrix(
            work_dir=args.work_dir,
            output_json=args.output,
            output_markdown=args.markdown,
        )
    else:
        summary_label = "Removal benchmark"
        manifest = build_builtin_suite(args.work_dir, strict=args.strict) if args.builtin_suite else args.manifest
        if manifest is None:
            raise ValueError("A benchmark manifest path is required")
        report = run_removal_benchmark(
            manifest,
            work_dir=args.work_dir,
            output_json=args.output,
            output_markdown=args.markdown,
            external_outputs_dir=args.external_outputs_dir,
            strict=args.strict,
        )
    log.info(
        "%s complete: total=%s passed=%s failed=%s unavailable=%s -> %s",
        summary_label,
        report["counts"]["total"],
        report["counts"]["passed"],
        report["counts"]["failed"],
        report["counts"]["unavailable"],
        args.output,
    )
    if report["counts"]["failed"] > 0 or (args.strict and report["counts"]["unavailable"] > 0):
        sys.exit(1)


if __name__ == "__main__":
    main()
