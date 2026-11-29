"""Shared ffmpeg frame-encoding helpers."""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence
    from typing import Any, BinaryIO

from remove_ai_watermarks._internal.constants import VIDEO_ENCODERS
from remove_ai_watermarks.video_tools import find_video_tool, require_video_tool

log = logging.getLogger(__name__)

_FFMPEG_STDERR_LIMIT = 64 * 1024
_FFMPEG_STDERR_TRUNCATION = b"\n...[ffmpeg stderr truncated]...\n"
HIGH_BIT_DEPTH_PIXEL_FORMATS = frozenset({"yuv420p10le", "yuv422p10le", "yuv444p10le"})
_PIXEL_FORMATS = frozenset({"yuv420p", "yuv422p", "yuv444p", *HIGH_BIT_DEPTH_PIXEL_FORMATS})
_PIXEL_FORMAT_ALIASES = {
    "yuvj420p": "yuv420p",
    "yuvj422p": "yuv422p",
    "yuvj444p": "yuv444p",
    "p010le": "yuv420p10le",
    "yuv420p10be": "yuv420p10le",
    "yuv422p10be": "yuv422p10le",
    "yuv444p10be": "yuv444p10le",
}
_COLOR_RANGES = frozenset({"tv", "pc"})
_COLOR_SPACES = frozenset({"bt709", "fcc", "bt470bg", "smpte170m", "smpte240m", "bt2020nc", "bt2020c"})
_COLOR_TRANSFERS = frozenset(
    {
        "bt709",
        "gamma22",
        "gamma28",
        "smpte170m",
        "smpte240m",
        "linear",
        "log",
        "log_sqrt",
        "iec61966-2-4",
        "bt1361e",
        "iec61966-2-1",
        "bt2020-10",
        "bt2020-12",
        "smpte2084",
        "smpte428",
        "arib-std-b67",
    }
)
_COLOR_PRIMARIES = frozenset(
    {
        "bt709",
        "bt470m",
        "bt470bg",
        "smpte170m",
        "smpte240m",
        "film",
        "bt2020",
        "smpte428",
        "smpte431",
        "smpte432",
        "jedec-p22",
        "ebu3213",
    }
)


@dataclass(frozen=True)
class VideoEncodeProfile:
    """Source video properties that the raw-frame encoder can preserve."""

    pixel_format: str = "yuv420p"
    color_range: str | None = None
    color_space: str | None = None
    color_transfer: str | None = None
    color_primaries: str | None = None
    time_base: str | None = None
    start_pts: int | None = None
    source_pixel_format: str | None = None
    component_depth: int | None = None


@dataclass
class _RawVideoEncoder:
    """Running ffmpeg process with diagnostics redirected outside a pipe."""

    process: subprocess.Popen[bytes]
    stdin: BinaryIO
    _stderr_buffer: BinaryIO

    def poll(self) -> int | None:
        return self.process.poll()

    def kill(self) -> None:
        self.process.kill()

    def wait(self) -> int:
        return self.process.wait()

    def collect_stderr(self) -> str:
        """Return bounded ffmpeg diagnostics and release the temporary file."""
        if self._stderr_buffer.closed:
            raise RuntimeError("ffmpeg diagnostics have already been collected")
        try:
            return _read_bounded_stderr(self._stderr_buffer)
        finally:
            self._stderr_buffer.close()

    def discard_stderr(self) -> None:
        """Release the diagnostic buffer after an abort."""
        if self._stderr_buffer.closed:
            return
        self._stderr_buffer.close()


def _read_bounded_stderr(buffer: BinaryIO) -> str:
    """Read bounded head-and-tail diagnostics from a seekable binary stream."""
    buffer.seek(0, os.SEEK_END)
    size = buffer.tell()
    if size <= _FFMPEG_STDERR_LIMIT:
        buffer.seek(0)
        raw_stderr = buffer.read()
    else:
        payload_limit = _FFMPEG_STDERR_LIMIT - len(_FFMPEG_STDERR_TRUNCATION)
        head_size = payload_limit // 2
        tail_size = payload_limit - head_size
        buffer.seek(0)
        head = buffer.read(head_size)
        buffer.seek(-tail_size, os.SEEK_END)
        tail = buffer.read(tail_size)
        raw_stderr = head + _FFMPEG_STDERR_TRUNCATION + tail
    return raw_stderr.decode("utf-8", errors="replace")


def _known_value(value: object, allowed: frozenset[str]) -> str | None:
    """Return a supported ffmpeg enum value, otherwise omit it."""
    return value if isinstance(value, str) and value in allowed else None


def _time_base(value: object) -> str | None:
    """Normalize a positive ffprobe time base."""
    if not isinstance(value, str):
        return None
    try:
        fraction = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    if fraction <= 0:
        return None
    return f"{fraction.numerator}/{fraction.denominator}"


def _pixel_component_depth(pixel_format: object, raw_bits: object) -> int | None:
    """Return the largest component depth reported by ffprobe or PyAV."""
    depths: list[int] = []
    if isinstance(raw_bits, str) and raw_bits.isdigit():
        depths.append(int(raw_bits))
    if isinstance(pixel_format, str):
        try:
            import av

            depths.extend(component.bits for component in av.VideoFormat(pixel_format).components)
        except (ImportError, ValueError):
            pass
    return max(depths) if depths else None


@dataclass(frozen=True)
class VideoEndRepair:
    """Durations for the separate decode-order and presentation-order ends."""

    last_packet_index: int
    last_packet_duration: int
    final_frame_pts: int
    final_frame_duration: int
    movie_timescale: int

    @property
    def bitstream_filter(self) -> str:
        return (
            "setts=pts=PTS:dts=DTS:duration='"
            f"if(eq(N,{self.last_packet_index}),{self.last_packet_duration},"
            f"if(eq(PTS,{self.final_frame_pts}),{self.final_frame_duration},DURATION))'"
        )


def video_end_repair(source_clock: dict[str, Any], encoded_clock: dict[str, Any]) -> VideoEndRepair:
    """Fit both packet ends to the original stream window without moving PTS/DTS."""
    try:
        source = source_clock["streams"][0]
        encoded = encoded_clock["streams"][0]
        source_base = Fraction(source["time_base"])
        encoded_base = Fraction(encoded["time_base"])
        packets = encoded_clock["packets"]
        source_duration = int(source["duration_ts"]) * source_base
        end_pts = round((int(source["start_pts"]) * source_base + source_duration) / encoded_base)
        final_pts = max(int(packet["pts"]) for packet in packets)
        presentation_duration = end_pts - final_pts
        decode_duration = round(source_duration / encoded_base) - (int(packets[-1]["dts"]) - int(packets[0]["dts"]))
        if int(packets[-1]["pts"]) == final_pts:
            decode_duration = max(decode_duration, presentation_duration)
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("Could not read the terminal video packet clocks") from exc
    if (
        source_base <= 0
        or encoded_base <= 0
        or source_duration <= 0
        or min(presentation_duration, decode_duration) <= 0
    ):
        raise ValueError("Encoded packet clocks do not fit the source video window")
    return VideoEndRepair(
        last_packet_index=len(packets) - 1,
        last_packet_duration=decode_duration,
        final_frame_pts=final_pts,
        final_frame_duration=presentation_duration,
        movie_timescale=encoded_base.denominator,
    )


def _run_ffprobe(
    source: Path,
    arguments: Sequence[str],
    *,
    purpose: str,
    output_format: str,
) -> str | None:
    """Run one ffprobe query with shared logging and failure handling."""
    ffprobe = find_video_tool("ffprobe")
    if ffprobe is None:
        log.warning("ffprobe is unavailable; cannot inspect %s of %s", purpose, source)
        return None
    command = [ffprobe, "-v", "error", *arguments, "-of", output_format, str(source)]
    result = subprocess.run(  # noqa: S603
        command,
        capture_output=True,
        check=False,
        text=True,
    )
    log.info(
        "ffprobe %s: command=%s status=%s stdout=%s stderr=%s",
        purpose,
        command,
        result.returncode,
        result.stdout,
        result.stderr,
    )
    if result.returncode != 0:
        log.warning("ffprobe could not inspect %s for %s", purpose, source)
        return None
    return result.stdout


def probe_video_encode_profile(source: Path) -> VideoEncodeProfile:
    """Read source properties that survive the package's 8-bit BGR boundary."""
    raw_profile = _run_ffprobe(
        source,
        (
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt,bits_per_raw_sample,color_range,color_space,color_transfer,color_primaries,time_base,start_pts",
        ),
        purpose="video profile",
        output_format="json",
    )
    if raw_profile is None:
        return VideoEncodeProfile()
    try:
        payload = json.loads(raw_profile)
        streams = payload.get("streams", [])
        stream = streams[0]
    except (AttributeError, IndexError, TypeError, json.JSONDecodeError):
        log.warning("ffprobe returned no usable video profile for %s; using yuv420p", source)
        return VideoEncodeProfile()

    raw_pixel_format = stream.get("pix_fmt")
    pixel_format = _PIXEL_FORMAT_ALIASES.get(raw_pixel_format, raw_pixel_format)
    if pixel_format not in _PIXEL_FORMATS:
        pixel_format = "yuv420p"
    time_base = _time_base(stream.get("time_base"))
    raw_start_pts = stream.get("start_pts")
    start_pts = raw_start_pts if isinstance(raw_start_pts, int) and time_base is not None else None
    return VideoEncodeProfile(
        pixel_format=pixel_format,
        color_range=_known_value(stream.get("color_range"), _COLOR_RANGES),
        color_space=_known_value(stream.get("color_space"), _COLOR_SPACES),
        color_transfer=_known_value(stream.get("color_transfer"), _COLOR_TRANSFERS),
        color_primaries=_known_value(stream.get("color_primaries"), _COLOR_PRIMARIES),
        time_base=time_base,
        start_pts=start_pts,
        source_pixel_format=raw_pixel_format if isinstance(raw_pixel_format, str) else None,
        component_depth=_pixel_component_depth(raw_pixel_format, stream.get("bits_per_raw_sample")),
    )


def probe_video_duration(path: Path) -> float:
    """Read the first video stream duration without changing its time origin."""
    value = _run_ffprobe(
        path,
        ("-select_streams", "v:0", "-show_entries", "stream=duration"),
        purpose="video duration",
        output_format="csv=p=0",
    )
    if value is None:
        raise ValueError(f"Could not read video duration: {path}")
    duration = float(value.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {path}")
    return duration


@dataclass(frozen=True)
class VideoKeyframeSpec:
    """Keyframe packet layout and codec properties for selective GOP stream-copy."""

    codec_name: str
    profile_name: str | None
    start_pts: int | None
    has_b_frames: int
    packet_count: int
    keyframes: tuple[tuple[int, float], ...]


def probe_video_keyframes(source: Path) -> VideoKeyframeSpec | None:
    """Inspect packet keyframe indices, timestamps, and H.264 stream parameters."""
    raw = _run_ffprobe(
        source,
        (
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,profile,start_pts,has_b_frames:packet=pts_time,flags",
        ),
        purpose="video keyframes",
        output_format="json",
    )
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
        stream = payload["streams"][0]
        packets = payload.get("packets", [])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return None
    codec_name = stream.get("codec_name")
    if not isinstance(codec_name, str) or not packets:
        return None
    keyframes: list[tuple[int, float]] = []
    for idx, pkt in enumerate(packets):
        flags = pkt.get("flags", "")
        pts_raw = pkt.get("pts_time")
        if isinstance(flags, str) and "K" in flags and pts_raw is not None:
            try:
                pts_val = float(pts_raw)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(pts_val):
                return None
            keyframes.append((idx, pts_val))
    if not keyframes:
        return None
    raw_start_pts = stream.get("start_pts")
    raw_b = stream.get("has_b_frames")
    return VideoKeyframeSpec(
        codec_name=codec_name,
        profile_name=stream.get("profile") if isinstance(stream.get("profile"), str) else None,
        start_pts=raw_start_pts if isinstance(raw_start_pts, int) else None,
        has_b_frames=raw_b if isinstance(raw_b, int) else 0,
        packet_count=len(packets),
        keyframes=tuple(keyframes),
    )


def count_decoded_video_frames(source: Path) -> int | None:
    """Count exact decodable video frames via ffprobe without materializing Python buffers."""
    raw = _run_ffprobe(
        source,
        (
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
        ),
        purpose="decoded frame count",
        output_format="csv=p=0",
    )
    if raw is None:
        return None
    token = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    return int(token) if token.isdigit() else None


def write_raw_frame_bytes(pipe: BinaryIO, array: Any) -> None:
    """Write a C-contiguous byte view of ``array`` without allocating an extra bytes copy."""
    import numpy as np

    contiguous = np.asarray(array)
    if not contiguous.flags.c_contiguous:
        contiguous = np.ascontiguousarray(contiguous)
    pipe.write(contiguous.data.cast("B"))


def _probe_frame_timestamps(source: Path) -> tuple[float, ...]:
    """Fallback frame-level timestamp probe via full stream demux/decode."""
    raw_timestamps = _run_ffprobe(
        source,
        (
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
        ),
        purpose="video timestamps",
        output_format="csv=p=0",
    )
    if raw_timestamps is None:
        return ()
    try:
        timestamps = tuple(float(line.split(",", 1)[0]) for line in raw_timestamps.splitlines() if line)
    except ValueError:
        log.warning("ffprobe returned unusable frame timestamps for %s", source)
        return ()
    if not timestamps or not all(math.isfinite(timestamp) for timestamp in timestamps):
        log.warning("ffprobe returned no finite frame timestamps for %s", source)
        return ()
    return timestamps


def probe_video_timestamps(source: Path) -> tuple[float, ...]:
    """Read authoritative display timestamps for the first video stream.

    Reads container packet PTS first to avoid decoding every video frame, and
    falls back to ``-show_frames`` when packet PTS is incomplete, carries
    discarded edit-list packets, or contains duplicate timestamps.
    """
    raw_packets = _run_ffprobe(
        source,
        (
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=pts_time,flags",
        ),
        purpose="video packet timestamps",
        output_format="csv=p=0",
    )
    if raw_packets is None:
        return ()
    pts_values: list[float] = []
    fallback_needed = False
    for line in raw_packets.splitlines():
        if not line:
            continue
        parts = line.split(",")
        try:
            pts_val = float(parts[0])
        except ValueError:
            fallback_needed = True
            break
        if not math.isfinite(pts_val):
            fallback_needed = True
            break
        flags = parts[1].strip() if len(parts) > 1 else ""
        if flags and " " not in flags and set(flags) <= set("KDCBT_") and "D" in flags:
            fallback_needed = True
            break
        pts_values.append(pts_val)
    if fallback_needed or not pts_values or (len(pts_values) > 1 and len(set(pts_values)) != len(pts_values)):
        return _probe_frame_timestamps(source)
    return tuple(sorted(pts_values))


@contextmanager
def _temporary_video_path(output: Path, *, prefix: str) -> Generator[Path]:
    """Yield one sibling temporary path and remove it on exit."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=prefix,
        suffix=output.suffix,
        dir=output.parent,
        delete=False,
    ) as stream:
        temporary_output = Path(stream.name)
    try:
        yield temporary_output
    finally:
        temporary_output.unlink(missing_ok=True)


@contextmanager
def atomic_video_output(output: Path) -> Generator[Path]:
    """Yield a sibling temporary path and publish it only after success."""
    with _temporary_video_path(output, prefix=f".{output.stem}-") as temporary_output:
        yield temporary_output
        os.replace(temporary_output, output)


@lru_cache(maxsize=4)
def _available_ffmpeg_encoders(ffmpeg_path: str) -> frozenset[str]:
    result = subprocess.run(  # noqa: S603
        [ffmpeg_path, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return frozenset()
    names: set[str] = set()
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if len(stripped) > 8 and stripped[0] == "V":
            parts = stripped.split()
            if len(parts) >= 2:
                names.add(parts[1])
    return frozenset(names)


def _resolve_hw_codec(encoder: str, ffmpeg_path: str, *, high_depth: bool) -> tuple[str, str]:
    if encoder == "software":
        return "software", ""
    avail = _available_ffmpeg_encoders(ffmpeg_path)
    vt_codec = "hevc_videotoolbox" if high_depth else "h264_videotoolbox"
    nv_codec = "hevc_nvenc" if high_depth else "h264_nvenc"
    if encoder == "videotoolbox":
        return ("videotoolbox", vt_codec) if vt_codec in avail else ("software", "")
    if encoder == "nvenc":
        return ("nvenc", nv_codec) if nv_codec in avail else ("software", "")
    if encoder == "auto":
        if nv_codec in avail:
            return "nvenc", nv_codec
        if vt_codec in avail:
            return "videotoolbox", vt_codec
    return "software", ""


def _video_codec_args(
    suffix: str,
    *,
    crf: int,
    profile: VideoEncodeProfile,
    encoder: str = "software",
    ffmpeg_path: str | None = None,
    h264_profile: str | None = None,
) -> list[str]:
    high_depth = profile.pixel_format in HIGH_BIT_DEPTH_PIXEL_FORMATS
    is_isobmff = suffix in {".mp4", ".mov", ".m4v"}
    if suffix == ".webm":
        vp9_args = ["-c:v", "libvpx-vp9", "-row-mt", "1", "-deadline", "good", "-cpu-used", "2"]
        if crf == 0:
            vp9_args.extend(["-lossless", "1"])
        else:
            vp9_args.extend(["-crf", str(crf), "-b:v", "0"])
        if high_depth:
            vp9_args.extend(["-profile:v", "2"])
        return vp9_args

    hw_mode, hw_codec = (
        _resolve_hw_codec(encoder, ffmpeg_path or require_video_tool("ffmpeg"), high_depth=high_depth)
        if encoder != "software" and crf > 0 and profile.pixel_format in {"yuv420p", "yuv420p10le"}
        else ("software", "")
    )
    if hw_mode == "videotoolbox":
        q_val = max(35, min(92, round(100 - crf * 2.0)))
        args = ["-c:v", hw_codec, "-allow_sw", "1", "-q:v", str(q_val)]
        if high_depth and is_isobmff:
            args.extend(["-tag:v", "hvc1"])
        return args
    if hw_mode == "nvenc":
        args = ["-c:v", hw_codec, "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        if high_depth and is_isobmff:
            args.extend(["-tag:v", "hvc1"])
        return args

    if high_depth:
        args = ["-c:v", "libx265", "-preset", "medium", "-crf", str(crf)]
        if is_isobmff:
            args.extend(["-tag:v", "hvc1"])
        x265_params = ["log-level=error"]
        if crf == 0:
            x265_params.append("lossless=1")
        if profile.color_primaries in {"bt2020", "bt709"}:
            x265_params.append(f"colorprim={profile.color_primaries}")
        if profile.color_transfer in {"smpte2084", "arib-std-b67", "bt709", "bt2020-10"}:
            x265_params.append(f"transfer={profile.color_transfer}")
        if profile.color_space in {"bt2020nc", "bt709"}:
            x265_params.append(f"colormatrix={profile.color_space}")
        if profile.color_range is not None:
            x265_params.append(f"range={'full' if profile.color_range == 'pc' else 'limited'}")
        args.extend(["-x265-params", ":".join(x265_params)])
        return args
    args = ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf)]
    if h264_profile is not None and crf > 0 and profile.pixel_format == "yuv420p":
        args.extend(["-profile:v", h264_profile])
    x264_params: list[str] = []
    if profile.color_primaries == "bt709":
        x264_params.append("colorprim=bt709")
    if profile.color_transfer == "bt709":
        x264_params.append("transfer=bt709")
    if profile.color_space == "bt709":
        x264_params.append("colormatrix=bt709")
    if profile.color_range is not None:
        x264_params.append(f"range={'full' if profile.color_range == 'pc' else 'limited'}")
    if x264_params:
        args.extend(["-x264-params", ":".join(x264_params)])
    return args


def _profile_args(profile: VideoEncodeProfile) -> list[str]:
    """Build generic output options for source properties ffmpeg understands."""
    args = ["-pix_fmt", profile.pixel_format]
    for option, value in (
        ("-color_range", profile.color_range),
        ("-colorspace", profile.color_space),
        ("-color_trc", profile.color_transfer),
        ("-color_primaries", profile.color_primaries),
    ):
        if value is not None:
            args.extend([option, value])
    if profile.time_base is not None:
        args.extend(["-enc_time_base:v", profile.time_base])
    return args


def container_format_args(suffix: str) -> list[str]:
    """Return explicit ffmpeg muxer format flags when extension auto-detection is restrictive."""
    return ["-f", "mp4"] if suffix.lower() == ".m4v" else []


def mp4_timescale_args(suffix: str, time_base: str | None) -> list[str]:
    """Return ISOBMFF video track timescale flags when the source time base has unit numerator."""
    if suffix.lower() in {".mp4", ".mov", ".m4v"} and time_base is not None:
        numerator, denominator = (int(part) for part in time_base.split("/", 1))
        if numerator == 1:
            return ["-video_track_timescale", str(denominator)]
    return []


def raw_video_command(
    output: Path,
    *,
    width: int,
    height: int,
    fps: float,
    crf: int,
    profile: VideoEncodeProfile,
    timestamped_input: bool = False,
    copy_input_timestamps: bool = False,
    input_pix_fmt: str = "bgr24",
    encoder: str = "software",
    h264_profile: str | None = None,
) -> list[str]:
    """Build an ffmpeg command for BGR/BGR48LE frames on standard input."""
    if encoder not in VIDEO_ENCODERS:
        raise ValueError("encoder must be software, auto, videotoolbox, or nvenc")
    ffmpeg = require_video_tool("ffmpeg")
    frame_input = (
        ["-f", "nut", "-i", "pipe:0"]
        if timestamped_input
        else [
            "-f",
            "rawvideo",
            "-pix_fmt",
            input_pix_fmt,
            "-s:v",
            f"{width}x{height}",
            "-r",
            f"{fps:.12g}",
            "-i",
            "pipe:0",
        ]
    )
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        *(["-copyts"] if copy_input_timestamps else []),
        *frame_input,
        "-map",
        "0:v:0",
        *_video_codec_args(
            output.suffix.lower(),
            crf=crf,
            profile=profile,
            encoder=encoder,
            ffmpeg_path=ffmpeg,
            h264_profile=h264_profile,
        ),
        *_profile_args(profile),
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
    ]
    command.extend(["-fps_mode", "passthrough"])
    if copy_input_timestamps:
        command.extend(["-avoid_negative_ts", "disabled"])
    command.extend(mp4_timescale_args(output.suffix, profile.time_base))
    command.extend(container_format_args(output.suffix))
    command.append(str(output))
    return command


def mux_encoded_video(
    encoded_video: Path,
    source: Path,
    output: Path,
    *,
    strip_metadata: bool,
    copy_input_timestamps: bool = False,
    trim_end_seconds: float | None = None,
    video_input_args: Sequence[str] = (),
) -> None:
    """Copy encoded video and source audio into the final container."""
    ffmpeg = require_video_tool("ffmpeg")
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        *(["-copyts"] if copy_input_timestamps else []),
        *video_input_args,
        "-i",
        str(encoded_video),
        *(["-to", f"{trim_end_seconds:.6f}"] if trim_end_seconds is not None else []),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c",
        "copy",
        "-map_metadata",
        "-1" if strip_metadata else "1",
        "-map_chapters",
        "-1" if strip_metadata else "1",
    ]
    if copy_input_timestamps:
        command.extend(["-avoid_negative_ts", "disabled"])
    if output.suffix.lower() in {".mp4", ".mov", ".m4v"}:
        command.extend(["-movflags", "+faststart"])
    command.extend(container_format_args(output.suffix))
    command.append(str(output))
    with tempfile.TemporaryFile(mode="w+b") as stderr_buffer:
        result = subprocess.run(  # noqa: S603
            command,
            stdout=subprocess.DEVNULL,
            stderr=stderr_buffer,
            check=False,
        )
        stderr = _read_bounded_stderr(stderr_buffer)
    log.info(
        "ffmpeg video mux: command=%s status=%s stderr=%s",
        command,
        result.returncode,
        stderr,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to mux {output}: {stderr.strip()[:500]}")


@contextmanager
def staged_video_output(output: Path) -> Generator[tuple[Path, Path]]:
    """Yield video-only and final temporary paths, then publish atomically."""
    with (
        atomic_video_output(output) as temporary_output,
        _temporary_video_path(
            output,
            prefix=f".{output.stem}-video-",
        ) as encoded_video,
    ):
        yield encoded_video, temporary_output


def start_raw_video_encoder(command: list[str]) -> _RawVideoEncoder:
    """Start ffmpeg and validate its raw-frame pipes."""
    log.info("Starting ffmpeg video encode: command=%s", command)
    stderr_buffer = cast(
        "BinaryIO",
        tempfile.TemporaryFile(mode="w+b"),  # noqa: SIM115 - encoder owns the lifetime
    )
    try:
        process = subprocess.Popen(  # noqa: S603
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_buffer,
        )
    except Exception:
        stderr_buffer.close()
        raise
    if process.stdin is None:
        process.kill()
        process.wait()
        stderr_buffer.close()
        raise RuntimeError("Could not open ffmpeg input pipe")
    return _RawVideoEncoder(process, cast("BinaryIO", process.stdin), stderr_buffer)


def finish_raw_video_encoder(
    process: _RawVideoEncoder,
    output: Path,
    *,
    operation: str,
) -> None:
    """Close the frame stream and raise when ffmpeg rejects the encode."""
    process.stdin.close()
    return_code = process.wait()
    stderr = process.collect_stderr()
    log.info("ffmpeg %s finished: status=%s stderr=%s", operation, return_code, stderr)
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed to encode {output}: {stderr.strip()[:500]}")


def abort_raw_video_encoder(process: _RawVideoEncoder) -> None:
    """Stop an incomplete ffmpeg encode."""
    if process.poll() is None:
        process.kill()
    process.wait()
    process.discard_stderr()
