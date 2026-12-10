"""High-level video processing API.

The product path covers provenance identification, container-level AI metadata
removal, temporally stabilized visible Sora, Veo, Seedance, Doubao, Dola,
Hailuo AI, Vidu, and Kling AI removal, and explicit VAE profiles for video
SynthID, Seedance, and 3D Wan 2.1 processing.
The visible pixel path reuses the image package's shared fill backends.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, cast

from remove_ai_watermarks._internal.constants import (
    ISOBMFF_VIDEO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    VIDEO_INVISIBLE_PROFILES,
    VIDEO_MESSAGE_SCHEMES,
    VIDEO_PROFILE_ALIASES,
    VIDEO_VISIBLE_MARKS,
    WAN_EXPERIMENTAL_PROFILES,
    WAN_PROFILES,
    VideoInvisibleProfile,
    watermark_platform_text,
)
from remove_ai_watermarks._internal.tc260_producers import TC260_PRODUCERS
from remove_ai_watermarks.video_synthid import (
    DEFAULT_VIDEO_SYNTHID_FPS,
    DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
    DEFAULT_VIDEO_SYNTHID_NOISE_STD,
    DEFAULT_VIDEO_SYNTHID_VAE,
)

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from remove_ai_watermarks._internal.constants import (
        AudioDevice,
        AudioMethod,
        AudioScheme,
        AudioVendor,
        WanExperimentalProfile,
    )
    from remove_ai_watermarks.audio import AudioProvenanceReport
    from remove_ai_watermarks.video_invisible import RegenerationMetrics, VideoVaeRuntime
    from remove_ai_watermarks.video_visible import VideoScan, VisibleMaskStyle
    from remove_ai_watermarks.video_wan import VideoWanRuntime

# Re-exported from _internal.constants for callers importing VIDEO_EXTENSIONS or VIDEO_VISIBLE_MARKS from video.
_VIDEO_EXTENSIONS_EXPORT: frozenset[str] = VIDEO_EXTENSIONS
_VIDEO_VISIBLE_MARKS_EXPORT: tuple[str, ...] = VIDEO_VISIBLE_MARKS
_EXPECTED_VIDEO_MARKS = f"{', '.join(('auto', *VIDEO_VISIBLE_MARKS[:-1]))}, or {VIDEO_VISIBLE_MARKS[-1]}"
_NON_GOOGLE_GENERATOR_MARKS: frozenset[str] = frozenset(VIDEO_VISIBLE_MARKS) - {"veo"}
_SYNTHID_VIDEO_PROFILES: frozenset[str] = frozenset({"synthid", "wan21-synthid"})
_ISOBMFF_VIDEO_EXTENSIONS: frozenset[str] = ISOBMFF_VIDEO_EXTENSIONS
_EBML_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".webm", ".mkv"})
_RIFF_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".avi"})
_FLV_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".flv"})
_REGENERATED_VIDEO_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS
_EXPECTED_REGENERATED_VIDEO_EXTENSIONS = ", ".join(sorted(_REGENERATED_VIDEO_EXTENSIONS))


def _require_video_runtime() -> None:
    """Raise with the public install command when a video runtime is absent.

    Shell-quoted, for the same reason as the other install hints: a bare
    ``pkg[extra]`` is a glob in zsh, so an unquoted copy-paste dies with
    "no matches found" before pip ever runs.
    """
    from remove_ai_watermarks.optional_deps import module_available

    if not module_available("cv2", "numpy", "av"):
        raise RuntimeError("Video pixel processing requires 'remove-ai-watermarks[video]'")


@dataclass(frozen=True)
class VideoMetadataReport:
    """AI metadata found in one supported video container."""

    source: Path
    has_ai_metadata: bool
    markers: dict[str, str]


@dataclass(frozen=True)
class VideoAudioStatus:
    """Audio disposition and watermark status for a video output."""

    stream_action: Literal["copied_if_present", "not_written", "processed", "absent"] = "copied_if_present"
    watermark_status: Literal["unverified", "not_detected", "detected"] = "unverified"
    caveats: tuple[str, ...] = ()


class _VideoAudioBoundary:
    """Derive the audio disposition from explicit audio processing or output presence."""

    @property
    def audio(self) -> VideoAudioStatus:
        """Return the audio status for this result."""
        explicit = getattr(self, "audio_status", None)
        if isinstance(explicit, VideoAudioStatus):
            return explicit
        action: Literal["copied_if_present", "not_written"] = (
            "copied_if_present" if getattr(self, "output", None) is not None else "not_written"
        )
        return VideoAudioStatus(stream_action=action)


@dataclass(frozen=True)
class VideoMetadataResult(_VideoAudioBoundary):
    """Result of a verified metadata strip that preserves source audio."""

    source: Path
    output: Path
    detected: dict[str, str]
    remaining: dict[str, str]


@dataclass(frozen=True)
class VideoProvenanceReport:
    """Locally verifiable provenance signals found in one video."""

    source: Path
    is_ai_generated: Literal[True] | None
    confidence: Literal["high", "unknown"]
    platform: str | None
    visible_mark: str | None
    visible_detected_frames: int
    total_frames: int | None
    has_ai_metadata: bool
    metadata_markers: dict[str, str]
    caveats: tuple[str, ...]
    invisible_watermark_hints: tuple[str, ...] = ()
    audio_streams: tuple[AudioProvenanceReport, ...] = ()
    recommended_recipe: str | None = None
    visible_marks: tuple[str, ...] = ()
    invisible_watermark_status: Literal["detected", "not_detected", "unverified"] = "unverified"
    invisible_detections: tuple[Any, ...] = ()


@dataclass(frozen=True)
class VideoVisibleResult(_VideoAudioBoundary):
    """Result of visible AI-watermark removal with unverified copied audio."""

    source: Path
    output: Path | None
    mark: str
    total_frames: int
    detected_frames: int
    removed_frames: int
    remaining_metadata: dict[str, str]
    marks: tuple[str, ...] = ()
    trimmed_bumper_frames: int = 0


@dataclass(frozen=True)
class VideoEraseResult(_VideoAudioBoundary):
    """Result of user-directed rectangular region removal on video frames."""

    source: Path
    output: Path
    regions: tuple[tuple[int, int, int, int], ...]
    total_frames: int
    erased_frames: int
    frame_range: tuple[int, int] | None
    backend: str
    remaining_metadata: dict[str, str]
    tracked: bool = False


@dataclass(frozen=True)
class VideoInvisibleResult(_VideoAudioBoundary):
    """Result of applying the calibrated VAE profile to video pixels only."""

    source: Path
    output: Path
    noise_std: float
    metrics: RegenerationMetrics
    remaining_metadata: dict[str, str]
    profile: str = "synthid"
    audio_status: VideoAudioStatus | None = None
    audio_processed_streams: tuple[int, ...] = ()
    audio_verification_scope: tuple[str, ...] = ()
    audio_quality_passed: bool | None = None

    @property
    def visual_invisible_action(self) -> Literal["regenerated"]:
        """Describe the pixel action without claiming a per-file watermark verdict."""
        return "regenerated"

    @property
    def total_frames(self) -> int:
        return self.metrics.frames

    @property
    def fps(self) -> float:
        return self.metrics.fps

    @property
    def width(self) -> int:
        return self.metrics.width

    @property
    def height(self) -> int:
        return self.metrics.height

    @property
    def psnr_db(self) -> float:
        return self.metrics.psnr_db

    @property
    def temporal_residual_ratio(self) -> float:
        return self.metrics.temporal_residual_ratio


@dataclass(frozen=True)
class VideoSeedanceResult(VideoInvisibleResult):
    """Seedance texture-transfer video reconstruction result."""

    quality: Literal["delivery", "master"] = "delivery"
    profile: str = "seedance"
    experimental: bool = False


VideoSeedanceExperimentalResult = VideoSeedanceResult


@dataclass(frozen=True)
class VideoWanResult(VideoInvisibleResult):
    """CUDA/MPS 3D Wan 2.1 video diffusion reconstruction result.

    ``strength`` carries the calibrated flow-matching denoising strength;
    ``noise_std`` mirrors it for ``VideoInvisibleResult`` compatibility.
    """

    quality: Literal["delivery", "master"] = "delivery"
    profile: WanExperimentalProfile = "wan21-synthid"
    experimental: bool = False
    strength: float = -1.0

    def __post_init__(self) -> None:
        if self.strength < 0.0:
            object.__setattr__(self, "strength", self.noise_std)


VideoWanExperimentalResult = VideoWanResult


@dataclass(frozen=True)
class VideoAllResult(_VideoAudioBoundary):
    """Result of visible, metadata, and optional video-pixel processing."""

    source: Path
    output: Path
    visible_mark: str | None
    total_frames: int
    visible_detected_frames: int
    visible_removed_frames: int
    detected_metadata: dict[str, str]
    remaining_metadata: dict[str, str]
    invisible_removed: bool
    invisible_profile: VideoInvisibleProfile | None = None
    audio_status: VideoAudioStatus | None = None
    audio_processed_streams: tuple[int, ...] = ()
    audio_verification_scope: tuple[str, ...] = ()
    audio_quality_passed: bool | None = None
    visible_marks: tuple[str, ...] = ()
    trimmed_bumper_frames: int = 0

    @property
    def visual_invisible_action(self) -> Literal["not_run", "regenerated"]:
        """Describe whether the opt-in visual regeneration stage ran."""
        return "regenerated" if self.invisible_removed else "not_run"


@dataclass(frozen=True)
class VideoBatchItem(_VideoAudioBoundary):
    """Outcome for one source in a video batch, including the audio boundary."""

    source: Path
    output: Path | None
    mode: Literal["all", "visible", "metadata"]
    changed: bool
    visible_mark: str | None
    invisible_removed: bool
    error: str | None = None
    audio_status: VideoAudioStatus | None = None
    audio_verification_scope: tuple[str, ...] = ()
    audio_quality_passed: bool | None = None
    visible_marks: tuple[str, ...] = ()

    @property
    def visual_invisible_action(self) -> Literal["not_run", "regenerated"]:
        """Describe whether visual regeneration ran for this item."""
        return "regenerated" if self.invisible_removed else "not_run"


@dataclass(frozen=True)
class VideoBatchResult:
    """Aggregate outcome for a sequential video batch."""

    directory: Path
    output_directory: Path
    items: tuple[VideoBatchItem, ...]

    @property
    def processed(self) -> int:
        return sum(item.error is None for item in self.items)

    @property
    def failed(self) -> int:
        return sum(item.error is not None for item in self.items)

    @property
    def invisible_removed(self) -> int:
        return sum(item.invisible_removed for item in self.items)


_VISIBLE_PLATFORM = {
    "sora": "OpenAI Sora",
    "veo": "Google Veo",
    "jimeng": "ByteDance Jimeng AI",
    "jimeng_pill": "ByteDance Jimeng AI",
    "seedance": "ByteDance Seedance",
    "dola": "ByteDance Dola",
    "runninghub": "RunningHub",
    "microsoft": "Microsoft",
    "pixverse": "PixVerse",
    "luma": "Luma AI",
    "heygen": "HeyGen",
    "sync_labs": "sync. labs",
    "tiktok_ai": "TikTok",
    "runway": "Runway",
    "higgsfield": "Higgsfield AI",
    "generic_ai_label": "AI-generated content (GB 45438-2025 label)",
    **{
        row.video_mark: row.video_platform
        for row in TC260_PRODUCERS
        if row.video_mark is not None and row.video_platform is not None
    },
    # The Jimeng TC260 producer corroborates the Dreamina badge, but the badge names its own product.
    "dreamina": "ByteDance Dreamina",
}

_VIDEO_MARK_VENDOR_GROUP: dict[str, str] = {
    "sora": "openai",
    "veo": "google",
    "dreamina": "bytedance",
    "jimeng": "bytedance",
    "jimeng_pill": "bytedance",
    "seedance": "bytedance",
    "doubao": "bytedance",
    "dola": "bytedance",
    "hailuo": "minimax",
    "vidu": "shengshu",
    "wan": "alibaba",
    "qwen": "alibaba",
    "yuanbao": "tencent",
    "baidu": "baidu",
    "runninghub": "runninghub",
    "microsoft": "microsoft",
    "pixverse": "pixverse",
    "luma": "luma",
    "heygen": "heygen",
    "sync_labs": "sync_labs",
    "tiktok_ai": "bytedance",
    "runway": "runway",
    "higgsfield": "higgsfield",
    "generic_ai_label": "generic_tc260",
    "kling": "kuaishou",
}


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    return min(ax0 + aw, bx0 + bw) > max(ax0, bx0) and min(ay0 + ah, by0 + bh) > max(ay0, by0)


def _union_box(regions: Sequence[tuple[int, int, int, int] | None]) -> tuple[int, int, int, int] | None:
    present = [r for r in regions if r is not None]
    if not present:
        return None
    x0 = min(r[0] for r in present)
    y0 = min(r[1] for r in present)
    x1 = max(r[0] + r[2] for r in present)
    y1 = max(r[1] + r[3] for r in present)
    return (x0, y0, x1 - x0, y1 - y0)


def _video_source(source: str | Path) -> Path:
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Video does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Video source must be a file: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise ValueError(f"Unsupported video format {path.suffix or '<none>'}; expected one of: {supported}")
    from remove_ai_watermarks._internal.ebml import EBML_MAGIC

    with path.open("rb") as stream:
        head = stream.read(12)
    suffix = path.suffix.lower()
    matches_container = (
        (suffix in _ISOBMFF_VIDEO_EXTENSIONS and len(head) >= 8 and head[4:8] == b"ftyp")
        or (suffix in _EBML_VIDEO_EXTENSIONS and head.startswith(EBML_MAGIC))
        or (suffix in _RIFF_VIDEO_EXTENSIONS and len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"AVI ")
        or (suffix in _FLV_VIDEO_EXTENSIONS and head.startswith(b"FLV"))
    )
    if not matches_container:
        raise ValueError(f"Video content does not match its {suffix} extension: {path}")
    from remove_ai_watermarks.metadata import unreadable_reason

    if (reason := unreadable_reason(path)) is not None:
        raise ValueError(f"Cannot read video {path}: {reason}")
    return path


def _video_output(
    source: Path,
    output: str | Path | None,
    *,
    operation: str = "metadata removal",
) -> Path:
    path = Path(output) if output is not None else source.with_stem(source.stem + "_clean")
    if path.suffix.lower() != source.suffix.lower():
        raise ValueError(
            f"Video output container must match the source ({source.suffix}); "
            f"{operation} does not change containers to {path.suffix or '<none>'}"
        )
    if path.resolve() == source.resolve():
        raise ValueError(f"Video {operation} requires a distinct output path")
    return path


def _clear_video_model_caches() -> None:
    import sys

    for mod_name, fn_name in (
        ("remove_ai_watermarks._internal.video_message_models", "clear_model_cache"),
        ("remove_ai_watermarks._internal.video_message_regeneration", "clear_model_cache"),
        ("remove_ai_watermarks.region_eraser", "clear_session_cache"),
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            clear_fn = getattr(mod, fn_name, None)
            if callable(clear_fn):
                clear_fn()


def release_video_models() -> None:
    """Release cached video message/VAE runtimes, ONNX sessions, and GPU/MPS allocator caches."""
    from remove_ai_watermarks._internal.utils import empty_accelerator_cache

    _clear_video_model_caches()
    empty_accelerator_cache()


def release_models() -> None:
    """Release cached audio and video neural models and empty GPU/MPS allocator caches."""
    from remove_ai_watermarks._internal.utils import empty_accelerator_cache
    from remove_ai_watermarks.audio import clear_audio_model_caches

    clear_audio_model_caches()
    _clear_video_model_caches()
    empty_accelerator_cache()


def _non_contradicted_marks(candidate_marks: tuple[str, ...], markers: dict[str, str]) -> tuple[str, ...]:
    """Filter out visible marks already contradicted by container provenance before scanning frames."""
    if not markers:
        return candidate_marks
    from remove_ai_watermarks.video_visible import contradicts_video_provenance

    return tuple(m for m in candidate_marks if not contradicts_video_provenance(m, markers))


def _scan_or_probe_video_marks(
    source_path: Path,
    active_marks: tuple[str, ...],
    *,
    markers: dict[str, str],
    collect_timestamps: bool = True,
    identify_only: bool = False,
) -> tuple[dict[str, VideoScan], VideoScan]:
    """Scan active marks or probe the timeline when all marks are contradicted."""
    from remove_ai_watermarks.video_visible import probe_empty_video_scan, scan_video_marks

    if not active_marks:
        return {}, probe_empty_video_scan(source_path, collect_timestamps=collect_timestamps)
    extra: dict[str, bool] = {}
    if not collect_timestamps:
        extra["collect_timestamps"] = False
    if "jimeng_pill" in active_marks and _has_compact_capcut_provenance(markers):
        extra["compact_capcut"] = True
    if identify_only and "identify_only" in inspect.signature(scan_video_marks).parameters:
        extra["identify_only"] = True
    scans = scan_video_marks(source_path, active_marks, **extra)
    return scans, scans[active_marks[0]]


def _visible_removal_plan(
    selected_mark: str,
    selected_scan: VideoScan,
    markers: dict[str, str],
) -> tuple[list[tuple[int, int, int, int] | None], float, VisibleMaskStyle]:
    """Resolve one provider's stable frame regions and fill geometry.

    Everything provider-specific -- the confidence floors, the run length, the fill
    padding and the mask style -- is data on ``VISIBLE_MARK_POLICIES``; which metadata
    confirms or contradicts which vendor lives beside the predicates in
    ``video_visible``.
    """
    from remove_ai_watermarks.video_visible import (
        VISIBLE_MARK_POLICIES,
        confirms_video_provenance,
        contradicts_video_provenance,
        stabilize_localizations,
    )

    policy = VISIBLE_MARK_POLICIES[selected_mark]
    if contradicts_video_provenance(selected_mark, markers):
        return [None] * len(selected_scan.detections), policy.padding_fraction, policy.mask_style
    confirmed = confirms_video_provenance(selected_mark, markers)
    regions = stabilize_localizations(selected_mark, selected_scan.detections, provenance=confirmed)
    return regions, policy.padding_fraction, policy.mask_style


def _select_stable_visible_marks(
    scans: dict[str, VideoScan],
    markers: dict[str, str],
    candidate_marks: tuple[str, ...],
    *,
    explicit_multi: bool = False,
) -> tuple[
    tuple[
        str,
        VideoScan,
        list[tuple[int, int, int, int] | None],
        float,
        VisibleMaskStyle,
    ],
    ...,
]:
    """Select one or more spatially disjoint stable marks without cross-vendor false merges."""
    accepted: list[
        tuple[
            str,
            VideoScan,
            list[tuple[int, int, int, int] | None],
            float,
            VisibleMaskStyle,
            tuple[int, int, int, int],
        ]
    ] = []
    for candidate_mark in candidate_marks:
        if accepted and not explicit_multi:
            from remove_ai_watermarks.video_visible import VISIBLE_MARK_POLICIES

            primary_mark = accepted[0][0]
            if not (
                VISIBLE_MARK_POLICIES[primary_mark].vendor_agnostic
                or VISIBLE_MARK_POLICIES[candidate_mark].vendor_agnostic
            ):
                primary_group = _VIDEO_MARK_VENDOR_GROUP.get(primary_mark)
                if primary_group is None or _VIDEO_MARK_VENDOR_GROUP.get(candidate_mark) != primary_group:
                    continue
        candidate_scan = scans.get(candidate_mark)
        if candidate_scan is None:
            continue
        regions, padding, mask_style = _visible_removal_plan(candidate_mark, candidate_scan, markers)
        ubox = _union_box(regions)
        if ubox is None:
            continue
        if not accepted:
            accepted.append((candidate_mark, candidate_scan, regions, padding, mask_style, ubox))
            continue
        if any(_boxes_overlap(ubox, prev_ubox) for *_, prev_ubox in accepted):
            continue
        if any(
            r_cur is not None and r_prev is not None and _boxes_overlap(r_cur, r_prev)
            for _m, _s, prev_regs, _p, _ms, _ub in accepted
            for r_cur, r_prev in zip(regions, prev_regs, strict=True)
        ):
            continue
        accepted.append((candidate_mark, candidate_scan, regions, padding, mask_style, ubox))
    return tuple((m, s, r, p, ms) for m, s, r, p, ms, _ub in accepted)


def _select_stable_visible_mark(  # pyright: ignore[reportUnusedFunction]
    scans: dict[str, VideoScan],
    markers: dict[str, str],
    candidate_marks: tuple[str, ...],
) -> (
    tuple[
        str,
        VideoScan,
        list[tuple[int, int, int, int] | None],
        float,
        VisibleMaskStyle,
    ]
    | None
):
    """Select the first stable mark in specificity order that provenance does not veto."""
    selected = _select_stable_visible_marks(scans, markers, candidate_marks)
    return selected[0] if selected else None


def _merge_selected_visible_marks(
    selected_all: tuple[
        tuple[str, VideoScan, list[tuple[int, int, int, int] | None], float, VisibleMaskStyle],
        ...,
    ],
    total_frames: int,
) -> tuple[
    tuple[str, ...],
    str,
    VideoScan,
    list[Any],
    int,
    float,
    VisibleMaskStyle,
    tuple[float, ...] | None,
    tuple[VisibleMaskStyle, ...] | None,
]:
    marks_tuple = tuple(item[0] for item in selected_all)
    primary_mark = marks_tuple[0]
    scan = selected_all[0][1]
    padding_fraction = selected_all[0][3]
    mask_style = selected_all[0][4]
    if len(selected_all) == 1:
        single_regions = selected_all[0][2]
        return (
            marks_tuple,
            primary_mark,
            scan,
            list(single_regions),
            sum(r is not None for r in single_regions),
            padding_fraction,
            mask_style,
            None,
            None,
        )
    slot_pads = tuple(item[3] for item in selected_all)
    slot_styles: tuple[VisibleMaskStyle, ...] = tuple(item[4] for item in selected_all)
    merged_regions: list[Any] = []
    detected_frames = 0
    for idx in range(total_frames):
        slot_tuple = tuple(item[2][idx] for item in selected_all)
        if any(r is not None for r in slot_tuple):
            merged_regions.append(slot_tuple)
            detected_frames += 1
        else:
            merged_regions.append(None)
    return (
        marks_tuple,
        primary_mark,
        scan,
        merged_regions,
        detected_frames,
        padding_fraction,
        mask_style,
        slot_pads,
        slot_styles,
    )


def _parse_mark_selector(mark: str) -> tuple[tuple[str, ...], bool]:
    if mark == "auto":
        return VIDEO_VISIBLE_MARKS, False
    if "," in mark:
        parts = tuple(dict.fromkeys(part.strip() for part in mark.split(",") if part.strip()))
        if not parts or any(part not in VIDEO_VISIBLE_MARKS for part in parts):
            raise ValueError(f"Unsupported visible video mark; expected {_EXPECTED_VIDEO_MARKS}")
        return parts, len(parts) > 1
    if mark not in VIDEO_VISIBLE_MARKS:
        raise ValueError(f"Unsupported visible video mark; expected {_EXPECTED_VIDEO_MARKS}")
    return (mark,), False


def _video_markers_claim_ai(markers: dict[str, str]) -> bool:
    """Return whether the metadata asserts AI, mirroring the image path's C2PA rule."""
    from remove_ai_watermarks._internal.c2pa import markers_claim_ai

    return markers_claim_ai(markers)


_UNNAMED_TC260_PLATFORM = "China AIGC-labeled content (TC260 standard)"


def _platform_from_video_metadata(markers: dict[str, str]) -> str | None:
    """Map supported C2PA-derived marker text to its generating platform."""
    from remove_ai_watermarks.metadata import platform_from_container_metadata

    return platform_from_container_metadata(markers)


def inspect_video_metadata(source: str | Path) -> VideoMetadataReport:
    """Inspect supported AI-provenance metadata in a video container."""
    from remove_ai_watermarks.metadata import get_ai_metadata

    source_path = _video_source(source)
    markers = get_ai_metadata(source_path)
    return VideoMetadataReport(
        source=source_path,
        has_ai_metadata=bool(markers),
        markers=markers,
    )


def _video_invisible_watermark_hints(
    markers: dict[str, str],
    *,
    claims_ai: bool | None = None,
    platform: str | None = None,
) -> tuple[str, ...]:
    """Name declared schemes and provider-policy hints, without decoding pixels."""
    if not markers:
        return ()
    from remove_ai_watermarks._internal.c2pa import c2pa_watermark_soft_binding_hints

    hints = c2pa_watermark_soft_binding_hints(markers)
    eff_claims_ai = _video_markers_claim_ai(markers) if claims_ai is None else claims_ai
    if eff_claims_ai:
        eff_platform = _platform_from_video_metadata(markers) if platform is None else platform
        if eff_platform == "Amazon Bedrock (Nova)":
            hints.add("Amazon Nova Reel")
    return tuple(sorted(hints))


def _recommend_video_recipe(
    *,
    markers: dict[str, str],
    selected_mark: str | None,
    claims_ai: bool,
    invisible_hints: tuple[str, ...],
    audio_streams: tuple[AudioProvenanceReport, ...],
    invisible_detected: bool = False,
) -> str | None:
    """Suggest an explicit read-only command recipe without claiming hidden marks exist."""
    if invisible_detected:
        if any(r.watermark_status == "detected" for r in audio_streams):
            return "remove-ai-watermarks video all input.mp4 -o clean.mp4 --invisible --audio-invisible"
        return "remove-ai-watermarks video all input.mp4 -o clean.mp4 --invisible"
    if "synthid_watermark" not in markers and (
        selected_mark in _BYTEDANCE_VISIBLE_MARKS or (claims_ai and _is_bytedance_video_provenance(markers))
    ):
        if _has_capcut_pixel_watermark_provenance(markers, selected_mark):
            return (
                "remove-ai-watermarks video all input.mp4 -o clean.mp4 --invisible --profile auto "
                "(CapCut / Seedance pixel profile)"
            )
        if selected_mark is None:
            return "remove-ai-watermarks video metadata input.mp4 --remove -o clean.mp4"
        return "remove-ai-watermarks video all input.mp4 -o clean.mp4"
    platform = _platform_from_video_metadata(markers) if claims_ai else None
    is_google = (
        any("synthid" in h.lower() for h in invisible_hints)
        or "google" in watermark_platform_text(platform)
        or selected_mark == "veo"
    )
    if is_google:
        if any(r.watermark_status != "detected" for r in audio_streams):
            return (
                "remove-ai-watermarks video all input.mp4 -o clean.mp4 "
                "--invisible --profile auto --audio-invisible --audio-method dac --audio-allow-unverified"
            )
        if audio_streams:
            return "remove-ai-watermarks video all input.mp4 -o clean.mp4 --invisible --profile auto --audio-invisible"
        return "remove-ai-watermarks video all input.mp4 -o clean.mp4 --invisible --profile auto"
    if any(r.watermark_status == "detected" for r in audio_streams):
        return "remove-ai-watermarks video all input.mp4 -o clean.mp4 --audio-invisible"
    if selected_mark is not None or claims_ai:
        return "remove-ai-watermarks video all input.mp4 -o clean.mp4"
    return None


def identify_video(
    source: str | Path,
    *,
    check_visible: bool = True,
    check_audio: bool = False,
    audio_scheme: AudioScheme = "auto",
    check_invisible: bool = False,
    invisible_scheme: Literal["auto", "videoseal", "pixelseal", "chunkyseal"] = "auto",
) -> VideoProvenanceReport:
    """Identify locally readable AI provenance, stable visible marks, and optional audio/frame marks.

    A negative result is reported as unknown, never clean. Proprietary pixel
    watermarks such as video SynthID have no public local decoder.
    """
    from remove_ai_watermarks.metadata import get_ai_metadata

    if invisible_scheme != "auto" and invisible_scheme not in VIDEO_MESSAGE_SCHEMES:
        raise ValueError(f"invisible_scheme must be auto or one of {', '.join(VIDEO_MESSAGE_SCHEMES)}")
    source_path = _video_source(source)
    markers = get_ai_metadata(source_path)
    selected_mark: str | None = None
    selected_marks_tuple: tuple[str, ...] = ()
    detected_frames = 0
    total_frames: int | None = None

    if check_visible:
        _require_video_runtime()

        active_marks = _non_contradicted_marks(VIDEO_VISIBLE_MARKS, markers)
        scans, base_scan = _scan_or_probe_video_marks(
            source_path,
            active_marks,
            collect_timestamps=False,
            markers=markers,
            identify_only=True,
        )
        total_frames = len(base_scan.detections)
        selected_all = _select_stable_visible_marks(scans, markers, VIDEO_VISIBLE_MARKS)
        if selected_all:
            selected_marks_tuple = tuple(item[0] for item in selected_all)
            selected_mark = selected_marks_tuple[0]
            detected_frames = sum(any(item[2][idx] is not None for item in selected_all) for idx in range(total_frames))

    audio_reports: list[AudioProvenanceReport] = []
    if check_audio:
        from remove_ai_watermarks import audio as _audio_mod
        from remove_ai_watermarks import video_audio as _video_audio_mod

        inv = _video_audio_mod.stream_inventory(source_path)
        n_audio = sum(1 for s in inv if s.get("codec_type") == "audio")
        for ordinal in range(n_audio):
            audio_reports.append(
                _audio_mod.identify_audio(source_path, check_invisible=True, stream=ordinal, scheme=audio_scheme)
            )
    audio_tuple = tuple(audio_reports)
    any_audio_detected = any(r.watermark_status == "detected" for r in audio_tuple)
    inv_detections: list[Any] = []
    inv_status: Literal["detected", "not_detected", "unverified"] = "unverified"
    if check_invisible:
        from remove_ai_watermarks import video_messages as _video_msg_mod

        sb_alg = markers.get("soft_binding_algorithm", "").casefold()
        if invisible_scheme == "auto":
            schemes_to_run: list[Literal["videoseal", "pixelseal", "chunkyseal"]] = ["videoseal", "pixelseal"]
            if "chunkyseal" in sb_alg:
                schemes_to_run.insert(0, "chunkyseal")
            elif "pixelseal" in sb_alg:
                schemes_to_run = ["pixelseal", "videoseal"]
        else:
            schemes_to_run = [invisible_scheme]
        for sch in schemes_to_run:
            rep_m = _video_msg_mod.detect_video_watermark_presence(source_path, scheme=sch)
            inv_detections.append(rep_m)
            if invisible_scheme == "auto" and rep_m.status in {"detected", "unverified"}:
                break
        if any(r.status == "detected" for r in inv_detections):
            inv_status = "detected"
        elif inv_detections and all(r.status == "not_detected" for r in inv_detections):
            inv_status = "not_detected"
    inv_tuple = tuple(inv_detections)
    claims_ai = _video_markers_claim_ai(markers)
    meta_platform = _platform_from_video_metadata(markers) if claims_ai else None
    has_signal = claims_ai or selected_mark is not None or any_audio_detected or inv_status == "detected"
    invisible_hints = _video_invisible_watermark_hints(markers, claims_ai=claims_ai, platform=meta_platform)
    caveats = ["No public local decoder can verify proprietary pixel watermarks such as video SynthID."]
    if check_invisible:
        caveats.append(
            "Frame watermark checks cover pinned public VideoSeal/PixelSeal/ChunkySeal decoders only; "
            "proprietary keys such as Meta Content Seal v4 or SynthID remain unverified locally."
        )
    if invisible_hints:
        caveats.append(
            "Invisible watermark hints come from metadata declarations or provider policy, not a pixel detection. "
            "They do not confirm a surviving watermark or verified removal on this file."
        )
    if not check_visible:
        caveats.append("Visible video-mark detection was skipped.")
    if check_audio:
        caveats.append(
            "Audio stream inspection covers installed compatible public decoders only; "
            "proprietary audio marks such as SynthID are not checked locally."
        )
    if not has_signal and ("issuer" in markers or "actions" in markers):
        caveats.append(
            f"A C2PA manifest signed by {markers.get('issuer', 'an unregistered signer')} records "
            f"{markers.get('actions', 'no actions')} and no AI claim, as a platform re-encode does "
            "(YouTube re-signs every upload); that is unknown, not proof that the video is clean."
        )
    elif not has_signal and markers:
        caveats.append("Metadata does not establish AI origin; this is unknown, not proof that the video is clean.")
    elif not has_signal:
        caveats.append("No supported signal was found; absence is unknown, not proof that the video is clean.")
    recipe = _recommend_video_recipe(
        markers=markers,
        selected_mark=selected_mark,
        claims_ai=claims_ai,
        invisible_hints=invisible_hints,
        audio_streams=audio_tuple,
        invisible_detected=(inv_status == "detected"),
    )
    if selected_mark == "jimeng_pill" and _has_compact_capcut_provenance(markers):
        platform = "CapCut AI"
    elif selected_mark is not None:
        platform = _VISIBLE_PLATFORM.get(selected_mark)
    else:
        platform = meta_platform
    return VideoProvenanceReport(
        source=source_path,
        is_ai_generated=True if has_signal else None,
        confidence="high" if has_signal else "unknown",
        platform=platform,
        visible_mark=selected_mark,
        visible_detected_frames=detected_frames,
        total_frames=total_frames,
        has_ai_metadata=bool(markers),
        metadata_markers=markers,
        caveats=tuple(caveats),
        invisible_watermark_hints=invisible_hints,
        audio_streams=audio_tuple,
        recommended_recipe=recipe,
        visible_marks=selected_marks_tuple,
        invisible_watermark_status=inv_status,
        invisible_detections=inv_tuple,
    )


def remove_video_metadata(
    source: str | Path,
    output: str | Path | None = None,
    *,
    keep_standard: bool = True,
    _detected_metadata: dict[str, str] | None = None,
) -> VideoMetadataResult:
    """Remove AI metadata without transcoding video or audio streams.

    The default output is ``<source_stem>_clean<source_suffix>``. A separate
    output is required so the operation never overwrites the original file.
    """
    from remove_ai_watermarks.metadata import get_ai_metadata, strip_and_verify

    source_path = _video_source(source)
    output_path = _video_output(source_path, output)
    detected = get_ai_metadata(source_path) if _detected_metadata is None else _detected_metadata
    written, remaining = strip_and_verify(source_path, output_path, keep_standard=keep_standard)
    return VideoMetadataResult(
        source=source_path,
        output=written,
        detected=detected,
        remaining=remaining,
    )


def _iter_decoded_bgr_frames(source_path: Path, *, max_frames: int | None = None) -> Iterator[Any]:
    from remove_ai_watermarks.video_decode import open_video_capture

    cap = open_video_capture(source_path)
    if not cap.isOpened():
        return
    try:
        idx = 0
        while max_frames is None or idx < max_frames:
            ok, raw = cap.read()
            if not ok or raw is None:
                break
            yield raw
            idx += 1
    finally:
        cap.release()


def _detect_source_bumper_cut(source_path: Path, fps: float) -> int | None:
    from remove_ai_watermarks.video_temporal import detect_ai_bumper_start

    return detect_ai_bumper_start(_iter_decoded_bgr_frames(source_path), fps=fps)


def remove_video_visible(
    source: str | Path,
    output: str | Path | None = None,
    *,
    mark: str = "auto",
    backend: str = "cv2",
    strip_metadata: bool = True,
    temporal_consistency: bool = True,
    trim_bumper: bool | Literal["auto"] = False,
    encoder: str = "software",
    _metadata_markers: dict[str, str] | None = None,
    _scans: dict[str, Any] | None = None,
) -> VideoVisibleResult:
    """Remove one or more supported visible AI marks (and optional trailing AI bumper) from a video."""
    _require_video_runtime()

    from remove_ai_watermarks._internal.constants import VIDEO_ENCODERS
    from remove_ai_watermarks.metadata import get_ai_metadata
    from remove_ai_watermarks.video_visible import encode_clean_video
    from remove_ai_watermarks.watermark_registry import resolve_backend

    candidate_marks, explicit_multi = _parse_mark_selector(mark)
    if backend not in {"auto", "cv2", "migan", "lama"}:
        raise ValueError("Unsupported fill backend; expected auto, cv2, migan, or lama")
    if encoder not in VIDEO_ENCODERS:
        raise ValueError("encoder must be software, auto, videotoolbox, or nvenc")

    source_path = _video_source(source)
    output_path = _video_output(source_path, output, operation="visible watermark removal")
    markers = get_ai_metadata(source_path) if _metadata_markers is None else _metadata_markers

    active_marks = _non_contradicted_marks(candidate_marks, markers)
    if _scans is not None and active_marks and all(m in _scans for m in active_marks):
        scans = _scans
        base_scan = _scans[active_marks[0]]
    else:
        scans, base_scan = _scan_or_probe_video_marks(source_path, active_marks, markers=markers)
    total_frames = len(base_scan.detections)
    selected_all = _select_stable_visible_marks(scans, markers, candidate_marks, explicit_multi=explicit_multi)
    should_trim_bumper = trim_bumper is True or (trim_bumper == "auto" and (bool(markers) or bool(selected_all)))
    bumper_cut = _detect_source_bumper_cut(source_path, base_scan.fps) if should_trim_bumper else None
    trimmed_bumper_frames = (total_frames - bumper_cut) if bumper_cut is not None else 0

    if not selected_all and bumper_cut is None:
        return VideoVisibleResult(
            source=source_path,
            output=None,
            mark=mark,
            total_frames=total_frames,
            detected_frames=0,
            removed_frames=0,
            remaining_metadata=markers if strip_metadata else {},
            marks=(),
            trimmed_bumper_frames=0,
        )

    resolve_backend(backend)  # type: ignore[arg-type]
    encode_extra: dict[str, Any] = {}
    if bumper_cut is not None:
        encode_extra["trim_end_frame"] = bumper_cut
    if encoder != "software":
        encode_extra["encoder"] = encoder

    if not selected_all:
        selected_marks_tuple: tuple[str, ...] = ()
        primary_mark = mark
        scan = base_scan
        merged_regions: list[Any] = [None] * total_frames
        padding_fraction = 0.12
        mask_style: VisibleMaskStyle = "box"
        detected_frames = 0
    else:
        (
            selected_marks_tuple,
            primary_mark,
            scan,
            merged_regions,
            detected_frames,
            padding_fraction,
            mask_style,
            slot_pads,
            slot_styles,
        ) = _merge_selected_visible_marks(selected_all, total_frames)
        if slot_pads is not None:
            encode_extra["slot_padding_fractions"] = slot_pads
        if slot_styles is not None:
            encode_extra["slot_mask_styles"] = slot_styles

    removed_frames = encode_clean_video(
        source_path,
        output_path,
        scan,
        merged_regions,
        backend=backend,  # type: ignore[arg-type]
        strip_metadata=strip_metadata,
        padding_fraction=padding_fraction,
        mask_style=mask_style,
        temporal_consistency=temporal_consistency,
        **encode_extra,
    )
    remaining_metadata = get_ai_metadata(output_path) if strip_metadata else {}
    return VideoVisibleResult(
        source=source_path,
        output=output_path,
        mark=primary_mark,
        total_frames=total_frames,
        detected_frames=detected_frames,
        removed_frames=removed_frames,
        remaining_metadata=remaining_metadata,
        marks=selected_marks_tuple,
        trimmed_bumper_frames=trimmed_bumper_frames,
    )


def remove_video_region(
    source: str | Path,
    output: str | Path | None = None,
    *,
    regions: Sequence[tuple[int, int, int, int]],
    frame_range: tuple[int, int] | None = None,
    backend: str = "cv2",
    dilate: int = 3,
    strip_metadata: bool = True,
    temporal_consistency: bool = True,
    track: bool = False,
) -> VideoEraseResult:
    """Erase user-specified (x, y, w, h) region(s) across all or a slice of video frames."""
    import cv2

    from remove_ai_watermarks.metadata import get_ai_metadata
    from remove_ai_watermarks.video_decode import open_video_capture
    from remove_ai_watermarks.video_encoding import probe_video_timestamps
    from remove_ai_watermarks.video_visible import FrameLocalization, VideoScan, encode_clean_video
    from remove_ai_watermarks.watermark_registry import Backend, resolve_backend

    if not regions:
        raise ValueError("At least one (x, y, w, h) region is required")
    if dilate < 0:
        raise ValueError("dilate must be nonnegative")
    source_path = _video_source(source)
    output_path = _video_output(source_path, output, operation="video region erase")
    resolved_backend = resolve_backend(cast("Backend", backend))
    _require_video_runtime()

    boxes: list[tuple[int, int, int, int]] = []
    for box in regions:
        if len(box) != 4:
            raise ValueError("Each region must be an (x, y, w, h) 4-tuple")
        bx, by, bw, bh = (int(v) for v in box)
        if bw <= 0 or bh <= 0:
            raise ValueError("Region width and height must be positive")
        boxes.append((bx, by, bw, bh))

    capture = open_video_capture(source_path)
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not decode video: {source_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total_frames = 0
    raw_timestamps: list[float] = []
    try:
        if width <= 0 or height <= 0 or fps <= 0:
            raise RuntimeError(f"Video metadata is missing geometry or frame rate: {source_path}")
        while True:
            ok = capture.grab()
            if not ok:
                break
            raw_timestamps.append(float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
            total_frames += 1
    finally:
        capture.release()
    if total_frames == 0:
        raise RuntimeError(f"Video contains no readable frames: {source_path}")

    clipped_boxes: list[tuple[int, int, int, int]] = []
    for bx, by, bw, bh in boxes:
        x0 = max(0, bx)
        y0 = max(0, by)
        x1 = min(width, bx + bw)
        y1 = min(height, by + bh)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Region {(bx, by, bw, bh)} lies completely outside {width}x{height} video frame")
        clipped_boxes.append((x0, y0, x1 - x0, y1 - y0))

    norm_range: tuple[int, int] | None = None
    if frame_range is not None:
        start_f, end_f = int(frame_range[0]), int(frame_range[1])
        if start_f < 0 or end_f < start_f or start_f >= total_frames:
            raise ValueError(f"Invalid frame_range {(start_f, end_f)} for {total_frames}-frame video")
        norm_range = (start_f, min(end_f, total_frames - 1))

    probed_ts = probe_video_timestamps(source_path)
    shared_ts = probed_ts if len(probed_ts) == total_frames else tuple(raw_timestamps)
    tuple_boxes = tuple(clipped_boxes)
    frame_entries: list[tuple[int, int, int, int] | tuple[tuple[int, int, int, int], ...] | None] = []
    detections: list[FrameLocalization] = []
    if track:
        from remove_ai_watermarks.video_temporal import track_video_regions

        t_start = norm_range[0] if norm_range is not None else 0
        t_end = norm_range[1] if norm_range is not None else None
        max_decode = (t_end + 1) if t_end is not None else None
        per_frame_boxes: list[tuple[tuple[int, int, int, int], ...] | None] = track_video_regions(
            _iter_decoded_bgr_frames(source_path, max_frames=max_decode),
            tuple_boxes,
            start_frame=t_start,
            end_frame=t_end,
        )
        if len(per_frame_boxes) < total_frames:
            per_frame_boxes.extend([None] * (total_frames - len(per_frame_boxes)))
        if len(per_frame_boxes) != total_frames:
            raise RuntimeError("Tracked frame count did not match probed video frame count")
    else:
        per_frame_boxes = [
            tuple_boxes if (norm_range is None or (norm_range[0] <= idx <= norm_range[1])) else None
            for idx in range(total_frames)
        ]

    for idx, t_regs in enumerate(per_frame_boxes):
        detections.append(FrameLocalization(idx, 1.0 if t_regs else 0.0, t_regs[0] if t_regs else None))
        if t_regs is None:
            frame_entries.append(None)
        elif len(t_regs) == 1:
            frame_entries.append(t_regs[0])
        else:
            frame_entries.append(t_regs)

    scan = VideoScan(width=width, height=height, fps=fps, detections=tuple(detections), timestamps=shared_ts)
    erased_frames = encode_clean_video(
        source_path,
        output_path,
        scan,
        frame_entries,
        backend=cast("Backend", resolved_backend),
        strip_metadata=strip_metadata,
        temporal_consistency=temporal_consistency,
        dilate_px=dilate,
        allow_unmasked_donors=bool(track and norm_range is None),
    )
    remaining = get_ai_metadata(output_path) if strip_metadata else {}
    return VideoEraseResult(
        source=source_path,
        output=output_path,
        regions=tuple_boxes,
        total_frames=total_frames,
        erased_frames=erased_frames,
        frame_range=norm_range,
        backend=resolved_backend,
        remaining_metadata=remaining,
        tracked=track,
    )


_BYTEDANCE_FALLBACK_TOKENS: tuple[str, ...] = (
    "bytedance",
    "byteplus",
    "seedance",
    "dreamina",
    "capcut",
    "doubao",
    "jimeng",
    "dola",
    "pippit",
    "volcengine",
    "spring (sg)",
)


def _has_2d_vae_overrides(
    *,
    noise_std: float,
    long_side: int,
    fps: float | None,
    batch_size: int,
    model: str,
    temporal_stabilize: bool,
) -> bool:
    return (
        noise_std != DEFAULT_VIDEO_SYNTHID_NOISE_STD
        or long_side != DEFAULT_VIDEO_SYNTHID_LONG_SIDE
        or fps != DEFAULT_VIDEO_SYNTHID_FPS
        or batch_size != 4
        or model != DEFAULT_VIDEO_SYNTHID_VAE
        or not temporal_stabilize
    )


_BYTEDANCE_VISIBLE_MARKS = frozenset({"dreamina", "jimeng", "jimeng_pill", "seedance", "doubao", "dola"})


def _is_bytedance_video_provenance(
    metadata_markers: dict[str, str],
    visible_mark: str | None = None,
) -> bool:
    if visible_mark in _BYTEDANCE_VISIBLE_MARKS:
        return True
    if not metadata_markers:
        return False
    from remove_ai_watermarks._internal.tc260_producers import producer_for_code
    from remove_ai_watermarks.video_visible import has_bytedance_video_provenance

    if has_bytedance_video_provenance(metadata_markers):
        return True
    producer_row = producer_for_code(metadata_markers.get("aigc_producer", ""))
    if producer_row is not None and producer_row.vendor == "ByteDance":
        return True
    platform = (_platform_from_video_metadata(metadata_markers) or "").lower()
    if any(token in platform for token in _BYTEDANCE_FALLBACK_TOKENS):
        return True
    haystack = " ".join(f"{k} {v}" for k, v in metadata_markers.items()).lower()
    return any(token in haystack for token in _BYTEDANCE_FALLBACK_TOKENS)


def _normalize_video_profile(profile: str) -> str:
    return VIDEO_PROFILE_ALIASES.get(profile, profile)


def _resolve_video_invisible_profile(
    profile: VideoInvisibleProfile,
    source_path: Path,
    *,
    device: str,
    quality: Literal["delivery", "master"],
    noise_std: float,
    long_side: int,
    fps: float | None,
    batch_size: int,
    seed: int,
    model: str,
    temporal_stabilize: bool,
    detected_metadata: dict[str, str] | None = None,
    visible_mark: str | None = None,
    source_vendor: str | None = None,
    runtime: VideoVaeRuntime | VideoWanRuntime | None = None,
    explicit_vendor: str | None = None,
) -> Literal["synthid", "seedance", "wan21-synthid", "wan21-seedance"]:
    if profile != "auto":
        return cast(
            "Literal['synthid', 'seedance', 'wan21-synthid', 'wan21-seedance']",
            _normalize_video_profile(profile),
        )
    has_overrides = _has_2d_vae_overrides(
        noise_std=noise_std,
        long_side=long_side,
        fps=fps,
        batch_size=batch_size,
        model=model,
        temporal_stabilize=temporal_stabilize,
    )
    resolved: Literal["synthid", "seedance", "wan21-synthid", "wan21-seedance"]
    if has_overrides or source_path.suffix.lower() not in _REGENERATED_VIDEO_EXTENSIONS:
        resolved = "synthid"
    else:
        from remove_ai_watermarks import video_wan

        can_wan = video_wan.can_run_wan_on_source(source_path, device=device, runtime=runtime, for_auto=True)
        if not can_wan and seed != 0:
            resolved = "synthid"
        elif explicit_vendor == "bytedance":
            resolved = "wan21-seedance" if can_wan else "seedance"
        else:
            from remove_ai_watermarks.metadata import get_ai_metadata

            markers = (
                detected_metadata
                if detected_metadata is not None
                else ({} if visible_mark in _BYTEDANCE_VISIBLE_MARKS else get_ai_metadata(source_path))
            )
            named_cohort = video_invisible_target_cohort({}, explicit_vendor=source_vendor)
            if named_cohort == "seedance" or (
                named_cohort is None
                and "synthid_watermark" not in markers
                and _is_bytedance_video_provenance(_pixel_evidence_markers(markers), visible_mark)
            ):
                resolved = "wan21-seedance" if can_wan else "seedance"
            else:
                resolved = "wan21-synthid" if can_wan else "synthid"
    if quality != "delivery" and resolved == "synthid":
        raise ValueError("quality=master requires the enabled seedance, wan21-synthid, or wan21-seedance profile")
    return resolved


def _pixel_evidence_markers(metadata_markers: dict[str, str]) -> dict[str, str]:
    """Drop the CapCut disclosure that covers only audio or lyric tools."""
    from remove_ai_watermarks.metadata import CAPCUT_NONVISUAL_SUFFIX

    if CAPCUT_NONVISUAL_SUFFIX not in metadata_markers.get("app_aigc", ""):
        return metadata_markers
    return {key: value for key, value in metadata_markers.items() if key != "app_aigc"}


def _has_compact_capcut_provenance(markers: dict[str, str]) -> bool:
    """Require the CapCut claim generator and an intact ByteDance C2PA credential."""
    from remove_ai_watermarks._internal.c2pa import c2pa_credential_level

    return (
        markers.get("claim_generator", "").casefold().startswith("capcut/")
        and "bytedance" in markers.get("issuer", "").casefold()
        and c2pa_credential_level(markers) == "verified"
    )


def _has_capcut_pixel_watermark_provenance(
    metadata_markers: dict[str, str],
    visible_mark: str | None = None,
) -> bool:
    """Identify the CapCut and Seedance exports eligible for pixel regeneration."""
    if visible_mark == "seedance" or (
        visible_mark == "jimeng_pill" and _has_compact_capcut_provenance(metadata_markers)
    ):
        return True
    metadata_markers = _pixel_evidence_markers(metadata_markers)
    if "capcut" in metadata_markers.get("app_aigc", "").casefold():
        return True
    if not _video_markers_claim_ai(metadata_markers):
        return False
    identity = " ".join(metadata_markers.get(key, "") for key in ("claim_generator", "issuer", "ai_tool")).casefold()
    model = metadata_markers.get("ai_model", "").casefold()
    return "capcut" in identity or (
        model.startswith("dreamina-seedance-2-5")
        and _is_bytedance_video_provenance(
            {key: value for key, value in metadata_markers.items() if key != "ai_model"}, visible_mark
        )
    )


def video_invisible_target_cohort(
    detected_metadata: dict[str, str],
    visible_mark: str | None = None,
    *,
    explicit_vendor: str | None = None,
) -> Literal["synthid", "seedance", "meta", "declared_watermark"] | None:
    """Return the confirmed invisible-watermark cohort for auto pixel regeneration, or None.

    Automatic pixel regeneration uses Google SynthID, ByteDance AI video,
    and Meta AI cohorts, explicit vendor requests, or declared C2PA
    watermark soft bindings. Neutral signers, local ComfyUI tags, and
    generator metadata without a supported pixel route leave pixels intact
    under automatic ``all``.
    """
    if explicit_vendor in {"google", "openai", "producer"}:
        return "synthid"
    if explicit_vendor == "bytedance":
        return "seedance"
    if explicit_vendor == "meta":
        return "meta"
    if explicit_vendor in {"microsoft", "amazon", "bfl"}:
        return "declared_watermark"
    if visible_mark == "veo":
        return "synthid"
    if "synthid_watermark" in detected_metadata:
        return "synthid"
    if _has_capcut_pixel_watermark_provenance(detected_metadata, visible_mark):
        return "seedance"
    if detected_metadata:
        claims_ai = _video_markers_claim_ai(detected_metadata)
        plat = _platform_from_video_metadata(detected_metadata) if claims_ai else None
        if plat == "Meta AI":
            return "meta"
        if _video_invisible_watermark_hints(detected_metadata, claims_ai=claims_ai, platform=plat):
            return "declared_watermark"
    return None


def _uses_auto_meta_guide(
    requested_profile: str,
    resolved_profile: str,
    detected_metadata: dict[str, str],
    visible_mark: str | None,
    source_vendor: str | None,
) -> bool:
    return (
        requested_profile == "auto"
        and resolved_profile == "synthid"
        and video_invisible_target_cohort(detected_metadata, visible_mark, explicit_vendor=source_vendor) == "meta"
    )


class UnknownVideoSourceError(ValueError):
    """No metadata, visible mark or caller names the model, so no invisible route applies."""

    def __init__(self, source: Path) -> None:
        super().__init__(
            f"The model that made {source.name} is unknown, so its invisible watermarks were left alone. "
            "Name it with an explicit profile (synthid, seedance, wan21-synthid or wan21-seedance)."
        )


def video_source_is_known(detected_metadata: dict[str, str], visible_mark: str | None = None) -> bool:
    """Return whether metadata or a visible mark names the model that made the video."""
    if visible_mark is not None and visible_mark != "generic_ai_label":
        return True
    if not detected_metadata:
        return False
    if video_invisible_target_cohort(detected_metadata, visible_mark) is not None:
        return True
    if not _video_markers_claim_ai(detected_metadata):
        return False
    platform = _platform_from_video_metadata(detected_metadata)
    return platform is not None and platform != _UNNAMED_TC260_PLATFORM


def video_vendor_is_known(source_vendor: str | None) -> bool:
    """Return whether the caller named a vendor with a video-pixel route; audio-only vendors have none."""
    return video_invisible_target_cohort({}, explicit_vendor=source_vendor) is not None


def _stable_visible_mark(source_path: Path, markers: dict[str, str]) -> str | None:
    """Return the primary stable visible mark, scanning every registered one."""
    scans, _base = _scan_or_probe_video_marks(
        source_path, _non_contradicted_marks(VIDEO_VISIBLE_MARKS, markers), collect_timestamps=False, markers=markers
    )
    selected = _select_stable_visible_marks(scans, markers, VIDEO_VISIBLE_MARKS)
    return selected[0][0] if selected else None


def video_has_invisible_provenance(
    detected_metadata: dict[str, str],
    visible_mark: str | None = None,
    *,
    explicit_vendor: str | None = None,
) -> bool:
    """Return True when video provenance indicates a confirmed pixel-domain watermark cohort."""
    return (
        video_invisible_target_cohort(
            detected_metadata,
            visible_mark,
            explicit_vendor=explicit_vendor,
        )
        is not None
    )


def _validate_video_profile(
    profile: str,
    quality: str,
    *,
    enabled: bool | Literal["auto"] = True,
    noise_std: float = DEFAULT_VIDEO_SYNTHID_NOISE_STD,
    long_side: int = DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
    fps: float | None = DEFAULT_VIDEO_SYNTHID_FPS,
    batch_size: int = 4,
    seed: int = 0,
    model: str = DEFAULT_VIDEO_SYNTHID_VAE,
    temporal_stabilize: bool = True,
) -> None:
    """Reject incompatible profile options before processing any stage."""
    norm_profile = _normalize_video_profile(profile)
    if norm_profile not in VIDEO_INVISIBLE_PROFILES:
        raise ValueError("profile must be auto, synthid, seedance, wan21-synthid, or wan21-seedance")
    profile = cast("VideoInvisibleProfile", norm_profile)
    if quality not in {"delivery", "master"}:
        raise ValueError("quality must be delivery or master")
    if profile not in {"auto", "synthid"} and not enabled:
        raise ValueError("Selecting an invisible profile requires include_invisible=True (--invisible)")
    fixed_quality_profiles = {
        "auto",
        "seedance",
        "wan21-synthid",
        "wan21-seedance",
    }
    if quality != "delivery" and (not enabled or profile not in fixed_quality_profiles):
        raise ValueError("quality=master requires the enabled seedance, wan21-synthid, or wan21-seedance profile")
    has_overrides = _has_2d_vae_overrides(
        noise_std=noise_std,
        long_side=long_side,
        fps=fps,
        batch_size=batch_size,
        model=model,
        temporal_stabilize=temporal_stabilize,
    )
    if profile == "seedance" and (has_overrides or seed != 0):
        raise ValueError("Seedance uses a fixed recipe; SynthID tuning options must retain their defaults")
    if profile in WAN_PROFILES and has_overrides:
        raise ValueError(
            "Wan 2.1 profiles use fixed native geometry and frame timing; "
            "2D VAE SynthID tuning options must retain their defaults"
        )


def _resolve_audio_invisible_option(
    include_audio_invisible: bool | Literal["auto"] | None,
    *,
    include_invisible: bool | Literal["auto"],
) -> bool | Literal["auto"]:
    resolved: bool | Literal["auto"] = (
        ("auto" if include_invisible else False) if include_audio_invisible is None else include_audio_invisible
    )
    if resolved not in {False, True, "auto"}:
        raise ValueError("include_audio_invisible must be True, False, 'auto', or None")
    return resolved


def _streams_support_dac_scrub(
    streams: Sequence[dict[str, Any]],
    selected_ordinals: Sequence[int] | None = None,
) -> bool:
    from remove_ai_watermarks.audio import audio_dac, can_dac_scrub_stream_layout

    if not audio_dac.is_available():
        return False
    audio_items = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_items:
        return False
    chosen = (
        audio_items
        if selected_ordinals is None
        else [audio_items[o] for o in selected_ordinals if 0 <= o < len(audio_items)]
    )
    if not chosen:
        return False
    return all(
        ("channels" not in s or int(s["channels"]) <= 0)
        or can_dac_scrub_stream_layout(int(s["channels"]), s.get("channel_layout"))
        for s in chosen
    )


def _has_google_synthid_audio(
    metadata_markers: dict[str, str],
    visible_marks: Sequence[str] = (),
    *,
    synthid_profile_applied: bool = False,
    explicit_profile: bool = False,
) -> bool:
    """Return whether the Google SynthID audio route applies to a video without a named vendor.

    Only direct Google evidence or an explicitly requested SynthID profile is enough.
    An ``auto`` profile that merely fell back to SynthID is not evidence, so the audio of
    a clip whose model nobody named stays unchanged.
    """
    from remove_ai_watermarks.audio import audio_metadata_vendor

    if (explicit_profile and synthid_profile_applied) or "veo" in visible_marks:
        return True
    is_google = audio_metadata_vendor(metadata_markers) == "google_synthid"
    if is_google and "synthid_watermark" in metadata_markers:
        return True
    if not synthid_profile_applied or any(mark in _NON_GOOGLE_GENERATOR_MARKS for mark in visible_marks):
        return False
    if _is_bytedance_video_provenance(metadata_markers):
        return False
    return is_google


@dataclass(frozen=True)
class _AudioRoute:
    """One audio decision shared by preflight and delivery."""

    vendor: AudioVendor | None
    verify: bool
    allow_unverified: bool
    inferred_google: bool = False
    caveats: tuple[str, ...] = ()

    def call_kwargs(self) -> dict[str, Any]:
        return {"verify": self.verify, "allow_unverified": self.allow_unverified, "vendor": self.vendor}

    def status(
        self,
        stream_action: Literal["copied_if_present", "processed", "absent"],
        watermark_status: Literal["unverified", "not_detected", "detected"],
    ) -> VideoAudioStatus:
        # A public-decoder negative says nothing about the proprietary mark this route targets.
        if watermark_status == "not_detected" and (self.inferred_google or self.caveats):
            watermark_status = "unverified"
        return VideoAudioStatus(stream_action, watermark_status, () if stream_action == "absent" else self.caveats)


def _resolve_audio_route(
    google_source: bool,
    metadata_markers: dict[str, str],
    streams: Sequence[dict[str, Any]],
    *,
    audio_vendor: AudioVendor | None,
    selected_ordinals: Sequence[int] | None,
    auto: bool,
    verify: bool | None = None,
    method: AudioMethod = "auto",
    scheme: AudioScheme = "auto",
    force: bool = False,
    allow_unverified: bool = False,
) -> _AudioRoute:
    from remove_ai_watermarks.audio import CERTIFIED_AUTO_AUDIO_VENDORS, audio_metadata_vendor, normalize_audio_vendor
    from remove_ai_watermarks.video_audio import INFERRED_MULTI_TRACK_CAVEAT

    vendor_inferable = (
        normalize_audio_vendor(audio_vendor) is None
        and method == "auto"
        and (google_source or audio_metadata_vendor(metadata_markers) in CERTIFIED_AUTO_AUDIO_VENDORS)
        and _streams_support_dac_scrub(streams, selected_ordinals)
    )
    multi_track = sum(s.get("codec_type") == "audio" for s in streams) > 1
    ambiguous = vendor_inferable and multi_track and selected_ordinals is None and not (force or allow_unverified)
    infer_google = vendor_inferable and google_source and not ambiguous
    eff_verify = verify if verify is not None else not (infer_google and auto and scheme == "auto")
    return _AudioRoute(
        vendor="google" if infer_google else audio_vendor,
        verify=eff_verify,
        allow_unverified=allow_unverified or (infer_google and not eff_verify),
        inferred_google=infer_google,
        caveats=(INFERRED_MULTI_TRACK_CAVEAT,) if ambiguous else (),
    )


def _reuse_preflight_audio_reports(
    source_path: Path,
    stage_path: Path,
    preflight_befores: Sequence[AudioProvenanceReport],
    dst_streams: Sequence[dict[str, Any]],
) -> Sequence[AudioProvenanceReport] | None:
    if not preflight_befores:
        return None
    from remove_ai_watermarks import video_audio

    try:
        src_a = [int(rep.stream.index) for rep in preflight_befores]
        dst_a = [int(s["index"]) for s in dst_streams if s.get("codec_type") == "audio"]
        if len(src_a) != len(dst_a):
            return None
        for sa, da in zip(src_a, dst_a, strict=True):
            video_audio.verify_stream_packets(source_path, stage_path, sa, output_index=da)
        # The remux renumbers streams, so each report must name its staged index.
        return tuple(
            replace(rep, stream=replace(rep.stream, index=da)) for rep, da in zip(preflight_befores, dst_a, strict=True)
        )
    except Exception:
        return None


def _surviving_metadata_error(remaining: dict[str, str]) -> RuntimeError:
    return RuntimeError(f"{len(remaining)} AI metadata marker(s) survived the complete pipeline: {sorted(remaining)}")


def remove_video_all(
    source: str | Path,
    output: str | Path | None = None,
    *,
    mark: str = "auto",
    backend: str = "cv2",
    temporal_consistency: bool = True,
    include_invisible: bool | Literal["auto"] = False,
    invisible_profile: VideoInvisibleProfile = "auto",
    invisible_quality: Literal["delivery", "master"] = "delivery",
    noise_std: float = DEFAULT_VIDEO_SYNTHID_NOISE_STD,
    long_side: int = DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
    fps: float | None = DEFAULT_VIDEO_SYNTHID_FPS,
    batch_size: int = 4,
    seed: int = 0,
    model: str = DEFAULT_VIDEO_SYNTHID_VAE,
    device: str = "auto",
    temporal_stabilize: bool = True,
    encoder: str = "software",
    include_audio_invisible: bool | Literal["auto"] | None = None,
    audio_scheme: AudioScheme = "auto",
    audio_method: AudioMethod = "auto",
    audio_bandwidth_kbps: float = 24.0,
    audio_vocoder_device: AudioDevice = "auto",
    audio_force: bool = False,
    audio_verify: bool | None = None,
    audio_allow_unverified: bool = False,
    audio_allow_positive: bool = False,
    audio_allow_quality_override: bool = False,
    audio_vendor: AudioVendor | None = None,
    audio_streams: Sequence[int] | None = None,
    trim_bumper: bool | Literal["auto"] = False,
    max_duration_seconds: float | None = None,
    max_frame_pixels: int | None = None,
    require_gpu: bool = False,
    low_memory: bool = False,
    progress_callback: Callable[[str, float], None] | None = None,
    source_vendor: str | None = None,
    allow_unknown_source: bool = False,
    _invisible_runtime: VideoVaeRuntime | VideoWanRuntime | None = None,
    _detected_metadata: dict[str, str] | None = None,
    _runtime_getter: Callable[[Literal["vae", "wan"]], VideoVaeRuntime | VideoWanRuntime] | None = None,
) -> VideoAllResult:
    """Run visible, metadata, and optional video-pixel and audio-watermark processing.

    The default path removes a stable visible provider mark when present and
    always strips verified AI metadata. It writes a same-container passthrough
    when neither signal is present, giving product callers one predictable
    output contract. ``include_invisible=True`` additionally runs lossy VAE
    regeneration with the oracle-certified default SynthID profile (with
    motion-compensated temporal stabilization enabled by default, plus automatic
    44.1 kHz DAC SynthID audio scrubbing) or the selected Seedance / Wan 2.1
    profile. ``include_audio_invisible=True``
    additionally inspects all audio streams with compatible public decoders and
    cleans any watermarked tracks while preserving clean audio tracks unchanged.
    """
    import shutil

    from remove_ai_watermarks.metadata import get_ai_metadata
    from remove_ai_watermarks.video_encoding import atomic_video_output

    _validate_video_profile(
        invisible_profile,
        invisible_quality,
        enabled=include_invisible,
        noise_std=noise_std,
        long_side=long_side,
        fps=fps,
        batch_size=batch_size,
        seed=seed,
        model=model,
        temporal_stabilize=temporal_stabilize,
    )
    if max_duration_seconds is not None and max_duration_seconds <= 0.0:
        raise ValueError("max_duration_seconds must be positive")
    if max_frame_pixels is not None and max_frame_pixels <= 0:
        raise ValueError("max_frame_pixels must be positive")
    if progress_callback is not None:
        progress_callback("preflight", 0.05)
    source_path = _video_source(source)
    output_path = _video_output(source_path, output, operation="complete cleaning")
    if max_frame_pixels is not None or max_duration_seconds is not None:
        from remove_ai_watermarks.video_encoding import probe_video_timestamps
        from remove_ai_watermarks.video_invisible import probe_video_geometry

        w_probe, h_probe, fps_probe = probe_video_geometry(source_path)
        if max_frame_pixels is not None and w_probe * h_probe > max_frame_pixels:
            area = w_probe * h_probe
            raise ValueError(
                f"Video frame area {w_probe}x{h_probe} ({area} px) exceeds max_frame_pixels={max_frame_pixels}"
            )
        if max_duration_seconds is not None:
            ts_probe = probe_video_timestamps(source_path)
            est_dur = (
                (ts_probe[-1] - ts_probe[0]) + (1.0 / max(fps_probe, 1e-6))
                if len(ts_probe) >= 2
                else (len(ts_probe) / max(fps_probe, 1e-6))
            )
            if est_dur > max_duration_seconds:
                raise ValueError(
                    f"Video duration {est_dur:.2f}s exceeds max_duration_seconds={max_duration_seconds:.2f}s"
                )
    explicit_invisible = include_invisible is True
    auto_invisible = include_invisible == "auto"
    named_source = invisible_profile != "auto" or video_vendor_is_known(source_vendor) or allow_unknown_source
    if explicit_invisible and source_path.suffix.lower() not in _REGENERATED_VIDEO_EXTENSIONS:
        raise ValueError(f"Video invisible regeneration requires one of: {_EXPECTED_REGENERATED_VIDEO_EXTENSIONS}")
    from remove_ai_watermarks import audio as _audio_mod
    from remove_ai_watermarks._internal.constants import VIDEO_ENCODERS
    from remove_ai_watermarks.audio import (
        audio_io as _audio_io_mod,
    )
    from remove_ai_watermarks.audio import (
        audio_spectral as _audio_spectral_mod,
    )
    from remove_ai_watermarks.audio import (
        normalize_audio_vendor,
    )

    if encoder not in VIDEO_ENCODERS:
        raise ValueError("encoder must be software, auto, videotoolbox, or nvenc")
    resolved_audio_invisible = _resolve_audio_invisible_option(
        include_audio_invisible,
        include_invisible=include_invisible,
    )

    preflight_befores: tuple[AudioProvenanceReport, ...] = ()
    explicit_audio_vendor = normalize_audio_vendor(audio_vendor)
    inferred_audio_invisible = include_audio_invisible is None and explicit_audio_vendor is None
    auto_audio_invisible = resolved_audio_invisible == "auto" and explicit_audio_vendor is None
    eff_audio_vocoder_device: AudioDevice = (
        "cpu" if (device == "cpu" and audio_vocoder_device == "auto") else audio_vocoder_device
    )
    want_audio_stage = include_audio_invisible is not False and (
        bool(resolved_audio_invisible) or explicit_audio_vendor is not None
    )
    if want_audio_stage:
        _audio_mod.validate_audio_arguments(
            method=audio_method,
            scheme=audio_scheme,
            verify=audio_verify is not False,
            force=audio_force,
            bandwidth_kbps=audio_bandwidth_kbps,
            vocoder_device=eff_audio_vocoder_device,
            allow_unverified=audio_allow_unverified or explicit_audio_vendor is not None,
            vendor=audio_vendor,
        )
    audio_stack_missing_in_auto = False
    if auto_audio_invisible and (not _audio_io_mod.is_available() or not _audio_spectral_mod.is_available()):
        audio_stack_missing_in_auto = True
        eff_include_audio_invisible = False
    else:
        eff_include_audio_invisible = want_audio_stage
    pre_metadata: dict[str, str] | None = _detected_metadata
    src_streams: list[dict[str, Any]] | None = None
    audio_route_kwargs: dict[str, Any] = {
        "audio_vendor": audio_vendor,
        "selected_ordinals": audio_streams,
        "auto": auto_audio_invisible,
        "verify": audio_verify,
        "method": audio_method,
        "scheme": audio_scheme,
        "force": audio_force,
        "allow_unverified": audio_allow_unverified,
    }
    if eff_include_audio_invisible:
        if source_path.suffix.lower() not in _REGENERATED_VIDEO_EXTENSIONS:
            raise ValueError(
                f"Video audio watermark processing requires one of: {_EXPECTED_REGENERATED_VIDEO_EXTENSIONS}"
            )
        from remove_ai_watermarks import video_audio as _video_audio_mod

        if pre_metadata is None:
            pre_metadata = get_ai_metadata(source_path)
        try:
            src_streams = _video_audio_mod.stream_inventory(source_path)
        except _video_audio_mod.VideoStreamProbeError:
            if not auto_audio_invisible:
                raise
        audio_track_count = sum(s.get("codec_type") == "audio" for s in src_streams or ())
        if src_streams is not None and audio_track_count:
            _video_audio_mod.resolve_selected_ordinals(audio_streams, audio_track_count)
            runs_explicit_synthid = _normalize_video_profile(invisible_profile) in _SYNTHID_VIDEO_PROFILES and (
                explicit_invisible or (auto_invisible and video_has_invisible_provenance(pre_metadata))
            )
            early_route = _resolve_audio_route(
                _has_google_synthid_audio(
                    pre_metadata,
                    synthid_profile_applied=runs_explicit_synthid,
                    explicit_profile=runs_explicit_synthid,
                ),
                pre_metadata,
                src_streams,
                **audio_route_kwargs,
            )
            # The unverified Google route has nothing for the public decoders to check up front;
            # the route itself already proved the method, DAC support and stream ordinals.
            if not (early_route.inferred_google and not early_route.verify) and (
                not inferred_audio_invisible
                or early_route.inferred_google
                or _audio_mod.audio_metadata_vendor(pre_metadata) in _audio_mod.CERTIFIED_AUTO_AUDIO_VENDORS
            ):
                preflight_kwargs: dict[str, Any] = {
                    "force": audio_force,
                    "method": audio_method,
                    "bandwidth_kbps": audio_bandwidth_kbps,
                    "scheme": audio_scheme,
                    "vocoder_device": eff_audio_vocoder_device,
                    "allow_positive": audio_allow_positive,
                    "allow_quality_override": audio_allow_quality_override,
                    "streams": audio_streams,
                    "_metadata_markers": pre_metadata,
                    "_container_streams": src_streams,
                    **early_route.call_kwargs(),
                }
                preflight_befores = _video_audio_mod.preflight_video_audio_workload(source_path, **preflight_kwargs)
    _require_video_runtime()
    detected_metadata = pre_metadata if pre_metadata is not None else get_ai_metadata(source_path)
    # With no model named by the caller or the metadata, only a visible mark can still name it.
    needs_visible_source = explicit_invisible and not named_source and not video_source_is_known(detected_metadata)
    audio_status: VideoAudioStatus | None = None
    audio_processed_streams: tuple[int, ...] = ()
    audio_verification_scope: tuple[str, ...] = ()
    audio_quality_passed: bool | None = None

    with (
        atomic_video_output(output_path) as staged_final,
        TemporaryDirectory(prefix=f".{source_path.stem}-video-all-", dir=output_path.parent) as temp_dir,
    ):
        stage_target = (
            Path(temp_dir) / f"visual-final{source_path.suffix}" if eff_include_audio_invisible else staged_final
        )
        resolved_invisible_profile: VideoInvisibleProfile | None = None
        invisible_applied = False
        can_fuse = (
            explicit_invisible
            and not needs_visible_source
            and not trim_bumper
            and remove_video_visible is _ORIG_REMOVE_VIDEO_VISIBLE
            and remove_video_invisible is _ORIG_REMOVE_VIDEO_INVISIBLE
        )
        if can_fuse:
            from remove_ai_watermarks.video_encoding import HIGH_BIT_DEPTH_PIXEL_FORMATS, probe_video_encode_profile
            from remove_ai_watermarks.video_visible import encode_clean_video, iter_clean_video_frames
            from remove_ai_watermarks.watermark_registry import resolve_backend

            candidate_marks, explicit_multi = _parse_mark_selector(mark)
            resolve_backend(backend)  # type: ignore[arg-type]
            active_marks = _non_contradicted_marks(candidate_marks, detected_metadata)
            scans, base_scan = _scan_or_probe_video_marks(source_path, active_marks, markers=detected_metadata)
            total_frames = len(base_scan.detections)
            selected_all = _select_stable_visible_marks(
                scans, detected_metadata, candidate_marks, explicit_multi=explicit_multi
            )
            vis_mark = selected_all[0][0] if selected_all else None
            resolved_invisible_profile = _resolve_video_invisible_profile(
                invisible_profile,
                source_path,
                device=device,
                quality=invisible_quality,
                noise_std=noise_std,
                long_side=long_side,
                fps=fps,
                batch_size=batch_size,
                seed=seed,
                model=model,
                temporal_stabilize=temporal_stabilize,
                detected_metadata=detected_metadata,
                visible_mark=vis_mark,
                source_vendor=source_vendor,
                runtime=_invisible_runtime,
                explicit_vendor=explicit_audio_vendor,
            )
            if require_gpu and resolved_invisible_profile == "synthid":
                raise RuntimeError(
                    "require_gpu=True refuses 2D VAE fallback; run on a CUDA/MPS GPU or disable require_gpu"
                )
            if progress_callback is not None:
                progress_callback("invisible", 0.5)
            active_runtime = _invisible_runtime
            if active_runtime is None and _runtime_getter is not None:
                active_runtime = _runtime_getter("wan" if resolved_invisible_profile in WAN_PROFILES else "vae")
            inv_fast_kwargs: dict[str, Any] = {"_compute_metrics": False, "include_audio_invisible": False}
            if encoder != "software":
                inv_fast_kwargs["encoder"] = encoder
            if _uses_auto_meta_guide(
                invisible_profile, resolved_invisible_profile, detected_metadata, vis_mark, source_vendor
            ):
                inv_fast_kwargs["_meta_guide"] = True
            if not selected_all:
                invisible_result = remove_video_invisible(
                    source_path,
                    stage_target,
                    profile=resolved_invisible_profile,
                    quality=invisible_quality,
                    noise_std=noise_std,
                    long_side=long_side,
                    fps=fps,
                    batch_size=batch_size,
                    seed=seed,
                    model=model,
                    device=device,
                    temporal_stabilize=temporal_stabilize,
                    _runtime=active_runtime,
                    **inv_fast_kwargs,
                )
                remaining_metadata = invisible_result.remaining_metadata
                visible_result = VideoVisibleResult(
                    source=source_path,
                    output=None,
                    mark=mark,
                    total_frames=total_frames,
                    detected_frames=0,
                    removed_frames=0,
                    remaining_metadata={},
                    marks=(),
                    trimmed_bumper_frames=0,
                )
            else:
                (
                    selected_marks_tuple,
                    primary_mark,
                    scan,
                    merged_regions,
                    detected_frames,
                    padding_fraction,
                    mask_style,
                    slot_pads,
                    slot_styles,
                ) = _merge_selected_visible_marks(selected_all, total_frames)

                src_prof = probe_video_encode_profile(source_path)
                high_depth = src_prof.pixel_format in HIGH_BIT_DEPTH_PIXEL_FORMATS
                if resolved_invisible_profile == "seedance":
                    lossless_vis = Path(temp_dir) / f"visible-lossless{source_path.suffix}"
                    rem_cnt = encode_clean_video(
                        source_path,
                        lossless_vis,
                        scan,
                        merged_regions,
                        backend=backend,  # type: ignore[arg-type]
                        strip_metadata=True,
                        padding_fraction=padding_fraction,
                        mask_style=mask_style,
                        slot_padding_fractions=slot_pads,
                        slot_mask_styles=slot_styles,
                        temporal_consistency=temporal_consistency,
                        crf=0,
                    )
                    invisible_result = remove_video_invisible(
                        lossless_vis,
                        stage_target,
                        profile=resolved_invisible_profile,
                        quality=invisible_quality,
                        noise_std=noise_std,
                        long_side=long_side,
                        fps=fps,
                        batch_size=batch_size,
                        seed=seed,
                        model=model,
                        device=device,
                        temporal_stabilize=temporal_stabilize,
                        _runtime=active_runtime,
                        **inv_fast_kwargs,
                    )
                else:
                    rem_cnt = 0

                    def _fused_clean_stream() -> Iterator[Any]:
                        nonlocal rem_cnt
                        for frm, was_rem in iter_clean_video_frames(
                            source_path,
                            scan,
                            merged_regions,
                            backend=backend,  # type: ignore[arg-type]
                            padding_fraction=padding_fraction,
                            mask_style=mask_style,
                            slot_padding_fractions=slot_pads,
                            slot_mask_styles=slot_styles,
                            temporal_consistency=temporal_consistency,
                            high_depth=high_depth,
                        ):
                            if was_rem:
                                rem_cnt += 1
                            yield frm

                    invisible_result = remove_video_invisible(
                        source_path,
                        stage_target,
                        profile=resolved_invisible_profile,
                        quality=invisible_quality,
                        noise_std=noise_std,
                        long_side=long_side,
                        fps=fps,
                        batch_size=batch_size,
                        seed=seed,
                        model=model,
                        device=device,
                        temporal_stabilize=temporal_stabilize,
                        _runtime=active_runtime,
                        _frame_stream=_fused_clean_stream(),
                        **inv_fast_kwargs,
                    )
                remaining_metadata = invisible_result.remaining_metadata
                visible_result = VideoVisibleResult(
                    source=source_path,
                    output=stage_target,
                    mark=primary_mark,
                    total_frames=total_frames,
                    detected_frames=detected_frames,
                    removed_frames=rem_cnt if rem_cnt else detected_frames,
                    remaining_metadata=remaining_metadata,
                    marks=selected_marks_tuple,
                    trimmed_bumper_frames=0,
                )
            invisible_applied = True
        else:
            visible_output = (
                Path(temp_dir) / f"visible{source_path.suffix}"
                if (explicit_invisible or auto_invisible)
                else stage_target
            )
            vis_kwargs: dict[str, Any] = {
                "mark": mark,
                "backend": backend,
                "strip_metadata": True,
                "temporal_consistency": temporal_consistency,
                "_metadata_markers": detected_metadata,
            }
            if trim_bumper:
                vis_kwargs["trim_bumper"] = trim_bumper
            if encoder != "software" and remove_video_visible is _ORIG_REMOVE_VIDEO_VISIBLE:
                vis_kwargs["encoder"] = encoder
            visible_result = remove_video_visible(source_path, visible_output, **vis_kwargs)
            current_source = visible_result.output or source_path
            detected_vis_mark = visible_result.mark if visible_result.output is not None else None
            run_invisible_now = explicit_invisible and (
                not needs_visible_source or video_source_is_known(detected_metadata, detected_vis_mark)
            )
            if explicit_invisible and not run_invisible_now:
                log.warning("%s", UnknownVideoSourceError(source_path))
            if (
                auto_invisible
                and video_has_invisible_provenance(
                    detected_metadata,
                    detected_vis_mark,
                    explicit_vendor=explicit_audio_vendor,
                )
                and current_source.suffix.lower() in _REGENERATED_VIDEO_EXTENSIONS
            ):
                from remove_ai_watermarks import video_invisible as _video_inv_mod

                if _video_inv_mod.is_available():
                    run_invisible_now = True
                else:
                    log.warning(
                        "AI video provenance detected on %s; skipping invisible regeneration "
                        "(install remove-ai-watermarks[video,diffusion])",
                        source_path.name,
                    )

            if run_invisible_now:
                resolved_invisible_profile = _resolve_video_invisible_profile(
                    invisible_profile,
                    current_source,
                    device=device,
                    quality=invisible_quality,
                    noise_std=noise_std,
                    long_side=long_side,
                    fps=fps,
                    batch_size=batch_size,
                    seed=seed,
                    model=model,
                    temporal_stabilize=temporal_stabilize,
                    detected_metadata=detected_metadata,
                    visible_mark=detected_vis_mark,
                    source_vendor=source_vendor,
                    runtime=_invisible_runtime,
                    explicit_vendor=explicit_audio_vendor,
                )
                if require_gpu and resolved_invisible_profile == "synthid":
                    raise RuntimeError(
                        "require_gpu=True refuses 2D VAE fallback; run on a CUDA/MPS GPU or disable require_gpu"
                    )
                if progress_callback is not None:
                    progress_callback("invisible", 0.55)
                active_runtime = _invisible_runtime
                if active_runtime is None and _runtime_getter is not None:
                    active_runtime = _runtime_getter("wan" if resolved_invisible_profile in WAN_PROFILES else "vae")
                extra_inv: dict[str, Any] = {}
                if remove_video_invisible is _ORIG_REMOVE_VIDEO_INVISIBLE:
                    extra_inv["_compute_metrics"] = False
                    extra_inv["include_audio_invisible"] = False
                    if encoder != "software":
                        extra_inv["encoder"] = encoder
                if _uses_auto_meta_guide(
                    invisible_profile, resolved_invisible_profile, detected_metadata, detected_vis_mark, source_vendor
                ):
                    extra_inv["_meta_guide"] = True
                invisible_result = remove_video_invisible(
                    current_source,
                    stage_target,
                    profile=resolved_invisible_profile,
                    quality=invisible_quality,
                    noise_std=noise_std,
                    long_side=long_side,
                    fps=fps,
                    batch_size=batch_size,
                    seed=seed,
                    model=model,
                    device=device,
                    temporal_stabilize=temporal_stabilize,
                    _runtime=active_runtime,
                    **extra_inv,
                )
                remaining_metadata = invisible_result.remaining_metadata
                invisible_applied = True
            elif visible_result.output is None and not detected_metadata:
                shutil.copyfile(source_path, stage_target)
                remaining_metadata = {}
            elif visible_result.output is None:
                metadata_result = remove_video_metadata(
                    source_path,
                    stage_target,
                    _detected_metadata=detected_metadata,
                )
                remaining_metadata = metadata_result.remaining
                if remaining_metadata:
                    # Nothing was staged, so the pipeline has no file to carry on with.
                    raise _surviving_metadata_error(remaining_metadata)
            else:
                if visible_result.output != stage_target:
                    shutil.move(str(visible_result.output), str(stage_target))
                remaining_metadata = visible_result.remaining_metadata

        if audio_stack_missing_in_auto:
            from remove_ai_watermarks import video_audio

            try:
                has_audio_auto = any(s.get("codec_type") == "audio" for s in video_audio.stream_inventory(stage_target))
                audio_status = VideoAudioStatus(
                    stream_action="copied_if_present" if has_audio_auto else "absent",
                    watermark_status="unverified",
                )
            except video_audio.VideoStreamProbeError:
                audio_status = None
        elif eff_include_audio_invisible:
            if invisible_applied and _invisible_runtime is None and _runtime_getter is None:
                active_runtime = None
                if low_memory:
                    release_video_models()
            if progress_callback is not None:
                progress_callback("audio", 0.8)
            from remove_ai_watermarks import video_audio
            from remove_ai_watermarks.audio import (
                accepts_kwarg,
                has_certified_auto_audio_target,
            )

            streams: list[dict[str, Any]] | None
            try:
                streams = video_audio.stream_inventory(stage_target)
            except video_audio.VideoStreamProbeError:
                if not auto_audio_invisible:
                    raise
                streams = None
            has_audio = streams is not None and any(s.get("codec_type") == "audio" for s in streams)
            published_by_audio = False
            wm_state: Literal["unverified", "not_detected", "detected"] = "unverified"
            audio_route = _AudioRoute(audio_vendor, True, audio_allow_unverified)
            if streams is not None and has_audio:
                reusable_befores = _reuse_preflight_audio_reports(
                    source_path,
                    stage_target,
                    preflight_befores,
                    streams,
                )
                vis_marks = tuple(
                    dict.fromkeys(
                        mark
                        for mark in (visible_result.mark, *getattr(visible_result, "marks", ()))
                        if visible_result.output is not None
                    )
                )
                audio_route = _resolve_audio_route(
                    _has_google_synthid_audio(
                        detected_metadata,
                        vis_marks,
                        synthid_profile_applied=invisible_applied
                        and resolved_invisible_profile in _SYNTHID_VIDEO_PROFILES,
                        explicit_profile=invisible_profile != "auto",
                    ),
                    detected_metadata,
                    src_streams if src_streams is not None else streams,
                    **audio_route_kwargs,
                )
                skip_inferred_non_synthid = (
                    inferred_audio_invisible
                    and audio_route.vendor is None
                    and not has_certified_auto_audio_target(detected_metadata)
                )
                if not skip_inferred_non_synthid:
                    audio_call_kwargs: dict[str, Any] = {
                        "force": audio_force,
                        "method": audio_method,
                        "bandwidth_kbps": audio_bandwidth_kbps,
                        "scheme": audio_scheme,
                        "vocoder_device": eff_audio_vocoder_device,
                        "allow_positive": audio_allow_positive,
                        "allow_quality_override": audio_allow_quality_override,
                        "streams": audio_streams,
                        **audio_route.call_kwargs(),
                        "_befores": reusable_befores,
                        "_metadata_markers": detected_metadata,
                    }
                    if accepts_kwarg(video_audio.remove_video_audio_all_streams, "_container_streams"):
                        audio_call_kwargs["_container_streams"] = streams
                    audio_res = video_audio.remove_video_audio_all_streams(
                        stage_target,
                        staged_final,
                        **audio_call_kwargs,
                    )
                    (
                        audio_verification_scope,
                        audio_quality_passed,
                        wm_state,
                        published_by_audio,
                        audio_processed_streams,
                    ) = _summarize_audio_multi_stream(audio_res)
                    if published_by_audio:
                        remaining_metadata = get_ai_metadata(staged_final)
                        audio_status = audio_route.status("processed", wm_state)
            if not published_by_audio:
                shutil.move(str(stage_target), str(staged_final))
                if streams is not None:
                    audio_status = audio_route.status("copied_if_present" if has_audio else "absent", wm_state)

        if remaining_metadata:
            raise _surviving_metadata_error(remaining_metadata)
    if low_memory:
        release_models()

    if progress_callback is not None:
        progress_callback("complete", 1.0)
    return VideoAllResult(
        source=source_path,
        output=output_path,
        visible_mark=visible_result.mark if visible_result.output is not None else None,
        total_frames=visible_result.total_frames,
        visible_detected_frames=visible_result.detected_frames,
        visible_removed_frames=visible_result.removed_frames,
        detected_metadata=detected_metadata,
        remaining_metadata=remaining_metadata,
        invisible_removed=invisible_applied,
        invisible_profile=resolved_invisible_profile,
        audio_status=audio_status,
        audio_processed_streams=audio_processed_streams,
        audio_verification_scope=audio_verification_scope,
        audio_quality_passed=audio_quality_passed,
        visible_marks=getattr(visible_result, "marks", ()) if visible_result.output is not None else (),
        trimmed_bumper_frames=getattr(visible_result, "trimmed_bumper_frames", 0),
    )


def remove_video_batch(
    directory: str | Path,
    output_directory: str | Path | None = None,
    *,
    mode: Literal["all", "visible", "metadata"] = "all",
    mark: str = "auto",
    backend: str = "cv2",
    temporal_consistency: bool = True,
    include_invisible: bool | Literal["auto"] = False,
    invisible_profile: VideoInvisibleProfile = "auto",
    invisible_quality: Literal["delivery", "master"] = "delivery",
    noise_std: float = DEFAULT_VIDEO_SYNTHID_NOISE_STD,
    long_side: int = DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
    fps: float | None = DEFAULT_VIDEO_SYNTHID_FPS,
    batch_size: int = 4,
    seed: int = 0,
    model: str = DEFAULT_VIDEO_SYNTHID_VAE,
    device: str = "auto",
    temporal_stabilize: bool = True,
    encoder: str = "software",
    include_audio_invisible: bool | Literal["auto"] | None = None,
    audio_scheme: AudioScheme = "auto",
    audio_method: AudioMethod = "auto",
    audio_bandwidth_kbps: float = 24.0,
    audio_vocoder_device: AudioDevice = "auto",
    audio_force: bool = False,
    audio_verify: bool | None = None,
    audio_allow_unverified: bool = False,
    audio_allow_positive: bool = False,
    audio_allow_quality_override: bool = False,
    audio_vendor: AudioVendor | None = None,
    audio_streams: Sequence[int] | None = None,
    trim_bumper: bool | Literal["auto"] = False,
    low_memory: bool = False,
    source_vendor: str | None = None,
    allow_unknown_source: bool = False,
) -> VideoBatchResult:
    """Process every supported video in one directory.

    Files are processed sequentially so model and ffmpeg resource use stays
    bounded. Per-file failures are returned in ``items`` and do not discard
    successful outputs. Visible-only no-op files are copied byte-for-byte so the
    output directory remains complete.
    """
    import shutil

    from remove_ai_watermarks.video_encoding import atomic_video_output

    _validate_video_profile(
        invisible_profile,
        invisible_quality,
        enabled=include_invisible,
        noise_std=noise_std,
        long_side=long_side,
        fps=fps,
        batch_size=batch_size,
        seed=seed,
        model=model,
        temporal_stabilize=temporal_stabilize,
    )
    directory_path = Path(directory)
    if not directory_path.exists():
        raise FileNotFoundError(f"Video directory does not exist: {directory_path}")
    if not directory_path.is_dir():
        raise ValueError(f"Video batch source must be a directory: {directory_path}")
    if mode not in {"all", "visible", "metadata"}:
        raise ValueError("Unsupported video batch mode; expected all, visible, or metadata")
    if mark not in {"auto", *VIDEO_VISIBLE_MARKS}:
        raise ValueError(f"Unsupported visible video mark; expected {_EXPECTED_VIDEO_MARKS}")
    if backend not in {"auto", "cv2", "migan", "lama"}:
        raise ValueError("Unsupported fill backend; expected auto, cv2, migan, or lama")
    from remove_ai_watermarks._internal.constants import VIDEO_ENCODERS
    from remove_ai_watermarks.audio import normalize_audio_vendor

    if encoder not in VIDEO_ENCODERS:
        raise ValueError("encoder must be software, auto, videotoolbox, or nvenc")
    resolved_batch_audio_invisible = _resolve_audio_invisible_option(
        include_audio_invisible,
        include_invisible=include_invisible,
    )
    explicit_batch_vendor = normalize_audio_vendor(audio_vendor)
    eff_batch_audio_invisible = include_audio_invisible is not False and (
        bool(resolved_batch_audio_invisible) or explicit_batch_vendor is not None
    )
    if include_invisible and mode != "all":
        raise ValueError("The invisible video stage is available only in all mode")
    if eff_batch_audio_invisible and mode != "all":
        raise ValueError("The audio watermark stage is available only in all mode")
    if eff_batch_audio_invisible:
        from remove_ai_watermarks import audio as _audio_mod

        _audio_mod.validate_audio_arguments(
            method=audio_method,
            scheme=audio_scheme,
            verify=audio_verify is not False,
            force=audio_force,
            bandwidth_kbps=audio_bandwidth_kbps,
            vocoder_device=audio_vocoder_device,
            allow_unverified=audio_allow_unverified or explicit_batch_vendor is not None,
            vendor=audio_vendor,
        )
    if mode != "metadata":
        _require_video_runtime()

    output_path = (
        Path(output_directory)
        if output_directory is not None
        else directory_path.parent / f"{directory_path.name}_clean"
    )
    if output_path.resolve() == directory_path.resolve():
        raise ValueError("Video batch output directory must differ from the source directory")
    sources = tuple(
        path
        for path in sorted(directory_path.iterdir(), key=lambda candidate: candidate.name.lower())
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if sources:
        output_path.mkdir(parents=True, exist_ok=True)
    items: list[VideoBatchItem] = []
    runtimes: dict[Literal["vae", "wan"], VideoVaeRuntime | VideoWanRuntime] = {}
    runtime_errors: dict[Literal["vae", "wan"], str] = {}

    def _get_batch_runtime(kind: Literal["vae", "wan"]) -> VideoVaeRuntime | VideoWanRuntime:
        if kind in runtimes:
            return runtimes[kind]
        if kind in runtime_errors:
            raise RuntimeError(runtime_errors[kind])
        try:
            if kind == "wan":
                from remove_ai_watermarks.video_wan import load_video_wan_runtime

                loaded: VideoVaeRuntime | VideoWanRuntime = load_video_wan_runtime(device=device)
            else:
                from remove_ai_watermarks.video_invisible import load_video_vae_runtime

                loaded = load_video_vae_runtime(model=model, device=device)
        except Exception as exc:
            runtime_errors[kind] = str(exc)
            raise
        runtimes[kind] = loaded
        return loaded

    for source_path in sources:
        item_output = output_path / source_path.name
        try:
            if mode == "all":
                selected_runtime: VideoVaeRuntime | VideoWanRuntime | None = None
                lazy_getter: Callable[[Literal["vae", "wan"]], VideoVaeRuntime | VideoWanRuntime] | None = None
                if include_invisible and not low_memory:
                    _video_source(source_path)
                    if invisible_profile == "auto" or include_invisible == "auto":
                        if source_path.suffix.lower() in _REGENERATED_VIDEO_EXTENSIONS:
                            lazy_getter = _get_batch_runtime
                    else:
                        norm_prof = _normalize_video_profile(invisible_profile)
                        needs_wan = norm_prof in WAN_PROFILES
                        if source_path.suffix.lower() in _REGENERATED_VIDEO_EXTENSIONS:
                            selected_runtime = _get_batch_runtime("wan" if needs_wan else "vae")
                all_result = remove_video_all(
                    source_path,
                    item_output,
                    mark=mark,
                    backend=backend,
                    temporal_consistency=temporal_consistency,
                    include_invisible=include_invisible,
                    invisible_profile=invisible_profile,
                    invisible_quality=invisible_quality,
                    noise_std=noise_std,
                    long_side=long_side,
                    fps=fps,
                    batch_size=batch_size,
                    seed=seed,
                    model=model,
                    device=device,
                    temporal_stabilize=temporal_stabilize,
                    encoder=encoder,
                    include_audio_invisible=include_audio_invisible,
                    audio_scheme=audio_scheme,
                    audio_method=audio_method,
                    audio_bandwidth_kbps=audio_bandwidth_kbps,
                    audio_vocoder_device=audio_vocoder_device,
                    audio_force=audio_force,
                    audio_verify=audio_verify,
                    audio_allow_unverified=audio_allow_unverified,
                    audio_allow_positive=audio_allow_positive,
                    audio_allow_quality_override=audio_allow_quality_override,
                    audio_vendor=audio_vendor,
                    audio_streams=audio_streams,
                    trim_bumper=trim_bumper,
                    low_memory=low_memory,
                    source_vendor=source_vendor,
                    allow_unknown_source=allow_unknown_source,
                    _invisible_runtime=selected_runtime,
                    _runtime_getter=lazy_getter,
                )
                if all_result.remaining_metadata:
                    raise RuntimeError(
                        f"{len(all_result.remaining_metadata)} AI metadata marker(s) survived the complete pipeline"
                    )
                items.append(
                    VideoBatchItem(
                        source=source_path,
                        output=all_result.output,
                        mode=mode,
                        changed=bool(
                            all_result.visible_mark
                            or all_result.detected_metadata
                            or all_result.invisible_removed
                            or all_result.audio.stream_action == "processed"
                        ),
                        visible_mark=all_result.visible_mark,
                        invisible_removed=all_result.invisible_removed,
                        audio_status=all_result.audio_status,
                        audio_verification_scope=all_result.audio_verification_scope,
                        audio_quality_passed=all_result.audio_quality_passed,
                        visible_marks=all_result.visible_marks,
                    )
                )
            elif mode == "visible":
                visible_result = remove_video_visible(
                    source_path,
                    item_output,
                    mark=mark,
                    backend=backend,
                    strip_metadata=False,
                    temporal_consistency=temporal_consistency,
                    encoder=encoder,
                )
                if visible_result.output is None:
                    with atomic_video_output(item_output) as temporary_output:
                        shutil.copyfile(source_path, temporary_output)
                items.append(
                    VideoBatchItem(
                        source=source_path,
                        output=item_output,
                        mode=mode,
                        changed=visible_result.output is not None,
                        visible_mark=visible_result.mark if visible_result.output is not None else None,
                        invisible_removed=False,
                        visible_marks=getattr(visible_result, "marks", ()) if visible_result.output is not None else (),
                    )
                )
            else:
                metadata_result = remove_video_metadata(source_path, item_output)
                if metadata_result.remaining:
                    raise RuntimeError(
                        f"{len(metadata_result.remaining)} AI metadata marker(s) survived metadata removal"
                    )
                items.append(
                    VideoBatchItem(
                        source=source_path,
                        output=metadata_result.output,
                        mode=mode,
                        changed=bool(metadata_result.detected),
                        visible_mark=None,
                        invisible_removed=False,
                    )
                )
        except Exception as exc:
            items.append(
                VideoBatchItem(
                    source=source_path,
                    output=None,
                    mode=mode,
                    changed=False,
                    visible_mark=None,
                    invisible_removed=False,
                    error=str(exc),
                )
            )

    if runtimes:
        from remove_ai_watermarks._internal.utils import empty_accelerator_cache

        runtimes.clear()
        empty_accelerator_cache()
    if low_memory and (mode != "all" or any(item.error is not None for item in items)):
        release_models()
    return VideoBatchResult(
        directory=directory_path,
        output_directory=output_path,
        items=tuple(items),
    )


def _summarize_audio_multi_stream(
    audio_res: Any,
) -> tuple[tuple[str, ...], bool | None, Literal["unverified", "not_detected", "detected"], bool, tuple[int, ...]]:
    """Summarize multi-stream audio verification scope, quality, and publication state."""
    seen_schemes: set[str] = set()
    for s in audio_res.streams:
        for det in getattr(s.before, "detections", ()):
            seen_schemes.add(det.scheme)
        after_obj = getattr(s, "after", None)
        if after_obj is not None:
            for det in getattr(after_obj, "detections", ()):
                seen_schemes.add(det.scheme)
    scope = tuple(sorted(seen_schemes))
    quality_passed = getattr(audio_res, "quality_passed", None)
    if audio_res.skipped or audio_res.output is None:
        all_neg = bool(audio_res.streams) and all(
            s.before.watermark_status == "not_detected" for s in audio_res.streams
        )
        wm_state: Literal["unverified", "not_detected", "detected"] = "not_detected" if all_neg else "unverified"
        return scope, quality_passed, wm_state, False, ()
    unprocessed_detected = any(
        getattr(s, "skipped", False) and s.before.watermark_status == "detected" for s in audio_res.streams
    )
    unprocessed_unverified = any(
        getattr(s, "skipped", False) and s.before.watermark_status != "not_detected" for s in audio_res.streams
    )
    if audio_res.verified_removed is False or unprocessed_detected:
        wm_state = "detected"
    elif audio_res.verified_removed is True and not unprocessed_unverified:
        wm_state = "not_detected"
    else:
        wm_state = "unverified"
    return scope, quality_passed, wm_state, True, tuple(audio_res.processed_ordinals)


def remove_video_invisible(
    source: str | Path,
    output: str | Path | None = None,
    *,
    profile: VideoInvisibleProfile = "auto",
    quality: Literal["delivery", "master"] = "delivery",
    noise_std: float = DEFAULT_VIDEO_SYNTHID_NOISE_STD,
    long_side: int = DEFAULT_VIDEO_SYNTHID_LONG_SIDE,
    fps: float | None = DEFAULT_VIDEO_SYNTHID_FPS,
    batch_size: int = 4,
    seed: int = 0,
    model: str = DEFAULT_VIDEO_SYNTHID_VAE,
    device: str = "auto",
    temporal_stabilize: bool = True,
    encoder: str = "software",
    include_audio_invisible: bool | Literal["auto"] = "auto",
    audio_vendor: AudioVendor | None = None,
    audio_streams: Sequence[int] | None = None,
    low_memory: bool = False,
    source_vendor: str | None = None,
    allow_unknown_source: bool = False,
    _runtime: VideoVaeRuntime | VideoWanRuntime | None = None,
    _frame_stream: Iterable[Any] | None = None,
    _compute_metrics: bool = True,
    _meta_guide: bool = False,
) -> VideoInvisibleResult:
    """Regenerate video pixels through SynthID, Seedance, or CUDA Wan 2.1 profiles.

    ``profile="auto"`` needs a named model: metadata, a visible mark, ``source_vendor``, or
    ``allow_unknown_source``. Otherwise it raises :class:`UnknownVideoSourceError`.

    The function also strips source metadata during the transcode and, by default
    (``include_audio_invisible="auto"``), cleans Google SynthID or compatible
    watermarked audio tracks on the output when the audio stack is installed.
    """
    import shutil

    from remove_ai_watermarks.audio import (
        accepts_kwarg,
        has_certified_auto_audio_target,
        normalize_audio_vendor,
    )
    from remove_ai_watermarks.audio import (
        audio_io as _audio_io_mod,
    )
    from remove_ai_watermarks.audio import (
        audio_spectral as _audio_spectral_mod,
    )
    from remove_ai_watermarks.metadata import get_ai_metadata
    from remove_ai_watermarks.video_encoding import atomic_video_output

    _validate_video_profile(
        profile,
        quality,
        noise_std=noise_std,
        long_side=long_side,
        fps=fps,
        batch_size=batch_size,
        seed=seed,
        model=model,
        temporal_stabilize=temporal_stabilize,
    )
    if include_audio_invisible not in {False, True, "auto"}:
        raise ValueError("include_audio_invisible must be True, False, or 'auto'")
    source_path = _video_source(source)
    clean_output = Path(output) if output is not None else source_path.with_stem(source_path.stem + "_clean")
    requested_profile = profile
    is_legacy_experimental = requested_profile.endswith("-experimental")
    cached_pre_meta: dict[str, str] | None = None

    def _source_metadata() -> dict[str, str]:
        nonlocal cached_pre_meta
        if cached_pre_meta is None:
            cached_pre_meta = get_ai_metadata(source_path)
        return cached_pre_meta

    found_visible_mark: str | None = None
    if profile == "auto":
        visible_mark: str | None = None
        if not (
            video_vendor_is_known(source_vendor) or allow_unknown_source or video_source_is_known(_source_metadata())
        ):
            visible_mark = found_visible_mark = _stable_visible_mark(source_path, _source_metadata())
            if not video_source_is_known(_source_metadata(), visible_mark):
                raise UnknownVideoSourceError(source_path)
        has_2d_overrides = _has_2d_vae_overrides(
            noise_std=noise_std,
            long_side=long_side,
            fps=fps,
            batch_size=batch_size,
            model=model,
            temporal_stabilize=temporal_stabilize,
        )
        auto_meta = (
            _source_metadata()
            if (not has_2d_overrides and source_path.suffix.lower() in _REGENERATED_VIDEO_EXTENSIONS)
            else None
        )
        profile = _resolve_video_invisible_profile(
            "auto",
            source_path,
            device=device,
            quality=quality,
            noise_std=noise_std,
            long_side=long_side,
            fps=fps,
            batch_size=batch_size,
            seed=seed,
            model=model,
            temporal_stabilize=temporal_stabilize,
            detected_metadata=auto_meta,
            visible_mark=visible_mark,
            source_vendor=source_vendor,
            runtime=_runtime,
        )
        _meta_guide = _uses_auto_meta_guide("auto", profile, auto_meta or {}, visible_mark, source_vendor)
    else:
        profile = cast("VideoInvisibleProfile", _normalize_video_profile(profile))

    def _run_visual_stage(target_output: Path, *, check_remaining_metadata: bool = True) -> VideoInvisibleResult:
        sub_extra: dict[str, Any] = {}
        if encoder != "software":
            sub_extra["encoder"] = encoder
        if not _compute_metrics:
            sub_extra["_compute_metrics"] = False
        if profile == "seedance":
            res_sd = remove_video_seedance(
                source_path,
                target_output,
                device=device,
                quality=quality,
                _runtime=cast("VideoVaeRuntime | None", _runtime),
                **sub_extra,
            )
            if is_legacy_experimental:
                from remove_ai_watermarks.video_seedance import SEEDANCE_EXPERIMENTAL_PROFILE

                return replace(res_sd, profile=SEEDANCE_EXPERIMENTAL_PROFILE, experimental=True)
            return res_sd
        if profile in WAN_PROFILES:
            res_wan = remove_video_wan(
                source_path,
                target_output,
                profile=profile,
                device=device,
                quality=quality,
                seed=seed,
                _runtime=cast("VideoWanRuntime | None", _runtime),
                _frame_stream=_frame_stream,
                **sub_extra,
            )
            return (
                replace(res_wan, profile=cast("WanExperimentalProfile", requested_profile), experimental=True)
                if is_legacy_experimental
                else res_wan
            )
        if source_path.suffix.lower() not in _REGENERATED_VIDEO_EXTENSIONS:
            supported = ", ".join(sorted(_REGENERATED_VIDEO_EXTENSIONS))
            raise ValueError(f"Video SynthID regeneration requires one of: {supported}")
        _require_video_runtime()
        from remove_ai_watermarks.video_invisible import regenerate_video_candidate

        validated_target = _video_output(
            source_path,
            target_output,
            operation="SynthID removal",
        )
        cand_extra: dict[str, Any] = {}
        if encoder != "software":
            cand_extra["encoder"] = encoder
        if not _compute_metrics:
            cand_extra["compute_metrics"] = False
        if _meta_guide and not _has_2d_vae_overrides(
            noise_std=noise_std,
            long_side=long_side,
            fps=fps,
            batch_size=batch_size,
            model=model,
            temporal_stabilize=temporal_stabilize,
        ):
            cand_extra["_adaptive_lanczos_guide"] = True
        metrics = regenerate_video_candidate(
            source_path,
            validated_target,
            noise_std=noise_std,
            long_side=long_side,
            fps=fps,
            batch_size=batch_size,
            seed=seed,
            model=model,
            device=device,
            runtime=cast("VideoVaeRuntime | None", _runtime),
            temporal_stabilize=temporal_stabilize,
            _frame_stream=_frame_stream,
            **cand_extra,
        )
        return VideoInvisibleResult(
            source=source_path,
            output=validated_target,
            noise_std=noise_std,
            metrics=metrics,
            remaining_metadata=get_ai_metadata(validated_target) if check_remaining_metadata else {},
        )

    explicit_audio_vendor = normalize_audio_vendor(audio_vendor)
    auto_inv_audio = include_audio_invisible == "auto" and explicit_audio_vendor is None
    want_inv_audio = include_audio_invisible is not False
    used_audio_models = False
    try:
        if not want_inv_audio:
            return _run_visual_stage(clean_output)
        if auto_inv_audio and (not _audio_io_mod.is_available() or not _audio_spectral_mod.is_available()):
            return _run_visual_stage(clean_output)

        from remove_ai_watermarks import video_audio as _video_audio_mod

        try:
            src_streams = _video_audio_mod.stream_inventory(source_path)
        except _video_audio_mod.VideoStreamProbeError:
            if not auto_inv_audio:
                raise
            return _run_visual_stage(clean_output)

        has_src_audio = any(s.get("codec_type") == "audio" for s in src_streams)
        if not has_src_audio:
            vis_only = _run_visual_stage(clean_output)
            return replace(
                vis_only,
                audio_status=VideoAudioStatus(stream_action="absent", watermark_status="unverified"),
            )

        final_output_path = _video_output(source_path, clean_output, operation="video invisible removal")
        pre_meta = _source_metadata()
        _video_audio_mod.resolve_selected_ordinals(
            audio_streams, sum(s.get("codec_type") == "audio" for s in src_streams)
        )
        route = _resolve_audio_route(
            _has_google_synthid_audio(
                pre_meta,
                (found_visible_mark,) if found_visible_mark is not None else (),
                synthid_profile_applied=profile in _SYNTHID_VIDEO_PROFILES,
                explicit_profile=requested_profile != "auto",
            ),
            pre_meta,
            src_streams,
            audio_vendor=audio_vendor,
            selected_ordinals=audio_streams,
            auto=auto_inv_audio,
        )
        if auto_inv_audio and route.vendor is None and not has_certified_auto_audio_target(pre_meta):
            vis_only = _run_visual_stage(clean_output)
            return (
                replace(vis_only, audio_status=route.status("copied_if_present", "unverified"))
                if route.caveats
                else vis_only
            )
        inv_vocoder_device: AudioDevice = "cpu" if device == "cpu" else "auto"
        preflight_kwargs: dict[str, Any] = {
            **route.call_kwargs(),
            "vocoder_device": inv_vocoder_device,
            "streams": audio_streams,
            "_metadata_markers": pre_meta,
        }
        if accepts_kwarg(_video_audio_mod.preflight_video_audio_workload, "_container_streams"):
            preflight_kwargs["_container_streams"] = src_streams
        preflight_befores = _video_audio_mod.preflight_video_audio_workload(
            source_path,
            **preflight_kwargs,
        )
        used_audio_models = True
        with (
            atomic_video_output(final_output_path) as staged_final,
            TemporaryDirectory(prefix=f".{source_path.stem}-video-inv-", dir=final_output_path.parent) as temp_dir,
        ):
            visual_stage = Path(temp_dir) / f"visual{source_path.suffix}"
            vis_res = _run_visual_stage(visual_stage, check_remaining_metadata=False)
            if low_memory and _runtime is None:
                release_video_models()
            dst_streams: list[dict[str, Any]] | None = None
            try:
                dst_streams = _video_audio_mod.stream_inventory(visual_stage)
            except _video_audio_mod.VideoStreamProbeError:
                dst_streams = None
            reusable_befores = (
                _reuse_preflight_audio_reports(source_path, visual_stage, preflight_befores, dst_streams)
                if dst_streams is not None
                else None
            )
            inv_audio_kwargs: dict[str, Any] = {
                **route.call_kwargs(),
                "vocoder_device": inv_vocoder_device,
                "streams": audio_streams,
                "_befores": reusable_befores,
                "_metadata_markers": pre_meta,
            }
            if dst_streams is not None and accepts_kwarg(
                _video_audio_mod.remove_video_audio_all_streams, "_container_streams"
            ):
                inv_audio_kwargs["_container_streams"] = dst_streams
            audio_res = _video_audio_mod.remove_video_audio_all_streams(
                visual_stage,
                staged_final,
                **inv_audio_kwargs,
            )
            scope, quality_passed, wm_state, published, processed_ordinals = _summarize_audio_multi_stream(audio_res)
            if published:
                audio_status = route.status("processed", wm_state)
            else:
                shutil.move(str(visual_stage), str(staged_final))
                audio_status = route.status("copied_if_present", wm_state)
            remaining_meta = get_ai_metadata(staged_final)
        return replace(
            vis_res,
            output=final_output_path,
            remaining_metadata=remaining_meta,
            audio_status=audio_status,
            audio_processed_streams=processed_ordinals,
            audio_verification_scope=scope,
            audio_quality_passed=quality_passed,
        )
    finally:
        if low_memory:
            if used_audio_models:
                release_models()
            else:
                release_video_models()


def remove_video_seedance(
    source: str | Path,
    output: str | Path | None = None,
    *,
    device: str = "auto",
    quality: Literal["delivery", "master"] = "delivery",
    encoder: str = "software",
    _runtime: VideoVaeRuntime | None = None,
    _compute_metrics: bool = True,
) -> VideoSeedanceResult:
    """Apply the Seedance texture-transfer recipe to an owned video.

    This pixel stage expects visible AI labels to have been handled separately.
    It preserves native geometry, all frame timestamps, and source audio, and
    strips AI metadata. ``delivery`` writes H.264/HEVC CRF18; ``master`` retains
    lossless-coded YUV.
    """
    from remove_ai_watermarks import video_seedance as _sd_mod
    from remove_ai_watermarks.metadata import get_ai_metadata

    source_path = _video_source(source)
    if source_path.suffix.lower() not in _REGENERATED_VIDEO_EXTENSIONS:
        raise ValueError(f"Seedance processing requires one of: {_EXPECTED_REGENERATED_VIDEO_EXTENSIONS}")
    if quality not in {"delivery", "master"}:
        raise ValueError("quality must be delivery or master")
    _require_video_runtime()

    clean_output = Path(output) if output is not None else source_path.with_stem(source_path.stem + "_clean")
    output_path = _video_output(source_path, clean_output, operation="Seedance processing")
    regen_fn = (
        _sd_mod.regenerate_seedance_experimental
        if _sd_mod.regenerate_seedance_experimental is not _sd_mod.DEFAULT_REGENERATE_SEEDANCE
        else _sd_mod.regenerate_seedance
    )
    sd_kwargs: dict[str, Any] = {"device": device, "quality": quality, "runtime": _runtime}
    if encoder != "software":
        sd_kwargs["encoder"] = encoder
    if not _compute_metrics and regen_fn is _sd_mod.DEFAULT_REGENERATE_SEEDANCE:
        sd_kwargs["compute_metrics"] = False
    metrics = regen_fn(source_path, output_path, **sd_kwargs)
    return VideoSeedanceResult(
        source=source_path,
        output=output_path,
        noise_std=0.0,
        metrics=metrics,
        remaining_metadata=get_ai_metadata(output_path),
        quality=quality,
    )


def remove_video_seedance_experimental(
    source: str | Path,
    output: str | Path | None = None,
    *,
    device: str = "auto",
    quality: Literal["delivery", "master"] = "delivery",
    encoder: str = "software",
    _runtime: VideoVaeRuntime | None = None,
    _compute_metrics: bool = True,
) -> VideoSeedanceResult:
    """Backward-compatible alias for ``remove_video_seedance``."""
    src_path = Path(source)
    clean_output = Path(output) if output is not None else src_path.with_stem(src_path.stem + "_seedance_experimental")
    res = remove_video_seedance(
        source,
        clean_output,
        device=device,
        quality=quality,
        encoder=encoder,
        _runtime=_runtime,
        _compute_metrics=_compute_metrics,
    )
    return replace(res, profile="seedance-texture-v1", experimental=True)


def remove_video_wan(
    source: str | Path,
    output: str | Path | None = None,
    *,
    profile: WanExperimentalProfile = "wan21-synthid",
    device: str = "auto",
    quality: Literal["delivery", "master"] = "delivery",
    seed: int = 0,
    chunk_frames: int = 193,
    overlap_frames: int = 17,
    inference_steps: int | None = None,
    encoder: str = "software",
    _runtime: VideoWanRuntime | None = None,
    _frame_stream: Iterable[Any] | None = None,
    _compute_metrics: bool = True,
) -> VideoWanResult:
    """Apply a CUDA/MPS 3D Wan 2.1 video-to-video profile across supported video containers.

    Preserves native resolution, exact frame timestamps, and source audio while
    stripping AI metadata. Clips exceeding ``chunk_frames`` are processed through
    overlapping 3D causal windows blended with a raised-cosine ramp. Requires an
    NVIDIA CUDA GPU or explicit Apple Silicon MPS unless a preloaded test runtime
    is supplied. Performs no runtime detector verification.
    """
    from remove_ai_watermarks import video_wan as _wan_mod
    from remove_ai_watermarks.metadata import get_ai_metadata

    source_path = _video_source(source)
    if source_path.suffix.lower() not in _REGENERATED_VIDEO_EXTENSIONS:
        raise ValueError(f"Wan 2.1 processing requires one of: {_EXPECTED_REGENERATED_VIDEO_EXTENSIONS}")
    if profile not in WAN_EXPERIMENTAL_PROFILES:
        raise ValueError("profile must be wan21-synthid or wan21-seedance")
    if quality not in {"delivery", "master"}:
        raise ValueError("quality must be delivery or master")
    _require_video_runtime()

    norm_profile = cast("WanExperimentalProfile", _normalize_video_profile(profile))
    clean_output = Path(output) if output is not None else source_path.with_stem(source_path.stem + "_clean")
    output_path = _video_output(source_path, clean_output, operation="Wan 2.1 processing")
    regen_fn = (
        _wan_mod.regenerate_wan_experimental
        if _wan_mod.regenerate_wan_experimental is not _wan_mod.DEFAULT_REGENERATE_WAN
        else _wan_mod.regenerate_wan
    )
    wan_kwargs: dict[str, Any] = {
        "profile": norm_profile,
        "device": device,
        "quality": quality,
        "seed": seed,
        "chunk_frames": chunk_frames,
        "overlap_frames": overlap_frames,
        "runtime": _runtime,
    }
    if inference_steps is not None:
        wan_kwargs["inference_steps"] = inference_steps
    if _frame_stream is not None:
        wan_kwargs["_frame_stream"] = _frame_stream
    if encoder != "software":
        wan_kwargs["encoder"] = encoder
    if not _compute_metrics and regen_fn is _wan_mod.DEFAULT_REGENERATE_WAN:
        wan_kwargs["compute_metrics"] = False
    metrics = regen_fn(source_path, output_path, **wan_kwargs)
    strength = _wan_mod.profile_strength(norm_profile)
    return VideoWanResult(
        source=source_path,
        output=output_path,
        noise_std=strength,
        metrics=metrics,
        remaining_metadata=get_ai_metadata(output_path),
        quality=quality,
        profile=norm_profile,
        strength=strength,
    )


def remove_video_wan_experimental(
    source: str | Path,
    output: str | Path | None = None,
    *,
    profile: WanExperimentalProfile = "wan21-synthid-experimental",
    device: str = "auto",
    quality: Literal["delivery", "master"] = "delivery",
    seed: int = 0,
    chunk_frames: int = 193,
    overlap_frames: int = 17,
    inference_steps: int | None = None,
    encoder: str = "software",
    _runtime: VideoWanRuntime | None = None,
    _frame_stream: Iterable[Any] | None = None,
    _compute_metrics: bool = True,
) -> VideoWanResult:
    """Backward-compatible alias for ``remove_video_wan``."""
    src_path = Path(source)
    suffix = profile.replace("-", "_")
    clean_output = Path(output) if output is not None else src_path.with_stem(f"{src_path.stem}_{suffix}")
    res = remove_video_wan(
        source,
        clean_output,
        profile=profile,
        device=device,
        quality=quality,
        seed=seed,
        chunk_frames=chunk_frames,
        overlap_frames=overlap_frames,
        inference_steps=inference_steps,
        encoder=encoder,
        _runtime=_runtime,
        _frame_stream=_frame_stream,
        _compute_metrics=_compute_metrics,
    )
    return replace(res, profile=profile, experimental=True)


_ORIG_REMOVE_VIDEO_VISIBLE = remove_video_visible
_ORIG_REMOVE_VIDEO_INVISIBLE = remove_video_invisible
