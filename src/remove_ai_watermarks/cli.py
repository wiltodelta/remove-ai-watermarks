"""Unified CLI for remove-ai-watermarks.

Provides commands for:
  - Visible watermark removal (Gemini sparkle) - works offline, fast
  - Invisible watermark removal (SynthID etc.) - requires GPU/diffusion models
  - AI metadata stripping - lightweight, no ML deps needed
  - Video identification, visible-wordmark removal, and metadata stripping
  - Oracle-certified video SynthID removal
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, TypedDict
from urllib.parse import urlsplit

import click

from remove_ai_watermarks import __version__, image_io, watermark_registry
from remove_ai_watermarks._internal.constants import (
    ALL_PRESETS,
    AUDIO_EXTENSIONS,
    AUDIO_METHODS,
    AUDIO_SCHEMES,
    AUDIO_VENDORS,
    AUDIO_VOCODER_DEVICES,
    DEFAULT_VIDEO_MESSAGE_LONG_SIDE,
    SUPPORTED_FORMATS,
    VIDEO_INVISIBLE_PROFILES,
    VIDEO_MESSAGE_DEVICES,
    VIDEO_MESSAGE_METHODS,
    VIDEO_MESSAGE_SCHEMES,
    VIDEO_VISIBLE_MARKS,
    AllPreset,
    AudioDevice,
    AudioMethod,
    AudioScheme,
    AudioVendor,
    VideoInvisibleProfile,
)
from remove_ai_watermarks._internal.utils import is_supported_image_or_svg
from remove_ai_watermarks._internal.watermark_profiles import (
    DEFAULT_PROFILE,
    INVISIBLE_EXTRA,
    PROFILE_CHOICES,
    VISIBLE_EXTRA,
    resolve_strength,
    strength_default_help,
    vendor_for_strength,
)
from remove_ai_watermarks.video_synthid import DEFAULT_VIDEO_SYNTHID_NOISE_STD

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from numpy.typing import NDArray

    from remove_ai_watermarks.api import InvisibleOptions


# ── plain-text output layer (replaces rich: no colors, no markup, no boxes) ──


class _Table:
    """Plain-text stand-in for rich.Table."""

    def __init__(self, *args: Any, title: str | None = None, **kwargs: Any) -> None:
        self._title = title
        self._headers: list[str] = []
        self._rows: list[list[str]] = []

    def add_column(self, header: str = "", *args: Any, **kwargs: Any) -> None:
        self._headers.append(str(header))

    def add_row(self, *cells: Any) -> None:
        self._rows.append([str(c) for c in cells])

    def render(self) -> str:
        lines: list[str] = []
        if self._title:
            lines.append(self._title)
        if any(self._headers):
            lines.append("  ".join(self._headers))
        lines.extend("  ".join(row) for row in self._rows)
        return "\n".join(f"  {line}" for line in lines)


class _Console:
    """Minimal plain-text replacement for rich.Console."""

    def print(self, *objects: Any, **kwargs: Any) -> None:
        click.echo(" ".join(o.render() if isinstance(o, _Table) else str(o) for o in objects))

    @contextlib.contextmanager
    def status(self, message: str = "", **kwargs: Any) -> Generator[None, None, None]:
        if message:
            click.echo(message)
        yield


def _panel(text: str = "", *args: Any, **kwargs: Any) -> str:
    return text


Panel = _panel
Table = _Table
console = _Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(name)s | %(message)s",
        handlers=[logging.StreamHandler()],
    )


def _banner() -> None:
    console.print(
        Panel(
            f"Remove-AI-Watermarks v{__version__}\nVisible & invisible watermark removal",
            border_style="cyan",
            padding=(0, 2),
        )
    )


def _validate_image(path: Path) -> Path:
    if not path.exists():
        console.print(f"Error: File not found: {path}")
        raise SystemExit(1)
    if not is_supported_image_or_svg(path):
        console.print(f"Warning: {path.suffix} may not be supported (expected: {', '.join(SUPPORTED_FORMATS)})")
    return path


def _unreadable_input_exit(source: Path, *, after_report: bool, to_stderr: bool = False) -> None:
    """Exit 1 when ``source`` is not a readable container; return otherwise.

    The metadata scanners read raw bytes, so on bytes that are not an image or video
    they find nothing, and "nothing" used to print as the same no-signal answer a
    real file gets, with exit 0. ``after_report`` says whether a partial report was
    already printed above. ``to_stderr`` keeps a ``--json`` stdout parseable.
    """
    from remove_ai_watermarks.metadata import unreadable_reason

    if (reason := unreadable_reason(source)) is None:
        return
    scanned = "The scan above is incomplete" if after_report else "Nothing was scanned"
    message = f"Error: cannot read {source.name}: {reason}. {scanned}, not a no-signal result."
    if to_stderr:
        click.echo(message, err=True)
    else:
        console.print(f"  {message}")
    raise SystemExit(1)


def _build_invisible_options(
    *,
    strength: float | None,
    vendor: str | None,
    pipeline: str,
    seed: int | None,
    hf_token: str | None,
    adaptive_polish: bool | None,
    max_resolution: int,
    controlnet_scale: float,
    cpu_offload: bool,
    tile: bool,
    tile_size: int,
    tile_overlap: int,
) -> Any:
    """Build :class:`api.InvisibleOptions` from the shared CLI diffusion flags."""
    from remove_ai_watermarks.api import InvisibleOptions

    return InvisibleOptions(
        strength=strength,
        vendor=_explicit_vendor(vendor),
        pipeline=pipeline,
        seed=seed,
        hf_token=hf_token,
        adaptive_polish=adaptive_polish,
        max_resolution=max_resolution,
        controlnet_conditioning_scale=controlnet_scale,
        cpu_offload=cpu_offload,
        tile=tile,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )


def _resolved_strength_for_display(
    source: Path,
    strength: float | None,
    vendor: str | None,
    pipeline: str,
) -> float:
    """Resolve the same profile-specific strength the engine will execute.

    One call for every profile, so the printed value cannot drift from the executed
    one; the size is what qwen-zimage derives its strength from.
    """
    from PIL import Image

    with Image.open(source) as image:
        return resolve_strength(strength, vendor, pipeline, size=image.size)


# -o/--output is the most-repeated option in this module. The image commands and the
# video commands differ only in the default they describe, so there are two decorators
# rather than one -- same reason as every other shared option here: define it once so
# the help text cannot drift between commands.
_output_option = click.option(
    "-o", "--output", type=click.Path(path_type=Path), default=None, help="Output path (default: <source>_clean.<ext>)."
)

_video_output_option = click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path (default: <source>_clean with the same container).",
)


# Shared option decorator for commands that run the invisible-watermark pipeline.
# Both cmd_invisible and cmd_all expose this flag; defining it once avoids
# copy-paste drift.
_controlnet_scale_option = click.option(
    "--controlnet-scale",
    type=float,
    default=1.0,
    help="Canny ControlNet conditioning scale on the global stage "
    "(structure/text preservation strength). Higher = closer to original structure.",
)

_adaptive_polish_option = click.option(
    "--adaptive-polish/--no-adaptive-polish",
    default=None,
    help="Restore the input's detail level after removal (capped unsharp + edge-masked grain "
    "targeting the input's sharpness, sparing text), countering the over-smoothed look. "
    "Unset follows the profile: ON for sdxl-zimage, OFF for qwen-zimage, whose "
    "upstream-matching output is left unchanged. It self-limits where there is no detail "
    "deficit (text/flat graphics).",
)


# Tiled-diffusion knobs, shared by the diffusion commands (invisible/all/batch).
# Tiling avoids an explicit resolution cap for large inputs that OOM on MPS/GPU:
# it regenerates overlapping tiles at the input's native dimensions.
def _tile_options(f: Any) -> Any:
    """Apply the --tile / --tile-size / --tile-overlap options to a command."""
    f = click.option(
        "--tile-overlap",
        type=int,
        default=128,
        help="Overlap between adjacent tiles in px (feather-blended, no seam). Default 128.",
    )(f)
    f = click.option(
        "--tile-size",
        type=int,
        default=1024,
        help="Tile dimension in px for --tile. Default 1024.",
    )(f)
    return click.option(
        "--tile/--no-tile",
        default=False,
        help="Process large images in overlapping tiles instead of one forward pass. This keeps "
        "the input's native dimensions instead of applying --max-resolution, but still regenerates "
        "every tile. Engages only when the long side exceeds --tile-size. Default off.",
    )(f)


# There is deliberately no --model, --steps, --guidance-scale or --device option.
# Each profile pins a fixed model stack, a distilled per-stage schedule, CFG 1.0 and
# CUDA; every one of those knobs existed only so the library could reject it several
# layers down. A flag whose sole outcome is an error is worse than no flag at all --
# it advertises a capability that does not exist.

# The two-stage profiles are the only ones left. The former controlnet, sdxl, qwen and
# default profiles were removed rather than kept as a CPU path: none matched this
# recipe's face preservation, so offering them implied a quality the library no longer
# delivers. BOTH remaining profiles are CUDA-only.
_PIPELINE_CHOICES = list(PROFILE_CHOICES)
_PIPELINE_HELP = (
    "Pipeline profile. qwen-zimage (DEFAULT, Apache-2.0) = Qwen-Image-2512 + Lightning + "
    "Canny, followed by SAM-masked Z-Image face repair; qwen21-zimage (NON-COMMERCIAL / "
    "PERSONAL & RESEARCH USE ONLY under the Qwen Research License) = Qwen-Image-2.1 + "
    "texture-fix VAE + Canny + the same Z-Image face stage; sdxl-zimage = the same recipe "
    "and the same face stage on an SDXL global pass, which needs more denoise; "
    "chroma-zimage = the same face stage on an Apache-2.0 Chroma1 global pass; auto = "
    "pick the commercial-safe engine from the provenance (sdxl-zimage for Google, "
    "chroma-zimage for Microsoft, qwen-zimage for OpenAI/Meta/unknown). "
    "All are CUDA-ONLY -- install the qwen-zimage extra. There is no CPU or MPS profile for "
    "invisible-watermark removal."
)

# Shared --pipeline / --strength decorators so the three diffusion commands
# (invisible/all/batch) keep an identical surface and the strength help can never
# drift from the watermark_profiles constants (strength_default_help derives it).
_pipeline_option = click.option(
    "--pipeline",
    type=click.Choice(_PIPELINE_CHOICES),
    default=DEFAULT_PROFILE,
    help=_PIPELINE_HELP,
)
_strength_option = click.option(
    "--strength",
    type=float,
    default=None,
    help=f"Denoising strength (0.0-1.0). Default: {strength_default_help()}.",
)
# Explicit strength-cohort override. Auto-detection reads the C2PA issuer, so it
# covers OpenAI / Google / Microsoft; Meta Content Seal has no provenance signal
# (no C2PA; the IPTC tag is a standard code), and an unknown or stripped manifest
# also leaves the resolution-adaptive curve in charge -- this flag is the way to
# name the cohort when the user knows what the file does not say.
_IMAGE_VENDOR_CHOICES = ("auto", "openai", "google", "microsoft", "meta", "amazon", "bfl")
_ALL_VENDOR_CHOICES = (*_IMAGE_VENDOR_CHOICES, *(v for v in AUDIO_VENDORS if v not in _IMAGE_VENDOR_CHOICES))

_vendor_option = click.option(
    "--vendor",
    type=click.Choice(list(_IMAGE_VENDOR_CHOICES)),
    default="auto",
    help=(
        "Strength cohort for the invisible-removal default, and it implies the scrub "
        "runs even without a local signal: naming the cohort asserts the pixel "
        "watermark is present. auto: derive from C2PA provenance, else "
        "resolution-adaptive. Set explicitly when the source is known but unreadable "
        "(e.g. meta for Muse Image Content Seal, which never carries C2PA)."
    ),
)
_all_vendor_option = click.option(
    "--vendor",
    type=click.Choice(list(_ALL_VENDOR_CHOICES)),
    default="auto",
    help=(
        f"Known AI generator cohort (image: {', '.join(_IMAGE_VENDOR_CHOICES[1:])}; "
        f"audio/video: {', '.join((*AUDIO_VENDORS[1:], 'bfl'))}). "
        "Naming the cohort asserts the invisible mark is present and runs the certified scrub "
        "even when provenance metadata was already stripped."
    ),
)


def _explicit_vendor(vendor: str | None) -> str | None:
    """Normalize --vendor's ``auto`` default to None for the engine/API seam.

    One helper so the three diffusion commands cannot drift on the spelling."""
    return None if vendor in (None, "auto") else vendor


_seed_option = click.option(
    "--seed",
    type=int,
    default=None,
    help="Random seed for reproducibility. Default 0: all profiles are certified "
    "at a fixed seed, because SynthID removal near the strength floor is seed-dependent.",
)
_hf_token_option = click.option("--hf-token", type=str, default=None, help="Hugging Face API token.")
_max_resolution_option = click.option(
    "--max-resolution",
    type=int,
    default=0,
    help="Cap long side (px) before diffusion; 0 = native and preserves the most detail. Raise only on GPU OOM.",
)
_force_option = click.option(
    "--force/--no-force",
    default=False,
    help=(
        "Run the diffusion scrub even when no invisible AI watermark is locally "
        "detectable. Default: skip it (regeneration only degrades a clean image; a "
        "skip never claims the image is watermark-free -- this package has no local "
        "SynthID pixel decoder)."
    ),
)
_cpu_offload_option = click.option(
    "--cpu-offload/--no-cpu-offload",
    default=False,
    help=(
        "Offload model components to CPU between CUDA calls instead of keeping the "
        "whole pipeline in VRAM, at the cost of speed. Forces the face stack to "
        "offload instead of using automatic residency, on every profile. It reaches "
        "the global stack of qwen-zimage, qwen21-zimage, and sdxl-zimage, which also "
        "stream theirs automatically on a card too small to hold it; chroma-zimage "
        "keeps its global stack resident either way."
    ),
)


_visible_backend_option = click.option(
    "--backend",
    "backend",
    type=click.Choice(["auto", "cv2", "migan", "lama"]),
    default="auto",
    help="Fill backend for visible-mark removal (localize -> fill). auto: best available, "
    "LaMa > MI-GAN > cv2 (a learned backend needs the 'lama' or 'migan' extra; else cv2, "
    "with a warning). cv2: classical inpaint (no model download, smears texture). migan: MI-GAN ONNX "
    "(light, ~1 GB, the memory-tight pick). lama: big-LaMa ONNX (best quality, ~4.7 GB).",
)


_visible_sensitivity_option = click.option(
    "--sensitivity",
    "sensitivity",
    type=click.Choice(["auto", "strict"]),
    default="auto",
    help="How hard to trust a borderline mark. auto: relax a mark only when metadata "
    "or a same-product sibling mark corroborates it (safe; clean images untouched). "
    "strict: high-precision visual gate only, never relaxed. To act on a mark YOU can "
    "see but the detector missed, use 'erase --region' or '--mark <name> --no-detect' "
    "rather than a blanket relaxation.",
)


def _visible_provenance(path: Path | None) -> frozenset[str]:
    """Vendor keys local metadata confirms, the EVIDENCE that drives ``auto``
    sensitivity. Thin wrapper over the public :func:`api.visible_provenance` (one
    implementation for the CLI and the library), with a None-path guard."""
    if path is None:
        return frozenset()
    from remove_ai_watermarks.api import visible_provenance

    return visible_provenance(path)


def _parse_sensitivity(value: str) -> watermark_registry.Sensitivity:
    """Map the CLI ``--sensitivity`` choice to the registry literal.

    A pass-through since ``assume-ai`` was removed (2026-07-19); kept as the single
    conversion point so a future kebab-cased choice has an obvious home.
    """
    return "strict" if value == "strict" else "auto"


# Exit code for the standalone ``visible`` command when no visible mark was
# removed -- distinct from success (0) and a hard error (1) so a wrapping
# service can tell "nothing to do here" apart and surface guidance instead of
# re-serving the unchanged input as a finished result.
EXIT_NO_VISIBLE_MARK = 2


def _pixels_required(func: Callable[..., None]) -> Callable[..., None]:
    """Report a missing pixel stack as an install hint instead of a traceback.

    The base package installs WITHOUT ``pixels``. Legacy metadata-only Homebrew
    builds followed this project's old install instructions and died mid-command
    on a bare ``ModuleNotFoundError: No module named
    'cv2'`` -- the one moment the user needed the extra named, and the only moment
    they were not told it. ``identify`` and ``metadata`` still answer without the
    stack, so the guard goes on the commands that cannot, not on the group. The video
    commands are NOT in that set on purpose: ``video._require_video_runtime`` already
    stops them and names the ``video`` extra, which is the one that actually makes
    them work -- wrapping them here would answer with ``visible`` instead.

    Applied innermost, below the click decorators, so the wrapper is what carries
    the options and what click invokes.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            func(*args, **kwargs)
        except ImportError as exc:
            src_arg = kwargs.get("source")
            if isinstance(src_arg, Path):
                from remove_ai_watermarks.text import TEXT_PIPELINE_EXTENSIONS
                from remove_ai_watermarks.video import VIDEO_EXTENSIONS

                if src_arg.suffix.lower() in (
                    *VIDEO_EXTENSIONS,
                    *AUDIO_EXTENSIONS,
                    *TEXT_PIPELINE_EXTENSIONS,
                ):
                    raise
            dir_arg = kwargs.get("directory")
            if (
                isinstance(dir_arg, Path)
                and dir_arg.is_dir()
                and not any(is_supported_image_or_svg(p) and p.is_file() for p in dir_arg.iterdir())
            ):
                raise
            from remove_ai_watermarks.optional_deps import pixels_available

            if pixels_available():
                raise
            console.print(
                "Error: the visible-mark dependencies are not installed.\n"
                f"  Install them with: pip install {VISIBLE_EXTRA}"
            )
            raise SystemExit(1) from exc

    return wrapper


def _write_output_or_exit(
    output: Path,
    bgr: NDArray[Any],
    alpha: NDArray[Any] | None,
    display_source: Path | None = None,
    *,
    strip_metadata: bool = False,
) -> None:
    """Write the final image, or fail with a readable error instead of a traceback.

    `image_io.imwrite` is contractually NON-RAISING: it returns False when the codec
    rejects the image or the path cannot be written. Every caller here follows its write
    with `output.stat()` to report the size, so a silently-failed write (read-only
    directory, full disk) died with a bare `FileNotFoundError` traceback pointing at the
    stat, not at the write. Found by the Tier E adversarial sweep 2026-07-20.
    Regression: `tests/test_cli_robustness.py::TestFailedWriteIsReported`.

    `display_source` is the file whose decode produced `bgr`; its ICC profile and EXIF
    orientation ride along into the re-encoded output (issue #98).

    ``strip_metadata`` strips and verifies AI metadata on a staged copy before it is
    published, so a marker that survives exits 1 with nothing written. Both commands
    using this used to swallow a failed strip unless ``--verbose`` was set."""
    from remove_ai_watermarks._internal.utils import staged_sibling
    from remove_ai_watermarks.metadata import strip_written_output

    output.parent.mkdir(parents=True, exist_ok=True)
    with staged_sibling(output) as staged:
        if not image_io.write_bgr_with_alpha(
            staged, bgr, alpha, display_tags_from=display_source, orientation_applied=False
        ):
            console.print(f"  Error: failed to write output (is the destination writable?): {output}")
            raise SystemExit(1)
        if not strip_metadata:
            return
        try:
            leftover = strip_written_output(staged)
        except (OSError, RuntimeError, ValueError) as e:
            console.print(f"  Error: failed to strip AI metadata from {output}: {e}")
            raise SystemExit(1) from e
        if leftover:
            console.print(f"  Error: AI metadata survived in {output}: {', '.join(sorted(leftover))}")
            raise SystemExit(1)


def _no_visible_mark_exit(source: Path) -> NoReturn:
    """Explain why no visible watermark was removed, then exit non-zero.

    The visible registry handles only known visual marks. Most images carry no
    registered mark and may instead have an invisible or metadata watermark.
    Returning the input
    unchanged with exit 0 reads as success to a caller and re-serves the
    watermarked image -- the recurring "it didn't work" report. Instead, run a
    cheap metadata-only :func:`identify`, tell the user what the image actually
    carries and which command removes it, and exit
    :data:`EXIT_NO_VISIBLE_MARK`.

    When the user can SEE a mark the detector missed, the honest next step is one that
    executes their instruction rather than guessing harder. This used to recommend
    ``--sensitivity assume-ai``, which did the opposite -- it relaxed every mark's gate
    on a blanket assumption -- and that mode is gone (2026-07-19).

    The advice is per-mark, because the forced paths are not equally reliable
    (measured 2026-07-19):
      * ``erase --region`` is always sound: the user supplies the coordinates, so there
        is nothing to guess. This is the primary recommendation.
      * ``--mark <text-mark> --no-detect`` is reasonable for the TEXT marks: the forced
        mask is built from the actual glyph blob, non-empty on 13/13 real marks the
        detector missed.
      * ``--mark gemini --no-detect`` is NOT recommended and is deliberately not
        suggested here: with no detection it falls back to a fixed default sparkle slot,
        which covered the real sparkle on only **31% of 97** genuine sparkles the strict
        gate missed (median offset 63px up-and-left). The other 69% fill a clean corner
        AND report a removal that did not happen -- the worst outcome the tool has.
    """
    from remove_ai_watermarks.identify import identify

    report = identify(source, check_visible=False, check_invisible=False)
    if report.is_ai_generated and report.watermarks:
        plat = report.platform or "an unidentified platform"
        console.print(
            f"  This image carries an invisible/metadata watermark ({plat}), not a visible mark,\n"
            "  so the 'visible' command cannot remove it. Run the full pipeline instead:\n"
            f"    remove-ai-watermarks all {source.name}"
        )
    else:
        console.print(
            "  No visible mark and no readable AI provenance signal. This does not prove\n"
            "  the image is clean: an invisible pixel watermark such as SynthID cannot be\n"
            "  detected here once the metadata proxy is absent (it may have been stripped\n"
            "  earlier). If the image is AI-generated, regenerate the pixels with:\n"
            f"    remove-ai-watermarks all {source.name}\n"
            "  If instead there is a logo or object to remove, target it with the region eraser:\n"
            f"    remove-ai-watermarks erase {source.name} --region x,y,w,h"
        )
    console.print(
        "  If you can SEE a mark here that was not detected, point at it directly --\n"
        "  that removes what you actually see instead of guessing:\n"
        f"    remove-ai-watermarks erase {source.name} --region x,y,w,h\n"
        "  For a known CJK text mark you can also force it by name:\n"
        f"    remove-ai-watermarks visible {source.name} --mark doubao --no-detect"
    )
    raise SystemExit(EXIT_NO_VISIBLE_MARK)


# Same value as EXIT_NO_VISIBLE_MARK (2): a distinct-from-success / distinct-from-
# error code that tells a wrapping service "the diffusion scrub was skipped because
# no invisible watermark was locally detectable", so it can surface the message
# instead of treating an unchanged image as a completed removal.
EXIT_NO_INVISIBLE_SIGNAL = 2

# Also 2: a batch directory with no supported file processed nothing, which is a
# no-signal outcome a wrapper must not read as a cleaned directory.
EXIT_NOTHING_PROCESSED = EXIT_NO_INVISIBLE_SIGNAL


def _no_invisible_signal_exit(source: Path) -> NoReturn:
    """Explain why the diffusion scrub was skipped, then exit non-zero.

    The ``invisible`` command regenerates pixels to remove SynthID / open
    watermarks; that regeneration also degrades a real photo. When
    :func:`identify` finds no locally-detectable invisible AI signal, running it
    anyway would damage a clean image for nothing -- the dominant paid score-0
    cause on no-watermark uploads. So skip it, but do NOT imply the image is
    clean: Google does not publish the SynthID payload decoder, and this package
    does not ship one, so a mark can still be present after its metadata proxy
    is gone. Write no output and exit :data:`EXIT_NO_INVISIBLE_SIGNAL`;
    ``--force`` runs the scrub regardless.
    """
    console.print(
        "  No supported invisible AI watermark detected (no provenance or open\n"
        "  watermark). Skipped the diffusion scrub -- regenerating the pixels would\n"
        "  only degrade the image with nothing to remove, so no output was written.\n"
        "  This does NOT prove the image is clean: this package has no local SynthID\n"
        "  pixel decoder. If you know the image is AI-generated and want the pixels\n"
        "  regenerated regardless, re-run with --force:\n"
        f"    remove-ai-watermarks invisible {source.name} --force"
    )
    raise SystemExit(EXIT_NO_INVISIBLE_SIGNAL)


def _should_skip_invisible_scrub(force: bool, image_path: Path) -> bool:
    """True when the diffusion scrub should be skipped for *image_path*.

    The shared no-signal gate for ``invisible`` / ``all`` / ``batch``: skip when
    ``--force`` is not set AND no invisible AI watermark is locally detectable
    (regenerating pixels would only degrade a clean image -- the dominant paid
    score-0 cause). Centralizes the condition + the lazy ``has_invisible_target``
    import so the three call sites cannot drift. ``--force`` short-circuits the
    detection entirely.
    """
    if force:
        return False
    from remove_ai_watermarks.identify import has_invisible_target

    return not has_invisible_target(image_path)


# ── Main group ──
@click.group(invoke_without_command=True)
@click.version_option(__version__, prog_name="remove-ai-watermarks")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """Remove visible and invisible AI watermarks, plus metadata provenance marks,
    from images, video, audio, and text.
    """
    from dotenv import load_dotenv

    load_dotenv()  # Load .env (e.g. HF_TOKEN)

    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _setup_logging(verbose)

    if ctx.invoked_subcommand is None:
        _banner()
        click.echo(ctx.get_help())


# ── Visible (Gemini) watermark removal ──
def _print_visible_validation(status: str | None, marks: tuple[Any, ...], labels: str) -> None:
    """Render one visible pass consistently across ``visible`` and ``all``."""
    if status == "partial":
        residuals = [mark.label for mark in marks if mark.status == "partial"]
        console.print(
            f"  Partial: fill completed for {labels}; overlapping residual still detected for {', '.join(residuals)}."
        )
    elif status == "unvalidated":
        unavailable = [mark.label for mark in marks if mark.status == "unvalidated"]
        console.print(f"  Filled: {labels}")
        console.print(f"  Post-removal validation unavailable for: {', '.join(unavailable)}.")
    elif status == "cleaned":
        console.print(f"  Removed and validated: {labels}")


def _run_visible_auto(
    source: Path,
    output: Path,
    *,
    backend: watermark_registry.Backend,
    sensitivity: watermark_registry.Sensitivity,
    strip_metadata: bool,
) -> None:
    """Run the registry-wide visible pass and render its CLI result."""
    from remove_ai_watermarks import api

    t0 = time.monotonic()
    try:
        with console.status("Detecting & removing visible marks..."):
            report = api.remove_visible_detailed(
                str(source),
                str(output),
                sensitivity=sensitivity,
                backend=backend,
                strip_metadata=strip_metadata,
                write_noop=False,
            )
    except RuntimeError as e:  # selected migan/lama backend whose extra is absent
        console.print(f"  Error: {e}")
        raise SystemExit(1) from e
    except (ValueError, OSError) as e:
        # Covers BOTH an unreadable input and an unwritable output, so the message must
        # not assert which: it used to say "cannot read image <input>" while quoting the
        # OUTPUT path, blaming the wrong file (Tier E, 2026-07-20).
        console.print(f"  Error: {e}")
        raise SystemExit(1) from e

    elapsed = time.monotonic() - t0
    result, removed = report.image, report.labels
    h, w = result.shape[:2]
    console.print(f"  Input:  {source.name}  ({w}x{h})")
    if not removed:
        # write_noop=False means nothing was written, so a pre-existing output is intact.
        console.print(f"  No known visible mark detected. Checked: {', '.join(watermark_registry.mark_keys())}.")
        _no_visible_mark_exit(source)
    _print_visible_validation(report.status, report.marks, ", ".join(removed))
    size_kb = output.stat().st_size / 1024
    console.print(f"  Saved: {output}  ({size_kb:.0f} KB, {elapsed:.2f}s)")


def _run_visible_explicit(
    source: Path,
    output: Path,
    *,
    detect: bool,
    mark: str,
    backend: watermark_registry.Backend,
    sensitivity: watermark_registry.Sensitivity,
    resolved_backend: str,
    strip_metadata: bool,
) -> None:
    """Run one explicitly selected visible-mark detector/remover."""
    image, alpha = image_io.read_bgr_and_alpha(source)
    if image is None:
        console.print(f"Error: Failed to read image: {source}")
        raise SystemExit(1)
    h, w = image.shape[:2]
    console.print(f"  Input:  {source.name}  ({w}x{h})")

    provenance = _visible_provenance(source)
    target = "gemini" if mark == "auto" else mark  # --no-detect auto: gemini fallback
    chosen = watermark_registry.get_mark(target)
    # A single explicit mark has no sibling corroboration. Keep its trust resolution
    # aligned with the registry arbiter.
    trust = watermark_registry.resolve_trust(
        chosen.key,
        sensitivity=sensitivity,
        provenance=provenance,
        strict_keys=set(),
    )
    relax = trust != "strict"
    detection = chosen.detect(image, provenance=relax)
    if detect and not detection.detected:
        console.print(f"  {chosen.label} not detected  (conf {detection.confidence:.2f}). Use --no-detect to force.")
        _no_visible_mark_exit(source)
    if detection.detected:
        console.print(f"  {chosen.label} detected  ({chosen.location}, conf {detection.confidence:.2f})")

    t0 = time.monotonic()
    try:
        with console.status(f"Removing {chosen.label}... ({resolved_backend})"):
            # Reuse the detection printed above instead of re-detecting inside remove():
            # nothing has touched `image` since, and the trust level is the same one.
            result, _ = chosen.remove(image, backend=backend, provenance=relax, force=not detect, detection=detection)
    except RuntimeError as e:  # selected migan/lama backend whose extra is absent
        console.print(f"  Error: {e}")
        raise SystemExit(1) from e
    elapsed = time.monotonic() - t0

    _write_output_or_exit(output, result, alpha, display_source=source, strip_metadata=strip_metadata)

    size_kb = output.stat().st_size / 1024
    console.print(f"  Saved: {output}  ({size_kb:.0f} KB, {elapsed:.2f}s)")


@main.command("visible")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_output_option
@click.option("--detect/--no-detect", default=True, help="Detect watermark before removal.")
@click.option(
    "--mark",
    type=click.Choice(["auto", *watermark_registry.mark_keys()]),
    default="auto",
    help="Which known visible mark to target (auto picks every detected mark). "
    "The fill backend is chosen by --backend (default auto).",
)
@_visible_backend_option
@_visible_sensitivity_option
@click.option("--strip-metadata/--keep-metadata", default=True, help="Strip AI metadata from output.")
@_pixels_required
def cmd_visible(
    source: Path,
    output: Path | None,
    detect: bool,
    mark: str,
    backend: str,
    sensitivity: str,
    strip_metadata: bool,
) -> None:
    """Remove a known visible AI watermark from an image.

    Finds registered marks in their expected areas and removes them by localizing
    each mark to a mask, then filling that mask with the selected ``--backend``.
    ``--mark auto`` removes every detected registry entry in one pass. Run
    ``--help`` to see the current mark keys. For arbitrary logos and objects, use
    ``erase``.
    """
    _banner()
    source = _validate_image(source)

    if output is None:
        output = source.with_stem(source.stem + "_clean")

    bk: watermark_registry.Backend = backend  # type: ignore[assignment]
    sens = _parse_sensitivity(sensitivity)
    resolved_backend = watermark_registry.resolve_backend(bk)
    if resolved_backend == "cv2" and not watermark_registry.inpaint_model_available():
        console.print("  Note: using cv2 fill (install the 'migan' extra for a lightweight ONNX model).")

    if source.suffix.lower() == ".svg":
        from remove_ai_watermarks.api import MetadataStripIncomplete, remove_svg_visible

        t0 = time.monotonic()
        try:
            svg_res = remove_svg_visible(
                source,
                output,
                mark=mark,
                detect=detect,
                backend=bk,
                sensitivity=sens,
                strip_metadata=strip_metadata,
            )
        except (MetadataStripIncomplete, ValueError, RuntimeError, OSError) as exc:
            console.print(f"  Error: {exc}")
            raise SystemExit(1) from exc
        if svg_res.output is None:
            console.print(f"  No visible AI watermark detected in embedded rasters of {source.name}")
            _no_visible_mark_exit(source)
        elapsed = time.monotonic() - t0
        _print_visible_validation(svg_res.status, svg_res.marks, ", ".join(svg_res.labels))
        size_kb = svg_res.output.stat().st_size / 1024
        console.print(f"  Saved: {svg_res.output}  ({size_kb:.0f} KB, {elapsed:.2f}s)")
        return

    # ``auto`` removes EVERY detected in_auto mark in one pass (a Jimeng-basic image
    # carries the top-left pill AND the bottom-right wordmark). Delegate the whole
    # read -> provenance -> localize/fill -> write -> metadata-strip to the library
    # entry point, so the CLI and the library go through ONE path (no drift).
    if mark == "auto" and detect:
        _run_visible_auto(source, output, backend=bk, sensitivity=sens, strip_metadata=strip_metadata)
        return

    _run_visible_explicit(
        source,
        output,
        detect=detect,
        mark=mark,
        backend=bk,
        sensitivity=sens,
        resolved_backend=resolved_backend,
        strip_metadata=strip_metadata,
    )


# ── Universal region eraser ──
def _parse_region(spec: str) -> tuple[int, int, int, int]:
    """Parse an ``x,y,w,h`` region string into a 4-int tuple."""
    parts = spec.replace(" ", "").split(",")
    if len(parts) != 4:
        raise click.BadParameter(f"region must be 'x,y,w,h', got: {spec!r}")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as e:
        raise click.BadParameter(f"region values must be integers: {spec!r}") from e
    if w <= 0 or h <= 0:
        raise click.BadParameter(f"region width/height must be positive: {spec!r}")
    return x, y, w, h


def _parse_frame_range(spec: str | None) -> tuple[int, int] | None:
    """Parse an inclusive 0-based ``START:END`` frame range."""
    if spec is None or not spec.strip():
        return None
    parts = spec.strip().split(":")
    if len(parts) != 2:
        raise click.BadParameter(f"frames must be 'START:END' (0-based inclusive), got: {spec!r}")
    try:
        start_f, end_f = int(parts[0]), int(parts[1])
    except ValueError as e:
        raise click.BadParameter(f"frame indices must be integers: {spec!r}") from e
    if start_f < 0 or end_f < start_f:
        raise click.BadParameter(f"frame range must satisfy 0 <= START <= END: {spec!r}")
    return start_f, end_f


@main.command("erase")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--region", "regions", multiple=True, required=True, help="x,y,w,h box to erase (repeatable).")
@click.option(
    "--frames",
    default=None,
    help="Inclusive 0-based START:END frame range when erasing a video clip.",
)
@click.option(
    "--track",
    is_flag=True,
    help="Track moving watermark/object box(es) across video frames from the starting frame.",
)
@_output_option
@click.option(
    "--backend",
    type=click.Choice(["auto", "cv2", "migan", "lama"]),
    default="auto",
    show_default=True,
    help="Inpaint backend. auto: best installed (LaMa > MI-GAN > cv2). cv2: instant, no model download. "
    "migan: light ONNX MI-GAN, ~1 GB RAM (extra 'migan'). lama: big-LaMa, best quality, ~4.7 GB RAM (extra 'lama').",
)
@click.option("--dilate", type=int, default=3, help="Grow the box by this many px before inpainting.")
@click.option("--strip-metadata/--keep-metadata", default=True, help="Strip AI metadata from output.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON output when erasing video.")
@click.pass_context
@_pixels_required
def cmd_erase(
    ctx: click.Context,
    source: Path,
    regions: tuple[str, ...],
    frames: str | None,
    track: bool,
    output: Path | None,
    backend: Literal["auto", "cv2", "migan", "lama"],
    dilate: int,
    strip_metadata: bool,
    as_json: bool,
) -> None:
    """Erase arbitrary region(s) from an image or video via inpainting.

    Universal and position-agnostic: removes any logo / watermark / object inside
    the boxes you pass, regardless of color or location. Runs on CPU. Use this
    for marks the dedicated ``visible`` registry does not cover.
    """
    from remove_ai_watermarks.video import VIDEO_EXTENSIONS

    if source.suffix.lower() in VIDEO_EXTENSIONS:
        ctx.invoke(
            cmd_video_erase,
            source=source,
            regions=regions,
            frames=frames,
            track=track,
            output=output,
            backend=backend,
            dilate=dilate,
            temporal_consistency=True,
            strip_metadata=strip_metadata,
            as_json=as_json,
        )
        return
    if frames is not None:
        raise click.UsageError("--frames is only supported for video inputs")
    if track:
        raise click.UsageError("--track is only supported for video inputs")

    from remove_ai_watermarks.region_eraser import erase
    from remove_ai_watermarks.watermark_registry import resolve_backend

    _banner()
    source = _validate_image(source)
    if output is None:
        output = source.with_stem(source.stem + "_clean")

    boxes = [_parse_region(r) for r in regions]
    resolved_img_backend = resolve_backend(backend)

    image, alpha = image_io.read_bgr_and_alpha(source)
    if image is None:
        console.print(f"Error: Failed to read image: {source}")
        raise SystemExit(1)
    h, w = image.shape[:2]
    console.print(f"  Input:  {source.name}  ({w}x{h})  {len(boxes)} region(s), backend={resolved_img_backend}")

    t0 = time.monotonic()
    try:
        with console.status(f"Erasing ({resolved_img_backend})..."):
            result = erase(image, boxes=boxes, backend=resolved_img_backend, dilate=dilate)
    except RuntimeError as e:
        console.print(f"  Error: {e}")
        raise SystemExit(1) from e
    elapsed = time.monotonic() - t0

    _write_output_or_exit(output, result, alpha, display_source=source, strip_metadata=strip_metadata)

    size_kb = output.stat().st_size / 1024
    console.print(f"  Erased {len(boxes)} region(s) -> {output}  ({size_kb:.0f} KB, {elapsed:.2f}s)")


# ── Invisible watermark removal ──
@main.command("invisible")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_output_option
@_strength_option
@_vendor_option
@_pipeline_option
@_seed_option
@_hf_token_option
@_max_resolution_option
@_controlnet_scale_option
@_adaptive_polish_option
@_tile_options
@_force_option
@_cpu_offload_option
@click.pass_context
def cmd_invisible(
    ctx: click.Context,
    source: Path,
    output: Path | None,
    strength: float | None,
    vendor: str | None,
    pipeline: str,
    seed: int | None,
    hf_token: str | None,
    max_resolution: int,
    controlnet_scale: float,
    adaptive_polish: bool | None,
    tile: bool,
    tile_size: int,
    tile_overlap: int,
    force: bool,
    cpu_offload: bool,
) -> None:
    """Attempt to disrupt invisible AI watermarks through pixel regeneration.

    Regenerates the pixels with the two-stage diffusion profile. CUDA-only:
    pip install 'remove-ai-watermarks[qwen-zimage]'
    """
    from remove_ai_watermarks.invisible_engine import is_available as invisible_available

    if not invisible_available():
        console.print(
            "Error: the invisible-removal dependencies are not installed.\n"
            f"  Install them with: pip install {INVISIBLE_EXTRA}"
        )
        raise SystemExit(1)

    from remove_ai_watermarks.invisible_engine import InvisibleEngine

    source = _validate_image(source)
    if output is None:
        output = source.with_stem(source.stem + "_clean")
    if source.suffix.lower() == ".svg":
        from remove_ai_watermarks.api import MetadataStripIncomplete, remove_svg_invisible

        t0 = time.monotonic()
        try:
            result_svg, _ = remove_svg_invisible(
                source,
                output,
                invisible=_build_invisible_options(
                    strength=strength,
                    vendor=vendor,
                    pipeline=pipeline,
                    seed=seed,
                    hf_token=hf_token,
                    adaptive_polish=adaptive_polish,
                    max_resolution=max_resolution,
                    controlnet_scale=controlnet_scale,
                    cpu_offload=cpu_offload,
                    tile=tile,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                ),
                force=force,
                progress=lambda _stage, msg: console.print(f"  {msg}"),
            )
        except (MetadataStripIncomplete, OSError, RuntimeError, ValueError) as exc:
            console.print(f"  Error: {exc}")
            raise SystemExit(1) from exc
        if result_svg is None:
            _no_invisible_signal_exit(source)
        elapsed = time.monotonic() - t0
        size_kb = result_svg.stat().st_size / 1024
        console.print(f"\n  Saved: {result_svg}  ({size_kb:.0f} KB, {elapsed:.1f}s)")
        return
    # The scrub gate reads an undecodable file as "no target", which would exit 2
    # (nothing to remove) for a file this command never looked at.
    if image_io.imread(source) is None:
        console.print(f"Error: Failed to read image: {source}")
        raise SystemExit(1)

    # An explicit --vendor wins over detection (see the option help) and implies the
    # scrub runs: naming the cohort asserts the pixel watermark is present, so the
    # no-signal gate must not skip it. Resolved BEFORE the gate for the same reason.
    resolved_vendor = _explicit_vendor(vendor)

    # Gate BEFORE building the engine: skip the destructive regeneration when no
    # invisible AI watermark is locally detectable (it would only degrade a clean
    # image -- dominant paid score-0 cause), so the common skip path pays nothing for
    # engine construction. A skip never claims the image is clean; --force and an
    # explicit --vendor override.
    detected_vendor = vendor_for_strength(source) if resolved_vendor is None else None
    visible_vendor = None
    if resolved_vendor is None and detected_vendor is None:
        from remove_ai_watermarks.api import visible_vendor_of

        # A visible mark can name the model when the metadata is gone.
        visible_vendor = visible_vendor_of(source)
    if visible_vendor is None and _should_skip_invisible_scrub(force or resolved_vendor is not None, source):
        _no_invisible_signal_exit(source)

    def progress_cb(msg: str) -> None:
        console.print(f"  {msg}")

    try:
        engine = InvisibleEngine(
            pipeline=pipeline,
            hf_token=hf_token,
            progress_callback=progress_cb,
            controlnet_conditioning_scale=controlnet_scale,
            cpu_offload=cpu_offload,
        )
    except (OSError, RuntimeError, ValueError) as exc:  # e.g. no CUDA device
        console.print(f"  Error: {exc}")
        raise SystemExit(1) from exc

    # Detect the SynthID vendor from the ORIGINAL (before processing strips C2PA) so the
    # displayed and executed strength agree on the vendor-adaptive default. An explicit
    # --vendor override wins over detection: it names a cohort the file cannot prove
    # (Meta Content Seal never carries C2PA; a stripped manifest proves nothing).
    vendor_label = resolved_vendor or detected_vendor or visible_vendor
    vendor_note = " (override)" if resolved_vendor else ""
    console.print(f"  Input:    {source.name}")
    console.print(f"  Pipeline: {pipeline}")
    console.print(
        f"  Strength: {_resolved_strength_for_display(source, strength, vendor_label, pipeline)}"
        + (f"  [vendor: {vendor_label}{vendor_note}]" if vendor_label else "")
    )

    t0 = time.monotonic()
    try:
        result_path = engine.remove_watermark(
            image_path=source,
            output_path=output,
            strength=strength,
            seed=seed,
            adaptive_polish=adaptive_polish,
            max_resolution=max_resolution,
            vendor=vendor_label,
            tile=tile,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        console.print(f"  Error: {exc}")
        raise SystemExit(1) from exc
    elapsed = time.monotonic() - t0

    size_kb = result_path.stat().st_size / 1024
    console.print(f"\n  Saved: {result_path}  ({size_kb:.0f} KB, {elapsed:.1f}s)")


# ── Metadata operations ──
def _print_metadata_not_a_clean_verdict() -> None:
    """Repeat the identify empty-scan limit on metadata check and strip success.

    ``metadata --check`` and ``metadata --remove`` answer a narrower question than
    ``identify``: they report embedded AI metadata only. A quiet result used to
    stop at "No AI metadata found" / "AI metadata stripped", which readers treat
    as a clean-image verdict. The pixel channel is unchanged, and this project has
    no local SynthID decoder, so the command must say so in the same words
    ``identify`` already uses.
    """
    console.print(
        "  This is not the same as 'clean': a pixel watermark such as SynthID cannot be\n"
        "  detected here once its metadata proxy is absent."
    )


def _print_metadata_report(source: Path, has_ai: bool, metadata: dict[str, str]) -> None:
    """Render one metadata inspection result for the generic and video commands."""
    if not has_ai:
        console.print(f"  No AI metadata found in {source.name}")
        _print_metadata_not_a_clean_verdict()
        return

    console.print(f"  Warning: AI metadata detected in {source.name}:")
    if synthid := metadata.get("synthid_watermark"):
        console.print(f"  Warning: SynthID watermark {synthid}")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for key, value in metadata.items():
        table.add_row(key, str(value)[:80])
    console.print(table)


@main.command("metadata")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--check", is_flag=True, help="Check for AI metadata (don't modify).")
@click.option("--remove", is_flag=True, help="Remove AI metadata.")
@click.option(
    "-o", "--output", type=click.Path(path_type=Path), default=None, help="Output path (default: overwrite source)."
)
@click.option("--keep-standard/--remove-all", default=True, help="Keep standard metadata (Author, Title, etc.).")
@click.pass_context
def cmd_metadata(
    ctx: click.Context,
    source: Path,
    check: bool,
    remove: bool,
    output: Path | None,
    keep_standard: bool,
) -> None:
    """Check or remove AI-generation metadata (images, video, and audio).

    Strips EXIF AI tags, PNG text chunks, C2PA provenance manifests, and the
    China TC260 AIGC label. Beyond images (PNG/JPEG/WebP/GIF/AVIF/HEIF/JXL/TIFF/DNG/SVG)
    it also strips provenance metadata from MP4/MOV/M4V/M4A containers and, via ffmpeg,
    from WebM/MKV/MKA/AVI/FLV/MP3/WAV/FLAC/OGG/OGA/Opus/AAC. The coded image,
    audio, and video data are left untouched.
    """
    from remove_ai_watermarks.metadata import get_ai_metadata, has_ai_metadata, strip_and_verify

    # No _validate_image() here: unlike the image-only commands, metadata also
    # accepts video/audio containers, so the image-format warning would misfire.
    # click's `exists=True` on the argument already enforces the file exists.
    _banner()
    _unreadable_input_exit(source, after_report=False)

    if check or (not remove):
        has_ai = has_ai_metadata(source)
        metadata = get_ai_metadata(source) if has_ai else {}
        _print_metadata_report(source, has_ai, metadata)

        if not remove:
            return

    # Remove
    try:
        out, leftover = strip_and_verify(source, output, keep_standard=keep_standard)
    except (OSError, RuntimeError, ValueError) as e:  # unreadable input, or ffmpeg absent or failing
        console.print(f"  Error: cannot process {source.name}: {e}")
        raise SystemExit(1) from e

    if leftover:
        console.print(
            f"  FAILED: {len(leftover)} AI metadata marker(s) could not be removed; nothing was written to {out}"
        )
        console.print(f"    still present: {', '.join(sorted(leftover))}")
        raise SystemExit(1)
    console.print(f"  AI metadata stripped -> {out}")
    _print_metadata_not_a_clean_verdict()


# ── Video pipeline ──
def _verification_error(exc: Exception, *, as_json: bool) -> NoReturn:
    from dataclasses import asdict

    from remove_ai_watermarks.audio import AudioVerificationIncomplete
    from remove_ai_watermarks.video_messages import VideoMessageVerificationIncomplete

    if as_json:
        report: dict[str, Any] = {"error": str(exc), "output": None}
        if isinstance(exc, (AudioVerificationIncomplete, VideoMessageVerificationIncomplete)):
            report["before"] = asdict(exc.before)
            report["after"] = asdict(exc.after)
        click.echo(json.dumps(report, indent=2, default=str))
        raise SystemExit(1)
    raise click.ClickException(str(exc)) from exc


def _exit_if_metadata_survived(result: Any) -> None:
    """Exit 1 when AI metadata survived in a media command's published output."""
    if result.remaining_metadata:
        console.print(f"  FAILED: {len(result.remaining_metadata)} AI metadata marker(s) survived in {result.output}")
        raise SystemExit(1)


def _emit_json_result(result: Any, *, no_output_exit: int | None = None) -> None:
    """Print a media result as JSON with the same exit code as its text output.

    ``no_output_exit`` is the code for a run that wrote no output; it takes
    precedence over surviving metadata.
    """
    from dataclasses import asdict

    click.echo(json.dumps(asdict(result), indent=2, default=str))
    if no_output_exit is not None and result.output is None:
        raise SystemExit(no_output_exit)
    if result.remaining_metadata:
        raise SystemExit(1)


@main.group("audio")
def cmd_audio() -> None:
    """Inspect audio watermarks and process supported research marks."""


def _audio_vendor_option(
    func: Any = None,
    *,
    flag: str = "--vendor",
    help_text: str = (
        "Known source vendor when metadata was stripped; selects a wideband profile (e.g. DAC) "
        "and authorizes scrubbing without --allow-unverified."
    ),
) -> Any:
    opt = click.option(
        flag,
        type=click.Choice(list(AUDIO_VENDORS)),
        default=AUDIO_VENDORS[0],
        show_default=True,
        help=help_text,
    )
    return opt if func is None else opt(func)


def _audio_method_options(func: Any) -> Any:
    func = _audio_vendor_option(func)
    func = click.option(
        "--vocoder-device",
        type=click.Choice(list(AUDIO_VOCODER_DEVICES)),
        default=AUDIO_VOCODER_DEVICES[0],
        show_default=True,
        help="Neural audio inference device for DAC, SNAC, EnCodec, and combined; spectral requires cpu.",
    )(func)
    return click.option(
        "--method",
        type=click.Choice(list(AUDIO_METHODS)),
        default=AUDIO_METHODS[0],
        show_default=True,
        help=(
            "Select automatically, or choose spectral, EnCodec, combined, 44.1 kHz DAC, "
            "or 44.1 kHz SNAC (fast on Apple Silicon MPS)."
        ),
    )(func)


def _audio_scheme_option(
    func: Any = None,
    *,
    flag: str = "--scheme",
) -> Any:
    opt = click.option(
        flag,
        type=click.Choice(list(AUDIO_SCHEMES)),
        default="auto",
        show_default=True,
        help="Compatible public models to check; auto checks installed models, all requests every named model.",
    )
    return opt if func is None else opt(func)


def _audio_permission_options(func: Any = None, *, prefix: str = "--") -> Any:
    """Apply audio unverified-processing permission flag."""
    opt = click.option(
        f"{prefix}allow-unverified",
        is_flag=True,
        help=(
            "Process without a local source-positive decoder match (or with --no-verify), "
            "keeping the quality gate active."
        ),
    )
    return opt if func is None else opt(func)


def _audio_check_label(scheme: str) -> str:
    return {
        "audioseal": "open AudioSeal",
        "wavmark": "public WavMark",
        "perth": "public Perth v1",
        "silentcipher": "public SilentCipher-44k",
        "all": "AudioSeal, WavMark, Perth v1, and SilentCipher-44k",
        "auto": "installed compatible public audio watermark",
    }[scheme]


@cmd_audio.command("identify")
@_audio_scheme_option
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--no-invisible", is_flag=True, help="Inspect metadata and stream geometry without audio watermark models."
)
@click.option(
    "--stream", type=click.IntRange(min=0), default=0, show_default=True, help="Audio track ordinal, starting at zero."
)
@click.option("--json", "as_json", is_flag=True, help="Emit the report as JSON.")
def cmd_audio_identify(
    source: Path,
    no_invisible: bool,
    stream: int,
    as_json: bool,
    scheme: AudioScheme,
) -> None:
    """Inspect a selected audio track with compatible optional decoders."""
    from dataclasses import asdict

    from remove_ai_watermarks.audio import identify_audio

    try:
        report = identify_audio(source, check_invisible=not no_invisible, stream=stream, scheme=scheme)
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)
    if as_json:
        click.echo(json.dumps(asdict(report), indent=2, default=str))
        return
    _banner()
    console.print(f"  Audio: {report.stream.sample_rate} Hz, {report.stream.channels} channel(s)")
    if report.platform is not None:
        console.print(f"  Platform: {report.platform}")
    if report.resolved_vendor is not None:
        console.print(f"  Resolved vendor: {report.resolved_vendor}")
    console.print(f"  Compatible watermark checks: {report.watermark_status.upper()}")
    console.print(f"  Metadata markers: {', '.join(report.metadata_markers) or 'none found'}")
    if report.recommended_recipe is not None:
        console.print(f"  Recommended recipe: {report.recommended_recipe}")
    for caveat in report.caveats:
        console.print(f"  - {caveat}")


@cmd_audio.command("metadata")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--check", is_flag=True, help="Check for AI metadata (don't modify).")
@click.option("--remove", is_flag=True, help="Remove AI metadata.")
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output audio path (default: <source_stem>_clean<suffix>).",
)
@click.option("--keep-standard/--remove-all", default=True, help="Keep standard metadata.")
@click.option("--json", "as_json", is_flag=True, help="Emit the report or result as JSON.")
def cmd_audio_metadata(
    source: Path,
    check: bool,
    remove: bool,
    output: Path | None,
    keep_standard: bool,
    as_json: bool,
) -> None:
    """Check or remove AI metadata without re-encoding audio samples."""
    from dataclasses import asdict

    from remove_ai_watermarks.audio import inspect_audio_metadata, remove_audio_metadata

    try:
        report = inspect_audio_metadata(source)
    except (OSError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)

    if check or not remove:
        if as_json and not remove:
            click.echo(json.dumps(asdict(report), indent=2, default=str))
            return
        if not as_json:
            _banner()
            _print_metadata_report(source, report.has_ai_metadata, report.markers)
        if not remove:
            return

    try:
        result = remove_audio_metadata(source, output, keep_standard=keep_standard, _detected_metadata=report.markers)
    except (OSError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)

    if as_json:
        click.echo(json.dumps(asdict(result), indent=2, default=str))
        if result.remaining:
            raise SystemExit(1)
        return
    _banner()
    if result.remaining:
        console.print(
            f"  FAILED: {len(result.remaining)} AI metadata marker(s) could not be removed; "
            f"nothing was written to {result.output}"
        )
        console.print(f"    still present: {', '.join(sorted(result.remaining))}")
        raise SystemExit(1)
    console.print(f"  AI metadata stripped -> {result.output}")
    _print_metadata_not_a_clean_verdict()


@cmd_audio.command("invisible")
@_audio_method_options
@_audio_scheme_option
@_audio_permission_options
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output WAV, FLAC, MP3, M4A, OGG, OGA, Opus, AAC, or MKA, default SOURCE_processed.wav.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Force processing even without a local source-positive match or when final decoder/quality checks fail.",
)
@click.option(
    "--verify/--no-verify",
    default=True,
    show_default=True,
    help="Check selected compatible models before and after; disabling requires --allow-unverified or --force.",
)
@click.option(
    "--stream", type=click.IntRange(min=0), default=0, show_default=True, help="Audio track ordinal, starting at zero."
)
@click.option(
    "--low-memory",
    is_flag=True,
    help="Evict cached neural audio models and empty GPU/MPS caches after processing.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the result as JSON.")
def cmd_audio_invisible(
    source: Path,
    output: Path | None,
    force: bool,
    allow_unverified: bool,
    verify: bool,
    stream: int,
    low_memory: bool,
    as_json: bool,
    method: AudioMethod,
    vocoder_device: AudioDevice,
    vendor: AudioVendor,
    scheme: AudioScheme,
) -> None:
    """Apply an audio processing profile, keeping verification explicit."""
    from dataclasses import asdict

    from remove_ai_watermarks.audio import remove_audio_invisible

    target = output if output is not None else source.with_name(f"{source.stem}_processed.wav")
    try:
        inv_extra: dict[str, Any] = {"low_memory": True} if low_memory else {}
        result = remove_audio_invisible(
            source,
            target,
            force=force,
            allow_unverified=allow_unverified,
            verify=verify,
            stream=stream,
            method=method,
            vocoder_device=vocoder_device,
            vendor=vendor,
            scheme=scheme,
            **inv_extra,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)
    if as_json:
        click.echo(json.dumps(asdict(result), indent=2, default=str))
    else:
        _banner()
        if result.skipped:
            console.print("  No compatible source-positive audio check was found; no output was written.")
            console.print("  Use --allow-unverified (or --force) for unverified processing.")
        else:
            console.print(f"  Audio: {result.frames_processed} frames -> {result.output}")
            console.print(f"  Processing method: {result.method}")
            if result.verified_removed is True:
                console.print(
                    f"  Compatible {_audio_check_label(scheme)} signals: NOT DETECTED in saved output "
                    "(source-positive check)"
                )
            elif result.verified_removed is False:
                console.print(
                    f"  Compatible {_audio_check_label(scheme)} signals: STILL DETECTED; failed removal candidate"
                )
            else:
                console.print("  Audio watermark removal: UNVERIFIED")
            if result.fidelity is not None:
                console.print(f"  Delivered RMS error against decoded source: {result.fidelity.rms_error:.6g}")
                if result.fidelity.snr_db is not None:
                    console.print(f"  Delivered SNR against decoded source: {result.fidelity.snr_db:.2f} dB")
        caveats = result.before.caveats + (() if result.after is None else result.after.caveats)
        for caveat in dict.fromkeys(caveats):
            console.print(f"  - {caveat}")
    if result.skipped:
        raise SystemExit(EXIT_NO_INVISIBLE_SIGNAL)
    if result.verified_removed is False:
        raise SystemExit(1)


@cmd_audio.command("all")
@_audio_method_options
@_audio_scheme_option
@_audio_permission_options
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output audio path (default: <source_stem>_clean<suffix>).",
)
@click.option(
    "--invisible/--no-invisible",
    default=False,
    help="Opt into compatible audio-watermark inspection and removal.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Force audio processing when --invisible is set even if unverified or failing final decoder/quality checks.",
)
@click.option(
    "--verify/--no-verify",
    default=True,
    show_default=True,
    help="Check selected compatible models before and after when --invisible is set.",
)
@click.option(
    "--stream", type=click.IntRange(min=0), default=0, show_default=True, help="Audio track ordinal, starting at zero."
)
@click.option("--keep-standard/--remove-all", default=True, help="Keep standard metadata.")
@click.option(
    "--low-memory",
    is_flag=True,
    help="Evict cached neural audio models and empty GPU/MPS caches after processing.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the result as JSON.")
def cmd_audio_all(
    source: Path,
    output: Path | None,
    invisible: bool,
    force: bool,
    allow_unverified: bool,
    verify: bool,
    stream: int,
    keep_standard: bool,
    low_memory: bool,
    as_json: bool,
    method: AudioMethod,
    vocoder_device: AudioDevice,
    vendor: AudioVendor,
    scheme: AudioScheme,
) -> None:
    """Remove AI metadata and optionally clean compatible audio watermarks."""

    from remove_ai_watermarks.audio import remove_audio_all

    try:
        all_extra: dict[str, Any] = {"low_memory": True} if low_memory else {}
        result = remove_audio_all(
            source,
            output,
            include_invisible=invisible,
            force=force,
            allow_unverified=allow_unverified,
            verify=verify,
            stream=stream,
            method=method,
            scheme=scheme,
            vocoder_device=vocoder_device,
            vendor=vendor,
            keep_standard=keep_standard,
            **all_extra,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)

    if as_json:
        _emit_json_result(result)
        return

    _banner()
    _exit_if_metadata_survived(result)
    console.print(f"  AI metadata: stripped -> {result.output}")
    if result.invisible_applied and result.invisible_result is not None:
        console.print(f"  Audio watermark: processed ({result.invisible_result.method})")
    elif invisible:
        console.print("  Audio watermark: no compatible source-positive signal found; audio preserved")
    else:
        _print_metadata_not_a_clean_verdict()


@cmd_audio.command("batch")
@_audio_method_options
@_audio_scheme_option
@_audio_permission_options
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: <directory>_clean).",
)
@click.option(
    "--mode",
    type=click.Choice(["all", "metadata"]),
    default="all",
    show_default=True,
    help="Audio batch processing mode.",
)
@click.option(
    "--invisible/--no-invisible",
    default=False,
    help="Opt into compatible audio-watermark inspection and removal in all mode.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Force audio processing when --invisible is set even if unverified or failing final decoder/quality checks.",
)
@click.option(
    "--verify/--no-verify",
    default=True,
    show_default=True,
    help="Check selected compatible models before and after when --invisible is set.",
)
@click.option("--keep-standard/--remove-all", default=True, help="Keep standard metadata.")
@click.option(
    "--low-memory",
    is_flag=True,
    help="Evict cached neural audio models and empty GPU/MPS caches after each file.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the batch summary as JSON.")
def cmd_audio_batch(
    directory: Path,
    output_dir: Path | None,
    mode: Literal["all", "metadata"],
    invisible: bool,
    force: bool,
    allow_unverified: bool,
    verify: bool,
    keep_standard: bool,
    low_memory: bool,
    as_json: bool,
    method: AudioMethod,
    vocoder_device: AudioDevice,
    vendor: AudioVendor,
    scheme: AudioScheme,
) -> None:
    """Process every supported audio file in a directory."""
    from dataclasses import asdict

    from remove_ai_watermarks.audio import remove_audio_batch

    try:
        batch_extra: dict[str, Any] = {"low_memory": True} if low_memory else {}
        result = remove_audio_batch(
            directory,
            output_dir,
            mode=mode,
            include_invisible=invisible,
            force=force,
            allow_unverified=allow_unverified,
            verify=verify,
            method=method,
            scheme=scheme,
            vocoder_device=vocoder_device,
            vendor=vendor,
            keep_standard=keep_standard,
            **batch_extra,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)

    if as_json:
        click.echo(json.dumps(asdict(result), indent=2, default=str))
        if not result.items:
            raise SystemExit(EXIT_NOTHING_PROCESSED)
        if result.failed:
            raise SystemExit(1)
        return

    _banner()
    if not result.items:
        console.print(f"  No supported audio files found in {directory}; nothing was processed")
        raise SystemExit(EXIT_NOTHING_PROCESSED)
    for item in result.items:
        if item.error is not None:
            console.print(f"  FAILED {item.source.name}: {item.error}")
        elif item.changed:
            detail = " (audio watermark processed)" if item.invisible_applied else ""
            console.print(f"  Processed {item.source.name}{detail} -> {item.output}")
        else:
            console.print(f"  Completed {item.source.name}; no supported signal found -> {item.output}")
    console.print(
        f"  Batch complete: {result.processed} processed, {result.failed} failed -> {result.output_directory}"
    )
    if result.failed:
        raise SystemExit(1)


def _video_encoder_option(f: Any) -> Any:
    from remove_ai_watermarks._internal.constants import VIDEO_ENCODERS

    return click.option(
        "--encoder",
        type=click.Choice(list(VIDEO_ENCODERS)),
        default="software",
        show_default=True,
        help="FFmpeg video encoder backend (auto prefers nvenc or videotoolbox when available).",
    )(f)


def _video_visible_options(f: Any) -> Any:
    """Apply the shared visible-video detector and fill options."""
    f = click.option(
        "--temporal-consistency/--no-temporal-consistency",
        default=True,
        help="Motion-align adjacent accepted fills to reduce frame-to-frame flicker.",
    )(f)
    f = click.option(
        "--backend",
        type=click.Choice(["auto", "cv2", "migan", "lama"]),
        default="auto",
        show_default=True,
        help="Per-frame visible-fill backend.",
    )(f)
    return click.option(
        "--mark",
        type=click.Choice(["auto", *VIDEO_VISIBLE_MARKS]),
        default="auto",
        help="Visible AI mark to remove. Auto scans every supported provider in one decode pass.",
    )(f)


# click.Choice is generic only since Click 8.2; subscripting it at runtime breaks 8.0 and 8.1.
if TYPE_CHECKING:
    _StrChoice = click.Choice[str]
else:
    _StrChoice = click.Choice


class _VideoProfileChoice(_StrChoice):
    """Advertise canonical video profiles while silently normalizing legacy *-experimental aliases."""

    def convert(self, value: Any, param: click.Parameter | None, ctx: click.Context | None) -> str:
        from remove_ai_watermarks._internal.constants import VIDEO_PROFILE_ALIASES

        if isinstance(value, str) and value in VIDEO_PROFILE_ALIASES:
            value = VIDEO_PROFILE_ALIASES[value]
        return str(super().convert(value, param, ctx))


def _video_invisible_options(f: Any) -> Any:
    """Apply the shared invisible-video removal options."""
    f = click.option(
        "--low-memory",
        is_flag=True,
        help="Evict cached neural models and empty GPU/MPS caches between stages and files.",
    )(f)
    f = click.option(
        "--profile",
        type=_VideoProfileChoice(list(VIDEO_INVISIBLE_PROFILES)),
        default="auto",
        show_default=True,
        help="Video-pixel profile. 'auto' routes ByteDance/Seedance and SynthID clips automatically.",
    )(f)
    f = click.option(
        "--quality",
        type=click.Choice(["delivery", "master"]),
        default="delivery",
        show_default=True,
        help="Output quality; master requires seedance, wan21-synthid, or wan21-seedance.",
    )(f)
    f = click.option(
        "--device",
        type=click.Choice(["auto", "cuda", "mps", "cpu"]),
        default="auto",
        show_default=True,
        help="VAE inference device.",
    )(f)
    f = click.option("--seed", type=int, default=0, show_default=True, help="SynthID noise seed.")(f)
    f = click.option(
        "--batch-size",
        type=click.IntRange(min=1),
        default=4,
        show_default=True,
        help="SynthID inference batch size; Seedance uses a fixed batch size.",
    )(f)
    f = click.option(
        "--fps",
        type=click.FloatRange(min=1.0),
        default=None,
        help="Optional SynthID output frame-rate cap (default: preserve source frame rate).",
    )(f)
    return click.option(
        "--noise-std",
        type=click.FloatRange(min=0.0, max=1.0),
        default=DEFAULT_VIDEO_SYNTHID_NOISE_STD,
        show_default=True,
        help="SynthID shared latent-noise strength. Higher values change more detail.",
    )(f)


def _video_audio_invisible_options(f: Any) -> Any:
    """Apply optional multi-stream audio-watermark options to video all / video batch."""
    f = _audio_vendor_option(
        f,
        flag="--audio-vendor",
        help_text="Known audio vendor when metadata was stripped; enables wideband audio scrubbing.",
    )
    f = click.option(
        "--audio-stream",
        "audio_streams",
        type=click.IntRange(min=0),
        multiple=True,
        help=(
            "Restrict --audio-invisible inspection/processing to specific zero-based "
            "audio stream ordinals (repeatable)."
        ),
    )(f)
    f = _audio_permission_options(f, prefix="--audio-")
    f = click.option(
        "--audio-force",
        is_flag=True,
        help=(
            "Force audio processing when --audio-invisible is set even if unverified or failing "
            "final decoder/quality checks."
        ),
    )(f)
    f = click.option(
        "--audio-method",
        type=click.Choice(list(AUDIO_METHODS)),
        default=AUDIO_METHODS[0],
        show_default=True,
        help="Audio watermark removal method when --audio-invisible is enabled.",
    )(f)
    f = _audio_scheme_option(f, flag="--audio-scheme")
    return click.option(
        "--audio-invisible/--no-audio-invisible",
        default=None,
        help="Inspect and clean audio watermarks across all audio streams (automatic when --invisible is enabled).",
    )(f)


@main.group("video")
def cmd_video() -> None:
    """Process AI watermarks in video files."""


@cmd_video.group("message")
def cmd_video_message() -> None:
    """Inspect or disrupt an independently known public-model watermark message."""


def _video_message_options(func: Any) -> Any:
    func = click.option(
        "--reference",
        required=True,
        help="Independent encoder message hex (64 hex digits for videoseal/pixelseal, 256 for chunkyseal).",
    )(func)
    return click.option(
        "--scheme", type=click.Choice(list(VIDEO_MESSAGE_SCHEMES)), default=VIDEO_MESSAGE_SCHEMES[0], show_default=True
    )(func)


@cmd_video_message.command("identify")
@_video_message_options
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit hash-bound known-message evidence as JSON.")
def cmd_video_message_identify(
    source: Path, reference: str, scheme: Literal["videoseal", "pixelseal", "chunkyseal"], as_json: bool
) -> None:
    """Compare all video frames with an independently known encoder message."""
    from dataclasses import asdict

    from remove_ai_watermarks.video_messages import identify_video_message

    try:
        report = identify_video_message(source, reference_hex=reference, scheme=scheme)
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)
    if as_json:
        click.echo(json.dumps(asdict(report), indent=2, default=str))
    else:
        console.print(f"  Public {scheme} known message: {report.status}")
        for caveat in report.caveats:
            console.print(f"  - {caveat}")


@cmd_video_message.command("detect")
@click.option(
    "--scheme",
    type=click.Choice(list(VIDEO_MESSAGE_SCHEMES)),
    default=VIDEO_MESSAGE_SCHEMES[0],
    show_default=True,
)
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit blind presence evidence as JSON.")
def cmd_video_message_detect(
    source: Path,
    scheme: Literal["videoseal", "pixelseal", "chunkyseal"],
    as_json: bool,
) -> None:
    """Check a video for blind VideoSeal, PixelSeal, or ChunkySeal presence without a known hex key."""
    from dataclasses import asdict

    from remove_ai_watermarks.video_messages import detect_video_watermark_presence

    try:
        report = detect_video_watermark_presence(source, scheme=scheme)
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)
    if as_json:
        click.echo(json.dumps(asdict(report), indent=2, default=str))
    else:
        console.print(f"  Public {scheme} blind presence: {report.status}")
        if report.decoded_hex is not None:
            console.print(f"  Recovered payload hex: {report.decoded_hex}")
        for caveat in report.caveats:
            console.print(f"  - {caveat}")


@cmd_video_message.command("remove")
@_video_message_options
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output MP4, MOV, M4V, MKV, WebM, AVI, or FLV.",
)
@click.option(
    "--method",
    type=click.Choice(list(VIDEO_MESSAGE_METHODS)),
    default=VIDEO_MESSAGE_METHODS[0],
    show_default=True,
)
@click.option("--noise-std", type=click.FloatRange(0, 1), help="Explicit VAE noise; requires --method vae.")
@click.option("--long-side", type=click.IntRange(min=8), default=DEFAULT_VIDEO_MESSAGE_LONG_SIDE, show_default=True)
@click.option(
    "--device",
    type=click.Choice(list(VIDEO_MESSAGE_DEVICES)),
    default=VIDEO_MESSAGE_DEVICES[0],
    show_default=True,
)
@click.option("--force", is_flag=True, help="Permit a final unverified or still-matching candidate.")
@click.option(
    "--verify/--no-verify", default=True, show_default=True, help="Saved-file checks; disabling requires --force."
)
@click.option("--json", "as_json", is_flag=True, help="Emit the result and delivered-file quality as JSON.")
def cmd_video_message_remove(
    source: Path,
    output: Path | None,
    reference: str,
    scheme: Literal["videoseal", "pixelseal", "chunkyseal"],
    method: Literal["auto", "codec", "vae"],
    noise_std: float | None,
    long_side: int,
    device: str,
    force: bool,
    verify: bool,
    as_json: bool,
) -> None:
    """Process a known target, verifying the delivered file before publication."""
    from dataclasses import asdict

    from remove_ai_watermarks.video_messages import remove_video_message

    target = output or source.with_name(source.stem + "_message_processed.mp4")
    try:
        result = remove_video_message(
            source,
            target,
            reference_hex=reference,
            scheme=scheme,
            method=method,
            noise_std=noise_std,
            long_side=long_side,
            device=device,
            force=force,
            verify=verify,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)
    if as_json:
        click.echo(json.dumps(asdict(result), indent=2, default=str, allow_nan=False))
    else:
        console.print(f"  Known-message processing: {'skipped' if result.skipped else result.output}")
        console.print(f"  Verified known-target disruption: {result.verified_removed}")
        if result.quality:
            console.print(f"  Delivered SSIM: {result.quality['source_ssim']}; method: {result.method}")
        console.print("  Scope covers the known public-model message. Other watermarks remain unverified.")
    if result.skipped:
        raise SystemExit(EXIT_NO_INVISIBLE_SIGNAL)
    if result.after and result.after.status == "matched":
        raise SystemExit(1)


@cmd_video.command("audio")
@_audio_method_options
@_audio_scheme_option
@_audio_permission_options
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help=(
        "Output MKV/MOV/AVI with PCM, MP4 with AAC (also M4V/FLV), or WebM with Opus, "
        "default SOURCE_audio_processed.mkv."
    ),
)
@click.option(
    "--stream",
    "streams",
    type=click.IntRange(min=0),
    multiple=True,
    help=(
        "Zero-based audio stream ordinal to inspect/clean (repeatable; default: inspect all tracks "
        "and clean every watermarked track)."
    ),
)
@click.option(
    "--force",
    is_flag=True,
    help="Force processing even without a local source-positive match or when final decoder/quality checks fail.",
)
@click.option(
    "--verify/--no-verify",
    default=True,
    show_default=True,
    help="Verify selected compatible models; disabling requires --allow-unverified or --force.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the delivered-video report as JSON.")
def cmd_video_audio(
    source: Path,
    output: Path | None,
    streams: tuple[int, ...],
    force: bool,
    allow_unverified: bool,
    verify: bool,
    as_json: bool,
    method: AudioMethod,
    vocoder_device: AudioDevice,
    vendor: AudioVendor,
    scheme: AudioScheme,
) -> None:
    """Process one or all audio tracks while preserving encoded video and untouched tracks."""
    from dataclasses import asdict

    from remove_ai_watermarks.video_audio import remove_video_audio, remove_video_audio_all_streams

    streams = tuple(dict.fromkeys(streams))
    use_multi = len(streams) != 1
    target = output if output is not None else source.with_name(f"{source.stem}_audio_processed.mkv")
    try:
        outcome: Any = (
            remove_video_audio_all_streams(
                source,
                target,
                force=force,
                allow_unverified=allow_unverified,
                verify=verify,
                method=method,
                vocoder_device=vocoder_device,
                vendor=vendor,
                scheme=scheme,
                streams=streams or None,
            )
            if use_multi
            else remove_video_audio(
                source,
                target,
                stream=streams[0],
                force=force,
                allow_unverified=allow_unverified,
                verify=verify,
                method=method,
                vocoder_device=vocoder_device,
                vendor=vendor,
                scheme=scheme,
            )
        )
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        _verification_error(exc, as_json=as_json)
    if as_json:
        click.echo(json.dumps(asdict(outcome), indent=2, default=str))
    else:
        status = (
            "NOT DETECTED in saved output"
            if outcome.verified_removed is True
            else ("STILL DETECTED" if outcome.verified_removed is False else "UNVERIFIED")
        )
        if use_multi:
            if outcome.skipped:
                console.print("No compatible source-positive audio signal across streams; no output written.")
            else:
                tracks = ", ".join(map(str, outcome.processed_ordinals))
                console.print(f"Processed audio track(s) {tracks}: {outcome.output}")
                console.print(f"Compatible {_audio_check_label(scheme)} checks: {status}")
            caveats: tuple[str, ...] = tuple(outcome.caveats)
        else:
            console.print(
                "No compatible source-positive audio signal; no output written."
                if outcome.skipped
                else f"Processed audio track {streams[0]}: {outcome.output}"
            )
            console.print(f"Compatible {_audio_check_label(scheme)} checks: {status}")
            console.print(f"Processing method: {outcome.method}")
            extra_caveats = outcome.before.caveats + (() if outcome.after is None else outcome.after.caveats)
            caveats = tuple(dict.fromkeys((*outcome.caveats, *extra_caveats)))
        for caveat in caveats:
            console.print(f"  - {caveat}")
    if outcome.skipped:
        raise SystemExit(EXIT_NO_INVISIBLE_SIGNAL)
    if outcome.verified_removed is False:
        raise SystemExit(1)


@cmd_video.command("identify")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--no-visible", is_flag=True, help="Skip visible-mark detection; inspect metadata only.")
@click.option("--audio/--no-audio", default=False, help="Inspect audio streams with compatible public decoders.")
@_audio_scheme_option(flag="--audio-scheme")
@click.option(
    "--invisible/--no-invisible",
    default=False,
    help="Inspect video frames for blind VideoSeal, PixelSeal, or ChunkySeal watermarks.",
)
@click.option(
    "--invisible-scheme",
    type=click.Choice(["auto", *VIDEO_MESSAGE_SCHEMES]),
    default="auto",
    show_default=True,
    help="Public video watermark decoder(s) to check when --invisible is set.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the report as JSON.")
def cmd_video_identify(
    source: Path,
    no_visible: bool,
    audio: bool,
    audio_scheme: AudioScheme,
    invisible: bool,
    invisible_scheme: Literal["auto", "videoseal", "pixelseal", "chunkyseal"],
    as_json: bool,
) -> None:
    """Identify supported provenance, visible AI marks, and optional public invisible marks in video."""
    from dataclasses import asdict

    from remove_ai_watermarks.video import identify_video

    try:
        report = identify_video(
            source,
            check_visible=not no_visible,
            check_audio=audio,
            audio_scheme=audio_scheme,
            check_invisible=invisible,
            invisible_scheme=invisible_scheme,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        click.echo(json.dumps(asdict(report), default=str, indent=2))
        return

    _banner()
    verdict = "AI-generated" if report.is_ai_generated else "unknown"
    console.print(f"  Verdict: {verdict}  (confidence: {report.confidence})")
    console.print(f"  Platform: {report.platform or 'undetermined'}")
    if report.visible_mark is not None:
        mark_label = (
            ", ".join(report.visible_marks) if len(getattr(report, "visible_marks", ())) > 1 else report.visible_mark
        )
        console.print(
            f"  Visible mark: {mark_label} ({report.visible_detected_frames}/{report.total_frames} stable frames)"
        )
    else:
        console.print("  Visible mark: none found" if not no_visible else "  Visible mark: not checked")
    if report.metadata_markers:
        console.print(f"  AI metadata markers: {', '.join(sorted(report.metadata_markers))}")
    else:
        console.print("  AI metadata markers: none found")
    if audio:
        if report.audio_streams:
            statuses = ", ".join(f"stream {i}={s.watermark_status}" for i, s in enumerate(report.audio_streams))
            console.print(f"  Audio streams: {statuses}")
        else:
            console.print("  Audio streams: none found")
    if invisible:
        inv_details = (
            ", ".join(f"{d.scheme}={d.status}" for d in report.invisible_detections)
            or report.invisible_watermark_status
        )
        console.print(f"  Public frame watermark checks: {inv_details}")
    else:
        console.print("  Public frame watermark checks: not checked")
    if report.recommended_recipe is not None:
        console.print(f"  Recommended recipe: {report.recommended_recipe}")
    if report.invisible_watermark_hints:
        console.print(f"  Invisible watermark hints: {', '.join(report.invisible_watermark_hints)}")
    if report.caveats:
        console.print("  Caveats:")
        for caveat in report.caveats:
            console.print(f"  - {caveat}")


@cmd_video.command("metadata")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--check", is_flag=True, help="Check for AI metadata (don't modify).")
@click.option("--remove", is_flag=True, help="Remove AI metadata.")
@_video_output_option
@click.option("--keep-standard/--remove-all", default=True, help="Keep standard metadata.")
@click.option("--json", "as_json", is_flag=True, help="Emit the metadata report or strip result as JSON.")
def cmd_video_metadata(
    source: Path,
    check: bool,
    remove: bool,
    output: Path | None,
    keep_standard: bool,
    as_json: bool,
) -> None:
    """Check or remove AI metadata without transcoding video streams."""
    from dataclasses import asdict

    from remove_ai_watermarks.video import inspect_video_metadata, remove_video_metadata

    if not as_json:
        _banner()
    if check or not remove:
        try:
            report = inspect_video_metadata(source)
        except (OSError, ValueError) as e:
            raise click.ClickException(str(e)) from e
        if as_json and not remove:
            click.echo(json.dumps(asdict(report), indent=2, default=str))
            return
        if not as_json:
            _print_metadata_report(source, report.has_ai_metadata, report.markers)
        if not remove:
            return

    try:
        result = remove_video_metadata(source, output, keep_standard=keep_standard)
    except (OSError, RuntimeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        click.echo(json.dumps(asdict(result), indent=2, default=str))
        if result.remaining:
            raise SystemExit(1)
        return
    if result.remaining:
        console.print(
            f"  FAILED: {len(result.remaining)} AI metadata marker(s) could not be removed; "
            f"nothing was written to {result.output}"
        )
        console.print(f"    still present: {', '.join(sorted(result.remaining))}")
        raise SystemExit(1)
    console.print(f"  AI metadata stripped -> {result.output}")
    _print_metadata_not_a_clean_verdict()


def _video_profile_label(profile: str) -> str:
    """Name the selected recipe without implying a runtime detector verdict."""
    from remove_ai_watermarks.video_seedance import SEEDANCE_EXPERIMENTAL_PROFILE

    labels = {
        "seedance": "the Seedance profile",
        "seedance-experimental": "the Seedance profile",
        SEEDANCE_EXPERIMENTAL_PROFILE: "the Seedance profile",
        "wan21-synthid": "the 3D Wan 2.1 SynthID profile",
        "wan21-synthid-experimental": "the 3D Wan 2.1 SynthID profile",
        "wan21-seedance": "the 3D Wan 2.1 Seedance profile",
        "wan21-seedance-experimental": "the 3D Wan 2.1 Seedance profile",
    }
    return labels.get(profile, "the calibrated SynthID-removal profile")


def _print_video_audio_unverified() -> None:
    """Report the copied-audio boundary without claiming a watermark verdict."""
    console.print("  Audio watermark: UNVERIFIED; source audio copied unchanged if present")


def _print_video_audio_status(
    audio_status: Any,
    processed_streams: tuple[int, ...] = (),
    verification_scope: tuple[str, ...] = (),
    quality_passed: bool | None = None,
) -> None:
    """Report the audio disposition and public-decoder scope on video outputs."""
    if audio_status is None:
        _print_video_audio_unverified()
        return
    scope_suffix = (
        f" (public decoders: {', '.join(verification_scope)}; "
        "proprietary audio schemes such as SynthID are not checked locally)"
        if verification_scope
        else " (proprietary audio schemes such as SynthID are not checked locally)"
    )
    quality_suffix = "; WARNING: delivered audio failed minimum quality gate" if quality_passed is False else ""
    if audio_status.stream_action == "absent":
        console.print("  Audio watermark: ABSENT; source has no audio streams")
    elif audio_status.stream_action == "processed":
        tracks = ", ".join(map(str, processed_streams))
        console.print(
            f"  Audio watermark: {audio_status.watermark_status.upper()}; "
            f"processed audio stream(s) {tracks}{scope_suffix}{quality_suffix}"
        )
    elif audio_status.watermark_status == "not_detected":
        console.print(
            f"  Audio watermark: NOT DETECTED under compatible checks{scope_suffix}; "
            "source audio copied unchanged if present"
        )
    else:
        _print_video_audio_unverified()
    for caveat in getattr(audio_status, "caveats", ()):
        console.print(f"  Audio note: {caveat}")


@cmd_video.command("invisible")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_video_output_option
@_video_invisible_options
@_video_encoder_option
@click.option(
    "--audio-invisible/--no-audio-invisible",
    default=None,
    help=(
        "Clean SynthID or compatible audio watermarks on the output audio track(s) when present (automatic by default)."
    ),
)
@_audio_vendor_option(flag="--audio-vendor", help_text="Known audio vendor when metadata was stripped.")
@click.option(
    "--audio-stream",
    "audio_streams",
    type=click.IntRange(min=0),
    multiple=True,
    help="Restrict audio processing to specific zero-based audio stream ordinals (repeatable).",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the regeneration result as JSON.")
def cmd_video_invisible(
    source: Path,
    output: Path | None,
    profile: VideoInvisibleProfile,
    quality: Literal["delivery", "master"],
    noise_std: float,
    fps: float | None = None,
    low_memory: bool = False,
    batch_size: int = 4,
    seed: int = 0,
    device: str = "auto",
    encoder: str = "software",
    audio_invisible: bool | None = None,
    audio_vendor: AudioVendor = "auto",
    audio_streams: tuple[int, ...] = (),
    as_json: bool = False,
) -> None:
    """Regenerate video pixels with an explicitly selected profile."""

    from remove_ai_watermarks.video import UnknownVideoSourceError, remove_video_invisible

    if not as_json:
        _banner()
        console.print(f"  Regenerating {source.name} with the {profile} profile...")
    try:
        inv_extra: dict[str, Any] = {"low_memory": True} if low_memory else {}
        if encoder != "software":
            inv_extra["encoder"] = encoder
        if audio_invisible is not None:
            inv_extra["include_audio_invisible"] = audio_invisible
        if audio_vendor != "auto":
            inv_extra["audio_vendor"] = audio_vendor
        if audio_streams:
            inv_extra["audio_streams"] = audio_streams
        result = remove_video_invisible(
            source,
            output,
            profile=profile,
            quality=quality,
            noise_std=noise_std,
            fps=fps,
            batch_size=batch_size,
            seed=seed,
            device=device,
            **inv_extra,
        )
    except UnknownVideoSourceError as e:
        click.echo(f"  {e} No output written.", err=True)
        raise SystemExit(EXIT_NO_INVISIBLE_SIGNAL) from e
    except (OSError, ImportError, RuntimeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        _emit_json_result(result)
        return
    _exit_if_metadata_survived(result)
    console.print(
        f"  Video pixels: regenerated with {_video_profile_label(result.profile)} "
        f"(not a per-file verification): {result.width}x{result.height}, "
        f"{result.total_frames} frames at {result.fps:.4g} fps -> {result.output}"
    )
    _print_video_audio_status(
        getattr(result, "audio", None),
        getattr(result, "audio_processed_streams", ()),
        getattr(result, "audio_verification_scope", ()),
        getattr(result, "audio_quality_passed", None),
    )


@cmd_video.command("visible")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_video_output_option
@_video_visible_options
@_video_encoder_option
@click.option("--strip-metadata/--keep-metadata", default=True, help="Strip AI metadata from the transcoded output.")
@click.option("--trim-bumper", is_flag=True, help="Detect and trim a trailing full-screen static AI outro bumper.")
@click.option("--json", "as_json", is_flag=True, help="Emit the visible removal result as JSON.")
def cmd_video_visible(
    source: Path,
    output: Path | None,
    mark: str,
    backend: str,
    temporal_consistency: bool,
    strip_metadata: bool,
    trim_bumper: bool,
    as_json: bool,
    encoder: str = "software",
) -> None:
    """Remove a temporally stable visible AI wordmark from video."""

    from remove_ai_watermarks.video import remove_video_visible

    if not as_json:
        _banner()
        console.print(f"  Scanning {source.name} for a temporally stable {mark} mark...")
    try:
        vis_extra: dict[str, Any] = {}
        if trim_bumper:
            vis_extra["trim_bumper"] = True
        if encoder != "software":
            vis_extra["encoder"] = encoder
        result = remove_video_visible(
            source,
            output,
            mark=mark,
            backend=backend,
            strip_metadata=strip_metadata,
            temporal_consistency=temporal_consistency,
            **vis_extra,
        )
    except (OSError, RuntimeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        _emit_json_result(result, no_output_exit=EXIT_NO_VISIBLE_MARK)
        return
    if result.output is None:
        console.print(f"  No stable {mark} watermark detected; no output written")
        raise SystemExit(EXIT_NO_VISIBLE_MARK)
    _exit_if_metadata_survived(result)
    mark_label = ", ".join(result.marks) if len(getattr(result, "marks", ())) > 1 else result.mark
    console.print(
        f"  Removed {mark_label} watermark from {result.removed_frames}/{result.total_frames} frames -> {result.output}"
    )
    if getattr(result, "trimmed_bumper_frames", 0):
        console.print(f"  Trimmed {result.trimmed_bumper_frames} trailing AI bumper frame(s)")
    _print_video_audio_unverified()


@cmd_video.command("erase")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--region", "regions", multiple=True, required=True, help="x,y,w,h box to erase (repeatable).")
@click.option(
    "--frames",
    default=None,
    help="Inclusive 0-based START:END frame range (default: all frames).",
)
@click.option(
    "--track",
    is_flag=True,
    help="Track moving watermark/object box(es) across video frames from the starting frame.",
)
@_video_output_option
@click.option(
    "--backend",
    type=click.Choice(["auto", "cv2", "migan", "lama"]),
    default="auto",
    show_default=True,
    help="Inpaint backend for unrecovered core pixels.",
)
@click.option("--dilate", type=click.IntRange(min=0), default=3, show_default=True, help="Grow each box in pixels.")
@click.option(
    "--temporal-consistency/--no-temporal-consistency",
    default=True,
    show_default=True,
    help="Enable multi-frame YCrCb unblending, optical-flow clean-plate recovery, and temporal stabilization.",
)
@click.option("--strip-metadata/--keep-metadata", default=True, help="Strip AI metadata from the transcoded output.")
@click.option("--json", "as_json", is_flag=True, help="Emit the result as JSON.")
def cmd_video_erase(
    source: Path,
    regions: tuple[str, ...],
    frames: str | None,
    track: bool,
    output: Path | None,
    backend: str,
    dilate: int,
    temporal_consistency: bool,
    strip_metadata: bool,
    as_json: bool,
) -> None:
    """Erase user-directed (x,y,w,h) region(s) from a video across all or selected frames."""

    from remove_ai_watermarks.video import remove_video_region

    boxes = [_parse_region(r) for r in regions]
    parsed_frames = _parse_frame_range(frames)
    if not as_json:
        _banner()
        console.print(f"  Erasing {len(boxes)} region(s) from {source.name}...")
    try:
        erase_extra: dict[str, Any] = {}
        if track:
            erase_extra["track"] = True
        result = remove_video_region(
            source,
            output,
            regions=boxes,
            frame_range=parsed_frames,
            backend=backend,
            dilate=dilate,
            strip_metadata=strip_metadata,
            temporal_consistency=temporal_consistency,
            **erase_extra,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        _emit_json_result(result)
        return
    _exit_if_metadata_survived(result)
    console.print(
        f"  Erased {len(result.regions)} region(s) across "
        f"{result.erased_frames}/{result.total_frames} frames -> {result.output}"
    )
    _print_video_audio_unverified()


@cmd_video.command("all")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_video_output_option
@_video_visible_options
@click.option(
    "--invisible/--no-invisible",
    default=False,
    help="Opt into lossy video-pixel regeneration with the selected profile.",
)
@_video_invisible_options
@_video_encoder_option
@_video_audio_invisible_options
@click.option("--trim-bumper", is_flag=True, help="Detect and trim a trailing full-screen static AI outro bumper.")
@click.option("--json", "as_json", is_flag=True, help="Emit the complete video cleaning result as JSON.")
def cmd_video_all(
    source: Path,
    output: Path | None,
    mark: str,
    backend: str,
    temporal_consistency: bool,
    invisible: bool | Literal["auto"],
    profile: VideoInvisibleProfile,
    quality: Literal["delivery", "master"],
    noise_std: int | float,
    fps: float | None = None,
    low_memory: bool = False,
    batch_size: int = 4,
    seed: int = 0,
    device: str = "auto",
    audio_invisible: bool | Literal["auto"] | None = None,
    audio_scheme: AudioScheme = "auto",
    audio_method: AudioMethod = "auto",
    audio_force: bool = False,
    audio_allow_unverified: bool = False,
    audio_streams: tuple[int, ...] = (),
    audio_vendor: AudioVendor = "auto",
    trim_bumper: bool | Literal["auto"] = False,
    encoder: str = "software",
    as_json: bool = False,
    source_vendor: str | None = None,
    allow_unknown_source: bool = False,
) -> None:
    """Remove stable visible marks, AI metadata, and optional pixel/audio marks from video."""

    from remove_ai_watermarks.video import remove_video_all

    eff_audio_stage = audio_invisible is not False and (
        bool(audio_invisible) or (audio_invisible is None and bool(invisible)) or audio_vendor != "auto"
    )
    if not as_json:
        _banner()
        stage_parts = ["visible marks"]
        if invisible:
            stage_parts.append(profile)
        if eff_audio_stage:
            stage_parts.append(f"audio ({audio_scheme})")
        stage_parts.append("verified AI metadata")
        stages = " + ".join(stage_parts)
        console.print(f"  Cleaning {source.name}: {stages}...")
    try:
        all_extra: dict[str, Any] = {}
        if trim_bumper:
            all_extra["trim_bumper"] = trim_bumper
        if low_memory:
            all_extra["low_memory"] = True
        if encoder != "software":
            all_extra["encoder"] = encoder
        if source_vendor is not None:
            all_extra["source_vendor"] = source_vendor
        if allow_unknown_source:
            all_extra["allow_unknown_source"] = True
        result = remove_video_all(
            source,
            output,
            mark=mark,
            backend=backend,
            temporal_consistency=temporal_consistency,
            include_invisible=invisible,
            invisible_profile=profile,
            invisible_quality=quality,
            noise_std=float(noise_std),
            fps=fps,
            batch_size=batch_size,
            seed=seed,
            device=device,
            include_audio_invisible=audio_invisible,
            audio_scheme=audio_scheme,
            audio_method=audio_method,
            audio_force=audio_force,
            audio_allow_unverified=audio_allow_unverified,
            audio_vendor=audio_vendor,
            audio_streams=audio_streams or None,
            **all_extra,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        _emit_json_result(result)
        return

    _exit_if_metadata_survived(result)
    if result.visible_mark is None:
        detail = "" if result.invisible_removed else "; pixels preserved"
        console.print(f"  Visible mark: none found{detail}")
    else:
        mark_label = (
            ", ".join(result.visible_marks) if len(getattr(result, "visible_marks", ())) > 1 else result.visible_mark
        )
        console.print(
            f"  Visible mark: removed {mark_label} from {result.visible_removed_frames}/{result.total_frames} frames"
        )
    if getattr(result, "trimmed_bumper_frames", 0):
        console.print(f"  Trimmed {result.trimmed_bumper_frames} trailing AI bumper frame(s)")
    console.print(f"  AI metadata: stripped -> {result.output}")
    if result.invisible_removed:
        resolved_profile = result.invisible_profile or profile
        console.print(
            f"  Video pixels: regenerated with {_video_profile_label(resolved_profile)} (not a per-file verification)"
        )
    elif invisible is True:
        console.print("  Video pixels: not regenerated, the model is unknown; name it with --profile")
    _print_video_audio_status(
        getattr(result, "audio", None),
        getattr(result, "audio_processed_streams", ()),
        getattr(result, "audio_verification_scope", ()),
        getattr(result, "audio_quality_passed", None),
    )


@cmd_video.command("batch")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: <directory>_clean).",
)
@click.option(
    "--mode",
    type=click.Choice(["all", "visible", "metadata"]),
    default="all",
    show_default=True,
    help="Video processing mode.",
)
@_video_visible_options
@click.option(
    "--invisible/--no-invisible",
    default=False,
    help="Opt into lossy video-pixel regeneration with the selected profile in all mode.",
)
@_video_invisible_options
@_video_encoder_option
@_video_audio_invisible_options
@click.option("--json", "as_json", is_flag=True, help="Emit the video batch summary as JSON.")
def cmd_video_batch(
    directory: Path,
    output_dir: Path | None,
    mode: Literal["all", "visible", "metadata"],
    mark: str,
    backend: str,
    temporal_consistency: bool,
    invisible: bool | Literal["auto"],
    profile: VideoInvisibleProfile,
    quality: Literal["delivery", "master"],
    noise_std: float,
    fps: float | None = None,
    low_memory: bool = False,
    batch_size: int = 4,
    seed: int = 0,
    device: str = "auto",
    audio_invisible: bool | Literal["auto"] | None = None,
    audio_scheme: AudioScheme = "auto",
    audio_method: AudioMethod = "auto",
    audio_force: bool = False,
    audio_allow_unverified: bool = False,
    audio_streams: tuple[int, ...] = (),
    audio_vendor: AudioVendor = "auto",
    encoder: str = "software",
    as_json: bool = False,
) -> None:
    """Process every supported video in a directory."""
    from dataclasses import asdict

    from remove_ai_watermarks.video import remove_video_batch

    if not as_json:
        _banner()
        console.print(f"  Processing video directory {directory} in {mode} mode...")
    try:
        batch_extra: dict[str, Any] = {"low_memory": True} if low_memory else {}
        if encoder != "software":
            batch_extra["encoder"] = encoder
        result = remove_video_batch(
            directory,
            output_dir,
            mode=mode,
            mark=mark,
            backend=backend,
            temporal_consistency=temporal_consistency,
            include_invisible=invisible,
            invisible_profile=profile,
            invisible_quality=quality,
            noise_std=noise_std,
            fps=fps,
            batch_size=batch_size,
            seed=seed,
            device=device,
            include_audio_invisible=audio_invisible,
            audio_scheme=audio_scheme,
            audio_method=audio_method,
            audio_force=audio_force,
            audio_allow_unverified=audio_allow_unverified,
            audio_vendor=audio_vendor,
            audio_streams=audio_streams or None,
            **batch_extra,
        )
    except (OSError, ImportError, RuntimeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        click.echo(json.dumps(asdict(result), indent=2, default=str))
        if not result.items:
            raise SystemExit(EXIT_NOTHING_PROCESSED)
        if result.failed:
            raise SystemExit(1)
        return

    if not result.items:
        console.print(f"  No supported videos found in {directory}; nothing was processed")
        raise SystemExit(EXIT_NOTHING_PROCESSED)
    for item in result.items:
        if item.error is not None:
            console.print(f"  FAILED {item.source.name}: {item.error}")
        elif item.changed:
            detail = f" ({item.visible_mark})" if item.visible_mark is not None else ""
            console.print(f"  Processed {item.source.name}{detail} -> {item.output}")
        elif item.mode == "visible":
            console.print(f"  Copied {item.source.name} byte-for-byte -> {item.output}")
        else:
            console.print(f"  Completed {item.source.name}; no supported signal found -> {item.output}")
    console.print(
        f"  Batch complete: {result.processed} processed, {result.failed} failed -> {result.output_directory}"
    )
    if result.invisible_removed:
        console.print(f"  Video pixel regeneration: applied to {result.invisible_removed} file(s)")
    succeeded = [item.audio for item in result.items if item.error is None]
    for status in ("detected", "unverified", "not_detected"):
        audio_cleaned = sum(a.stream_action == "processed" and a.watermark_status == status for a in succeeded)
        if audio_cleaned:
            console.print(
                f"  Audio watermark: {status.upper()}; processed audio stream(s) on {audio_cleaned} file(s) "
                "(proprietary audio schemes such as SynthID are not checked locally)"
            )
    copied_unverified = sum(
        a.stream_action == "copied_if_present" and a.watermark_status == "unverified" for a in succeeded
    )
    if copied_unverified:
        console.print(
            f"  Audio watermark: UNVERIFIED; source audio copied unchanged if present on {copied_unverified} file(s)"
        )
    for caveat in dict.fromkeys(note for a in succeeded for note in a.caveats):
        console.print(f"  Audio note: {caveat}")
    if result.failed:
        raise SystemExit(1)


# ── Text pipeline ──


@main.group("text")
def cmd_text() -> None:
    """Process AI provenance wrappers, character steganography, and token watermarks in text files."""


@cmd_text.command("identify")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit the report as JSON.")
def cmd_text_identify(source: Path, as_json: bool) -> None:
    """Identify C2PA text/HTML wrappers, VSRMark soft bindings, and Unicode steganography in text."""
    from dataclasses import asdict

    from remove_ai_watermarks.text import identify_text

    try:
        report = identify_text(source)
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if as_json:
        click.echo(json.dumps(asdict(report), default=str, indent=2))
        return

    _banner()
    verdict = "AI-generated" if report.is_ai_generated else "unknown"
    console.print(f"  Verdict: {verdict}  (confidence: {report.confidence})")
    console.print(f"  Platform: {report.platform or 'undetermined'}")
    if report.signals:
        console.print(f"  Signals: {', '.join(report.signals)}")
    else:
        console.print("  Signals: none found")
    if report.metadata_markers:
        console.print(f"  AI metadata markers: {', '.join(sorted(report.metadata_markers))}")
    else:
        console.print("  AI metadata markers: none found")
    if report.vsrmark_payload is not None:
        console.print(f"  VSRMark payload: {report.vsrmark_payload}")
    if report.unicode_tags_payload is not None:
        console.print(f"  Unicode Tags payload: {report.unicode_tags_payload}")
    if report.caveats:
        console.print("  Caveats:")
        for caveat in report.caveats:
            console.print(f"  - {caveat}")


@cmd_text.command("metadata")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--check", is_flag=True, help="Check for AI text metadata and steganography (don't modify).")
@click.option("--remove", is_flag=True, help="Remove AI text metadata and steganography.")
@_output_option
def cmd_text_metadata(
    source: Path,
    check: bool,
    remove: bool,
    output: Path | None,
) -> None:
    """Check or remove C2PA text/HTML wrappers, VSRMark soft bindings, and Unicode steganography."""
    from remove_ai_watermarks.text import identify_text, remove_text_metadata

    _banner()
    if not remove:
        try:
            report = identify_text(source)
        except (OSError, UnicodeDecodeError, ValueError) as e:
            raise click.ClickException(str(e)) from e
        _print_metadata_report(source, report.has_ai_metadata, report.metadata_markers)
        return

    try:
        result = remove_text_metadata(source, output)
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if check:
        _print_metadata_report(source, bool(result.detected_markers), result.detected_markers)

    if result.remaining_markers:
        console.print(f"  FAILED: {len(result.remaining_markers)} AI text marker(s) survived in {result.output}")
        console.print(f"    still present: {', '.join(sorted(result.remaining_markers))}")
        raise SystemExit(1)
    console.print(
        f"  Text metadata and steganography stripped ({result.removed_codepoints} codepoint(s) removed) "
        f"-> {result.output}"
    )
    console.print(
        "  Note: stripping character wrappers does not alter statistical token watermarks; "
        "use 'text invisible' or 'text all --invisible' to regenerate prose spans."
    )


_TextBackend = Literal["transformers", "mlx", "ollama", "api"]


class _TextRewriteOptions(TypedDict, total=False):
    seed: int
    allow_partial: bool
    rewriter_backend: Literal["transformers", "mlx"]
    rewriter_model: str
    rewriter: Callable[[str], str]
    document_rewriter: Callable[[tuple[str, ...]], tuple[str, ...]]
    document_validator: Callable[[str, str], bool]
    document_repairer: Callable[[tuple[str, ...], tuple[str, ...]], tuple[str, ...] | None]
    document_refiner: Callable[[tuple[str, ...], tuple[str, ...]], tuple[str, ...] | None]


def _text_rewrite_options(
    backend: _TextBackend,
    model: str | None,
    ollama_url: str | None,
    ollama_timeout: float | None,
    seed: int,
    allow_partial: bool,
    strict_residual: bool,
    rewrite_spans: bool,
    api_url: str | None = None,
    api_key_env: str | None = None,
    api_timeout: float | None = None,
    verifier_model: str | None = None,
) -> _TextRewriteOptions:
    from remove_ai_watermarks.text import default_text_rewriter_model, verify_text_rewrite_facts

    if backend != "api":
        if api_url is not None:
            raise click.UsageError("--api-url requires --rewriter-backend api")
        if api_key_env is not None:
            raise click.UsageError("--api-key-env requires --rewriter-backend api")
        if api_timeout is not None:
            raise click.UsageError("--api-timeout requires --rewriter-backend api")
        if verifier_model is not None:
            raise click.UsageError("--verifier-model requires --rewriter-backend api")
    if backend != "ollama":
        if ollama_url is not None:
            raise click.UsageError("--ollama-url requires --rewriter-backend ollama")
        if ollama_timeout is not None:
            raise click.UsageError("--ollama-timeout requires --rewriter-backend ollama")
        if strict_residual:
            raise click.UsageError("--strict-residual requires --rewriter-backend ollama")
        if rewrite_spans:
            raise click.UsageError("--rewrite-spans requires --rewriter-backend ollama")

    def _guard_unchanged(
        rewriter: Callable[[tuple[str, ...]], tuple[str, ...]], label: str
    ) -> Callable[[tuple[str, ...]], tuple[str, ...]]:
        if allow_partial:
            return rewriter

        def wrapped(original: tuple[str, ...]) -> tuple[str, ...]:
            candidate = rewriter(original)
            if any(left == right for left, right in zip(original, candidate, strict=True)):
                raise RuntimeError(f"{label} returned an unchanged prose span. Use --allow-partial to retain it.")
            return candidate

        return wrapped

    if backend == "api":
        import os

        if not model or not model.strip():
            raise click.UsageError("--rewriter-backend api requires an explicit --rewriter-model")
        if not api_url or not api_url.strip():
            raise click.UsageError("--rewriter-backend api requires an explicit --api-url")
        api_key: str | None = None
        if api_key_env is not None:
            env_name = api_key_env.strip()
            if not env_name:
                raise click.UsageError("--api-key-env must be a nonempty environment variable name")
            api_key = os.environ.get(env_name, "").strip() or None
            if api_key is None:
                raise click.UsageError(f"Environment variable {env_name!r} is not set or empty")

        from remove_ai_watermarks.text import build_text_api_rewriter, is_raiw_rewriter_model

        if verifier_model is None and is_raiw_rewriter_model(model):
            return {
                "allow_partial": allow_partial,
                "rewriter": build_text_api_rewriter(
                    base_url=api_url,
                    model=model,
                    api_key=api_key,
                    max_completion_tokens=2000,
                    timeout=90.0 if api_timeout is None else api_timeout,
                    seed=seed,
                ),
            }

        from remove_ai_watermarks.text_api import build_text_api_verified_rewriter

        callbacks = build_text_api_verified_rewriter(
            base_url=api_url,
            model=model,
            api_key=api_key,
            verifier_model=verifier_model,
            timeout=90.0 if api_timeout is None else api_timeout,
            seed=seed,
        )
        return {
            "allow_partial": allow_partial,
            "document_rewriter": _guard_unchanged(callbacks["document_rewriter"], "Text API"),
            "document_validator": callbacks["document_validator"],
            "document_repairer": callbacks["document_repairer"],
        }
    if backend != "ollama":
        return {
            "seed": seed,
            "allow_partial": allow_partial,
            "rewriter_backend": backend,
            "rewriter_model": default_text_rewriter_model(backend) if model is None else model,
        }
    if not model or not model.strip():
        raise click.UsageError("--rewriter-backend ollama requires an explicit --rewriter-model")
    if strict_residual and allow_partial:
        raise click.UsageError("--strict-residual cannot be combined with --allow-partial")
    base_url = "http://127.0.0.1:11434/v1" if ollama_url is None else ollama_url
    try:
        parsed = urlsplit(base_url)
    except ValueError:
        raise click.UsageError("--ollama-url must be an HTTP URL on a loopback address") from None
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"}:
        raise click.UsageError("--ollama-url must be an HTTP URL on a loopback address")

    from remove_ai_watermarks.text import build_text_api_rewriter, is_raiw_rewriter_model
    from remove_ai_watermarks.text_api import build_text_api_document_rewriters, build_text_api_strict_residual_rewriter

    limit_field = "max_tokens"
    timeout = 185 if ollama_timeout is None else ollama_timeout
    if not strict_residual and not rewrite_spans and is_raiw_rewriter_model(model):
        return {
            "allow_partial": allow_partial,
            "rewriter": build_text_api_rewriter(
                base_url=base_url,
                model=model,
                max_completion_tokens=2000,
                completion_token_field=limit_field,
                timeout=timeout,
                seed=seed,
            ),
        }
    if strict_residual:
        return {
            **build_text_api_strict_residual_rewriter(
                base_url=base_url,
                model=model,
                seed=seed,
                completion_token_field=limit_field,
                timeout=timeout,
                initial_rewrite_style="standard" if rewrite_spans else "sentence",
            )
        }
    rewrite, _ = build_text_api_document_rewriters(
        base_url=base_url,
        model=model,
        rewrite_style="standard" if rewrite_spans else "sentence",
        structured_output=True,
        disable_reasoning=True,
        max_completion_tokens=2048,
        completion_token_field=limit_field,
        timeout=timeout,
        temperature=0,
        seed=seed,
    )

    return {
        "document_rewriter": _guard_unchanged(rewrite, "Local Ollama"),
        "document_validator": verify_text_rewrite_facts,
    }


@cmd_text.command("invisible")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_output_option
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--allow-partial", is_flag=True, help="Keep rejected prose unchanged and report partial regeneration.")
@click.option(
    "--rewriter-backend",
    type=click.Choice(["transformers", "mlx", "ollama", "api"]),
    default="transformers",
    show_default=True,
)
@click.option("--rewriter-model", help="Checkpoint path or model ID for the selected backend.")
@click.option("--ollama-url", help="Local Ollama Chat Completions base URL (default: http://127.0.0.1:11434/v1).")
@click.option(
    "--ollama-timeout",
    type=click.FloatRange(min=0, min_open=True),
    help="Ollama timeout per request in seconds (default: 185).",
)
@click.option("--strict-residual", is_flag=True, help="With Ollama, regenerate retained sentences in a second pass.")
@click.option(
    "--rewrite-spans", is_flag=True, help="With Ollama, allow sentence boundaries to change within prose spans."
)
@click.option("--api-url", help="OpenAI-compatible Chat Completions base URL for --rewriter-backend api.")
@click.option("--api-key-env", help="Environment variable holding the bearer API key for --rewriter-backend api.")
@click.option(
    "--api-timeout",
    type=click.FloatRange(min=0, min_open=True),
    help="API timeout per request in seconds (default: 90).",
)
@click.option(
    "--verifier-model",
    help="Model ID for LLM semantic verification with --rewriter-backend api (default: --rewriter-model).",
)
def cmd_text_invisible(
    source: Path,
    output: Path | None,
    seed: int,
    allow_partial: bool,
    rewriter_backend: _TextBackend,
    rewriter_model: str | None,
    ollama_url: str | None,
    ollama_timeout: float | None,
    strict_residual: bool,
    rewrite_spans: bool,
    api_url: str | None,
    api_key_env: str | None,
    api_timeout: float | None,
    verifier_model: str | None,
) -> None:
    """Remove statistical token watermarks by regenerating unlocked prose spans."""
    from remove_ai_watermarks.text import remove_text_invisible

    _banner()
    console.print(f"  Regenerating unlocked prose spans in {source.name} while locking code, math, and URLs...")
    try:
        result = remove_text_invisible(
            source,
            output,
            **_text_rewrite_options(
                rewriter_backend,
                rewriter_model,
                ollama_url,
                ollama_timeout,
                seed,
                allow_partial,
                strict_residual,
                rewrite_spans,
                api_url=api_url,
                api_key_env=api_key_env,
                api_timeout=api_timeout,
                verifier_model=verifier_model,
            ),
        )
    except (OSError, RuntimeError, UnicodeDecodeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    console.print(
        f"  Prose spans regenerated: {result.rewritten_spans} rewritten, "
        f"{result.locked_spans} locked verbatim ({result.locked_characters} chars) -> {result.output}"
    )
    if result.retained_prose_spans:
        console.print(
            f"  PARTIAL: {result.retained_prose_spans} prose span(s) retained unchanged; "
            "statistical watermark removal is unverified."
        )


@cmd_text.command("all")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_output_option
@click.option(
    "--invisible/--no-invisible",
    default=False,
    help="Opt into span-protected local prose regeneration for statistical token watermarks.",
)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--allow-partial", is_flag=True, help="Keep rejected prose unchanged and report partial regeneration.")
@click.option(
    "--rewriter-backend",
    type=click.Choice(["transformers", "mlx", "ollama", "api"]),
    default="transformers",
    show_default=True,
)
@click.option("--rewriter-model", help="Checkpoint path or model ID for the selected backend.")
@click.option("--ollama-url", help="Local Ollama Chat Completions base URL (default: http://127.0.0.1:11434/v1).")
@click.option(
    "--ollama-timeout",
    type=click.FloatRange(min=0, min_open=True),
    help="Ollama timeout per request in seconds (default: 185).",
)
@click.option("--strict-residual", is_flag=True, help="With Ollama, regenerate retained sentences in a second pass.")
@click.option(
    "--rewrite-spans", is_flag=True, help="With Ollama, allow sentence boundaries to change within prose spans."
)
@click.option("--api-url", help="OpenAI-compatible Chat Completions base URL for --rewriter-backend api.")
@click.option("--api-key-env", help="Environment variable holding the bearer API key for --rewriter-backend api.")
@click.option(
    "--api-timeout",
    type=click.FloatRange(min=0, min_open=True),
    help="API timeout per request in seconds (default: 90).",
)
@click.option(
    "--verifier-model",
    help="Model ID for LLM semantic verification with --rewriter-backend api (default: --rewriter-model).",
)
def cmd_text_all(
    source: Path,
    output: Path | None = None,
    invisible: bool = False,
    seed: int = 0,
    allow_partial: bool = False,
    rewriter_backend: _TextBackend = "transformers",
    rewriter_model: str | None = None,
    ollama_url: str | None = None,
    ollama_timeout: float | None = None,
    strict_residual: bool = False,
    rewrite_spans: bool = False,
    api_url: str | None = None,
    api_key_env: str | None = None,
    api_timeout: float | None = None,
    verifier_model: str | None = None,
) -> None:
    """Strip deterministic text provenance and optionally regenerate prose spans."""
    from remove_ai_watermarks.text import remove_text_all

    if allow_partial and not invisible:
        raise click.UsageError("--allow-partial requires --invisible")
    if strict_residual and not invisible:
        raise click.UsageError("--strict-residual requires --invisible")
    if rewrite_spans and not invisible:
        raise click.UsageError("--rewrite-spans requires --invisible")
    if ollama_timeout is not None and not invisible:
        raise click.UsageError("--ollama-timeout requires --invisible")
    if not invisible and (
        rewriter_backend != "transformers"
        or rewriter_model is not None
        or ollama_url is not None
        or api_url is not None
        or api_key_env is not None
        or api_timeout is not None
        or verifier_model is not None
    ):
        raise click.UsageError("Rewriter backend/model options require --invisible")
    _banner()
    stages = (
        "character provenance + span-protected prose regeneration"
        if invisible
        else "character provenance + C2PA wrappers"
    )
    console.print(f"  Cleaning {source.name}: {stages}...")
    try:
        result = remove_text_all(
            source,
            output,
            include_invisible=invisible,
            **_text_rewrite_options(
                rewriter_backend,
                rewriter_model,
                ollama_url,
                ollama_timeout,
                seed,
                allow_partial,
                strict_residual,
                rewrite_spans,
                api_url=api_url,
                api_key_env=api_key_env,
                api_timeout=api_timeout,
                verifier_model=verifier_model,
            ),
        )
    except (OSError, RuntimeError, UnicodeDecodeError, ValueError) as e:
        raise click.ClickException(str(e)) from e

    if result.remaining_markers:
        console.print(f"  FAILED: {len(result.remaining_markers)} AI text marker(s) survived in {result.output}")
        raise SystemExit(1)
    console.print(
        f"  Text metadata and steganography: stripped ({result.removed_codepoints} codepoint(s) removed) "
        f"-> {result.output}"
    )
    if invisible:
        console.print(
            f"  Prose regeneration: {result.rewritten_spans} span(s) rewritten, "
            f"{result.locked_spans} technical span(s) locked verbatim"
        )
        if result.retained_prose_spans:
            console.print(
                f"  PARTIAL: {result.retained_prose_spans} prose span(s) retained unchanged; "
                "statistical watermark removal is unverified."
            )


# ── Provenance identification ──
@main.command("identify")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--no-visible",
    is_flag=True,
    help="Skip pixel-domain detectors (visible sparkle + invisible watermark); metadata-only.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the report as JSON instead of a table.")
@click.pass_context
def cmd_identify(ctx: click.Context, source: Path, no_visible: bool, as_json: bool) -> None:
    """Identify where an image was made and what watermarks it carries.

    Aggregates supported C2PA, IPTC, EXIF, XMP, generator, visible-mark, and
    optional invisible-watermark signals into one provenance verdict. Absence of
    signals is reported as "unknown", never as "clean" because stripped metadata
    leaves no local proof.
    """
    from dataclasses import asdict

    from remove_ai_watermarks.identify import identify
    from remove_ai_watermarks.text import TEXT_EXTENSIONS
    from remove_ai_watermarks.video import VIDEO_EXTENSIONS

    suffix = source.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        ctx.invoke(
            cmd_video_identify,
            source=source,
            no_visible=no_visible,
            audio=not no_visible,
            audio_scheme="auto",
            as_json=as_json,
        )
        return
    if suffix in AUDIO_EXTENSIONS:
        ctx.invoke(
            cmd_audio_identify,
            source=source,
            no_invisible=no_visible,
            stream=0,
            as_json=as_json,
            scheme="auto",
        )
        return
    if suffix in TEXT_EXTENSIONS:
        ctx.invoke(cmd_text_identify, source=source, as_json=as_json)
        return

    # No _validate_image() here (matching cmd_metadata): Click enforces exists=True,
    # _unreadable_input_exit validates container readability, and identify legitimately
    # inspects GIF/TIFF/DNG/JXL/BMP containers without polluting --json stdout.
    report = identify(source, check_visible=not no_visible, check_invisible=not no_visible)

    if as_json:
        click.echo(json.dumps(asdict(report), default=str, indent=2))
        _unreadable_input_exit(source, after_report=True, to_stderr=True)
        return

    _banner()
    verdict = {True: "AI-generated", False: "not AI", None: "unknown"}[report.is_ai_generated]
    # Sharpen the True verdict when the C2PA source type says the image is a real
    # photo with an AI-composited region rather than a full AI generation, so the
    # caller (and the user) can tell "scrub the whole frame" from "scrub the AI region".
    if report.is_ai_generated and report.ai_source_kind == "enhanced":
        verdict = "AI-enhanced (real content with an AI-composited region)"
    elif report.is_ai_generated and report.ai_source_kind == "generated":
        verdict = "AI-generated (fully synthetic)"
    console.print(f"\n  Verdict: {verdict}  (confidence: {report.confidence})")
    console.print(f"  Platform: {report.platform or 'undetermined'}")
    if report.c2pa_validation is not None:
        validation = report.c2pa_validation
        console.print(
            "  C2PA validation: "
            f"integrity={validation['integrity']}, signature={validation['signature']}, "
            f"signer trust={validation['signer_trust']}, signer validity={validation['signer_validity']}"
        )

    if report.is_ai_generated is None:
        console.print(
            "  No locally-readable AI signal found. This is not the same as 'clean': "
            "metadata is often stripped by re-encoding, screenshots, or upload, and this "
            "package has no local SynthID pixel decoder. See caveats below."
        )

    if report.integrity_clashes:
        console.print("\n  Warning: Integrity clash (provenance signals contradict each other)")
        for clash in report.integrity_clashes:
            console.print(f"  - {clash}")

    if report.watermarks:
        table = Table(show_header=True, header_style="bold", title="Watermarks / provenance markers")
        table.add_column("Marker", style="cyan")
        for wm in report.watermarks:
            table.add_row(wm)
        console.print(table)
    else:
        console.print("  No watermarks or provenance markers found.")

    if report.caveats:
        console.print("\n  Caveats:")
        for c in report.caveats:
            console.print(f"  - {c}")
    _unreadable_input_exit(source, after_report=True)


# ── Multi-provider source-pipeline classification (opt-in, never a tail of identify) ──
@main.command("classify-source")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit the source classification as JSON.")
def cmd_classify_source(source: Path, as_json: bool) -> None:
    """Classify an image's likely AI provider and model version from pixels.

    Runs the abstaining 10-provider source-pipeline classifier and stacked
    Stage-2 version head. This is not provenance and does not detect or verify
    SynthID. identify never starts this command.
    Install: pip install 'remove-ai-watermarks[source-classify]'
    """
    from remove_ai_watermarks import source_classify

    if not source_classify.is_available():
        console.print(
            "Error: the source-classification dependencies are not installed.\n"
            f"  Install them with: pip install {source_classify.SOURCE_CLASSIFY_EXTRA}"
        )
        raise SystemExit(1)

    source = _validate_image(source)
    try:
        result = source_classify.classify_source(source)
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2))
        return

    _banner()
    console.print("\n  Source-pipeline classification (not provenance and not SynthID detection)")
    console.print(f"  Label: {result.label}")
    console.print(f"  Version subfamily: {result.version_subfamily or 'none'}")
    syn_word = "yes" if result.synthetic_detected else "no"
    console.print(f"  Synthetic: {syn_word} ({result.synthetic_probability:.4f})")
    console.print(f"  Reason: {result.reason}")
    console.print(f"  Confidence: {result.confidence:.4f}")
    console.print(f"  Watermark truth: {result.watermark_truth}")
    console.print("  identify is unchanged. This command does not detect SynthID or prove a file is clean.")


_preset_option = click.option(
    "--preset",
    type=click.Choice(list(ALL_PRESETS)),
    default=None,
    help="Cleaning preset: lossless-fast (metadata + fast visible), balanced (auto backend + verified signals), "
    "or deep-clean (full studio pixel/audio regeneration).",
)


def _resolve_preset(
    preset: AllPreset | None,
    *,
    force: bool,
    backend: str,
) -> tuple[bool, str, bool]:
    eff_force = force or preset == "deep-clean"
    lossless_only = preset == "lossless-fast" and not force
    return eff_force, backend, lossless_only


# ── Combined "all" mode ──
@main.command("all")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@_output_option
@_preset_option
@_visible_backend_option
@_visible_sensitivity_option
@_strength_option
@_all_vendor_option
@_pipeline_option
@_seed_option
@_hf_token_option
@_max_resolution_option
@_controlnet_scale_option
@_adaptive_polish_option
@_tile_options
@_force_option
@_cpu_offload_option
@click.pass_context
@_pixels_required
def cmd_all(
    ctx: click.Context,
    source: Path,
    output: Path | None,
    preset: AllPreset | None,
    backend: str,
    sensitivity: str,
    strength: float | None,
    vendor: str | None,
    pipeline: str,
    seed: int | None,
    hf_token: str | None,
    max_resolution: int,
    controlnet_scale: float,
    adaptive_polish: bool | None,
    tile: bool,
    tile_size: int,
    tile_overlap: int,
    force: bool,
    cpu_offload: bool,
) -> None:
    """Remove ALL watermarks: visible + invisible + metadata.

    Runs the full pipeline in order:
      1. Visible watermark removal (Gemini sparkle / text marks, localize -> fill)
      2. Invisible watermark removal (SynthID etc., diffusion regeneration)
      3. AI metadata stripping (EXIF, PNG text, C2PA)

    If invisible watermark deps are not installed, skips step 2 with a warning.
    """
    from remove_ai_watermarks.text import TEXT_PIPELINE_EXTENSIONS
    from remove_ai_watermarks.video import VIDEO_EXTENSIONS, video_vendor_is_known

    eff_force, eff_backend, lossless_only = _resolve_preset(preset, force=force, backend=backend)

    suffix = source.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        mapped_audio_vendor: AudioVendor = vendor if vendor in AUDIO_VENDORS else "auto"  # type: ignore[assignment]
        vid_inv_mode: bool | Literal["auto"] = (
            False if lossless_only else (True if (eff_force or video_vendor_is_known(vendor)) else "auto")
        )
        vid_audio_mode: bool | Literal["auto"] = (
            False if lossless_only else (True if (eff_force or mapped_audio_vendor != "auto") else "auto")
        )
        ctx.invoke(
            cmd_video_all,
            source=source,
            output=output,
            mark="auto",
            backend=eff_backend,
            temporal_consistency=True,
            invisible=vid_inv_mode,
            profile="auto",
            quality="delivery",
            noise_std=DEFAULT_VIDEO_SYNTHID_NOISE_STD,
            fps=None,
            batch_size=4,
            seed=(seed or 0) if vid_inv_mode else 0,
            device="auto",
            audio_invisible=vid_audio_mode,
            audio_scheme="auto",
            audio_method="auto",
            audio_force=eff_force,
            audio_allow_unverified=False,
            audio_streams=(),
            audio_vendor=mapped_audio_vendor,
            trim_bumper="auto" if not lossless_only else False,
            as_json=False,
            source_vendor=None if vendor in (None, "auto") else vendor,
            allow_unknown_source=eff_force,
        )
        return
    if suffix in AUDIO_EXTENSIONS:
        mapped_vendor: AudioVendor = vendor if vendor in AUDIO_VENDORS else "auto"  # type: ignore[assignment]
        ctx.invoke(
            cmd_audio_all,
            source=source,
            output=output,
            invisible=not lossless_only,
            force=eff_force,
            allow_unverified=False,
            verify=True,
            stream=0,
            keep_standard=True,
            low_memory=False,
            as_json=False,
            method="auto",
            vocoder_device="auto",
            vendor=mapped_vendor,
            scheme="auto",
        )
        return
    if suffix in TEXT_PIPELINE_EXTENSIONS:
        ctx.invoke(
            cmd_text_all,
            source=source,
            output=output,
            invisible=False if lossless_only else eff_force,
            seed=seed or 0,
        )
        return

    _banner()
    source = _validate_image(source)
    if vendor is not None and vendor not in _IMAGE_VENDOR_CHOICES:
        raise click.UsageError(f"--vendor {vendor} is only supported for audio or video inputs")
    backend = eff_backend
    force = eff_force
    extra_all_kwargs: dict[str, Any] = {"include_invisible": False} if lossless_only else {}

    if output is None:
        output = source.with_stem(source.stem + "_clean")

    t0 = time.monotonic()

    from remove_ai_watermarks.api import MetadataStripIncomplete, remove_all

    stage_labels = {
        "visible": "\n  1) Visible watermark removal",
        "invisible": "\n  2) Invisible watermark removal",
        "metadata": "\n  3) AI metadata stripping",
    }
    # The library reports WHAT happened as a (stage, detail) pair of stable tokens; the
    # console wording is the CLI's business. These two skips in particular carry guidance
    # a library caller does not need but a user very much does.
    stage_text = {
        ("invisible", "no-signal"): (
            "Skipped (no invisible AI watermark detected; pixels left intact).\n"
            "    Not a clean-image guarantee: this package has no local SynthID pixel\n"
            "    decoder. Re-run with --force to scrub regardless."
        ),
        ("invisible", "unavailable"): (
            f"Warning: Skipped - GPU dependencies not installed.\n    Install them with: pip install {INVISIBLE_EXTRA}"
        ),
        ("invisible", "removed"): "Invisible watermark removed",
        ("metadata", "stripped"): "AI metadata stripped",
    }
    seen: set[str] = set()

    def progress(stage: str, detail: str) -> None:
        if stage in stage_labels and stage not in seen:
            seen.add(stage)
            console.print(stage_labels[stage])
        if (text := stage_text.get((stage, detail))) is not None:
            console.print(f"    {text}")
        elif stage == "visible":
            console.print(
                f"    Visible watermark removed ({detail})" if detail else "    Skipped (no visible watermark detected)"
            )
        elif detail.startswith("strength="):
            console.print(f"    Strength: {detail.removeprefix('strength=')}")
        else:
            console.print(f"    {detail}")

    try:
        outcome = remove_all(
            source,
            output,
            backend=backend,  # type: ignore[arg-type]
            sensitivity=_parse_sensitivity(sensitivity),
            invisible=_build_invisible_options(
                strength=strength,
                vendor=vendor,
                pipeline=pipeline,
                seed=seed,
                hf_token=hf_token,
                adaptive_polish=adaptive_polish,
                max_resolution=max_resolution,
                controlnet_scale=controlnet_scale,
                cpu_offload=cpu_offload,
                tile=tile,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            ),
            force=force,
            progress=progress,
            **extra_all_kwargs,
        )
    except MetadataStripIncomplete as e:
        console.print(f"    Error: metadata stripping was incomplete; {', '.join(sorted(e.surviving))} survived")
        raise SystemExit(1) from e
    except ValueError as e:
        console.print(f"Error: {e}")
        raise SystemExit(1) from e
    except RuntimeError as e:  # a selected migan/lama backend whose extra is absent
        console.print(f"  Error: {e}")
        raise SystemExit(1) from e
    except OSError as e:
        console.print(f"  Error: {e}")
        raise SystemExit(1) from e

    _print_visible_validation(outcome.visible_status, outcome.visible_marks, outcome.visible_label or "")

    # ── Done ──
    elapsed = time.monotonic() - t0
    size_kb = output.stat().st_size / 1024
    console.print(f"\n  Done: {output}  ({size_kb:.0f} KB, {elapsed:.1f}s total)")

    # A skipped invisible step is the single most common "it didn't work" report:
    # the output looks processed but still carries the SynthID watermark. Make that
    # impossible to miss -- a prominent banner plus a non-zero exit so scripts and
    # batch callers can detect the incomplete run instead of trusting the file.
    if outcome.invisible == "unavailable":
        console.print(
            "\n  =====================================================================\n"
            "  WARNING: the invisible (SynthID) watermark was NOT removed.\n"
            "  Step 2 was skipped because the GPU dependencies are not installed,\n"
            "  so this output still carries the invisible watermark -- only the\n"
            "  visible mark and metadata were stripped.\n"
            "\n"
            "  Install the extra and rerun to remove it:\n"
            f"    pip install {INVISIBLE_EXTRA}\n"
            "  ====================================================================="
        )
        raise SystemExit(1)


# ── Batch command ──
def _batch_engine(mode: str, options: InvisibleOptions) -> object | None:
    """Build the ONE invisible engine this batch reuses, or None.

    Called once per run, not per image: ``--pipeline`` is a single CLI value, constant
    across the batch, so building the model here and threading it down is what keeps the
    diffusion stack from reloading for every file. Modes that never scrub get None, so
    nothing is loaded at all.
    """
    if mode not in ("all", "invisible"):
        return None
    from remove_ai_watermarks.invisible_engine import InvisibleEngine, is_available

    if not is_available():
        return None
    return InvisibleEngine(
        pipeline=options.pipeline,
        hf_token=options.hf_token,
        controlnet_conditioning_scale=options.controlnet_conditioning_scale,
        cpu_offload=options.cpu_offload,
    )


@main.command("batch")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output directory (default: <dir>_clean/).",
)
@click.option(
    "--mode",
    type=click.Choice(["visible", "invisible", "metadata", "all"]),
    default="all",
    show_default=True,
    help="Processing mode.",
)
@_preset_option
@_strength_option
@_visible_backend_option
@_visible_sensitivity_option
@_all_vendor_option
@_pipeline_option
@_seed_option
@_hf_token_option
@_max_resolution_option
@_controlnet_scale_option
@_adaptive_polish_option
@_tile_options
@_force_option
@_cpu_offload_option
@click.pass_context
@_pixels_required
def cmd_batch(
    ctx: click.Context,
    directory: Path,
    mode: str,
    preset: AllPreset | None,
    output_dir: Path | None,
    strength: float | None,
    vendor: str | None,
    pipeline: str,
    seed: int | None,
    hf_token: str | None,
    backend: str,
    sensitivity: str,
    max_resolution: int,
    controlnet_scale: float,
    adaptive_polish: bool | None,
    tile: bool,
    tile_size: int,
    tile_overlap: int,
    force: bool,
    cpu_offload: bool,
) -> None:
    """Process all supported media files (images, videos, audio, text) in a directory."""
    from remove_ai_watermarks.text import TEXT_PIPELINE_EXTENSIONS
    from remove_ai_watermarks.video import VIDEO_EXTENSIONS

    _banner()

    if output_dir is None:
        output_dir = directory.parent / (directory.name + "_clean")

    eff_force, eff_backend, lossless_only = _resolve_preset(preset, force=force, backend=backend)

    entries = sorted(p for p in directory.iterdir() if p.is_file())
    images = [p for p in entries if is_supported_image_or_svg(p)]
    videos = [p for p in entries if p.suffix.lower() in VIDEO_EXTENSIONS]
    # Audio and text have no visible pixel mode; ignore sidecar notes/tracks under --mode visible.
    # SVGs route through the image/SVG pipeline so embedded rasters are cleaned instead of LLM-rewritten.
    audios = [] if mode == "visible" else [p for p in entries if p.suffix.lower() in AUDIO_EXTENSIONS]
    texts = [] if mode == "visible" else [p for p in entries if p.suffix.lower() in TEXT_PIPELINE_EXTENSIONS]

    if not (images or videos or audios or texts):
        # Nothing processed is the no-signal code, not success: a wrapper must not read
        # an empty run as a cleaned directory.
        console.print(f"No supported images or media files found in {directory}; nothing was processed")
        raise SystemExit(EXIT_NOTHING_PROCESSED)
    output_dir.mkdir(parents=True, exist_ok=True)

    modality_parts: list[str] = []
    if images:
        modality_parts.append(f"{len(images)} images")
    if videos:
        modality_parts.append(f"{len(videos)} videos")
    if audios:
        modality_parts.append(f"{len(audios)} audio files")
    if texts:
        modality_parts.append(f"{len(texts)} text files")
    console.print(f"  Found {', '.join(modality_parts)} in {directory}")
    console.print(f"  Output -> {output_dir}")
    console.print(f"  Mode: {mode}" + (f" (preset: {preset})" if preset else ""))

    processed = 0
    errors = 0
    synthid_skipped_count = 0

    if images:
        if vendor is not None and vendor not in _IMAGE_VENDOR_CHOICES and not (videos or audios):
            raise click.UsageError(f"--vendor {vendor} is only supported for audio or video inputs")
        from remove_ai_watermarks.api import remove_batch as api_remove_batch

        img_vendor = vendor if vendor in _IMAGE_VENDOR_CHOICES else None
        extra_batch_kwargs: dict[str, Any] = {"include_invisible": False} if (lossless_only and mode == "all") else {}
        invisible_options = _build_invisible_options(
            strength=strength,
            vendor=img_vendor,
            pipeline=pipeline,
            seed=seed,
            hf_token=hf_token,
            adaptive_polish=adaptive_polish,
            max_resolution=max_resolution,
            controlnet_scale=controlnet_scale,
            cpu_offload=cpu_offload,
            tile=tile,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
        )

        def on_progress(img: Path, stage: str, detail: str) -> None:
            if ctx.obj.get("verbose"):
                console.print(f"  {img.name}: {stage}{f' {detail}' if detail else ''}")

        try:
            engine = None if (lossless_only and mode == "all") else _batch_engine(mode, invisible_options)
        except (OSError, RuntimeError, ValueError) as e:
            console.print(f"  Error: {e}")
            raise SystemExit(1) from e
        summary = api_remove_batch(
            directory,
            output_dir,
            mode=mode,  # type: ignore[arg-type]
            backend=eff_backend,  # type: ignore[arg-type]
            sensitivity=_parse_sensitivity(sensitivity),
            invisible=invisible_options,
            force=eff_force,
            engine=engine,
            progress=on_progress,
            **extra_batch_kwargs,
        )
        processed += summary.processed
        errors += summary.failed
        synthid_skipped_count += len(summary.invisible_unavailable)

        if summary.failed and ctx.obj.get("verbose"):
            for failed_path, message in summary.errors:
                console.print(f"  {failed_path.name}: {message}")

        status_order = ("no_watermark", "cleaned", "partial", "unvalidated")
        counts = dict.fromkeys(status_order, 0)
        for item in summary.items:
            if item.visible_status is not None:
                counts[item.visible_status] += 1
        if sum(counts.values()):
            details = ", ".join(f"{count} {status.replace('_', ' ')}" for status, count in counts.items() if count)
            console.print(f"  Visible validation: {details}")
            partial = counts["partial"]
            unvalidated = counts["unvalidated"]
            if partial:
                console.print(f"  Warning: overlapping visible residual detected in {partial} output(s).")
            if unvalidated:
                console.print(f"  Post-removal validation unavailable for {unvalidated} output(s).")

    mapped_av_vendor: AudioVendor = vendor if vendor in AUDIO_VENDORS else "auto"  # type: ignore[assignment]
    named_vendor = None if vendor in (None, "auto") else vendor
    non_image_total = len(videos) + len(audios) + len(texts)
    if non_image_total:
        prog_ctx: Any = (
            click.progressbar(length=non_image_total, label="  Processing media")
            if getattr(console, "is_terminal", False)
            else contextlib.nullcontext()
        )
        with prog_ctx as bar:
            if videos:
                from remove_ai_watermarks.video import (
                    UnknownVideoSourceError,
                    remove_video_batch,
                    remove_video_invisible,
                    video_vendor_is_known,
                )

                if mode == "invisible":
                    for vp in videos:
                        try:
                            remove_video_invisible(
                                vp,
                                output_dir / vp.name,
                                profile="auto",
                                seed=seed or 0,
                                source_vendor=named_vendor,
                                allow_unknown_source=eff_force,
                            )
                            processed += 1
                        except UnknownVideoSourceError as exc:
                            # Keep the output directory complete, like the image batch.
                            import shutil

                            shutil.copyfile(vp, output_dir / vp.name)
                            processed += 1
                            console.print(f"  {exc}")
                        except Exception as exc:
                            errors += 1
                            if ctx.obj.get("verbose"):
                                console.print(f"  {vp.name}: {exc}")
                        if bar is not None:
                            bar.update(1)
                else:
                    vid_inv_mode: bool | Literal["auto"] = (
                        False
                        if (mode != "all" or lossless_only)
                        else (True if (eff_force or video_vendor_is_known(vendor)) else "auto")
                    )
                    vid_audio_batch: bool | Literal["auto"] = (
                        False
                        if (mode != "all" or lossless_only)
                        else (True if (eff_force or mapped_av_vendor != "auto") else "auto")
                    )
                    v_res = remove_video_batch(
                        directory,
                        output_dir,
                        mode=mode,  # type: ignore[arg-type]
                        mark="auto",
                        backend=eff_backend,
                        include_invisible=vid_inv_mode,
                        invisible_profile="auto",
                        seed=(seed or 0) if vid_inv_mode else 0,
                        include_audio_invisible=vid_audio_batch,
                        audio_force=eff_force,
                        audio_vendor=mapped_av_vendor,
                        trim_bumper="auto" if (mode == "all" and not lossless_only) else False,
                        source_vendor=named_vendor,
                        allow_unknown_source=eff_force,
                    )
                    processed += v_res.processed
                    errors += v_res.failed
                    if v_res.failed and ctx.obj.get("verbose"):
                        for v_item in v_res.items:
                            if v_item.error:
                                console.print(f"  {v_item.source.name}: {v_item.error}")
                    if bar is not None:
                        bar.update(len(videos))

            if audios:
                from remove_ai_watermarks.audio import remove_audio_batch

                a_mode: Literal["all", "metadata"] = "metadata" if (mode == "metadata" or lossless_only) else "all"
                a_res = remove_audio_batch(
                    directory,
                    output_dir,
                    mode=a_mode,
                    include_invisible=bool(mode in {"all", "invisible"} and not lossless_only),
                    force=eff_force,
                    vendor=mapped_av_vendor,
                )
                processed += a_res.processed
                errors += a_res.failed
                if a_res.failed and ctx.obj.get("verbose"):
                    for a_item in a_res.items:
                        if a_item.error:
                            console.print(f"  {a_item.source.name}: {a_item.error}")
                if bar is not None:
                    bar.update(len(audios))

            if texts:
                from remove_ai_watermarks.text import remove_text_all

                for tp in texts:
                    try:
                        t_res = remove_text_all(
                            tp,
                            output_dir / tp.name,
                            include_invisible=bool(mode in {"all", "invisible"} and not lossless_only and eff_force),
                            seed=seed or 0,
                        )
                        if t_res.remaining_markers:
                            raise RuntimeError("AI text markers survived")
                        processed += 1
                    except Exception as exc:
                        errors += 1
                        if ctx.obj.get("verbose"):
                            console.print(f"  {tp.name}: {exc}")
                    if bar is not None:
                        bar.update(1)

    console.print(f"\n  {processed} processed" + (f"  {errors} errors" if errors else ""))

    if synthid_skipped_count:
        console.print(
            f"\n  WARNING: the invisible (SynthID) watermark was NOT removed on "
            f"{synthid_skipped_count} image(s) -- the GPU dependencies are not installed, "
            f"so those outputs still carry the invisible watermark.\n"
            f"  Install the extra and rerun: pip install {INVISIBLE_EXTRA}"
        )

    if errors or synthid_skipped_count:
        raise SystemExit(1)


# ── MCP server ──
@main.command("mcp")
def cmd_mcp() -> None:
    """Run a Model Context Protocol server on stdin/stdout.

    Exposes identify, remove and batch as MCP tools for agent clients. Each tool
    runs one command of this CLI, so results and exit codes match it. Start it as
    `uvx remove-ai-watermarks mcp` from the client's server configuration.
    """
    from remove_ai_watermarks.mcp_server import serve

    serve()


if __name__ == "__main__":
    main()
