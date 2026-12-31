#!/usr/bin/env python3
"""Report whether this machine can run remove-ai-watermarks.

Stdlib only. JSON on stdout, indented with --pretty.
Works on Windows, macOS, and Linux. No interactive prompts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
import zlib
from pathlib import Path
from typing import Any

_GPU_MARKERS = ("GPU ", "gpu:")
# Below this, the CLI predates flags and behavior this skill documents. Raise it in
# the same change as any reference that names a flag the previous release lacked:
# 0.68.0 adds the `genspark` visible image mark and full `.gif` metadata parity;
# 0.64.0 adds `video erase`, `video message detect`, the chunkyseal scheme, and
# audio --vendor/--audio-vendor cohorts;
# 0.63.0 added audio commands, text --allow-partial/--rewriter-backend/--rewriter-model
# (text-mlx), video message, --profile auto/wan21-*, and --method dac/snac;
# 0.48.0 added `classify-source`; 0.39.0 added the `liblib_pill` mark and `auto`
# routing OpenAI provenance to qwen-zimage (`--pipeline auto` 0.36.0;
# chroma-zimage and the doubao video mark 0.35.0; the `microsoft` mark 0.34.0;
# `--vendor` 0.32.0), and a stale floor told an agent its CLI was current right
# 0.73.0 unified all 7 video containers and 9 audio output formats, pruned
# obsolete experimental audio backends, and promoted non-experimental video
# 0.74.0 adds 5 visible video marks (`pixverse`, `luma`, `heygen`, `sync_labs`,
# `tiktok_ai`) and default `preserve_hf_hz=14000.0` for SNAC on `>= 44.1 kHz` audio;
# 0.75.0 adds `--low-memory` on audio/video invisible, all, and batch commands;
# 0.76.0 promotes guided native-resolution/FPS 2D SynthID to the default,
# unifies `--backend auto`, `--scheme auto`, `batch --mode all`, and `video audio --stream`,
# and removes legacy debug/workaround CLI flags;
# 0.77.0 adds `--encoder` on `video visible|invisible|all|batch`, VFR/PTS preservation
# on 2D SynthID, `.avi`/`.flv` support in `video audio`, and auto audio inspection on `all`/`batch`.
# 0.78.0 enables default 44.1 kHz DAC SynthID audio cleaning on video SynthID paths
# and promotes canonical `seedance`, `wan21-synthid`, and `wan21-seedance` profiles.
# 0.79.0 adds `mindvideo`, `higgsfield`, `capcut`, `jianying`, and Samsung `en`/`es`/`fr`
# visible image marks, Udio C2PA recognition, and distinct audio removal outcome fields.
# 0.80.0 adds the `runway` visible video mark detector.
# 0.82.0 adds the `mirelo` audio vendor.
# 0.83.0 adds the `higgsfield` visible video mark, `video identify --invisible` /
# `--invisible-scheme`, image cohorts `amazon` and `bfl`, audio cohorts `producer`,
# `inworld`, `bytedance`, `amazon`, `xai`, `alibaba`, and `minimax`, and > 30 s
# chunked DAC/SNAC stem inference.
# 0.83.10 adds the `meta_ai`, `dreamina`, and `tiktok_ai` visible image marks.
# 0.84.0 adds the `vivo_ai` visible image mark.
# 0.94.11 adds `--rewriter-backend api` / `--api-*`, C2PA Appendix A.3.3 SVG
# metadata stripping, embedded-raster pixel cleaning for `.svg`, and SVG routing
# in `batch` and MCP.
# tests/test_agent_skill.py pins it against the package version and against every
# "(since CLI X.Y.Z)" annotation.
MIN_CLI_VERSION = (0, 94, 11)
# Markers a build without the pixel stack prints. The first is the current CLI's own
# install hint; the rest are what older builds emit before the guard existed, and the
# legacy Homebrew installs can still contain such a build.
_NO_PIXELS_MARKERS = (
    "visible-mark dependencies are not installed",
    "No module named 'cv2'",
    "No module named 'numpy'",
)
_NO_INVISIBLE_MARKER = "invisible-removal dependencies are not installed"
# The capability checks run the CLI on a file with this name. A caller reading a trace
# of CLI invocations uses it to tell the probe's own calls from the ones an agent chose.
PROBE_IMAGE_NAME = "probe.png"


def _which(name: str) -> str | None:
    return shutil.which(name)


def _run(argv: list[str], timeout: float = 8.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(  # noqa: S603
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 1, "", ""
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _probe_python() -> dict[str, Any]:
    info = sys.version_info
    return {
        "executable": sys.executable,
        "version": f"{info.major}.{info.minor}.{info.micro}",
        "note": "Interpreter running this probe, not the CLI runtime.",
    }


def _parse_version(text: str) -> tuple[int, ...] | None:
    """The dotted release out of ``remove-ai-watermarks, version X.Y.Z``."""
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(part) for part in match.groups()) if match else None


def _cli() -> dict[str, Any]:
    path = _which("remove-ai-watermarks")
    if path is None:
        return {"found": False, "path": None, "version": None, "outdated": None}
    code, stdout, stderr = _run([path, "--version"])
    text = (stdout or stderr).strip()
    parsed = _parse_version(text)
    return {
        "found": code == 0,
        "path": path,
        "version": text or None,
        # None means the version could not be read, which is not the same as current.
        "outdated": None if parsed is None else parsed < MIN_CLI_VERSION,
    }


def _blank_png(path: Path) -> None:
    """Write a 64x64 grey PNG with zlib and struct alone, no Pillow, no cv2."""
    width = height = 64
    raw = b"".join(b"\x00" + bytes([128]) * (width * 3) for _ in range(height))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        body = tag + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _run_on_blank(cli_path: str, subcommand: str) -> tuple[int, str]:
    """Run one subcommand on a blank image this probe writes, and return (code, output).

    Both capability checks need the same invocation, so they share one shape: writing
    the PNG twice and spelling the flags twice is how the two would drift apart.
    """
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / PROBE_IMAGE_NAME
        _blank_png(source)
        code, stdout, stderr = _run(
            [cli_path, subcommand, str(source), "-o", str(Path(tmp) / "probe_clean.png")],
            timeout=60.0,
        )
    return code, f"{stdout}\n{stderr}"


def _pixel_stack(cli_path: str) -> str:
    """Whether the INSTALLED build can actually run a visible-mark command.

    A found binary says nothing about this. The default package ships without the
    pixel extra, so ``cli.found`` reported "ok" for a metadata-only install whose very
    first ``visible`` died on a missing cv2. So ask the real seam: run ``visible``
    on a blank image the probe writes itself. Exit 2 is the documented "no mark
    here", which only a working pixel stack can reach.
    """
    code, blob = _run_on_blank(cli_path, "visible")
    if code == 2:
        return "ok"
    if any(marker in blob for marker in _NO_PIXELS_MARKERS):
        return "missing"
    return "ok" if code == 0 else "unknown"


def _invisible_stack(cli_path: str) -> str:
    """Whether the diffusion extra is installed, WITHOUT downloading a model.

    ``all`` behaves in two opposite ways on a machine without CUDA, and the
    difference is this stack, not the GPU: without the extra it skips the invisible
    stage and still writes a visible+metadata result, and with the extra it fails at
    device construction and writes nothing. Advising "do not run" in both cases threw
    away the one command that does useful work on a Mac.

    ``invisible`` checks the extra first and detection second, so a blank image with
    no signal exits 2 before anything loads -- 0.23s here, no download.
    """
    code, blob = _run_on_blank(cli_path, "invisible")
    if _NO_INVISIBLE_MARKER in blob:
        return "missing"
    return "installed" if code == 2 else "unknown"


def _video_stacks(cli_path: str) -> dict[str, str]:
    """Ask the CLI's own Python runtime, without constructing or downloading a model.

    pip/uv entry points name their interpreter. Unrecognized launchers (including
    native Windows executables) remain unverified; this probe's Python is never a
    substitute for the environment running the installed CLI.
    """
    unknown = {"pixels": "unknown", "invisible": "unknown", "tools": "unknown"}
    try:
        with Path(cli_path).open(encoding="utf-8") as stream:
            lines = [stream.readline() for _ in range(3)]
        command = shlex.split(lines[0][2:].strip()) if lines[0].startswith("#!") else []
        if command == ["/bin/sh"] and lines[1].startswith("'" * 3 + "exec' "):
            command = shlex.split(lines[1][len("'" * 3 + "exec' ") :])
            if command[-2:] != ["$0", "$@"]:
                return unknown
            command = command[:-2]
        if (
            len(command) != 1
            or not Path(command[0]).is_absolute()
            or not re.fullmatch(r"python(?:[0-9]+(?:\.[0-9]+)?)?", Path(command[0]).name)
        ):
            return unknown
    except (OSError, UnicodeError, ValueError):
        return unknown
    code, stdout, _stderr = _run([command[0], "-c", _VIDEO_RUNTIME_CHECK], timeout=60.0)
    if code != 0:
        return unknown
    try:
        result = json.loads(stdout)
    except ValueError:
        return unknown
    if not isinstance(result, dict):
        return unknown
    return {
        "tools": result.get("tools") if result.get("tools") in {"installed", "missing"} else "unknown",
        "pixels": result.get("pixels") if result.get("pixels") in {"ok", "missing"} else "unknown",
        "invisible": result.get("invisible") if result.get("invisible") in {"installed", "missing"} else "unknown",
    }


_VIDEO_RUNTIME_CHECK = """
import json
import sys
result = {"pixels": "unknown", "invisible": "unknown", "tools": "unknown"}
try:
    from remove_ai_watermarks.video import _require_video_runtime
    _require_video_runtime()
    import av
    result["pixels"] = "ok"
except RuntimeError:
    result["pixels"] = "missing"
except ImportError:
    result["pixels"] = "missing"
try:
    from remove_ai_watermarks.video_invisible import is_available
    if is_available():
        from diffusers import AutoencoderKL
        result["invisible"] = "installed"
    else:
        result["invisible"] = "missing"
except ImportError:
    result["invisible"] = "missing"
import shutil
ready = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
if not ready:
    try:
        from remove_ai_watermarks.video_tools import bundled_video_tools_available
        ready = bundled_video_tools_available()
    except ImportError:
        ready = False
result["tools"] = "installed" if ready else "missing"
sys.stdout.write(json.dumps(result))
"""


def _audio_stack(cli_path: str) -> str:
    """Exercise CPU processing on a temporary WAV without loading neural weights."""
    with tempfile.TemporaryDirectory(prefix="raiw-audio-probe-") as tmp:
        source, output = Path(tmp) / "probe.wav", Path(tmp) / "processed.wav"
        with wave.open(str(source), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b"\0" * 3200)
        code, stdout, stderr = _run(
            [
                cli_path,
                "audio",
                "invisible",
                str(source),
                "-o",
                str(output),
                "--force",
                "--no-verify",
                "--method",
                "spectral",
                "--json",
            ],
            timeout=60.0,
        )
        if "Audio processing requires" in stdout + stderr:
            return "missing"
        try:
            result = json.loads(stdout)
            if code == 0 and result.get("frames_processed") == 1600 and output.read_bytes()[:4] == b"RIFF":
                return "ok"
        except (OSError, ValueError, AttributeError):
            pass
    return "unknown"


def _has_cuda() -> bool:
    exe = _which("nvidia-smi")
    if exe is None:
        return False
    code, stdout, stderr = _run([exe, "-L"])
    blob = f"{stdout}\n{stderr}"
    return code == 0 and any(marker in blob for marker in _GPU_MARKERS)


def _installers() -> dict[str, str | None]:
    return {
        "uv": _which("uv"),
        "pipx": _which("pipx"),
        "pip": _which("pip"),
        "brew": _which("brew"),
    }


def _preferred_installer(installers: dict[str, str | None]) -> str | None:
    for name in ("uv", "pipx", "pip"):
        if installers[name]:
            return name
    return None


def _image_all(*, no_pixels: bool, cuda: bool, invisible: str) -> str:
    """What ``all`` actually does here, measured rather than inferred from the GPU."""
    if no_pixels:
        return "needs_visible_extra"
    if cuda:
        return "ok"
    if invisible == "missing":
        # Writes the visible+metadata result and exits 1 with the invisible stage
        # named as skipped. A partial file, not a failure.
        return "partial_writes_visible_and_metadata"
    return "do_not_run_writes_nothing"


def _advice(
    *,
    cli_found: bool,
    pixels: str,
    cuda: bool,
    ffmpeg: bool,
    installer: str | None,
    outdated: bool | None,
    invisible: str,
    video: dict[str, str],
) -> dict[str, str]:
    host = "https://raiw.cc"
    if not cli_found:
        if installer is None:
            return {
                "next": "install_python_tooling",
                "detail": (
                    "No remove-ai-watermarks CLI and no uv/pipx/pip. "
                    f"Send the user to {host} or install Python 3.11-3.14 first."
                ),
            }
        return {
            "next": "install_visible",
            "detail": f"Install with {installer}. Default extra is visible.",
        }

    # A found CLI without the pixel stack can still use the metadata-only image and
    # video routes. Reporting pixel commands as "ok" is what sent an agent into a
    # missing-cv2 crash on a machine the probe had just called ready.
    no_pixels = pixels == "missing"
    if no_pixels or video["pixels"] == "missing":
        video_visible = "needs_video_extra"
    elif video["pixels"] != "ok":
        video_visible = "unverified"
    else:
        video_visible = "ok" if ffmpeg else "needs_ffmpeg"

    if no_pixels or video["pixels"] == "missing" or video["invisible"] == "missing":
        video_invisible = "needs_video_and_diffusion_extras"
    elif video["pixels"] != "ok" or video["invisible"] != "installed":
        video_invisible = "unverified"
    else:
        video_invisible = "ok_cpu_or_gpu" if ffmpeg else "needs_ffmpeg"

    advice = {
        "identify": "metadata_only_no_pixels" if no_pixels else "ok",
        "visible": "needs_visible_extra" if no_pixels else "ok",
        "metadata": "ok",
        "video_identify": "metadata_only_no_pixels" if no_pixels else "ok",
        "video_metadata": "ok",
        "video_visible": video_visible,
        "invisible_images": "unavailable_no_cuda" if not cuda else ("needs_visible_extra" if no_pixels else "ok"),
        "image_all": _image_all(no_pixels=no_pixels, cuda=cuda, invisible=invisible),
        "video_invisible": video_invisible,
        "no_cuda_fallback": host,
    }
    if no_pixels:
        advice["next"] = "install_visible"
        advice["detail"] = (
            "The installed CLI has no pixel dependencies. Metadata-only image and video "
            "commands still work, including both metadata batch modes. "
            f"Reinstall with the visible extra using {installer or 'uv, pipx or pip'}. "
            "Homebrew users can run brew reinstall wiltodelta/tap/remove-ai-watermarks --with-visible."
        )
    elif pixels == "unknown":
        advice["detail"] = (
            "The pixel check gave an unrecognized result; treat visible commands as unverified "
            "and read the first real error instead of assuming a cause."
        )
    if outdated:
        advice["upgrade_cli"] = (
            f"Installed CLI is older than {'.'.join(str(part) for part in MIN_CLI_VERSION)}; "
            "flags this skill documents may be missing. Upgrade before reporting a flag as broken."
        )
    return advice


def build_report() -> dict[str, Any]:
    installers = _installers()
    installer = _preferred_installer(installers)
    cli = _cli()
    cuda = _has_cuda()
    ffmpeg = _which("ffmpeg") is not None and _which("ffprobe") is not None
    pixels = _pixel_stack(str(cli["path"])) if cli["found"] else "unknown"
    invisible = _invisible_stack(str(cli["path"])) if cli["found"] else "unknown"
    video = (
        _video_stacks(str(cli["path"]))
        if cli["found"]
        else {"pixels": "unknown", "invisible": "unknown", "tools": "unknown"}
    )
    ffprobe = video.get("tools") == "installed" or (
        video.get("tools", "unknown") == "unknown" and _which("ffprobe") is not None
    )
    ffmpeg = video.get("tools") == "installed" or (video.get("tools", "unknown") == "unknown" and ffmpeg)
    audio = _audio_stack(str(cli["path"])) if cli["found"] and ffmpeg and ffprobe else "unknown"
    audio_advice = (
        "needs_ffmpeg_and_ffprobe"
        if not (ffmpeg and ffprobe)
        else {"ok": "processor_ok_decoder_unverified", "missing": "needs_audio_extra", "unknown": "unverified"}[audio]
    )
    return {
        "os": os.name,
        "platform": sys.platform,
        "probe_python": _probe_python(),
        "cli": cli,
        "cuda": cuda,
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "audio_stack": audio,
        "pixel_stack": pixels,
        "invisible_stack": invisible,
        "video_stacks": video,
        "installers": {name: path is not None for name, path in installers.items()},
        "preferred_installer": installer,
        "advice": {
            "audio_invisible": audio_advice,
            **_advice(
                cli_found=bool(cli["found"]),
                pixels=pixels,
                cuda=cuda,
                ffmpeg=ffmpeg,
                installer=installer,
                outdated=cli["outdated"],
                invisible=invisible,
                video=video,
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Probe this machine for remove-ai-watermarks.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Indent the JSON on stdout.",
    )
    args = parser.parse_args(argv)
    report = build_report()
    dumped = json.dumps(report, indent=2 if args.pretty else None, sort_keys=True)
    sys.stdout.write(dumped + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
