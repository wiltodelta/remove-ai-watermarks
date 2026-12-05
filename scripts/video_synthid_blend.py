"""Reproduce the tested 70/30 blend of two independently regenerated Veo videos."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remove_ai_watermarks._internal.audio_io import require_tool
from remove_ai_watermarks.video_audio import _verify_audio_trimming, _verify_packets, stream_inventory
from remove_ai_watermarks.video_encoding import probe_video_duration, probe_video_timestamps
from remove_ai_watermarks.video_quality import delivered_geometry

log = logging.getLogger(__name__)


@click.command()
@click.argument("wan", type=click.Path(exists=True, dir_okay=False, resolve_path=True, path_type=Path))
@click.argument("guide", type=click.Path(exists=True, dir_okay=False, resolve_path=True, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, resolve_path=True, path_type=Path))
def main(wan: Path, guide: Path, output: Path) -> None:
    """Blend a regenerated Wan video with a regenerated 2D guide from the same source."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if output.suffix.lower() != ".mp4" or output.exists():
        raise click.ClickException("The output must be a new MP4 file.")

    try:
        source_streams = stream_inventory(wan)
        if (
            not source_streams
            or source_streams[0]["codec_type"] != "video"
            or any(stream["codec_type"] != "audio" for stream in source_streams[1:])
        ):
            raise ValueError("The Wan input must contain one video stream followed by optional audio streams.")
        if sum(stream["codec_type"] == "video" for stream in stream_inventory(guide)) != 1:
            raise ValueError("The guide must contain exactly one video stream.")
        width, height, _ = delivered_geometry(wan)
        guide_width, guide_height, _ = delivered_geometry(guide)
        if (width * guide_height != guide_width * height) or guide_width > width:
            raise ValueError("The guide must have the Wan video's aspect ratio and fit within its dimensions.")
        timestamps = probe_video_timestamps(wan)
        duration = probe_video_duration(wan)
        if not timestamps or timestamps != probe_video_timestamps(guide):
            raise ValueError("The inputs must have identical per-frame presentation timestamps.")
        if abs(duration - probe_video_duration(guide)) > 0.000001:
            raise ValueError("The inputs must have the same video duration.")

        audio_indices = [int(stream["index"]) for stream in source_streams if stream["codec_type"] == "audio"]
        timing_args = ["-copyts"] if timestamps[0] else []
        timestamp_filter = "" if timing_args else "setpts=PTS-STARTPTS"
        wan_filter = f"[0:v]{timestamp_filter or 'null'}[wan];"
        guide_filter = f"[1:v]scale={width}:{height}:flags=lanczos"
        if timestamp_filter:
            guide_filter += f",{timestamp_filter}"
        graph = f"{wan_filter}{guide_filter}[guide];[wan][guide]blend=all_expr=A*0.7+B*0.3:shortest=1[v]"
        audio_args = ["-map", "0:a", "-c:a", "copy"] if audio_indices else ["-an"]
        with TemporaryDirectory(dir=output.parent, prefix=".veo-blend-") as work:
            staged = Path(work) / "blend.mp4"
            command = [
                require_tool("ffmpeg"),
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-n",
                *timing_args,
                "-i",
                str(wan),
                "-i",
                str(guide),
                "-filter_complex_threads",
                "2",
                "-filter_complex",
                graph,
                "-map",
                "[v]",
                *audio_args,
                "-c:v",
                "libx264",
                "-threads:v",
                "4",
                "-preset",
                "fast",
                "-crf",
                "15",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-fps_mode",
                "passthrough",
                str(staged),
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
            log.info("FFmpeg command=%s status=%s stderr=%s", command, result.returncode, result.stderr)
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "FFmpeg could not encode the blend.")
            if probe_video_timestamps(staged) != timestamps or abs(probe_video_duration(staged) - duration) > 0.000001:
                raise RuntimeError("Blending changed the video timeline.")
            if delivered_geometry(staged)[:2] != (width, height):
                raise RuntimeError("Blending changed the video dimensions.")
            for source_index in audio_indices:
                _verify_packets(wan, staged, source_index)
                _verify_audio_trimming(wan, staged, source_index)
            os.link(staged, output)
    except (OSError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
