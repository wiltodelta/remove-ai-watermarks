from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner
from video_synthid_blend import main

from remove_ai_watermarks.video_audio import _verify_packets, stream_inventory
from remove_ai_watermarks.video_encoding import probe_video_timestamps

if TYPE_CHECKING:
    from pathlib import Path

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(not FFMPEG or not shutil.which("ffprobe"), reason="FFmpeg is required")


def _video(path: Path, color: str, geometry: str, fps: int, *, audio: bool = False) -> None:
    command = [FFMPEG, "-v", "error", "-f", "lavfi", "-i", f"color={color}:s={geometry}:r={fps}:d=1"]
    if audio:
        command.extend(["-f", "lavfi", "-i", "sine=duration=1:sample_rate=48000", "-c:a", "aac"])
    subprocess.run([*command, "-c:v", "libx264", str(path)], check=True)  # noqa: S603


def test_blend_uses_certified_weights_and_preserves_timing_and_audio(tmp_path: Path) -> None:
    wan, guide, output = (tmp_path / name for name in ("wan.mp4", "guide.mp4", "blend.mp4"))
    _video(wan, "black", "64x36", 12, audio=True)
    _video(guide, "white", "32x18", 12)

    result = CliRunner().invoke(main, [str(wan), str(guide), "--output", str(output)])

    assert result.exit_code == 0, result.output
    assert probe_video_timestamps(output) == probe_video_timestamps(wan)
    assert [item["codec_type"] for item in stream_inventory(output)] == ["video", "audio"]
    _verify_packets(wan, output, 1)
    luminance = subprocess.check_output(  # noqa: S603
        [FFMPEG, "-v", "error", "-i", str(output), "-map", "0:v:0", "-frames:v", "1", "-f", "rawvideo", "-"]
    )
    assert luminance[0] == pytest.approx(16 * 0.7 + 235 * 0.3, abs=2)


def test_blend_rejects_unpaired_timestamps(tmp_path: Path) -> None:
    wan, guide, output = (tmp_path / name for name in ("wan.mp4", "guide.mp4", "blend.mp4"))
    _video(wan, "black", "64x36", 12)
    _video(guide, "white", "32x18", 24)

    result = CliRunner().invoke(main, [str(wan), str(guide), "--output", str(output)])

    assert result.exit_code == 1
    assert "identical per-frame presentation timestamps" in result.output
    assert not output.exists()
