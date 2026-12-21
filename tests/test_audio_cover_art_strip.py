"""Regression tests for stripping AI metadata from audio files with embedded cover art."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from PIL import Image

from remove_ai_watermarks import audio, metadata
from remove_ai_watermarks.video_tools import require_video_tool

if TYPE_CHECKING:
    from pathlib import Path


def _make_ai_cover_jpeg(path: Path) -> Path:
    """Create a valid JPEG carrying synthetic C2PA + SynthID provenance bytes."""
    Image.new("RGB", (64, 64), (100, 120, 140)).save(path, format="JPEG")
    raw = bytearray(path.read_bytes())
    payload = b"jumbc2pa trainedAlgorithmicMedia Google LLC c2pa.watermarked"
    com = b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload
    path.write_bytes(bytes(raw[:2] + com + raw[2:]))
    return path


def _make_mp3_with_cover(tmp_path: Path, cover_path: Path, *, comment: str = "") -> Path:
    ffmpeg = require_video_tool("ffmpeg")
    wav_base = tmp_path / "base.wav"
    subprocess.run(  # noqa: S603 - Fixed local fixture encoder, no shell.
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "0.2",
            str(wav_base),
        ],
        check=True,
    )
    mp3 = tmp_path / "with_cover.mp3"
    extra = ["-metadata", f"comment={comment}"] if comment else []
    subprocess.run(  # noqa: S603 - Fixed local fixture encoder, no shell.
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav_base),
            "-i",
            str(cover_path),
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-c:a",
            "libmp3lame",
            "-c:v",
            "copy",
            "-disposition:v:0",
            "attached_pic",
            "-metadata",
            "title=Track",
            *extra,
            str(mp3),
        ],
        check=True,
    )
    return mp3


def _make_wav_with_id3_cover(tmp_path: Path, mp3_with_cover: Path) -> Path:
    """Append an ID3 chunk containing an APIC attached-picture frame to a RIFF WAV."""
    wav_base = tmp_path / "base.wav"
    mp3_bytes = mp3_with_cover.read_bytes()
    assert mp3_bytes[:3] == b"ID3"
    sz = (
        ((mp3_bytes[6] & 0x7F) << 21)
        | ((mp3_bytes[7] & 0x7F) << 14)
        | ((mp3_bytes[8] & 0x7F) << 7)
        | (mp3_bytes[9] & 0x7F)
    )
    id3_tag = mp3_bytes[: 10 + sz]
    wav_bytes = bytearray(wav_base.read_bytes())
    pad = b"\x00" if len(id3_tag) % 2 else b""
    wav_bytes.extend(b"id3 " + len(id3_tag).to_bytes(4, "little") + id3_tag + pad)
    wav_bytes[4:8] = (len(wav_bytes) - 8).to_bytes(4, "little")
    wav_out = tmp_path / "with_cover.wav"
    wav_out.write_bytes(bytes(wav_bytes))
    return wav_out


def test_wav_with_embedded_id3_cover_art_strips_cleanly(tmp_path: Path) -> None:
    cover = _make_ai_cover_jpeg(tmp_path / "cover.jpg")
    mp3 = _make_mp3_with_cover(tmp_path, cover)
    wav = _make_wav_with_id3_cover(tmp_path, mp3)

    assert metadata.get_ai_metadata(wav), "fixture WAV must report AI metadata before strip"
    result = audio.remove_audio_metadata(wav, tmp_path / "clean.wav")
    assert result.output.exists()
    assert result.remaining == {}
    assert metadata.get_ai_metadata(result.output) == {}


def test_mp3_with_ai_provenance_cover_art_drops_cover_and_strips_cleanly(tmp_path: Path) -> None:
    cover = _make_ai_cover_jpeg(tmp_path / "cover.jpg")
    mp3 = _make_mp3_with_cover(tmp_path, cover)

    assert "synthid_watermark" in metadata.get_ai_metadata(mp3)
    result = audio.remove_audio_metadata(mp3, tmp_path / "clean.mp3")
    assert result.output.exists()
    assert result.remaining == {}
    assert metadata.get_ai_metadata(result.output) == {}


def test_mp3_with_clean_cover_art_preserves_cover_stream(tmp_path: Path) -> None:
    clean_cover = tmp_path / "clean_cover.jpg"
    Image.new("RGB", (64, 64), (80, 90, 100)).save(clean_cover, format="JPEG")
    mp3 = _make_mp3_with_cover(
        tmp_path,
        clean_cover,
        comment="Made with Suno; created=2026-05-01T12:00:00Z; id=12345678-1234-5678-9abc-123456789abc",
    )

    assert metadata.get_ai_metadata(mp3), "fixture MP3 must report AI metadata from comment tag"
    result = audio.remove_audio_metadata(mp3, tmp_path / "clean.mp3")
    assert result.output.exists()
    assert result.remaining == {}
    ffprobe = require_video_tool("ffprobe")
    streams = subprocess.check_output(  # noqa: S603 - Fixed local ffprobe, no shell.
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(result.output)],
        text=True,
    ).splitlines()
    assert "video" in streams, "clean cover art stream should be preserved"
