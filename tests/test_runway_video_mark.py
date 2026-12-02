"""Regression tests for the Runway free-tier visible video watermark detector."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from remove_ai_watermarks._internal.constants import VIDEO_VISIBLE_MARKS
from remove_ai_watermarks.metadata import get_ai_metadata
from remove_ai_watermarks.video import identify_video, remove_video_visible
from remove_ai_watermarks.video_tools import find_video_tool
from remove_ai_watermarks.video_visible import (
    _template_sources,
    confirms_video_provenance,
    contradicts_video_provenance,
    detect_runway_frame,
    has_runway_video_provenance,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]


def _render_runway_frame(
    width: int,
    height: int,
    *,
    margin_frac: float = 1.0 / 24.0,
    dark_glyph_on_white: bool = False,
    glyph_bgr: tuple[float, float, float] | None = None,
) -> NDArray[np.uint8]:
    if dark_glyph_on_white:
        base_luma = np.full((height, width), 238.0, dtype=np.float32)
    else:
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        base_luma = 54.0 + 38.0 * xs + 24.0 * ys
    bgr = np.stack(
        [
            np.clip(base_luma + 10.0, 0.0, 255.0),
            np.clip(base_luma + 4.0, 0.0, 255.0),
            np.clip(base_luma - 6.0, 0.0, 255.0),
        ],
        axis=-1,
    ).astype(np.uint8)

    short = min(width, height)
    tmpl = _template_sources()["runway"]
    th = max(10, round(short * 0.0285))
    tw = max(36, round(tmpl.shape[1] * th / tmpl.shape[0]))
    margin = round(short * margin_frac)
    x = width - tw - margin
    y = height - th - margin
    alpha = (cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0) * 0.84
    if glyph_bgr is not None:
        target = np.asarray(glyph_bgr, dtype=np.float32)[None, None, :]
    else:
        target = np.full((1, 1, 3), 24.0 if dark_glyph_on_white else 248.0, dtype=np.float32)
    roi = bgr[y : y + th, x : x + tw].astype(np.float32)
    blended = roi * (1.0 - alpha[..., None]) + target * alpha[..., None]
    bgr[y : y + th, x : x + tw] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return bgr


def test_runway_frame_detector_scales_by_short_side_and_rejects_misplaced_or_dark_text() -> None:
    assert "runway" in VIDEO_VISIBLE_MARKS

    for width, height in ((1280, 720), (720, 1280), (960, 834)):
        frame = _render_runway_frame(width, height)
        det = detect_runway_frame(frame)
        assert det.region is not None, (width, height)
        assert det.confidence >= 0.65, (width, height, det.confidence)
        rx, ry, rw, rh = det.region
        short = min(width, height)
        expected_x = width - round(short * 0.125) - round(short / 24.0)
        expected_y = height - round(short * 0.0285) - round(short / 24.0)
        assert rx <= expected_x + 2
        assert rx + rw >= width - round(short / 24.0) - 2
        assert abs(ry - expected_y) <= 8
        assert rh >= round(short * 0.025)

    inland = _render_runway_frame(1280, 720, margin_frac=0.075)
    assert detect_runway_frame(inland).confidence == 0.0

    dark_on_light = _render_runway_frame(1280, 720, dark_glyph_on_white=True)
    assert detect_runway_frame(dark_on_light).confidence == 0.0

    saturated_yellow = _render_runway_frame(1280, 720, glyph_bgr=(0.0, 245.0, 245.0))
    assert detect_runway_frame(saturated_yellow).confidence == 0.0


def test_runway_provenance_corroboration_and_paid_c2pa_negative_control() -> None:
    paid_fixture = ROOT / "data" / "fixtures" / "provenance" / "runway-gen45-video.mp4"
    markers = get_ai_metadata(paid_fixture)
    assert has_runway_video_provenance(markers) is True
    assert confirms_video_provenance("runway", markers) is True
    assert contradicts_video_provenance("runway", markers) is False
    assert contradicts_video_provenance("sora", markers) is True

    google_markers = {
        "issuer": "Google LLC",
        "claim_generator": "Google C2PA",
        "source_type": "trainedAlgorithmicMedia (AI-generated)",
        "c2pa_validation_state": "Valid",
        "c2pa_integrity": "valid",
        "c2pa_signature": "valid",
    }
    assert has_runway_video_provenance(google_markers) is False
    assert contradicts_video_provenance("runway", google_markers) is True

    report = identify_video(paid_fixture, check_visible=True)
    assert report.has_ai_metadata is True
    assert report.platform == "Runway"
    assert report.visible_mark is None


def test_runway_video_identify_and_visible_removal_round_trip(tmp_path: Path) -> None:
    if find_video_tool("ffmpeg") is None or find_video_tool("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe required")

    src = tmp_path / "runway_free.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (960, 540))
    assert writer.isOpened()
    frame_i16 = _render_runway_frame(960, 540).astype(np.int16)
    variants = [np.clip(frame_i16 + delta, 0, 255).astype(np.uint8) for delta in range(-2, 3)]
    for idx in range(18):
        writer.write(variants[idx % 5])
    writer.release()

    before = identify_video(src, check_visible=True)
    assert before.visible_mark == "runway"
    assert before.platform == "Runway"
    assert before.visible_detected_frames == 18

    cleaned = tmp_path / "runway_clean.mp4"
    result = remove_video_visible(src, cleaned, mark="auto", backend="cv2")
    assert result.mark == "runway"
    assert result.removed_frames == 18

    after = identify_video(cleaned, check_visible=True)
    assert after.visible_mark is None
