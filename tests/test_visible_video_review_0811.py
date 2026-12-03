"""Regression tests for the 0.81.1 visible-mark and video review findings."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pytest

from remove_ai_watermarks import _text_mark_variants, video_messages, video_tools, video_visible
from remove_ai_watermarks._text_mark_engine import TextMarkDetection, iter_match_peaks
from remove_ai_watermarks.capcut_engine import CapCutEngine
from remove_ai_watermarks.samsung_engine import SamsungEngine
from remove_ai_watermarks.video_encoding import probe_video_timestamps
from remove_ai_watermarks.video_visible import VISIBLE_MARK_POLICIES, FrameLocalization, stabilize_localizations

if TYPE_CHECKING:
    from pathlib import Path

BOX = (1700, 980, 200, 60)


def _detections(mark: str, total: int, *runs: range) -> list[FrameLocalization]:
    policy = VISIBLE_MARK_POLICIES[mark]
    score = max(policy.strong_floor, policy.weak_floor) + 0.05
    marked = {index for run in runs for index in run}
    return [FrameLocalization(i, score, BOX) if i in marked else FrameLocalization(i, 0.0, None) for i in range(total)]


@pytest.mark.parametrize("mark", ["sora", "veo", "kling", "runway"])
@pytest.mark.parametrize("runs", [(range(200, 240),), (range(21), range(219, 240)), (range(100, 130),)])
def test_carry_stays_near_each_confirmed_run(mark: str, runs: tuple[range, ...]) -> None:
    reach = VISIBLE_MARK_POLICIES[mark].min_stable_frames
    accepted = stabilize_localizations(mark, _detections(mark, 240, *runs), provenance=True)
    expected = {i for run in runs for i in range(max(0, run.start - reach), min(240, run.stop + reach))}
    assert {i for i, region in enumerate(accepted) if region is not None} == expected


def test_transition_chain_is_followed_through_a_fade_in_both_directions() -> None:
    policy = VISIBLE_MARK_POLICIES["runway"]
    detections = _detections("runway", 200, range(80, 110))
    for index in (60, 70, 120, 130, 180):
        detections[index] = FrameLocalization(index, policy.transition_floor + 0.02, BOX)
    accepted = stabilize_localizations("runway", detections)
    covered = {index for index, region in enumerate(accepted) if region is not None}
    assert covered == set(range(48, 143)) | {180}


def test_carry_repeats_the_confirmed_box_not_a_transition_match() -> None:
    policy = VISIBLE_MARK_POLICIES["sora"]
    detections = _detections("sora", 60, range(20, 30))
    detections[32] = FrameLocalization(32, policy.transition_floor + 0.02, (BOX[0], BOX[1] + 9, *BOX[2:]))
    accepted = stabilize_localizations("sora", detections, provenance=True)
    assert accepted[32] == (BOX[0], BOX[1] + 9, *BOX[2:])
    assert accepted[33:38] == [BOX] * 5
    assert accepted[38:] == [None] * 22


@pytest.fixture
def vfr_10bit(tmp_path: Path) -> Path:
    av = pytest.importorskip("av")
    path = tmp_path / "vfr10.mkv"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p10le"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 10)
        for level, pts in enumerate((0, 1, 5, 12)):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 40 * level + 30, np.uint8), format="bgr24")
            frame = frame.reformat(format="yuv420p10le")
            frame.pts, frame.time_base = pts, Fraction(1, 10)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def test_16bit_reader_returns_each_vfr_frame_once(vfr_10bit: Path) -> None:
    from remove_ai_watermarks.video_decode import open_video_capture_16bit

    capture = open_video_capture_16bit(vfr_10bit, width=64, height=48)
    levels = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            levels.append(int(frame.mean()) >> 8)
    finally:
        capture.release()
    assert len(levels) == len(probe_video_timestamps(vfr_10bit)) == 4
    assert levels == sorted(set(levels))


@pytest.mark.parametrize("plant", ["cwd", "pythonpath", "cache"])
def test_bundle_helper_ignores_planted_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: str) -> None:
    pytest.importorskip("filelock")
    planted = tmp_path / ("planted" if plant != "cache" else ".cache/remove-ai-watermarks/ffmpeg")
    planted.mkdir(parents=True)
    (planted / "json.py").write_text("raise SystemExit('planted module ran')\n")
    if plant == "cwd":
        monkeypatch.chdir(planted)
    elif plant == "pythonpath":
        monkeypatch.setenv("PYTHONPATH", str(planted))
    seen: dict[str, Any] = {}
    real_run = subprocess.run

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs)
        code = "import json; print(json.dumps(['ffmpeg', 'ffprobe']))"
        return real_run([*command[: command.index("-c") + 1], code], **kwargs)

    monkeypatch.setattr(video_tools, "bundled_video_tools_available", lambda: True)
    monkeypatch.setattr(video_tools.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(video_tools.subprocess, "run", run)
    video_tools._bundled_tools.cache_clear()
    try:
        assert video_tools._bundled_tools() == ("ffmpeg", "ffprobe")
    finally:
        video_tools._bundled_tools.cache_clear()
    assert seen["stdin"] is subprocess.DEVNULL
    assert seen["cwd"] == tmp_path / ".cache" / "remove-ai-watermarks" / "ffmpeg"


def _clip(path: Path, *, offset: str = "0", setpts: str = "PTS") -> Path:
    ffmpeg = video_tools.require_video_tool("ffmpeg")
    subprocess.run(  # noqa: S603 - synthetic fixture
        [
            *(ffmpeg, "-v", "error", "-y", "-itsoffset", offset, "-f", "lavfi"),
            *("-i", "testsrc2=size=64x64:rate=10:duration=1", "-f", "lavfi", "-i", "sine=duration=3"),
            *("-vf", f"setpts='{setpts}'", "-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "aac", str(path)),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.mark.parametrize("case", ["offset", "burst-hold"])
def test_message_codec_candidate_keeps_source_presentation_times(tmp_path: Path, case: str) -> None:
    source = tmp_path / "source.mp4"
    if case == "offset":
        _clip(source, offset="2")
    else:
        _clip(source, setpts="if(lt(N,9),N,N+30)/10/TB")
    result = video_messages.remove_video_message(
        source,
        tmp_path / "out.mp4",
        reference_hex="0" * 64,
        method="codec",
        force=True,
        verify=False,
        long_side=64,
    )
    before, after = probe_video_timestamps(source), probe_video_timestamps(tmp_path / "out.mp4")
    assert result.output is not None
    assert after[0] == pytest.approx(before[0], abs=0.001)
    assert after[-1] == pytest.approx(before[-1], abs=0.001)
    assert all(min(abs(a - b) for b in before) < 0.001 for a in after)


@pytest.mark.parametrize("suffix", [".avi", ".flv"])
def test_message_output_that_would_shift_frames_is_refused(tmp_path: Path, suffix: str) -> None:
    out = tmp_path / f"out{suffix}"
    with pytest.raises(ValueError, match="frame times"):
        video_messages.remove_video_message(
            _clip(tmp_path / "source.mp4", offset="2"),
            out,
            reference_hex="0" * 64,
            method="codec",
            force=True,
            verify=False,
        )
    assert not out.exists()


def test_message_vae_candidate_receives_the_selected_source_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from remove_ai_watermarks import video_invisible
    from remove_ai_watermarks._internal import video_message_regeneration

    source = _clip(tmp_path / "source.mp4", offset="2")
    seen: dict[str, Any] = {}

    def regenerate(_source: Path, _target: Path, **kwargs: Any) -> None:
        seen.update(kwargs, frames=list(kwargs["_frame_stream"]))
        raise RuntimeError("captured")

    monkeypatch.setattr(video_invisible, "regenerate_video_candidate", regenerate)
    monkeypatch.setattr(video_message_regeneration, "load_runtime", lambda _device: object())
    with pytest.raises(RuntimeError, match="captured"):
        video_messages.remove_video_message(
            source, tmp_path / "out.mp4", reference_hex="0" * 64, method="vae", force=True, verify=False
        )
    assert seen["fps"] is None
    assert seen["timestamps"][0] == pytest.approx(2.0, abs=0.001)
    assert len(seen["frames"]) == len(seen["timestamps"])


def test_message_codec_candidate_ends_with_the_source_video(tmp_path: Path) -> None:
    from remove_ai_watermarks.video_seedance import _clock

    source, target = tmp_path / "source.mp4", tmp_path / "out.mp4"
    _clip(source, setpts="if(lt(N,9),N,N+30)/10/TB")
    # Dropping the last sampled frame leaves the end to the previous frame's duration.
    video_messages._encode_timed_frames(
        (np.full((64, 64, 3), 90, np.uint8) for _ in range(2)),
        source,
        target,
        size=(64, 64),
        fps=10.0,
        timestamps=probe_video_timestamps(source)[:2],
    )
    ends = [float(_clock(path)["streams"][0]["duration"]) for path in (source, target)]
    assert ends[0] == pytest.approx(ends[1], abs=0.001)


@pytest.mark.parametrize("suffix", [".mkv", ".flv"])
def test_message_codec_delivers_a_decimated_silent_clip(tmp_path: Path, suffix: str) -> None:
    source, target = tmp_path / "source.mp4", tmp_path / f"out{suffix}"
    subprocess.run(  # noqa: S603 - synthetic fixture
        [
            *(video_tools.require_video_tool("ffmpeg"), "-v", "error", "-f", "lavfi"),
            *("-i", "testsrc2=size=64x64:rate=30:duration=1", "-c:v", "libx264", str(source)),
        ],
        check=True,
        capture_output=True,
    )
    video_messages.remove_video_message(
        source, target, reference_hex="0" * 64, method="codec", force=True, verify=False, long_side=64
    )
    delivered = probe_video_timestamps(target)
    assert len(delivered) == 12
    assert delivered[-1] < 1.2


@pytest.mark.parametrize("rate", [0.4, 7.3, 12.0, 60.0])
def test_selection_clock_reproduces_the_selection_at_any_rate(rate: float) -> None:
    from remove_ai_watermarks.video_invisible import select_sampled_indices

    selected = [0, 3, 4, 9]
    assert select_sampled_indices(video_messages._selection_clock(12, selected), rate) == selected


def test_match_peaks_are_distinct_ordered_and_leave_the_input_alone() -> None:
    scores = np.zeros((20, 60), np.float32)
    scores[5, 10], scores[5, 12], scores[5, 40], scores[15, 50] = 0.9, 0.88, 0.7, 0.2
    before = scores.copy()
    peaks = [(round(s, 2), x, y) for s, x, y in iter_match_peaks(scores, 30, 8, floor=0.5)]
    assert peaks == [(0.9, 10, 5), (0.7, 40, 5)]
    np.testing.assert_array_equal(scores, before)
    assert [x for _s, x, _y in iter_match_peaks(scores, 30, 8, floor=0.95)] == [10]


def _runway_frame() -> tuple[np.ndarray, int, int, int, int]:
    frame = np.full((720, 1280, 3), 70, np.uint8)
    template = video_visible._template_sources()["runway"]
    th = round(720 * 0.029)
    tw = round(template.shape[1] * th / template.shape[0])
    x, y = 1280 - tw - 30, 720 - th - 30
    return frame, x, y, tw, th


def _stamp_runway(frame: np.ndarray, x: int, y: int, tw: int, th: int, opacity: float) -> None:
    template = video_visible._template_sources()["runway"]
    alpha = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255 * opacity
    roi = frame[y : y + th, x : x + tw]
    roi[:] = (roi * (1 - alpha) + 245 * alpha).astype(np.uint8)


def test_runway_decoy_outside_the_margins_does_not_hide_the_mark() -> None:
    frame, x, y, tw, th = _runway_frame()
    _stamp_runway(frame, x, y, tw, th, 0.9)
    alone = video_visible.detect_runway_frame(frame)
    assert alone.region is not None
    rng = np.random.default_rng(0)
    frame[y - 4 : y + th + 4, x - 4 : x + tw + 4] = np.clip(
        frame[y - 4 : y + th + 4, x - 4 : x + tw + 4] + rng.normal(0, 70, (th + 8, tw + 8, 1)), 0, 255
    ).astype(np.uint8)
    _stamp_runway(frame, x, 720 - th - 4, tw, th, 0.9)  # cleaner copy below the margin
    found = video_visible.detect_runway_frame(frame)
    assert found.region is not None
    assert video_visible._region_iou(found.region, alone.region) > 0.8


def test_samsung_paper_decoy_does_not_hide_the_mark(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = SamsungEngine()._variants[1]
    image = np.full((1402, 1122, 3), 120, np.uint8)
    loc = engine.locate(image)
    scale = engine.config.ladder[1]
    gw = int(engine.config.alpha_width_frac * 1122 * scale)
    gh = max(8, int(engine.config.alpha_height_frac * 1122 * scale))
    x = round(0.025 * 1122)
    # A white-paper, dark-ink patch scores best; the translucent mark sits below it.
    decoy = image[loc.y : loc.y + gh, loc.x + x : loc.x + x + gw]
    decoy[:] = 255
    decoy[:, ::8] = 20
    scores = np.full((loc.h - gh + 1, loc.w - gw + 1), 0.1, np.float32)
    scores[0, x], scores[-1, x] = 0.9, 0.6
    monkeypatch.setattr(cv2, "matchTemplate", lambda *_a: scores.copy())
    response = np.zeros((loc.h, loc.w), np.uint8)
    score, box = engine._ladder_best(image, loc, response=response)
    assert score == pytest.approx(0.6)
    assert box is not None
    assert box[1] == scores.shape[0] - 1


def test_corner_mark_detail_reject_falls_through_to_the_next_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = CapCutEngine()
    image = np.full((1080, 1920, 3), 90, np.uint8)
    loc = engine.locate(image)
    response = np.zeros((loc.h, loc.w), np.uint8)
    response[:] = np.arange(loc.h, dtype=np.uint8)[:, None]

    def match(sub: np.ndarray, template: np.ndarray, _method: int) -> np.ndarray:
        scores = np.zeros((sub.shape[0] - template.shape[0] + 1, sub.shape[1] - template.shape[1] + 1), np.float32)
        scores[0, 0], scores[-1, 0] = 0.95, 0.80
        return scores

    monkeypatch.setattr(_text_mark_variants.cv2, "matchTemplate", match)
    monkeypatch.setattr(CapCutEngine, "_detail_ok", lambda _self, patch, _template: int(patch[0, 0]) > 0)
    score, box = engine._ladder_best(image, loc, response=response)
    assert score == pytest.approx(0.80)
    assert box is not None
    assert box[1] > 0
    monkeypatch.setattr(CapCutEngine, "_detail_ok", lambda *_a: False)
    assert engine._ladder_best(image, loc, response=response)[0] == pytest.approx(0.95)


@pytest.mark.parametrize(("variant", "dilate"), [(0, 0), (1, 0)])
def test_box_footprint_clips_each_edge_on_its_own(variant: int, dilate: int) -> None:
    engine = SamsungEngine()._variants[variant]
    image = np.zeros((1402, 1122, 3), np.uint8)
    loc = engine.locate(image)
    x0, y0, x1, y1 = -loc.x + 2, 5, 120, 30
    detection = TextMarkDetection(detected=True, match_box=(x0, y0, x1, y1), template_asset=engine.config.asset_name)
    mask = engine.footprint_mask(image, dilate=dilate, detection=detection)
    assert mask is not None
    columns = np.flatnonzero(mask.any(axis=0))
    assert columns[0] == 0
    assert columns[-1] == loc.x + x1


def test_samsung_platform_does_not_name_one_language() -> None:
    from remove_ai_watermarks.watermark_registry import get_mark

    platform = get_mark("samsung").platform
    assert platform is not None
    assert platform.startswith("Samsung Galaxy AI")
    assert "Contenuti" not in platform
