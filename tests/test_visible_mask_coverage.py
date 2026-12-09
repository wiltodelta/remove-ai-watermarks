"""Removal masks that cover the whole rendered mark, and one mark per label.

A vendor re-renders its label a little heavier than the bundled alpha, so a mask
placed exactly on the template leaves stroke edges that every fill backend keeps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from remove_ai_watermarks import watermark_registry as reg
from remove_ai_watermarks._text_mark_engine import grow_to_glyph_evidence
from remove_ai_watermarks.watermark_registry import Candidate, Context, MarkDetection

if TYPE_CHECKING:
    import pytest


def _strokes(thickness: int) -> np.ndarray:
    mask = np.zeros((120, 240), np.uint8)
    for x in (40, 100, 160):
        cv2.line(mask, (x, 30), (x + 30, 90), 255, thickness)
    cv2.line(mask, (40, 30), (190, 30), 255, thickness)
    return mask


class TestGlyphEvidenceGrowth:
    def test_covers_a_heavier_render_of_the_same_strokes(self) -> None:
        rendered = _strokes(9)
        template = _strokes(5)
        gray = np.where(rendered > 0, 220, 50).astype(np.uint8)
        halo = cv2.dilate(template, np.ones((3, 3), np.uint8))

        grown = grow_to_glyph_evidence(gray, template, halo, reach=6)

        assert np.count_nonzero((rendered > 0) & (halo == 0)) > 0, "the template must miss edges for this test"
        assert np.count_nonzero((rendered > 0) & (grown == 0)) == 0

    def test_low_contrast_mark_is_left_alone(self) -> None:
        rendered = _strokes(9)
        template = _strokes(5)
        gray = np.where(rendered > 0, 140, 125).astype(np.uint8)
        halo = cv2.dilate(template, np.ones((3, 3), np.uint8))

        assert np.array_equal(grow_to_glyph_evidence(gray, template, halo, reach=6), halo)

    def test_bright_texture_that_does_not_touch_the_mask_stays_out(self) -> None:
        template = _strokes(5)
        gray = np.where(template > 0, 220, 50).astype(np.uint8)
        gray[100:104, 120:124] = 230  # a separate highlight within reach of the glyphs
        halo = cv2.dilate(template, np.ones((3, 3), np.uint8))

        grown = grow_to_glyph_evidence(gray, template, halo, reach=12)

        assert not grown[100:104, 120:124].any()


class TestRectangleFootprintGrowth:
    def test_stroke_cut_by_the_rectangle_is_recovered(self, monkeypatch: pytest.MonkeyPatch) -> None:
        engine = reg._engine("yuanbao")
        image = np.full((1200, 1600, 3), 20, np.uint8)
        loc = engine.locate(image)
        x0, y0 = loc.x + loc.w // 3, loc.y + loc.h // 3
        image[y0 : y0 + 60, x0 : x0 + 160] = 200  # the glyph body the blob found
        image[y0 - 6 : y0, x0 + 20 : x0 + 140] = 200  # a top bar just above the rectangle
        blob = np.zeros((loc.h, loc.w), np.uint8)
        blob[y0 - loc.y : y0 - loc.y + 60, x0 - loc.x : x0 - loc.x + 160] = 255
        monkeypatch.setattr(engine, "extract_mask", lambda img, location, **_: blob)
        monkeypatch.setattr(engine, "_footprint_rect", lambda img, location, **_: (x0, y0 - 2, x0 + 160, y0 + 60))

        mask = engine.footprint_mask(image, dilate=0)

        assert mask is not None
        assert mask[y0 - 6 : y0 - 2, x0 + 20 : x0 + 140].all()


def _candidate(key: str, region: tuple[int, int, int, int], confidence: float) -> Candidate:
    det = MarkDetection(key, key, "bottom-right", True, confidence, region)
    return Candidate(key, key, True, True, {}, strict_detection=det, relaxed_detection=det)


class TestOneMarkPerRegion:
    def test_metadata_confirmed_vendor_wins_an_overlapping_label(self) -> None:
        doubao = _candidate("doubao", (795, 1280, 225, 76), 0.51)
        workbuddy = _candidate("workbuddy", (795, 1223, 225, 133), 0.65)

        fired = reg.decide([doubao, workbuddy], Context(provenance=frozenset({"workbuddy"})))

        assert [d.candidate.key for d in fired] == ["workbuddy"]

    def test_stronger_match_wins_without_metadata(self) -> None:
        doubao = _candidate("doubao", (795, 1280, 225, 76), 0.71)
        workbuddy = _candidate("workbuddy", (795, 1223, 225, 133), 0.65)

        fired = reg.decide([doubao, workbuddy], Context())

        assert [d.candidate.key for d in fired] == ["doubao"]

    def test_marks_in_different_corners_are_all_kept(self) -> None:
        gemini = _candidate("gemini", (900, 900, 60, 60), 0.8)
        doubao = _candidate("doubao", (700, 20, 200, 60), 0.9)

        fired = reg.decide([gemini, doubao], Context())

        assert {d.candidate.key for d in fired} == {"gemini", "doubao"}


class TestGensparkGlyphFootprint:
    def test_center_mark_masks_strokes_not_the_whole_rectangle(self) -> None:
        from scripts.render_visible_examples import base_photo, stamp_image_mark

        stamped = stamp_image_mark("genspark", base_photo(1280, 960, seed=7))
        assert stamped is not None
        image, _box = stamped
        engine = reg._engine("genspark")
        det = engine.detect(image)
        assert det.detected

        mask = engine.footprint_mask(image, detection=det)

        assert mask is not None
        _, _, w, h = cv2.boundingRect(mask)
        assert np.count_nonzero(mask) < 0.7 * w * h
