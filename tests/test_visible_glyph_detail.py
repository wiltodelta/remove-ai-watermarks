"""Glyph-detail floor on text-mark verdicts, and the Spanish Samsung short-side pass."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from remove_ai_watermarks import _text_mark_engine
from remove_ai_watermarks._text_mark_engine import TextMarkLocation, TextMarkScan
from remove_ai_watermarks.dola_engine import DolaEngine
from remove_ai_watermarks.samsung_engine import SamsungEngine


def _scan_with_patch(patch: np.ndarray, score: float) -> TextMarkScan:
    h, w = patch.shape[:2]
    return TextMarkScan(
        TextMarkLocation(0, 0, w + 20, h + 20),
        np.zeros((h + 20, w + 20), np.uint8),
        1000,
        frame=(1000, 1000),
        coverage=0.2,
        score=score,
        match_box=(10, 10, 10 + w - 1, 10 + h - 1),
        match_patch=patch,
    )


class TestGlyphDetailFloor:
    """An NCC match whose 2D strokes do not follow the wordmark is not the wordmark."""

    @pytest.mark.parametrize("engine", [DolaEngine(), SamsungEngine()], ids=["dola", "samsung"])
    def test_the_wordmark_strokes_pass(self, engine) -> None:
        silhouette = engine._glyph_silhouette()
        assert silhouette is not None
        patch = cv2.resize(silhouette, (240, 40), interpolation=cv2.INTER_AREA)

        det = engine._verdict(_scan_with_patch(patch, 0.9), provenance=False)

        assert det.detected

    @pytest.mark.parametrize("engine", [DolaEngine(), SamsungEngine()], ids=["dola", "samsung"])
    def test_text_like_bars_are_demoted_at_either_trust_level(self, engine) -> None:
        patch = np.zeros((40, 240), np.uint8)
        for x in range(4, 236, 14):  # a run of evenly spaced glyph-height strokes
            patch[8:32, x : x + 6] = 255

        for provenance in (False, True):
            det = engine._verdict(_scan_with_patch(patch, 0.9), provenance=provenance)
            assert not det.detected
            assert det.confidence == pytest.approx(0.9)


def test_spanish_samsung_label_on_a_large_portrait_photo_is_found_on_the_short_side() -> None:
    """The label scales with the short side; the width-sized Spanish pass missed it."""
    engine = SamsungEngine()
    variant = next(v for v in engine._variants if v.config.name.startswith("Samsung Galaxy AI (es, short"))
    config = variant.config
    width, height = 1500, 2600
    clean = np.full((height, width, 3), 70, np.uint8)
    alpha = _text_mark_engine.load_alpha_template(config.asset_name)
    assert alpha is not None
    base = variant.scale_base(clean)
    gw, gh = int(config.alpha_width_frac * base), int(config.alpha_height_frac * base)
    glyphs = cv2.resize(alpha, (gw, gh), interpolation=cv2.INTER_LINEAR)[:, :, None]
    loc = variant.locate(clean)
    x = loc.x + round(variant._BOX_PAD_LEFT_HEIGHT * gh)
    y = loc.y + loc.h - gh
    marked = clean.copy()
    region = marked[y : y + gh, x : x + gw].astype(np.float32)
    stamped = region * (1 - 0.45 * glyphs) + 235 * 0.45 * glyphs
    marked[y : y + gh, x : x + gw] = np.clip(stamped, 0, 255).astype(np.uint8)

    det = engine.detect(marked)

    assert det.detected
    assert det.template_name == config.name
    assert not engine.detect(clean).detected
