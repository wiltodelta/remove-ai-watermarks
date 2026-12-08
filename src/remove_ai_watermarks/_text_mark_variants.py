"""Combine independently gated text layouts and retain their mask geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from remove_ai_watermarks._text_mark_engine import (
    BottomRightAnchoredEngine,
    TextMarkConfig,
    TextMarkDetection,
    TextMarkEngine,
    TextMarkLocation,
    TextMarkScan,
    best_detection,
    glyph_detail_ncc,
    iter_match_peaks,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


class TextMarkVariantsMixin(TextMarkEngine):
    """Add independently configured layouts to an existing text-mark engine."""

    _variants: tuple[TextMarkEngine, ...] = ()
    config: TextMarkConfig

    def detect_both(self, image: NDArray[Any] | None) -> tuple[TextMarkDetection, TextMarkDetection]:
        pairs = [super().detect_both(image), *(engine.detect_both(image) for engine in self._variants)]
        return best_detection(*(pair[0] for pair in pairs)), best_detection(*(pair[1] for pair in pairs))

    def detect(self, image: NDArray[Any], *, provenance: bool = False) -> TextMarkDetection:
        return self.detect_both(image)[int(provenance)]

    def variant_engine(self, detection: TextMarkDetection) -> TextMarkEngine:
        for engine in (*self._variants, self):
            if engine.config.asset_name == detection.template_asset and detection.template_name in (
                None,
                engine.config.name,
            ):
                return engine
        return self

    def footprint_mask(
        self,
        image: NDArray[Any] | None,
        *,
        force: bool = False,
        dilate: int | None = None,
        detection: TextMarkDetection | None = None,
    ) -> NDArray[Any] | None:
        if image is None or image.size == 0 or force:
            return super().footprint_mask(image, force=force, dilate=dilate, detection=detection)
        det = detection if detection is not None else self.detect(image)
        engine = self.variant_engine(det)
        if engine is self:
            return super().footprint_mask(image, force=False, dilate=dilate, detection=det)
        return engine.footprint_mask(image, force=False, dilate=dilate, detection=det)


class GlyphTextMarkEngine(TextMarkEngine):
    """Use the accepted template's aligned strokes instead of a textured ROI."""

    def footprint_mask(
        self,
        image: NDArray[Any] | None,
        *,
        force: bool = False,
        dilate: int | None = None,
        detection: TextMarkDetection | None = None,
    ) -> NDArray[Any] | None:
        from remove_ai_watermarks._text_mark_engine import load_alpha_template

        if force:
            return super().footprint_mask(image, force=True, dilate=dilate, detection=detection)
        if image is None or image.size == 0:
            return None
        det = detection if detection is not None else self.detect(image)
        alpha = load_alpha_template(self.config.asset_name)
        if alpha is None or not det.detected:
            return None
        return self._aligned_alpha_mask(
            image,
            det,
            alpha,
            alpha_floor=0.05,
            dilate=dilate,
            base_dilate=2,
        )

    def _anchored_ladder_best(
        self,
        image: NDArray[Any],
        loc: TextMarkLocation,
        *,
        response: NDArray[Any] | None = None,
        max_x_frac: float,
        max_y_frac: float,
        accept: Callable[[NDArray[Any], NDArray[Any]], bool] | None = None,
    ) -> tuple[float, tuple[int, int, int, int] | None]:
        """Find the strongest template match within the corner anchor window.

        ``accept(patch, silhouette)`` is a per-candidate gate: the strongest accepted
        match wins, so a rejected decoy cannot hide a valid mark. When nothing passes,
        the strongest raw match is returned for the caller's own verdict.
        """
        resp = self._detect_response(image, loc) if response is None else response
        silhouette = self._glyph_silhouette()
        if resp is None or silhouette is None:
            return 0.0, None
        frame_h, frame_w = image.shape[:2]
        anchor_base = min(frame_h, frame_w)
        base = self.scale_base(image)
        cfg = self.config
        corner = cfg.corner
        best_score = 0.0
        best_box: tuple[int, int, int, int] | None = None
        floor = cfg.detect_ncc_threshold * min(1.0, cfg.provenance_ncc_factor)
        accepted_score = 0.0
        accepted_box: tuple[int, int, int, int] | None = None
        for scale in cfg.ladder:
            glyph_w = max(cfg.min_gw, int(cfg.alpha_width_frac * base * scale))
            glyph_h = max(4, int(cfg.alpha_height_frac * base * scale))
            if glyph_w >= resp.shape[1] or glyph_h >= resp.shape[0]:
                continue
            scores_w = resp.shape[1] - glyph_w + 1
            scores_h = resp.shape[0] - glyph_h + 1
            if "r" in corner:
                min_x = max(0, round(frame_w - loc.x - glyph_w - max_x_frac * anchor_base))
                max_x = min(scores_w - 1, frame_w - loc.x - glyph_w)
            else:
                min_x = 0
                max_x = min(scores_w - 1, max(0, round(max_x_frac * anchor_base - loc.x)))
            if "b" in corner:
                min_y = max(0, round(frame_h - loc.y - glyph_h - max_y_frac * anchor_base))
                max_y = min(scores_h - 1, frame_h - loc.y - glyph_h)
            else:
                min_y = 0
                max_y = min(scores_h - 1, max(0, round(max_y_frac * anchor_base - loc.y)))
            if min_x > max_x or min_y > max_y:
                continue
            plain = template = cv2.resize(silhouette, (glyph_w, glyph_h), interpolation=cv2.INTER_AREA)
            if cfg.template_blur > 0 and cfg.detect_frontend != "binary":
                k = max(3, round(cfg.template_blur * glyph_h) | 1)
                template = cv2.GaussianBlur(template, (k, k), 0)
            sub = np.ascontiguousarray(resp[min_y : max_y + glyph_h, min_x : max_x + glyph_w])
            scores = cv2.matchTemplate(sub, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, point = cv2.minMaxLoc(scores)
            if score > best_score:
                x, y = min_x + int(point[0]), min_y + int(point[1])
                best_score = float(score)
                best_box = (x, y, x + glyph_w - 1, y + glyph_h - 1)
            if accept is None or score < floor:
                continue
            for peak, peak_x, peak_y in iter_match_peaks(scores, glyph_w, glyph_h, floor=floor):
                if peak <= accepted_score:
                    break
                x, y = min_x + peak_x, min_y + peak_y
                if accept(resp[y : y + glyph_h, x : x + glyph_w], plain):
                    accepted_score = peak
                    accepted_box = (x, y, x + glyph_w - 1, y + glyph_h - 1)
                    break
        return (best_score, best_box) if accepted_box is None else (accepted_score, accepted_box)


class BottomRightGlyphTextMarkEngine(GlyphTextMarkEngine, BottomRightAnchoredEngine):
    """Glyph-mask variant whose accepted match must hug the bottom-right corner."""

    _ANCHOR_MAX_RIGHT = 0.04
    _ANCHOR_MAX_BOTTOM = 0.04

    def _ladder_best(
        self,
        image: NDArray[Any],
        loc: TextMarkLocation,
        *,
        response: NDArray[Any] | None = None,
    ) -> tuple[float, tuple[int, int, int, int] | None]:
        return self._anchored_ladder_best(
            image,
            loc,
            response=response,
            max_x_frac=self._ANCHOR_MAX_RIGHT,
            max_y_frac=self._ANCHOR_MAX_BOTTOM,
        )


def _box_footprint(
    engine: GlyphTextMarkEngine,
    image: NDArray[Any] | None,
    *,
    force: bool,
    dilate: int | None,
    detection: TextMarkDetection | None,
    pad_left_height: float,
    pad_right_height: float,
    pad_y: int = 0,
    pad_y_height: float = 0.0,
    default_dilate: int = 2,
) -> NDArray[Any] | None:
    """Mask the full winning text rectangle for outlined or stacked layouts."""
    if image is None or image.size == 0 or force:
        return GlyphTextMarkEngine.footprint_mask(
            engine,
            image,
            force=force,
            dilate=dilate,
            detection=detection,
        )
    det = detection if detection is not None else engine.detect(image)
    if not det.detected or det.match_box is None:
        return None
    from remove_ai_watermarks import region_eraser

    loc = engine.locate(image)
    x0, y0, x1, y1 = det.match_box
    extra_left = round((y1 - y0 + 1) * pad_left_height)
    extra_right = round((y1 - y0 + 1) * pad_right_height)
    pad_y += round((y1 - y0 + 1) * pad_y_height)
    pad = default_dilate if dilate is None else max(0, dilate)
    return region_eraser.boxes_to_mask(
        image.shape[:2],
        [
            (
                # Signed origin: boxes_to_mask clips each edge on its own, so a pad cut
                # off at the frame border does not move the opposite edge.
                loc.x + x0 - extra_left,
                loc.y + y0 - pad_y,
                x1 - x0 + 1 + extra_left + extra_right,
                y1 - y0 + 1 + 2 * pad_y,
            )
        ],
        dilate=pad,
    )


class BoxTextMarkEngine(GlyphTextMarkEngine):
    """Text detector with a solid detector-aligned removal footprint."""

    _BOX_PAD_LEFT_HEIGHT = 0.0
    _BOX_PAD_RIGHT_HEIGHT = 0.0
    _BOX_PAD_Y = 0
    # Vertical pad as a fraction of the matched height, added to ``_BOX_PAD_Y``.
    _BOX_PAD_Y_HEIGHT = 0.0
    _BOX_DEFAULT_DILATE = 2

    def footprint_mask(
        self,
        image: NDArray[Any] | None,
        *,
        force: bool = False,
        dilate: int | None = None,
        detection: TextMarkDetection | None = None,
    ) -> NDArray[Any] | None:
        return _box_footprint(
            self,
            image,
            force=force,
            dilate=dilate,
            detection=detection,
            pad_left_height=self._BOX_PAD_LEFT_HEIGHT,
            pad_right_height=self._BOX_PAD_RIGHT_HEIGHT,
            pad_y=self._BOX_PAD_Y,
            pad_y_height=self._BOX_PAD_Y_HEIGHT,
            default_dilate=self._BOX_DEFAULT_DILATE,
        )


class BottomRightBoxTextMarkEngine(BottomRightGlyphTextMarkEngine):
    """Anchored text detector with a solid detector-aligned footprint."""

    _BOX_PAD_LEFT_HEIGHT = 0.0
    _BOX_PAD_RIGHT_HEIGHT = 0.0

    def footprint_mask(
        self,
        image: NDArray[Any] | None,
        *,
        force: bool = False,
        dilate: int | None = None,
        detection: TextMarkDetection | None = None,
    ) -> NDArray[Any] | None:
        return _box_footprint(
            self,
            image,
            force=force,
            dilate=dilate,
            detection=detection,
            pad_left_height=self._BOX_PAD_LEFT_HEIGHT,
            pad_right_height=self._BOX_PAD_RIGHT_HEIGHT,
        )


@dataclass(frozen=True)
class _CornerTextMarkScan(TextMarkScan):
    detail_ok: bool = True


class CornerAnchoredBoxTextMarkEngine(BoxTextMarkEngine):
    """Box-footprint detector constrained to a corner anchor and 2D glyph detail."""

    _ANCHOR_MAX_X = 0.045
    _ANCHOR_MAX_Y = 0.050
    _MIN_GLYPH_DETAIL_NCC = 0.40

    def _ladder_best(
        self,
        image: NDArray[Any],
        loc: TextMarkLocation,
        *,
        response: NDArray[Any] | None = None,
    ) -> tuple[float, tuple[int, int, int, int] | None]:
        return self._anchored_ladder_best(
            image,
            loc,
            response=response,
            max_x_frac=self._ANCHOR_MAX_X,
            max_y_frac=self._ANCHOR_MAX_Y,
            accept=self._detail_ok if self._MIN_GLYPH_DETAIL_NCC > 0.0 else None,
        )

    def _detail_ok(self, patch: NDArray[Any], template: NDArray[Any]) -> bool:
        return glyph_detail_ncc(patch, template) >= self._MIN_GLYPH_DETAIL_NCC

    def _scan(self, image: NDArray[Any] | None) -> TextMarkScan:
        scan = super()._scan(image)
        if self._MIN_GLYPH_DETAIL_NCC <= 0.0 or scan.score is None:
            return scan
        min_gate = self.config.detect_ncc_threshold * self.config.provenance_ncc_factor
        if scan.score < min_gate:
            return scan
        patch = scan.match_patch
        silhouette = self._glyph_silhouette()
        detail_ok = False
        if patch is not None and silhouette is not None:
            template = cv2.resize(silhouette, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_AREA)
            detail_ok = self._detail_ok(patch, template)
        return _CornerTextMarkScan(
            loc=scan.loc,
            box=scan.box,
            base=scan.base,
            frame=scan.frame,
            coverage=scan.coverage,
            score=scan.score,
            match_box=scan.match_box,
            match_patch=scan.match_patch,
            detail_ok=detail_ok,
        )

    def _post_gate(self, det: TextMarkDetection, scan: TextMarkScan) -> TextMarkDetection:
        if det.detected and not getattr(scan, "detail_ok", True):
            det.detected = False
        return det
