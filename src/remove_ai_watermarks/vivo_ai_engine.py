"""Detect vivo's top-right AI-edit badge.

vivo Albums stamps edited images with three four-point sparkles and a medium-weight
``AI`` in the top-right corner, about 6.5% of the short side wide, light on dark
photos and gray on white documents (so the polarity-independent front-end).

Calibrated 2026-12-08 on the local evaluation corpus against a template drawn from
PIL polygons and Helvetica Neue Medium: four visible badges scored 0.66-0.86 while
3,000 corpus controls peaked at 0.43. The gate sits at 0.55, and vivo metadata
relaxes it to 0.45 for removal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from remove_ai_watermarks._text_mark_engine import TextMarkConfig, TextMarkDetection
from remove_ai_watermarks._text_mark_variants import CornerAnchoredBoxTextMarkEngine, GlyphTextMarkEngine

if TYPE_CHECKING:
    from numpy.typing import NDArray

_WIDTH_FRAC = 0.065
_GATE = 0.55
_METADATA_GATE = 0.45

_CONFIG = TextMarkConfig(
    name="vivo AI badge",
    asset_name="vivo_ai_alpha.png",
    corner="tr",
    margin_floor=2,
    width_frac=0.20,
    height_frac=0.12,
    margin_x_frac=0.0,
    margin_bottom_frac=0.0,
    max_saturation=255,
    logo_min_luma=0,
    tophat_delta=4,
    morph_open_size=3,
    detect_min_coverage=0.0,
    detect_ncc_threshold=_GATE,
    provenance_ncc_factor=_METADATA_GATE / _GATE,
    alpha_width_frac=_WIDTH_FRAC,
    alpha_height_frac=_WIDTH_FRAC * 97 / 239,
    detect_frontend="contrast",
    scale_basis="short",
    ladder=(0.92, 1.0, 1.08),
    min_gw=8,
)


class VivoAiEngine(CornerAnchoredBoxTextMarkEngine):
    """Detect and localize the vivo AI-edit badge."""

    _ANCHOR_MAX_X = 0.06
    _ANCHOR_MAX_Y = 0.06
    _MIN_GLYPH_DETAIL_NCC = 0.0

    # The drawn sparkles approximate the real ones, so the aligned glyph mask grows by
    # this fraction of the badge height to cover their anti-aliased edges.
    _GLYPH_DILATE_HEIGHT = 0.12

    def __init__(self) -> None:
        super().__init__(_CONFIG)

    def footprint_mask(
        self,
        image: NDArray[Any] | None,
        *,
        force: bool = False,
        dilate: int | None = None,
        detection: TextMarkDetection | None = None,
    ) -> NDArray[Any] | None:
        """Mask the aligned sparkle and ``AI`` strokes, not their box: the badge can
        sit over document text, which a solid box would erase with it."""
        det = detection if detection is not None or image is None or force else self.detect(image)
        if dilate is None and det is not None and det.match_box is not None:
            dilate = max(2, round((det.match_box[3] - det.match_box[1] + 1) * self._GLYPH_DILATE_HEIGHT))
        return GlyphTextMarkEngine.footprint_mask(self, image, force=force, dilate=dilate, detection=det)
