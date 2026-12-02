"""MindVideo AI top-right visible watermark detector/localizer.

MindVideo AI image exports place a horizontal-bars play-triangle emblem followed by
``MindVideo AI`` in the top-right corner (~0.295 x 0.047 of the short side, inset by
~0.031-0.034 of the short side). Because the overlay renders light glyphs with a
subtle dark shadow on bright backgrounds, detection uses the polarity-independent
``contrast`` front end within a top-right anchor window, gated by 2D glyph-detail
correlation so horizontal ceiling tubes and letterbox borders cannot clear the gate.

Calibrated on real MindVideo AI captures (0.614-0.617 NCC, 0.444-0.454 2D glyph
detail; post-cv2 removal <= 0.360) against 60 tracked repository fixtures (max
0.387) and 1,498 corpus controls (p99 0.341, max 0.447 before the 2D glyph-detail
gate, 0.059 on the top horizontal-stripe negative; 0/1,558 false fires at 0.52).
"""

from __future__ import annotations

from remove_ai_watermarks._text_mark_engine import TextMarkConfig
from remove_ai_watermarks._text_mark_variants import CornerAnchoredBoxTextMarkEngine

DETECT_NCC_THRESHOLD = 0.52

_CONFIG = TextMarkConfig(
    name="MindVideo AI",
    asset_name="mindvideo_alpha.png",
    corner="tr",
    margin_floor=2,
    width_frac=0.44,
    height_frac=0.11,
    margin_x_frac=0.010,
    margin_bottom_frac=0.010,
    max_saturation=80,
    logo_min_luma=100,
    tophat_delta=8,
    morph_open_size=3,
    detect_min_coverage=0.01,
    detect_ncc_threshold=DETECT_NCC_THRESHOLD,
    detect_frontend="contrast",
    scale_basis="short",
    ladder=(0.86, 1.0, 1.14, 1.22),
    alpha_width_frac=0.295,
    alpha_height_frac=0.295 * 52 / 357,
    min_gw=32,
    provenance_ncc_factor=1.0,
)


class MindVideoEngine(CornerAnchoredBoxTextMarkEngine):
    """Detect and localize the top-right MindVideo AI badge and wordmark."""

    _ANCHOR_MAX_X = 0.055
    _ANCHOR_MAX_Y = 0.055

    def __init__(self) -> None:
        super().__init__(_CONFIG)
