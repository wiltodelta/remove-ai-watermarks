"""CapCut AI top-left visible watermark detector/localizer.

International CapCut AI image exports render a semi-transparent ``CapCut Ai``
wordmark with a four-point sparkle dot above the ``i`` in the top-left corner
(~0.148 x 0.035 of the short side across portrait and landscape frames, inset by
~0.020 of the short side). Calibrated on the confirmed corpus carrier (0.694 NCC,
0.619 2D glyph detail; post-cv2 removal 0.144) against 60 tracked fixtures (max
0.299) and 1,498 corpus controls (p99 0.281, max 0.403 before 2D glyph-detail
projection, 0.053 on the top border negative; 0/1,558 false fires at 0.52).
"""

from __future__ import annotations

from remove_ai_watermarks._text_mark_engine import TextMarkConfig
from remove_ai_watermarks._text_mark_variants import CornerAnchoredBoxTextMarkEngine

DETECT_NCC_THRESHOLD = 0.52

_CONFIG = TextMarkConfig(
    name="CapCut AI",
    asset_name="capcut_alpha.png",
    corner="tl",
    margin_floor=2,
    width_frac=0.22,
    height_frac=0.08,
    margin_x_frac=0.006,
    margin_bottom_frac=0.006,
    max_saturation=80,
    logo_min_luma=95,
    tophat_delta=8,
    morph_open_size=3,
    detect_min_coverage=0.01,
    detect_ncc_threshold=DETECT_NCC_THRESHOLD,
    detect_frontend="contrast",
    scale_basis="short",
    ladder=(0.92, 1.0, 1.08),
    alpha_width_frac=0.148,
    alpha_height_frac=0.148 * 78 / 333,
    min_gw=24,
    provenance_ncc_factor=1.0,
)


class CapCutEngine(CornerAnchoredBoxTextMarkEngine):
    """Detect and localize the top-left CapCut AI wordmark."""

    _ANCHOR_MAX_X = 0.040
    _ANCHOR_MAX_Y = 0.040

    def __init__(self) -> None:
        super().__init__(_CONFIG)
