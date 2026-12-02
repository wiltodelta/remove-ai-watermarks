"""Jianying (剪映AI) bottom-right visible watermark detector/localizer.

Jianying (剪映), ByteDance's China CapCut product, stamps a bold ``剪映AI`` wordmark
in the bottom-right corner (~0.107 x 0.030 of the short side across portrait, tall
portrait, and landscape exports, inset by ~0.025 of the short side), often paired
with the top-left ``AI生成`` pill (corroborated via ``watermark_registry``).

Calibrated on confirmed corpus carriers (0.581-0.583 NCC, 0.510 2D glyph detail;
post-cv2 removal 0.087-0.104) against 60 tracked fixtures (max 0.326) and 1,498
corpus controls (p99 0.278, max 0.333; 0/1,558 false fires at 0.46).
"""

from __future__ import annotations

from remove_ai_watermarks._text_mark_engine import TextMarkConfig
from remove_ai_watermarks._text_mark_variants import CornerAnchoredBoxTextMarkEngine

DETECT_NCC_THRESHOLD = 0.46

_CONFIG = TextMarkConfig(
    name="Jianying AI",
    asset_name="jianying_alpha.png",
    corner="br",
    margin_floor=2,
    width_frac=0.18,
    height_frac=0.08,
    margin_x_frac=0.008,
    margin_bottom_frac=0.008,
    max_saturation=80,
    logo_min_luma=110,
    tophat_delta=8,
    morph_open_size=3,
    detect_min_coverage=0.01,
    detect_ncc_threshold=DETECT_NCC_THRESHOLD,
    detect_frontend="contrast",
    scale_basis="short",
    ladder=(0.94, 1.0, 1.06),
    alpha_width_frac=0.107,
    alpha_height_frac=0.107 * 102 / 318,
    min_gw=24,
    provenance_ncc_factor=1.0,
)


class JianyingEngine(CornerAnchoredBoxTextMarkEngine):
    """Detect and localize the bottom-right Jianying (剪映AI) wordmark."""

    def __init__(self) -> None:
        super().__init__(_CONFIG)
