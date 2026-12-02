"""Higgsfield AI bottom-right visible watermark detector/localizer.

Watermarked Higgsfield AI exports render a bold italic white ``HIGGSFIELD`` wordmark
followed by a slanted neon-lime rounded rectangle with ``AI`` knocked out (~0.2935 x
0.0425 of the short side, inset by ~0.0225 right and ~0.0322 bottom). Setting
``max_saturation=255`` retains the bright neon-lime badge (luminance ~216) alongside
the white wordmark while keeping the dark ``AI`` cutout, producing a single
high-contrast composite silhouette in the ``tophat`` front end.

Paid Higgsfield Soul / API exports carry ``hf-job-id`` metadata with no visible mark,
so ``provenance_ncc_factor`` remains ``1.0`` (strict only). Calibrated against the
confirmed 2048x2048 corpus carrier (0.706 NCC, 0.653 2D glyph detail; post-cv2
removal 0.114), 60 tracked fixtures (max 0.334), and 1,498 corpus controls (p99
0.356, max 0.416; 0/1,558 false fires at 0.54).
"""

from __future__ import annotations

from remove_ai_watermarks._text_mark_engine import TextMarkConfig
from remove_ai_watermarks._text_mark_variants import CornerAnchoredBoxTextMarkEngine

DETECT_NCC_THRESHOLD = 0.54

_CONFIG = TextMarkConfig(
    name="Higgsfield AI",
    asset_name="higgsfield_alpha.png",
    corner="br",
    margin_floor=2,
    width_frac=0.38,
    height_frac=0.10,
    margin_x_frac=0.008,
    margin_bottom_frac=0.010,
    max_saturation=255,
    logo_min_luma=120,
    tophat_delta=10,
    morph_open_size=3,
    detect_min_coverage=0.01,
    detect_ncc_threshold=DETECT_NCC_THRESHOLD,
    detect_frontend="tophat",
    scale_basis="short",
    ladder=(0.94, 1.0, 1.06, 1.15),
    alpha_width_frac=0.2935,
    alpha_height_frac=0.2935 * 62 / 409,
    min_gw=36,
    provenance_ncc_factor=1.0,
)


class HiggsfieldEngine(CornerAnchoredBoxTextMarkEngine):
    """Detect and localize the bottom-right HIGGSFIELD AI wordmark and badge."""

    def __init__(self) -> None:
        super().__init__(_CONFIG)
