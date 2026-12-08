"""Detect Meta AI's bottom-right ``Meta AI`` image disclosure.

Meta AI exports stamp a small white ring of eight dots followed by ``Meta AI``
in the bottom-right corner, about 8% of the short side wide.

Calibrated 2026-12-08 on the local evaluation corpus against a template drawn from
Avenir Next and PIL ellipses: twelve visible marks scored 0.558-0.729 (one more,
placed well inside the frame, scored 0.237 and stays a miss), 71 files with Meta
AI metadata but no visible mark peaked at 0.35, and the unlabeled controls without
the mark peaked at 0.465. The gate sits at 0.52.
"""

from remove_ai_watermarks._text_mark_engine import TextMarkConfig
from remove_ai_watermarks._text_mark_variants import BoxTextMarkEngine

_CONFIG = TextMarkConfig(
    name="Meta AI image disclosure",
    asset_name="meta_ai_alpha.png",
    corner="br",
    margin_floor=2,
    width_frac=0.17,
    height_frac=0.07,
    margin_x_frac=0.004,
    margin_bottom_frac=0.004,
    max_saturation=255,
    logo_min_luma=110,
    tophat_delta=8,
    morph_open_size=3,
    detect_min_coverage=0.01,
    detect_ncc_threshold=0.52,
    provenance_ncc_factor=1.0,
    alpha_width_frac=0.086,
    alpha_height_frac=0.086 * 91 / 577,
    detect_frontend="tophat",
    scale_basis="short",
    ladder=(0.82, 0.91, 1.0, 1.1, 1.2),
    min_gw=24,
)


class MetaAiEngine(BoxTextMarkEngine):
    """Detect and localize the Meta AI image wordmark."""

    # The real ring's outer dots reach past the drawn template's box, so the box grows
    # by these fractions of the matched height (a dot was left behind at zero pad).
    _BOX_PAD_LEFT_HEIGHT = 0.30
    _BOX_PAD_RIGHT_HEIGHT = 0.15
    _BOX_PAD_Y_HEIGHT = 0.25

    def __init__(self) -> None:
        super().__init__(_CONFIG)
