"""Detect the bottom-right Dola AI image disclosure, independently of video marks."""

from remove_ai_watermarks._text_mark_engine import TextMarkConfig
from remove_ai_watermarks._text_mark_variants import BoxTextMarkEngine

_CONFIG = TextMarkConfig(
    name="Dola AI image disclosure",
    asset_name="dola_alpha.png",
    corner="br",
    margin_floor=4,
    width_frac=0.28,
    height_frac=0.09,
    margin_x_frac=0.002,
    margin_bottom_frac=0.002,
    max_saturation=255,
    logo_min_luma=110,
    tophat_delta=8,
    morph_open_size=3,
    detect_min_coverage=0.01,
    detect_ncc_threshold=0.50,
    alpha_width_frac=0.10,
    alpha_height_frac=0.10 * 86 / 347,
    detect_frontend="tophat",
    scale_basis="width",
    ladder=(0.95, 1.0, 1.05, 1.20, 1.26),
    # Dola C2PA confirms the vendor, so the gate relaxes to 0.48: two Dola exports
    # with Dola C2PA scored 0.494 on a bright background, while 3,000 corpus
    # controls peaked at 0.431 and the 49 corpus positives at p50 0.747.
    provenance_ncc_factor=0.96,
    # Bold Latin text in the corner ("@cyberonix", "toda Colombia") reached 0.52-0.59
    # on the NCC gate but 0.30 and 0.46 on glyph detail, while 150 real corpus marks
    # scored 0.485 and up; no 3,000-control corner reached the NCC gate at all.
    min_glyph_detail_ncc=0.47,
    min_gw=24,
)


class DolaEngine(BoxTextMarkEngine):
    """Detect and localize the Dola AI image wordmark."""

    def __init__(self) -> None:
        super().__init__(_CONFIG)
