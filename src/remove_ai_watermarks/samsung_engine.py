"""Samsung Galaxy AI visible watermark detector/localizer.

Samsung's on-device Generative AI photo edits burn a visible localized wordmark
into the bottom-LEFT corner (calibrated here for Italian ``✦ Contenuti generati
dall'AI``, Korean ``✦ AI로 생성한 콘텐츠``, Russian ``✦ Содержимое,
сгенерированное ИИ``, English ``✦ AI-generated content``, Spanish ``✦ Contenido
generado por IA``, French ``✦ Contenu généré par l'IA``, and Japanese
``✦ AIで生成されたコンテンツ``; other locales are
not yet detected, though the fill mask itself is locale-agnostic).
It is a faint, near-white semi-transparent overlay, the same overlay class as the
Doubao/Jimeng marks but bottom-left.

Detection matches the bundled glyph silhouette against the corner; removal is the
shared **localize -> fill** (a detector-aligned alpha :meth:`footprint_mask` feeds
``region_eraser``), NOT reverse-alpha. This module shares
:class:`remove_ai_watermarks._text_mark_engine.TextMarkEngine` and
supplies only Samsung's tuned :class:`TextMarkConfig` (bottom-LEFT corner, a lower glyph
luma since the mark is faint, ``assets/samsung_alpha.png`` -- the detection silhouette,
solved from the flat captures by ``scripts/visible_alpha_solve.py``). Samsung Galaxy AI
edits are also caught by C2PA + the ``genAIType`` marker, so this is the visible-mark
*removal* path; it also feeds ``identify`` as the medium-confidence ``visible_samsung``
signal via the registry.
"""
# The module-level _alpha_template / _glyph_silhouette / _template_match_score below
# are thin test-facing shims (imported by tests/), so pyright's src-only pass sees them
# as unused; the use is cross-module.
# pyright: reportUnusedFunction=false

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from remove_ai_watermarks import _text_mark_engine, image_io
from remove_ai_watermarks._text_mark_engine import (
    MIN_DETECT_SHORT_SIDE,
    TextMarkConfig,
    TextMarkDetection,
    TextMarkLocation,
    TextMarkScan,
)
from remove_ai_watermarks._text_mark_variants import BoxTextMarkEngine, TextMarkVariantsMixin

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Locate geometry as a fraction of image WIDTH (mark scales with width, bottom-LEFT).
WM_WIDTH_FRAC = 0.40
WM_HEIGHT_FRAC = 0.060
MARGIN_LEFT_FRAC = 0.004
MARGIN_BOTTOM_FRAC = 0.002

# Glyph appearance: a light, low-saturation gray. LOGO_MIN_LUMA is lower than Jimeng's
# because the mark is faint (peak alpha ~0.38), so on a mid/dark background its glyph
# luma is lower; a white-paper document is still left untouched.
MAX_SATURATION = 55
LOGO_MIN_LUMA = 110
TOPHAT_DELTA = 8

# Shape-consistent detection. Retained real positives score 0.69-0.90 (0.82-0.90 on
# the three primary calibration captures) and clean non-caption controls stay <=0.39,
# while archival bottom-left postcard captions and negative borders in WildAIGC-Bench
# reach 0.403-0.434 (and synthetic caption decoys reach 0.435). Raising the strict gate
# to 0.50 clears captions with >=0.065 headroom while retaining 305/421 nominal
# constructed marks; ``PROVENANCE_NCC_FACTOR = 0.40 / DETECT_NCC_THRESHOLD`` keeps the
# ``samsung_genai`` metadata-corroborated gate at 0.40 (above clean texture, avoiding
# the 0.28 clean-fire band). The exact one-rung ladder matches both measured widths and
# avoids handing clean corners unneeded scale trials.
DETECT_MIN_COVERAGE = 0.01
DETECT_NCC_THRESHOLD = 0.50
PROVENANCE_NCC_FACTOR = 0.40 / DETECT_NCC_THRESHOLD

# Detection-silhouette geometry, solved by scripts/visible_alpha_solve.py from the flat
# gray capture (native width 1086). Real photos are ~2958 wide, so the captured glyph is
# upscaled; width-scale + NCC-align sizes the silhouette for the detection match (removal
# aligns this alpha to the detector's match box; see footprint_mask).
_ALPHA_NATIVE_WIDTH = 1086
_ALPHA_WIDTH_FRAC = 0.3195  # asset width / image width -- sizes the detection silhouette
_ALPHA_HEIGHT_FRAC = 0.0378

# The solved alpha carries a wide low-opacity halo. A 0.05 floor plus one-pixel
# dilation covered the visible strokes on both retained provider captures while
# reducing the fill from ~19.7k pixels to ~4.9k at 1086 px width. It also covers
# >=94% of every changed pixel on both deterministic gallery backgrounds.
_FOOTPRINT_ALPHA_FLOOR = 0.05
_FOOTPRINT_DILATE = 1

_CONFIG = TextMarkConfig(
    name="Samsung Galaxy AI",
    asset_name="samsung_alpha.png",
    corner="bl",
    margin_floor=2,
    width_frac=WM_WIDTH_FRAC,
    height_frac=WM_HEIGHT_FRAC,
    margin_x_frac=MARGIN_LEFT_FRAC,
    margin_bottom_frac=MARGIN_BOTTOM_FRAC,
    max_saturation=MAX_SATURATION,
    logo_min_luma=LOGO_MIN_LUMA,
    tophat_delta=TOPHAT_DELTA,
    morph_open_size=3,
    detect_min_coverage=DETECT_MIN_COVERAGE,
    detect_ncc_threshold=DETECT_NCC_THRESHOLD,
    detect_frontend="tophat",
    ladder=(1.0,),
    provenance_ncc_factor=PROVENANCE_NCC_FACTOR,
    # Every variant inherits this floor. A Fraktur document caption (0.51) and a
    # 275-pixel striped thumbnail (0.65) cleared their NCC gates with glyph detail
    # 0.08, while the real corpus labels scored 0.23-0.62.
    min_glyph_detail_ncc=0.15,
    alpha_width_frac=_ALPHA_WIDTH_FRAC,
    alpha_height_frac=_ALPHA_HEIGHT_FRAC,
    min_gw=16,
)


def _alpha_template() -> NDArray[Any] | None:
    """The bundled Samsung alpha template (float [0,1]), or None."""
    return _text_mark_engine.load_alpha_template(_CONFIG.asset_name)


def _glyph_silhouette() -> NDArray[Any] | None:
    """Binary "Contenuti generati dall'AI" silhouette (255 = glyph), or None."""
    return _text_mark_engine.glyph_silhouette(_CONFIG.asset_name)


def _template_match_score(box_mask: NDArray[Any], scale_base: int) -> float:
    """TM_CCOEFF_NORMED of the Samsung glyph silhouette against ``box_mask``."""
    return _text_mark_engine.template_match_score(box_mask, scale_base, _CONFIG)


_RU_DX_CACHE: dict[str, NDArray[Any]] = {}


class _KoreanSamsungEngine(BoxTextMarkEngine):
    _BOX_PAD_LEFT_HEIGHT = 1.3
    _BOX_DEFAULT_DILATE = _FOOTPRINT_DILATE


class _RussianSamsungEngine(BoxTextMarkEngine):
    """Horizontal-stroke-gradient detector for Russian Samsung One UI exports.

    On pale wood or cream backgrounds whose luminance matches Samsung's light-gray
    glyph fill, local-luma residual loses the glyph interior and broad wood-grain
    gradients swamp the thin dark border. Correlating horizontal Sobel ``|dx|``
    isolates the 30-character Cyrillic vertical stem sequence regardless of whether
    the glyph interior is brighter or equal to the background, while ignoring
    horizontal card/UI borders. Opaque dark-ink captions on white paper are
    rejected directly because Samsung's translucent overlay never reaches dark ink.
    """

    _ANCHOR_MIN_LEFT = 0.018
    _ANCHOR_MAX_LEFT = 0.036
    _BOX_PAD_LEFT_HEIGHT = 1.5
    _BOX_PAD_Y = 2
    _BOX_DEFAULT_DILATE = 2

    def _glyph_detail_ok(self, scan: TextMarkScan) -> bool:
        # This pass matches a horizontal stroke-gradient map, not the glyph silhouette
        # the shared glyph-detail floor compares against (a real outlined label scores
        # about 0), so the floor does not apply to it.
        return True

    def _dx_template(self) -> NDArray[Any] | None:
        asset = self.config.asset_name
        cached = _RU_DX_CACHE.get(asset)
        if cached is not None:
            return cached
        alpha = _text_mark_engine.load_alpha_template(asset)
        if alpha is None:
            return None
        dx = np.abs(cv2.Sobel(alpha * 255.0, cv2.CV_32F, 1, 0, ksize=3))
        peak = float(dx.max())
        if peak <= 1e-6:
            return None
        _RU_DX_CACHE[asset] = (dx / peak * 255.0).astype(np.uint8)
        return _RU_DX_CACHE[asset]

    def _scan(self, image: NDArray[Any] | None) -> TextMarkScan:
        if image is None or image.size == 0 or min(image.shape[:2]) < MIN_DETECT_SHORT_SIDE:
            return TextMarkScan(None, None, 0)
        loc = self.locate(image)
        x, y, bw, bh = loc.bbox
        base = self.scale_base(image)
        if bh < 12 or bw < 32:
            empty = np.zeros((max(1, bh), max(1, bw)), np.uint8)
            return TextMarkScan(loc, empty, base, frame=image.shape[:2], score=0.0)
        roi = image_io.to_bgr(image[y : y + bh, x : x + bw]).astype(np.float32)
        luma = roi.mean(axis=2)
        sat = roi.max(axis=2) - roi.min(axis=2)
        resp = self._detect_response(image, loc, _fields=(luma, sat, luma))
        score, match_box = self._ladder_best(image, loc, response=resp)
        match_patch: NDArray[Any] | None = None
        if resp is not None and match_box is not None:
            x0, y0, x1, y1 = match_box
            match_patch = resp[y0 : y1 + 1, x0 : x1 + 1]
        box = resp if resp is not None else np.zeros((bh, bw), np.uint8)
        coverage = float(np.count_nonzero(box)) / float(max(1, bw * bh))
        return TextMarkScan(
            loc,
            box,
            base,
            frame=image.shape[:2],
            coverage=coverage,
            score=score,
            match_box=match_box,
            match_patch=match_patch,
        )

    def _detect_response(
        self,
        image: NDArray[Any],
        loc: TextMarkLocation,
        *,
        _fields: tuple[NDArray[Any], NDArray[Any], NDArray[Any]] | None = None,
    ) -> NDArray[Any] | None:
        _x, _y, bw, bh = loc.bbox
        if bh < 12 or bw < 32:
            return None
        luma, sat, _ = self._roi_fields(image, loc) if _fields is None else _fields
        dx = np.abs(cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)) * (sat < self.config.max_saturation)
        cap = max(12.0, float(np.percentile(dx, 95)))
        return (np.minimum(dx, cap) / cap * 255.0).astype(np.uint8)

    def _ladder_best(
        self,
        image: NDArray[Any],
        loc: TextMarkLocation,
        *,
        response: NDArray[Any] | None = None,
    ) -> tuple[float, tuple[int, int, int, int] | None]:
        resp = self._detect_response(image, loc) if response is None else response
        tpl_base = self._dx_template()
        if resp is None or tpl_base is None:
            return 0.0, None
        base = self.scale_base(image)
        x_lo = max(0, round(self._ANCHOR_MIN_LEFT * base))
        best_score = 0.0
        best_box: tuple[int, int, int, int] | None = None
        floor = self.config.detect_ncc_threshold * min(1.0, self.config.provenance_ncc_factor)
        for scale in self.config.ladder:
            gw = max(self.config.min_gw, int(self.config.alpha_width_frac * base * scale))
            gh = max(8, int(self.config.alpha_height_frac * base * scale))
            if gw >= resp.shape[1] or gh >= resp.shape[0]:
                continue
            tpl = cv2.resize(tpl_base, (gw, gh), interpolation=cv2.INTER_AREA)
            scores = cv2.matchTemplate(resp, tpl, cv2.TM_CCOEFF_NORMED)
            x_hi = min(scores.shape[1] - 1, round(self._ANCHOR_MAX_LEFT * base))
            if x_lo > x_hi:
                continue
            for val, peak_x, my in _text_mark_engine.iter_match_peaks(scores[:, x_lo : x_hi + 1], gw, gh, floor=floor):
                if val <= best_score:
                    break
                mx = x_lo + peak_x
                patch_bgr = image_io.to_bgr(image[loc.y + my : loc.y + my + gh, loc.x + mx : loc.x + mx + gw])
                patch_sum = np.sum(patch_bgr, axis=2, dtype=np.uint16)
                if (
                    patch_sum.size > 0
                    and np.count_nonzero(patch_sum > 705) > 0.55 * patch_sum.size
                    and int(np.sort(patch_sum, axis=None)[int(0.05 * patch_sum.size)]) < 330
                ):
                    continue
                best_score = val
                best_box = (mx, my, mx + gw - 1, my + gh - 1)
                break
        return best_score, best_box


_LATIN_SHORT_CONFIG = replace(
    _CONFIG,
    scale_basis="short",
    margin_x_frac=0.018,
    margin_bottom_frac=0.010,
    height_frac=0.048,
    ladder=(0.95, 1.0, 1.05),
    max_saturation=80,
    detect_frontend="contrast",
)


# Shared shape of the short-side top-hat passes (see SamsungEngine). They reuse the
# Korean variant's box footprint, whose left pad covers the sparkle icon.
_TOPHAT_SHORT: dict[str, Any] = {
    "width_frac": 0.50,
    "height_frac": 0.08,
    "ladder": (0.92, 0.96, 1.0, 1.04, 1.08),
    "max_saturation": 255,
    "detect_frontend": "tophat",
    "provenance_ncc_factor": 1.0,
}
# Japanese ``AIで生成されたコンテンツ``, font-rendered (Hiragino Kaku Gothic W4) because
# no flat capture exists. Its one corpus carrier scores 0.58 at 0.30 of the short side
# and 3,000 corpus controls stay at or below 0.38.
_JA_WIDTH_FRAC = 0.30
# Spanish ``Contenido generado por IA`` glyph geometry, shared by its two layouts.
_ES_ASSET = "samsung_es_alpha.png"
_ES_WIDTH_FRAC = 0.310
_ES_HEIGHT_FRAC = 0.310 * 46 / 591
_JA_GATE = 0.48

# Spanish ``Contenido generado por IA`` on large portrait photos scales with the short
# side, like the Russian and English labels below. Its two corpus carriers score 0.48
# and 0.61 on the short-side pass (0.24 and 0.32 on the width-sized one), and 3,000
# corpus controls stay at or below 0.43.
_ES_SHORT_GATE = 0.47


class SamsungEngine(TextMarkVariantsMixin):
    """Detect/localize the visible Samsung Galaxy AI text mark (locate -> mask; mask feeds the fill)."""

    def __init__(self) -> None:
        super().__init__(_CONFIG)
        self._variants = (
            _KoreanSamsungEngine(
                replace(
                    _CONFIG,
                    asset_name="samsung_ko_alpha.png",
                    width_frac=0.28,
                    height_frac=0.065,
                    alpha_width_frac=0.20,
                    alpha_height_frac=0.20 * 49 / 344,
                    ladder=(0.95, 1.0, 1.05),
                    max_saturation=255,
                    detect_frontend="contrast",
                    detect_ncc_threshold=0.46,
                    provenance_ncc_factor=1.0,
                )
            ),
            _RussianSamsungEngine(
                replace(
                    _CONFIG,
                    asset_name="samsung_ru_alpha.png",
                    margin_x_frac=0.018,
                    margin_bottom_frac=0.008,
                    width_frac=0.470,
                    height_frac=0.042,
                    alpha_width_frac=0.412,
                    alpha_height_frac=0.024,
                    ladder=(0.96, 1.0, 1.04),
                    max_saturation=80,
                    detect_frontend="contrast",
                    detect_ncc_threshold=0.32,
                    provenance_ncc_factor=1.0,
                )
            ),
            _RussianSamsungEngine(
                replace(
                    _LATIN_SHORT_CONFIG,
                    asset_name="samsung_en_alpha.png",
                    width_frac=0.310,
                    alpha_width_frac=0.2345,
                    alpha_height_frac=0.2345 * 58 / 598,
                    detect_ncc_threshold=0.38,
                    provenance_ncc_factor=0.325 / 0.38,
                )
            ),
            _RussianSamsungEngine(
                replace(
                    _LATIN_SHORT_CONFIG,
                    asset_name=_ES_ASSET,
                    width_frac=0.380,
                    alpha_width_frac=_ES_WIDTH_FRAC,
                    alpha_height_frac=_ES_HEIGHT_FRAC,
                    detect_ncc_threshold=0.35,
                    provenance_ncc_factor=0.31 / 0.35,
                )
            ),
            _RussianSamsungEngine(
                replace(
                    _LATIN_SHORT_CONFIG,
                    asset_name="samsung_fr_alpha.png",
                    width_frac=0.340,
                    alpha_width_frac=0.2687,
                    alpha_height_frac=0.2687 * 55 / 593,
                    detect_ncc_threshold=0.38,
                    provenance_ncc_factor=1.0,
                )
            ),
            # Short-side top-hat passes. On a wide 4788x2502 night street the Russian
            # label scales with the short side, which the width-sized variant above
            # cannot reach (0.23); here it scores 0.81. The English label on dark paving
            # scores 0.56 here against 0.34 above. On 3,000 corpus controls the
            # strongest non-label corner reached 0.454 (Russian) and 0.457 (English,
            # a court line), so the gates sit at 0.55 and 0.52, and metadata does not
            # relax them.
            _KoreanSamsungEngine(
                replace(
                    _LATIN_SHORT_CONFIG,
                    name="Samsung Galaxy AI (ru, short-side top-hat)",
                    asset_name="samsung_ru_alpha.png",
                    alpha_width_frac=0.412,
                    alpha_height_frac=0.024,
                    **_TOPHAT_SHORT,
                    detect_ncc_threshold=0.55,
                )
            ),
            _KoreanSamsungEngine(
                replace(
                    _LATIN_SHORT_CONFIG,
                    name="Samsung Galaxy AI (en, short-side top-hat)",
                    asset_name="samsung_en_alpha.png",
                    alpha_width_frac=0.2345,
                    alpha_height_frac=0.2345 * 58 / 598,
                    **_TOPHAT_SHORT,
                    detect_ncc_threshold=0.52,
                )
            ),
            _KoreanSamsungEngine(
                replace(
                    _LATIN_SHORT_CONFIG,
                    name="Samsung Galaxy AI (es, short-side top-hat)",
                    asset_name=_ES_ASSET,
                    alpha_width_frac=_ES_WIDTH_FRAC,
                    alpha_height_frac=_ES_HEIGHT_FRAC,
                    **_TOPHAT_SHORT,
                    detect_ncc_threshold=_ES_SHORT_GATE,
                )
            ),
            _KoreanSamsungEngine(
                replace(
                    _LATIN_SHORT_CONFIG,
                    name="Samsung Galaxy AI (ja, short-side top-hat)",
                    asset_name="samsung_ja_alpha.png",
                    alpha_width_frac=_JA_WIDTH_FRAC,
                    alpha_height_frac=_JA_WIDTH_FRAC * 34 / 342,
                    **_TOPHAT_SHORT,
                    detect_ncc_threshold=_JA_GATE,
                )
            ),
        )

    def footprint_mask(
        self,
        image: NDArray[Any] | None,
        *,
        force: bool = False,
        dilate: int | None = None,
        detection: TextMarkDetection | None = None,
    ) -> NDArray[Any] | None:
        """Return the detector-aligned Samsung glyph footprint.

        Samsung's peak opacity is only about 0.38, so filling the enclosing wordmark
        rectangle destroys substantially more real content than the overlay damaged.
        The continuous detector already found the captured silhouette at one exact box;
        align the solved alpha to that box and mask its strokes only. Explicit
        ``force`` has no trustworthy alignment and retains the shared geometry box.
        """
        if force or image is None or image.size == 0:
            return super().footprint_mask(image, force=force, dilate=dilate, detection=detection)

        image = image_io.to_bgr(image)
        det = detection if detection is not None else self.detect(image)
        engine = self.variant_engine(det)
        if engine is not self:
            return super().footprint_mask(image, force=False, dilate=dilate, detection=det)
        alpha = _text_mark_engine.load_alpha_template(engine.config.asset_name)
        if alpha is not None:
            aligned = engine._aligned_alpha_mask(
                image,
                det,
                alpha,
                alpha_floor=_FOOTPRINT_ALPHA_FLOOR,
                dilate=dilate,
                base_dilate=_FOOTPRINT_DILATE,
            )
            if aligned is not None:
                return aligned
        return super().footprint_mask(image, force=False, dilate=dilate, detection=det)
