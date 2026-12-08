"""Alternate layouts registered on existing visible marks (gray labels, new locales).

Each case composites the mark's own bundled silhouette at its configured geometry, in
the polarity the real exports use, onto a flat synthetic background.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from remove_ai_watermarks import _text_mark_engine
from remove_ai_watermarks._text_mark_engine import TextMarkDetection, TextMarkEngine

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from remove_ai_watermarks._text_mark_variants import TextMarkVariantsMixin


def _stamp(engine: TextMarkEngine, size: tuple[int, int], *, background: int, ink: int) -> NDArray[Any]:
    """Composite ``engine``'s silhouette at its nominal rung, flush in its corner box."""
    w, h = size
    image = np.full((h, w, 3), background, np.uint8)
    cfg = engine.config
    base = engine.scale_base(image)
    gw = int(cfg.alpha_width_frac * base)
    gh = int(cfg.alpha_height_frac * base)
    alpha = _text_mark_engine.load_alpha_template(cfg.asset_name)
    assert alpha is not None
    alpha = cv2.resize(alpha, (gw, gh), interpolation=cv2.INTER_AREA)[..., None]
    loc = engine.locate(image)
    x = loc.x + loc.w - gw - 4 if "r" in cfg.corner else loc.x + 4
    y = loc.y + 4 if cfg.corner.startswith("t") else loc.y + loc.h - gh - 4
    roi = image[y : y + gh, x : x + gw].astype(np.float32)
    image[y : y + gh, x : x + gw] = (roi * (1 - alpha) + ink * alpha).astype(np.uint8)
    return image


def test_doubao_gray_label_on_white_is_detected_by_its_own_pass():
    from remove_ai_watermarks import doubao_engine

    engine = doubao_engine.DoubaoEngine()
    image = _stamp(doubao_engine._DARK_ENGINE, (1728, 2304), background=250, ink=200)
    det = engine.detect(image)
    assert det.detected
    assert det.template_name == doubao_engine._DARK_ENGINE.config.name
    mask = engine.footprint_mask(image, detection=det)
    assert mask is not None
    assert mask.any()


def test_qwen_platform_label_is_detected_dark_on_light():
    from remove_ai_watermarks import qwen_engine

    engine = qwen_engine.QwenEngine()
    variant = engine._variants[0]
    image = _stamp(variant, (2048, 2048), background=225, ink=40)
    det = engine.detect(image)
    assert det.detected
    assert det.template_asset == "qwen_platform_alpha.png"
    assert engine.variant_engine(det) is variant


def test_samsung_japanese_label_is_detected():
    from remove_ai_watermarks import samsung_engine

    engine = samsung_engine.SamsungEngine()
    variant = next(v for v in engine._variants if v.config.asset_name == "samsung_ja_alpha.png")
    image = _stamp(variant, (1440, 2560), background=70, ink=205)
    det = engine.detect(image)
    assert det.detected
    assert engine.variant_engine(det) is variant


def test_variant_engine_tells_apart_variants_sharing_an_asset():
    from remove_ai_watermarks import samsung_engine

    engine: TextMarkVariantsMixin = samsung_engine.SamsungEngine()
    en = [v for v in engine._variants if v.config.asset_name == "samsung_en_alpha.png"]
    assert len(en) == 2
    assert en[0].config.name != en[1].config.name
    for variant in en:
        det = TextMarkDetection(template_asset="samsung_en_alpha.png", template_name=variant.config.name)
        assert engine.variant_engine(det) is variant


def test_genspark_corner_copy_is_detected():
    from remove_ai_watermarks import genspark_engine

    engine = genspark_engine.GensparkEngine()
    variant = engine._variants[0]
    image = _stamp(variant, (2048, 1152), background=30, ink=235)
    det = engine.detect(image)
    assert det.detected
    assert engine.variant_engine(det) is variant


def test_yuanbao_one_line_label_needs_yuanbao_metadata():
    from remove_ai_watermarks import yuanbao_engine

    engine = yuanbao_engine.YuanbaoEngine()
    variant = next(v for v in engine._variants if v.config.asset_name == "yuanbao_line_alpha.png")
    image = _stamp(variant, (2560, 1440), background=40, ink=240)
    strict, relaxed = engine.detect_both(image)
    assert relaxed.detected
    assert relaxed.template_asset == "yuanbao_line_alpha.png"
    assert not (strict.detected and strict.template_asset == "yuanbao_line_alpha.png")
