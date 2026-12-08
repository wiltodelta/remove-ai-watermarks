"""Synthetic regressions for independently gated text-mark layouts."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from remove_ai_watermarks import _text_mark_engine, watermark_registry
from remove_ai_watermarks.capcut_engine import CapCutEngine
from remove_ai_watermarks.doubao_engine import DoubaoEngine, _OutlinedDoubaoEngine
from remove_ai_watermarks.higgsfield_engine import HiggsfieldEngine
from remove_ai_watermarks.jianying_engine import JianyingEngine
from remove_ai_watermarks.microsoft_engine import MicrosoftEngine
from remove_ai_watermarks.mindvideo_engine import MindVideoEngine
from remove_ai_watermarks.samsung_engine import SamsungEngine
from remove_ai_watermarks.yuanbao_engine import YuanbaoEngine
from scripts.render_visible_examples import stamp_image_mark


def _dark_ink_paper(asset_name: str, *, width: int, height: int, x: int, y: int, gw: int, gh: int) -> np.ndarray:
    alpha = _text_mark_engine.load_alpha_template(asset_name)
    assert alpha is not None
    ink = cv2.resize(alpha, (gw, gh), interpolation=cv2.INTER_LINEAR)[:, :, None]
    paper = np.full((height, width, 3), 252, np.uint8)
    paper[y : y + gh, x : x + gw] = np.clip(252.0 * (1.0 - ink) + 20.0 * ink, 0, 255).astype(np.uint8)
    return paper


def _stamp_variant(engine, variant_index: int, *, width: int = 1280, height: int = 960):
    variant = engine._variants[variant_index]
    config = variant.config
    background = 90 if config.asset_name != "microsoft_text_alpha.png" else 220
    foreground = 235 if background < 128 else 35
    clean = np.full((height, width, 3), background, np.uint8)
    alpha = _text_mark_engine.load_alpha_template(config.asset_name)
    assert alpha is not None
    base = variant.scale_base(clean)
    glyph_width = int(config.alpha_width_frac * base)
    glyph_height = int(config.alpha_height_frac * base)
    alpha = cv2.resize(alpha, (glyph_width, glyph_height), interpolation=cv2.INTER_LINEAR)
    loc = variant.locate(clean)
    x = loc.x if config.corner in {"bl", "tl"} else loc.x + loc.w - glyph_width
    y = loc.y if config.corner in {"tl", "tr"} else loc.y + loc.h - glyph_height
    if config.corner in {"bl", "tl"}:
        x += round(getattr(variant, "_BOX_PAD_LEFT_HEIGHT", 0.0) * glyph_height)
    marked = clean.copy()
    if config.asset_name == "microsoft_text_alpha.png":
        pad_x, pad_y = int(width * 0.012), int(width * 0.014)
        cv2.rectangle(
            marked,
            (x - pad_x, y - pad_y),
            (x + glyph_width + pad_x, y + glyph_height + pad_y),
            (242, 238, 232),
            -1,
        )
    region = marked[y : y + glyph_height, x : x + glyph_width].astype(np.float32)
    opacity = alpha[:, :, None]
    marked[y : y + glyph_height, x : x + glyph_width] = np.clip(
        region * (1.0 - opacity) + foreground * opacity, 0, 255
    ).astype(np.uint8)
    return clean, marked, (x, y, glyph_width, glyph_height)


@pytest.mark.parametrize(
    ("engine", "variant_index", "asset"),
    [
        (DoubaoEngine(), 0, "doubao_outline_alpha.png"),
        (YuanbaoEngine(), 0, "yuanbao_compact_alpha.png"),
        (SamsungEngine(), 0, "samsung_ko_alpha.png"),
        (SamsungEngine(), 1, "samsung_ru_alpha.png"),
        (SamsungEngine(), 2, "samsung_en_alpha.png"),
        (SamsungEngine(), 3, "samsung_es_alpha.png"),
        (SamsungEngine(), 4, "samsung_fr_alpha.png"),
        (MicrosoftEngine(), 0, "microsoft_text_alpha.png"),
    ],
)
def test_variant_detection_retains_winning_asset(engine, variant_index: int, asset: str) -> None:
    _clean, marked, _box = _stamp_variant(engine, variant_index)
    detection = engine.detect(marked)
    assert detection.detected
    assert detection.template_asset == asset


def test_microsoft_text_variant_masks_the_enclosing_pill() -> None:
    clean, marked, _box = _stamp_variant(MicrosoftEngine(), 0)
    detection = MicrosoftEngine().detect(marked)
    mask = MicrosoftEngine().footprint_mask(marked, detection=detection)
    assert mask is not None
    changed = np.any(clean != marked, axis=2)
    assert np.count_nonzero(mask[changed]) / np.count_nonzero(changed) >= 0.98


@pytest.mark.parametrize("variant_index", [0, 1, 2, 3, 4])
def test_samsung_korean_and_russian_variants_mask_the_leading_sparkle_area(variant_index: int) -> None:
    _clean, marked, (x, y, _width, height) = _stamp_variant(SamsungEngine(), variant_index)
    detection = SamsungEngine().detect(marked)
    mask = SamsungEngine().footprint_mask(marked, detection=detection)
    assert mask is not None
    sparkle_x = x - height // 2
    sparkle_y = y + height // 2
    assert mask[sparkle_y, sparkle_x] == 255


def test_samsung_russian_variant_detects_outlined_mark_on_bright_background_and_rejects_white_paper() -> None:
    engine = SamsungEngine()
    variant = engine._variants[1]
    alpha = _text_mark_engine.load_alpha_template(variant.config.asset_name)
    assert alpha is not None
    width, height = 1122, 1402
    marked = np.full((height, width, 3), (185, 205, 222), np.uint8)
    gw = int(variant.config.alpha_width_frac * width)
    gh = int(variant.config.alpha_height_frac * width)
    resized = cv2.resize(alpha, (gw, gh), interpolation=cv2.INTER_LINEAR)
    outline = cv2.morphologyEx((resized > 0.2).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    loc = variant.locate(marked)
    x = loc.x + round(0.85 * gh)
    y = loc.y + loc.h - gh - round(0.2 * gh)
    region = marked[y : y + gh, x : x + gw].astype(np.float32)
    region = region * (1.0 - 0.30 * resized[:, :, None]) + 210.0 * (0.30 * resized[:, :, None])
    region = region * (1.0 - 0.35 * outline[:, :, None]) + 95.0 * (0.35 * outline[:, :, None])
    marked[y : y + gh, x : x + gw] = np.clip(region, 0, 255).astype(np.uint8)

    det = engine.detect(marked)
    assert det.detected
    assert det.template_asset == "samsung_ru_alpha.png"

    paper = _dark_ink_paper(variant.config.asset_name, width=width, height=height, x=x, y=y, gw=gw, gh=gh)
    assert not engine.detect(paper).detected


def test_low_confidence_cjk_layouts_require_matching_provenance() -> None:
    doubao = DoubaoEngine()._variants[0].config
    yuanbao_contrast, yuanbao_gray, yuanbao_line = (variant.config for variant in YuanbaoEngine()._variants)
    assert (doubao.detect_ncc_threshold, doubao.provenance_ncc_factor) == (0.50, 0.25)
    assert (yuanbao_contrast.detect_ncc_threshold, yuanbao_contrast.provenance_ncc_factor) == (0.50, 0.62)
    assert (yuanbao_gray.detect_ncc_threshold, yuanbao_gray.provenance_ncc_factor) == (0.50, 0.50)
    # The bare one-line ``AI生成`` never fires on pixels alone.
    assert (yuanbao_line.detect_ncc_threshold, yuanbao_line.provenance_ncc_factor) == (1.0, 0.55)


def test_doubao_provenance_does_not_confirm_a_colored_template_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean, marked, _box = _stamp_variant(DoubaoEngine(), 0)
    gray = cv2.cvtColor(marked, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blend = np.clip((gray - 90) / 145, 0, 1)[:, :, None]
    background = np.array([30, 60, 120], np.float32)
    foreground = np.array([60, 180, 250], np.float32)
    colored_shape = (background * (1 - blend) + foreground * blend).astype(np.uint8)

    assert not DoubaoEngine().detect(colored_shape, provenance=True).detected
    monkeypatch.setattr(_OutlinedDoubaoEngine, "_outline_pixels_ok", lambda _cls, _patch: True)
    assert DoubaoEngine().detect(colored_shape, provenance=True).detected


def test_workbuddy_provenance_relaxes_threshold_for_tencent_tc260_code() -> None:
    from remove_ai_watermarks._internal.tc260_producers import producer_codes_for_mark
    from remove_ai_watermarks.workbuddy_engine import WorkBuddyEngine

    wb = WorkBuddyEngine().config
    assert producer_codes_for_mark("workbuddy") == ("911101085636549482",)
    assert (wb.detect_ncc_threshold, wb.provenance_ncc_factor) == (0.60, 0.90)


def test_samsung_latin_locales_scale_with_short_side_and_reject_white_paper() -> None:
    engine = SamsungEngine()
    en, es, fr = (engine._variants[i].config for i in (2, 3, 4))
    assert (en.scale_basis, en.detect_ncc_threshold, round(en.detect_ncc_threshold * en.provenance_ncc_factor, 3)) == (
        "short",
        0.38,
        0.325,
    )
    assert (es.scale_basis, es.detect_ncc_threshold, round(es.detect_ncc_threshold * es.provenance_ncc_factor, 2)) == (
        "short",
        0.35,
        0.31,
    )
    assert (fr.scale_basis, fr.detect_ncc_threshold, fr.provenance_ncc_factor) == ("short", 0.38, 1.0)

    _clean, portrait, (x, y, gw, gh) = _stamp_variant(engine, 2, width=960, height=1280)
    det = engine.detect(portrait)
    assert det.detected
    assert det.template_asset == "samsung_en_alpha.png"

    paper = _dark_ink_paper("samsung_en_alpha.png", width=960, height=1280, x=x, y=y, gw=gw, gh=gh)
    assert not engine.detect(paper, provenance=True).detected


@pytest.mark.parametrize(
    ("key", "engine_cls"),
    [
        ("mindvideo", MindVideoEngine),
        ("higgsfield", HiggsfieldEngine),
        ("capcut", CapCutEngine),
        ("jianying", JianyingEngine),
    ],
)
def test_corner_anchored_box_engines_detect_remove_and_reject_additive_grid_decoys(key: str, engine_cls: type) -> None:
    engine = engine_cls()
    cfg = engine.config
    alpha = _text_mark_engine.load_alpha_template(cfg.asset_name)
    assert alpha is not None

    # Build an additive 1D row + 1D column grid decoy (panel/window intersections) whose
    # separable profile matches the silhouette's row and column means (raw NCC > gate)
    # while having zero 2D glyph interaction after row/column projection.
    decoy = np.full((960, 1280, 3), 40, np.uint8)
    base = engine.scale_base(decoy)
    gw = int(cfg.alpha_width_frac * base)
    gh = int(cfg.alpha_height_frac * base)
    loc = engine.locate(decoy)
    dx = loc.x if "l" in cfg.corner else loc.x + loc.w - gw
    dy = loc.y if "t" in cfg.corner else loc.y + loc.h - gh
    sil = (cv2.resize(alpha, (gw, gh), interpolation=cv2.INTER_AREA) > 0.2).astype(np.float32)
    separable = sil.mean(axis=1, keepdims=True) + sil.mean(axis=0, keepdims=True) - float(sil.mean())
    separable = (separable - float(separable.min())) / max(1e-6, float(np.ptp(separable)))
    grid = np.clip(40.0 + 205.0 * separable, 0, 255).astype(np.uint8)
    decoy[dy : dy + gh, dx : dx + gw] = np.repeat(grid[:, :, None], 3, axis=2)
    assert not engine.detect(decoy, provenance=True).detected

    stamped = stamp_image_mark(key, np.full((1280, 960, 3), 85, np.uint8))
    assert stamped is not None
    portrait, _box = stamped

    det = watermark_registry.get_mark(key).detect(portrait)
    assert det.detected
    cleaned, region = watermark_registry.get_mark(key).remove(portrait, backend="cv2", detection=det)
    assert region is not None
    assert not watermark_registry.get_mark(key).detect(cleaned).detected
