"""Tests for the known-visible-watermark registry (localize -> fill)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from remove_ai_watermarks import watermark_registry as reg

DOUBAO_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "provenance" / "doubao-1.png"


class TestCatalog:
    def test_keys(self):
        assert reg.mark_keys() == [
            "gemini",
            "doubao",
            "jimeng",
            "qwen",
            "wan",
            "kling",
            "yuanbao",
            "dola",
            "workbuddy",
            "samsung",
            "runninghub",
            "baidu",
            "liblib",
            "liblib_pill",
            "microsoft",
            "generic_ai_label",
            "openart",
            "genspark",
            "mindvideo",
            "higgsfield",
            "capcut",
            "jianying",
            "meta_ai",
            "dreamina",
            "tiktok_ai",
            "vivo_ai",
            "jimeng_pill",
        ]

    def test_all_in_auto(self):
        assert all(m.in_auto for m in reg.known_marks())

    def test_marks_expose_detect_and_mask(self):
        # Every mark drives the uniform localize -> fill contract: a detect callable
        # (verdict + bbox, no mask) and a mask callable (full-frame footprint).
        for m in reg.known_marks():
            assert callable(m._detect)
            assert callable(m._mask)

    def test_locations(self):
        by_key = {m.key: m for m in reg.known_marks()}
        assert by_key["gemini"].location == "bottom-right"
        assert by_key["doubao"].location == "bottom-right"
        assert by_key["jimeng"].location == "bottom-right"
        assert by_key["yuanbao"].location == "bottom-right"
        assert by_key["samsung"].location == "bottom-left"
        assert by_key["liblib_pill"].location == "top-left"
        assert by_key["jimeng_pill"].location == "top-left"
        assert by_key["openart"].location == "frame-center"
        assert by_key["genspark"].location == "frame-center"
        assert by_key["mindvideo"].location == "top-right"
        assert by_key["higgsfield"].location == "bottom-right"
        assert by_key["capcut"].location == "top-left"
        assert by_key["jianying"].location == "bottom-right"

    def test_get_mark_unknown_raises(self):
        with pytest.raises(KeyError):
            reg.get_mark("nope")

    def test_every_registered_key_has_an_engine_row(self):
        assert set(reg._ENGINE_CLASS) == set(reg.mark_keys())

    def test_unknown_engine_key_raises(self):
        with pytest.raises(KeyError):
            reg._engine("nope")


class TestEngineImportsStayLazy:
    """The engine table holds NAMES, not imports.

    ``identify`` imports ``watermark_registry`` at module scope for a metadata-only
    scan, and the engines pull cv2. If the table were ever built from real imports,
    every ``--help`` and every metadata-only ``identify`` would pay for cv2 -- the
    exact regression a name table can silently introduce. Run in a subprocess because
    the in-process ``sys.modules`` is already polluted by the rest of the suite.
    """

    def _modules_after(self, statements: str) -> set[str]:
        import json
        import subprocess
        import sys

        script = f"import sys, json\n{statements}\nprint(json.dumps(sorted(sys.modules)))"
        out = subprocess.run(  # noqa: S603 - argv is this interpreter plus a literal script
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        return set(json.loads(out.stdout))

    def test_importing_the_registry_pulls_no_engine_and_no_cv2(self):
        loaded = self._modules_after("import remove_ai_watermarks.watermark_registry")
        assert "remove_ai_watermarks.gemini_engine" not in loaded
        assert "remove_ai_watermarks.doubao_engine" not in loaded
        assert "cv2" not in loaded

    def test_importing_identify_pulls_no_engine_and_no_cv2(self):
        # identify.py imports watermark_registry at module scope, so this -- not the
        # registry alone -- is the real dependency-light surface.
        loaded = self._modules_after("import remove_ai_watermarks.identify")
        assert "remove_ai_watermarks.gemini_engine" not in loaded
        assert "cv2" not in loaded

    def test_resolving_an_engine_imports_it(self):
        loaded = self._modules_after("from remove_ai_watermarks import watermark_registry as r\nr._engine('gemini')")
        assert "remove_ai_watermarks.gemini_engine" in loaded


class TestScan:
    def test_detect_marks_scans_all(self):
        img = np.zeros((256, 256, 3), np.uint8)
        keys = {d.key for d in reg.detect_marks(img)}
        assert keys == {
            "gemini",
            "doubao",
            "jimeng",
            "qwen",
            "wan",
            "kling",
            "yuanbao",
            "dola",
            "workbuddy",
            "samsung",
            "runninghub",
            "baidu",
            "liblib",
            "liblib_pill",
            "microsoft",
            "generic_ai_label",
            "openart",
            "genspark",
            "mindvideo",
            "higgsfield",
            "capcut",
            "jianying",
            "meta_ai",
            "dreamina",
            "tiktok_ai",
            "vivo_ai",
            "jimeng_pill",
        }

    def test_blank_image_no_auto_mark(self):
        dets = reg.detect_marks(np.zeros((256, 256, 3), np.uint8), include_explicit=False)
        assert not any(d.detected for d in dets)

    @pytest.mark.parametrize("shape", [(1, 1, 3), (8, 8, 3), (15, 15, 3), (12, 300, 3), (300, 10, 3)])
    def test_tiny_image_no_crash(self, shape):
        """Regression: an image whose short side is < 16 px (below the Gemini template
        floor) must yield no detection, not crash. detect_marks/remove_auto_marks are
        the public visible/all/batch path; a tiny thumbnail in a batch used to take the
        whole auto pass down with an IndexError (empty candidate list dereference)."""
        img = np.full(shape, 100, np.uint8)
        assert not any(d.detected for d in reg.detect_marks(img, include_explicit=False))
        result, removed = reg.remove_auto_marks(img, backend="cv2")
        assert removed == []
        assert result.shape == img.shape

    @pytest.mark.parametrize("shape", [(0, 5), (5, 0), (0, 5, 4), (0, 0)])
    def test_forced_remove_on_empty_array_no_crash(self, shape):
        """Regression: footprint_mask ran to_bgr (cvtColor) before any size check, so a
        forced remove on a zero-size ndarray crashed (cv2.error on an empty Mat). detect
        already guarded this; footprint_mask must too. Covers the text + gemini engines."""
        empty = np.zeros(shape, np.uint8)
        for key in ("doubao", "jimeng", "qwen", "yuanbao", "samsung", "gemini"):
            _result, mask = reg.get_mark(key).remove(empty, force=True)
            assert mask is None


class TestBackendResolution:
    def test_auto_resolves_to_available_backend(self):
        assert reg.resolve_backend("auto") in ("cv2", "migan", "lama")

    def test_explicit_backend_passes_through(self):
        assert reg.resolve_backend("cv2") == "cv2"
        assert reg.resolve_backend("lama") == "lama"

    def test_cv2_fallback_warns_once(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
        import logging

        from remove_ai_watermarks import region_eraser

        monkeypatch.setattr(region_eraser, "lama_available", lambda: False)
        monkeypatch.setattr(region_eraser, "migan_available", lambda: False)
        monkeypatch.setattr(reg, "_warned_cv2_fallback", False)
        with caplog.at_level(logging.WARNING):
            assert reg.preferred_inpaint_backend() == "cv2"
            assert reg.preferred_inpaint_backend() == "cv2"
        assert sum("cv2 classical inpaint" in r.message for r in caplog.records) == 1


class TestFill:
    def test_fill_erases_masked_region(self):
        # A bright square on a flat field, masked, is inpainted away (cv2 backend).
        img = np.full((128, 128, 3), 60, np.uint8)
        img[40:70, 40:70] = 240
        mask = np.zeros((128, 128), np.uint8)
        mask[36:74, 36:74] = 255
        out = reg.fill(img, mask, backend="cv2")
        assert out.shape == img.shape
        # the masked bright square is pulled toward the surrounding field
        assert int(out[55, 55].mean()) < 160

    def test_fill_empty_mask_is_noop(self):
        img = np.full((64, 64, 3), 100, np.uint8)
        out = reg.fill(img, np.zeros((64, 64), np.uint8), backend="cv2")
        assert np.array_equal(out, img)


class TestPostRemovalValidation:
    """A post-check reports the first fill; it never edits the image again."""

    @staticmethod
    def _install_single_mark(
        monkeypatch: pytest.MonkeyPatch,
        *,
        residual: bool,
        residual_region: reg.Region = (3, 3, 2, 2),
        validation_error: bool = False,
    ) -> dict[str, int]:
        calls = {"scan": 0, "fill": 0, "mask": 0}
        before = reg.MarkDetection("test", "Test mark", "top-left", True, 0.9, (2, 2, 4, 4))
        after = reg.MarkDetection("test", "Test mark", "top-left", residual, 0.7, residual_region)

        def detect_both(_image):
            calls["scan"] += 1
            return before, before

        def detect_after(_image, *, provenance=False):
            del provenance
            calls["scan"] += 1
            if validation_error:
                raise RuntimeError("validator failed")
            return after

        def mask(_image, *, force=False, detection=None):
            del force
            calls["mask"] += 1
            # The perception result must reach the mask builder. Calling `_detect`
            # again before the fill would discard the optimization that pays for the
            # post-removal check.
            assert detection is before
            result = np.zeros((10, 10), np.uint8)
            result[2:6, 2:6] = 255
            return result

        mark = reg.KnownMark(
            key="test",
            label="Test mark",
            location="top-left",
            in_auto=True,
            product="test",
            manufacturer="test",
            label_regime=None,
            platform="Test",
            _detect=detect_after,
            _mask=mask,
            _detect_both=detect_both,
        )

        def fill(image, selected_mask, *, backend="auto"):
            del backend
            calls["fill"] += 1
            result = image.copy()
            result[selected_mask > 0] = 123
            return result

        monkeypatch.setattr(reg, "_REGISTRY", (mark,))
        monkeypatch.setattr(reg, "_PRODUCT_OF", {"test": "test"})
        monkeypatch.setattr(reg, "fill", fill)
        return calls

    def test_cleaned_result_reuses_detection_and_fills_once(self, monkeypatch: pytest.MonkeyPatch):
        calls = self._install_single_mark(monkeypatch, residual=False)

        report = reg.remove_auto_marks_detailed(np.zeros((10, 10, 3), np.uint8), backend="cv2")

        assert report.status == "cleaned"
        assert report.labels == ["Test mark"]
        assert report.marks[0].status == "cleaned"
        assert report.marks[0].mask_bbox == (2, 2, 4, 4)
        assert report.marks[0].confidence_before == 0.9
        assert report.marks[0].confidence_after == 0.7
        assert report.marks[0].residual_region is None
        assert calls == {"scan": 2, "fill": 1, "mask": 1}

    def test_overlapping_residual_is_partial_without_retry(self, monkeypatch: pytest.MonkeyPatch):
        calls = self._install_single_mark(monkeypatch, residual=True)

        report = reg.remove_auto_marks_detailed(np.zeros((10, 10, 3), np.uint8), backend="cv2")

        assert report.status == "partial"
        assert report.marks[0].status == "partial"
        assert report.marks[0].residual_region == (3, 3, 2, 2)
        assert calls["fill"] == 1

    def test_nonoverlapping_detection_is_not_this_removals_residual(self, monkeypatch: pytest.MonkeyPatch):
        self._install_single_mark(monkeypatch, residual=True, residual_region=(8, 8, 2, 2))

        report = reg.remove_auto_marks_detailed(np.zeros((10, 10, 3), np.uint8), backend="cv2")

        assert report.status == "cleaned"
        assert report.marks[0].residual_region is None

    def test_validator_failure_is_not_reported_as_cleaned(self, monkeypatch: pytest.MonkeyPatch):
        calls = self._install_single_mark(monkeypatch, residual=False, validation_error=True)

        report = reg.remove_auto_marks_detailed(np.zeros((10, 10, 3), np.uint8), backend="cv2")

        assert report.status == "unvalidated"
        assert report.marks[0].status == "unvalidated"
        assert report.marks[0].confidence_after is None
        assert calls["fill"] == 1

    def test_no_decision_is_no_watermark(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(reg, "_REGISTRY", ())
        monkeypatch.setattr(reg, "_PRODUCT_OF", {})

        report = reg.remove_auto_marks_detailed(np.zeros((10, 10, 3), np.uint8), backend="cv2")

        assert report.status == "no_watermark"
        assert report.labels == []
        assert report.marks == ()


class TestProvenanceGate:
    """The Gemini trust gate relaxes from GEMINI_SPARKLE_TRUST_CONF to
    _GEMINI_PROVENANCE_MIN_CONF when provenance confirms Google; tested
    deterministically by stubbing the engine's raw detection confidence."""

    def _stub(self, monkeypatch: pytest.MonkeyPatch, conf: float) -> None:
        from remove_ai_watermarks.gemini_engine import DetectionResult

        # `detected` mirrors the engine's own internal floor (0.35), which is
        # independent of the registry gate under test here.
        def fake_detect(image, force_size=None, *, trust_provenance=False):
            return DetectionResult(detected=conf >= 0.35, confidence=conf, region=(10, 10, 48, 48))

        monkeypatch.setattr(reg._engine("gemini"), "detect_watermark", fake_detect)

    def test_midband_conf_needs_provenance(self, monkeypatch: pytest.MonkeyPatch):
        # Comfortably inside the relaxed band: demoted without provenance, trusted with it.
        conf = (reg._GEMINI_PROVENANCE_MIN_CONF + reg.GEMINI_SPARKLE_TRUST_CONF) / 2
        self._stub(monkeypatch, conf)
        img = np.zeros((256, 256, 3), np.uint8)
        assert reg.get_mark("gemini").detect(img).detected is False
        assert reg.get_mark("gemini").detect(img, provenance=True).detected is True

    def test_below_provenance_gate_rejected_even_with_provenance(self, monkeypatch: pytest.MonkeyPatch):
        """Provenance relaxes the gate, it does not remove it.

        Guards the 2026-07-18 raise of _GEMINI_PROVENANCE_MIN_CONF (0.35 -> 0.42).
        The engine still reports `detected` down at its own 0.35 floor, so without
        the registry gate this confidence would be accepted and inpainted. Measured
        precision just below the gate was 13% (n=30, 95% CI 5-30%) on real
        Google-metadata uploads -- i.e. ~7 of 8 accepts there destroy pixels on an
        image that never carried a sparkle, and report a removal that did not happen.
        """
        # 0.38 is inside the measured 13%-precision band and above the engine's own
        # 0.35 floor, so the engine reports `detected` and only the registry gate can
        # reject it. Hardcoded on purpose: if the gate is ever lowered back under this
        # value, this test must fail on the behavior below, not on its own arithmetic.
        self._stub(monkeypatch, 0.38)
        img = np.zeros((256, 256, 3), np.uint8)
        assert reg.get_mark("gemini").detect(img).detected is False
        assert reg.get_mark("gemini").detect(img, provenance=True).detected is False

    def test_provenance_gate_stays_below_the_strict_gate(self):
        """The relaxed gate must actually relax, and must not collapse onto the floor."""
        assert 0.35 < reg._GEMINI_PROVENANCE_MIN_CONF < reg.GEMINI_SPARKLE_TRUST_CONF

    def test_high_conf_detected_either_way(self, monkeypatch: pytest.MonkeyPatch):
        self._stub(monkeypatch, 0.72)
        img = np.zeros((256, 256, 3), np.uint8)
        assert reg.get_mark("gemini").detect(img).detected is True
        assert reg.get_mark("gemini").detect(img, provenance=True).detected is True


@pytest.mark.skipif(not DOUBAO_SAMPLE.exists(), reason="doubao sample not present")
class TestRealSample:
    def test_doubao_sample_detected(self):
        from remove_ai_watermarks.image_io import imread

        fired = [d.key for d in reg.detect_marks(imread(DOUBAO_SAMPLE), include_explicit=False) if d.detected]
        assert "doubao" in fired

    def test_doubao_remove_returns_region(self):
        from remove_ai_watermarks.image_io import imread

        img = imread(DOUBAO_SAMPLE)
        result, region = reg.get_mark("doubao").remove(img, backend="cv2")
        assert region is not None
        assert result.shape == img.shape


class TestLocalizeFill:
    def test_clean_corner_is_untouched(self):
        # No glyph in the corner -> no mask -> remove is a no-op copy.
        img = np.zeros((512, 512, 3), np.uint8)
        result, region = reg.get_mark("doubao").remove(img, backend="cv2")
        assert region is None
        assert np.array_equal(result, img)


class TestSensitivity:
    """``resolve_trust`` turns the sensitivity policy + evidence into the per-mark
    trust level the engines consume."""

    def test_strict_never_relaxes(self):
        # even with metadata provenance, strict keeps the conservative gate
        assert (
            reg.resolve_trust("gemini", sensitivity="strict", provenance=frozenset({"gemini"}), strict_keys=set())
            == "strict"
        )

    def test_auto_relaxes_on_own_metadata(self):
        assert (
            reg.resolve_trust("gemini", sensitivity="auto", provenance=frozenset({"gemini"}), strict_keys=set())
            == "confirmed"
        )

    def test_auto_strict_without_evidence(self):
        assert reg.resolve_trust("gemini", sensitivity="auto", provenance=frozenset(), strict_keys=set()) == "strict"

    def test_auto_cross_mark_same_product(self):
        # a detected Jimeng wordmark relaxes the Jimeng pill (same product, other corner)
        assert (
            reg.resolve_trust("jimeng_pill", sensitivity="auto", provenance=frozenset(), strict_keys={"jimeng"})
            == "confirmed"
        )

    def test_auto_relaxes_liblib_pill_via_wordmark(self):
        assert (
            reg.resolve_trust("liblib_pill", sensitivity="auto", provenance=frozenset(), strict_keys={"liblib"})
            == "confirmed"
        )

    def test_auto_relaxes_liblib_pill_via_product_metadata(self):
        assert (
            reg.resolve_trust("liblib_pill", sensitivity="auto", provenance=frozenset({"liblib"}), strict_keys=set())
            == "confirmed"
        )

    def test_auto_no_cross_mark_across_products(self):
        # a detected Jimeng wordmark must NOT relax Doubao (distinct products, same corner)
        assert (
            reg.resolve_trust("doubao", sensitivity="auto", provenance=frozenset(), strict_keys={"jimeng"}) == "strict"
        )

    def test_remove_auto_marks_accepts_all_sensitivities(self):
        blank = np.zeros((256, 256, 3), np.uint8)
        for s in ("auto", "strict"):
            _, removed = reg.remove_auto_marks(blank, sensitivity=s, backend="cv2")
            assert removed == []


class TestNoBlanketRelaxation:
    """There is NO path that relaxes a mark's gate without same-product evidence.

    ``assume_ai`` was that path and was removed 2026-07-19: it bypassed every mark's
    false-positive gate on the caller's bare assertion that the image is AI, which says
    nothing about WHICH vendor or WHERE -- exactly what the bypass is contracted to
    require. Before it carried a confidence floor it filled a phantom sparkle on 59.8%
    of genuine camera photos. A user who can SEE a mark is served by `erase --region`
    (they supply the coordinates) or `--mark <name> --no-detect` for a text mark.
    """

    def test_sensitivity_has_exactly_two_levels(self):
        import typing

        assert set(typing.get_args(reg.Sensitivity)) == {"auto", "strict"}

    def test_trust_ladder_has_no_assumed_level(self):
        import typing

        assert set(typing.get_args(reg.Trust)) == {"strict", "confirmed"}

    def test_no_sensitivity_relaxes_without_same_product_evidence(self):
        for sens in ("auto", "strict"):
            assert reg.resolve_trust("gemini", sensitivity=sens, provenance=frozenset(), strict_keys=set()) == "strict"

    def test_the_assumed_floor_helper_is_gone(self):
        """It existed only to make the blanket relaxation tolerable."""
        assert not hasattr(reg, "assumed_floor_ok")
        assert not hasattr(reg, "_ASSUMED_CONF_FLOOR")

    def test_the_removed_value_raises_instead_of_silently_meaning_auto(self):
        """`Sensitivity` is a Literal and unenforced at runtime, so a 0.15 caller passing
        the removed value would quietly get `auto` -- a silent semantic change on exactly
        the release where they need to be told. The error names the replacement."""
        import pytest

        with pytest.raises(ValueError, match="erase"):
            reg.validate_sensitivity("assume_ai")
        with pytest.raises(ValueError, match="unknown sensitivity"):
            reg.validate_sensitivity("aggressive")
        assert reg.validate_sensitivity("auto") == "auto"
        assert reg.validate_sensitivity("strict") == "strict"

    def test_context_rejects_it_too(self):
        """The arbiter's own entry point validates, so a direct `decide()` caller cannot
        smuggle the removed mode past the public API."""
        import pytest

        with pytest.raises(ValueError, match=r"removed in 0\.16"):
            reg.Context(sensitivity="assume_ai")


class TestArbiter:
    """``decide`` is the PURE removal arbiter: (candidates, context) -> ordered
    winners, no image / no I/O. Tested in isolation by handing it fabricated
    Candidates -- this is the payoff of separating decision from perception."""

    @staticmethod
    def _c(key, *, strict=False, relaxed=False, flat=False):
        feats = {"footprint_flat": 1.0} if flat else {}
        return reg.Candidate(key, f"L:{key}", strict, relaxed, feats)

    def _keys(self, cands, ctx):
        return {d.candidate.key for d in reg.decide(cands, ctx)}

    def test_empty(self):
        assert reg.decide([], reg.Context()) == []

    def test_strict_uses_strict_verdict(self):
        # relaxed-only detection must NOT fire under strict
        assert self._keys([self._c("gemini", relaxed=True)], reg.Context(sensitivity="strict")) == set()

    def test_auto_relaxes_on_provenance(self):
        c = [self._c("gemini", relaxed=True)]
        assert self._keys(c, reg.Context(provenance=frozenset({"gemini"}))) == {"gemini"}
        assert self._keys(c, reg.Context()) == set()  # no evidence -> strict verdict (not fired)

    def test_cross_mark_relaxes_pill_via_jimeng(self):
        cands = [self._c("jimeng", strict=True, relaxed=True), self._c("jimeng_pill", relaxed=True, flat=True)]
        assert self._keys(cands, reg.Context()) == {"jimeng", "jimeng_pill"}

    def test_pill_dropped_on_doubao(self):
        cands = [
            self._c("doubao", strict=True, relaxed=True),
            self._c("jimeng_pill", strict=True, relaxed=True, flat=True),
        ]
        keys = self._keys(cands, reg.Context(provenance=frozenset({"jimeng"})))
        assert "doubao" in keys
        assert "jimeng_pill" not in keys

    @pytest.mark.parametrize("key", ["qwen", "yuanbao"])
    def test_other_manufacturers_do_not_join_the_bytedance_pill_family(self, key):
        # These marks and Jimeng share TC260, but not a manufacturer. The shared
        # standard must not create a product relationship.
        cands = [
            self._c(key, strict=True, relaxed=True),
            self._c("jimeng_pill", strict=True, relaxed=True, flat=True),
        ]
        keys = self._keys(cands, reg.Context(provenance=frozenset({"jimeng"})))
        assert keys == {key, "jimeng_pill"}

    def test_pill_metadata_arm_gated_on_flatness(self):
        ctx = reg.Context(provenance=frozenset({"jimeng"}))
        assert self._keys([self._c("jimeng_pill", strict=True, relaxed=True, flat=True)], ctx) == {"jimeng_pill"}
        assert self._keys([self._c("jimeng_pill", strict=True, relaxed=True, flat=False)], ctx) == set()

    def test_pill_wordmark_arm_ignores_flatness(self):
        # wordmark present -> pill removed even on a textured (non-flat) footprint
        cands = [
            self._c("jimeng", strict=True, relaxed=True),
            self._c("jimeng_pill", strict=True, relaxed=True, flat=False),
        ]
        assert "jimeng_pill" in self._keys(cands, reg.Context())

    def test_weak_pill_detection_does_not_confirm_the_jimeng_wordmark(self):
        """The pill is too false-fire-prone (~7%) to grant a sibling `confirmed` trust.

        Regression: a pill false fire on clean non-ByteDance
        content confirmed jimeng, relaxing its NCC gate 0.45 -> 0.3825; jimeng then
        false-fired, and _keep_pill's wordmark arm removed the pill UNRESTRICTED,
        skipping the flatness guard. Closed loop on the default `auto` path.
        """
        # Only the pill is strictly detected. jimeng scores in the band that is
        # reachable ONLY via the relaxed gate.
        cands = [
            self._c("jimeng_pill", strict=True, relaxed=True, flat=False),
            self._c("jimeng", strict=False, relaxed=True),
        ]
        fired = {d.candidate.key for d in reg.decide(cands, reg.Context("auto", frozenset()))}
        assert "jimeng" not in fired, "a weak pill hit must not relax the jimeng wordmark"
        # and with jimeng gone, the pill loses the wordmark arm too -- no unrestricted
        # removal of a textured footprint on content nothing confirmed.
        assert "jimeng_pill" not in fired

    def test_weak_liblib_pill_does_not_confirm_the_wordmark(self):
        assert (
            reg.resolve_trust("liblib", sensitivity="auto", provenance=frozenset(), strict_keys={"liblib_pill"})
            == "strict"
        )

    def test_real_jimeng_wordmark_still_corroborates_the_pill(self):
        """The fix removes only the pill's TESTIMONY, not the wordmark's."""
        cands = [
            self._c("jimeng", strict=True, relaxed=True),
            self._c("jimeng_pill", strict=True, relaxed=True, flat=False),
        ]
        fired = {d.candidate.key for d in reg.decide(cands, reg.Context("auto", frozenset()))}
        assert fired == {"jimeng", "jimeng_pill"}

    def test_jianying_wordmark_corroborates_pill_while_capcut_suppresses_it(self):
        """Jianying co-stamps the top-left AI生成 pill; international CapCut does not."""
        jianying_cands = [
            self._c("jianying", strict=True, relaxed=True),
            self._c("jimeng_pill", strict=False, relaxed=True, flat=False),
        ]
        assert self._keys(jianying_cands, reg.Context("auto", frozenset())) == {"jianying", "jimeng_pill"}

        capcut_cands = [
            self._c("capcut", strict=True, relaxed=True),
            self._c("jimeng_pill", strict=True, relaxed=True, flat=True),
        ]
        assert self._keys(capcut_cands, reg.Context("auto", frozenset({"jimeng"}))) == {"capcut"}


class TestSinglePassPerception:
    """``detect_both`` must equal two ``detect`` calls, for strictly less work.

    The arbiter's perception pass runs every detector at both trust levels. The trust
    level only moves a threshold (Gemini: whether a false-positive gate demotes the
    result afterwards), never the measurement -- so the expensive scan is shared. If
    that ever stops being true, this test is what says so.
    """

    @pytest.mark.parametrize(
        "image",
        [
            pytest.param(np.full((256, 256, 3), 100, np.uint8), id="clean"),
            pytest.param(np.zeros((40, 40, 3), np.uint8), id="below-the-size-floor"),
        ],
    )
    def test_dual_verdict_matches_two_separate_detects(self, image):
        for m in reg.known_marks():
            strict, relaxed = m.detect_both(image)
            for one, two, level in (
                (strict, m.detect(image, provenance=False), "strict"),
                (relaxed, m.detect(image, provenance=True), "relaxed"),
            ):
                assert one.detected == two.detected, f"{m.key} {level}"
                assert one.confidence == two.confidence, f"{m.key} {level}"
                assert one.region == two.region, f"{m.key} {level}"

    @pytest.mark.skipif(not DOUBAO_SAMPLE.exists(), reason="doubao sample not present")
    def test_dual_verdict_matches_on_a_real_positive(self):
        from remove_ai_watermarks import image_io

        image = image_io.imread(DOUBAO_SAMPLE)
        for m in reg.known_marks():
            strict, relaxed = m.detect_both(image)
            assert (strict.detected, strict.confidence) == (
                m.detect(image, provenance=False).detected,
                m.detect(image, provenance=False).confidence,
            ), m.key
            assert (relaxed.detected, relaxed.confidence) == (
                m.detect(image, provenance=True).detected,
                m.detect(image, provenance=True).confidence,
            ), m.key

    @pytest.mark.skipif(not DOUBAO_SAMPLE.exists(), reason="doubao sample not present")
    def test_perception_scans_each_mark_once(self, monkeypatch: pytest.MonkeyPatch):
        """The whole point: one template sweep per mark, not two."""
        import cv2

        from remove_ai_watermarks import image_io

        image = image_io.imread(DOUBAO_SAMPLE)
        calls = [0]
        real = cv2.matchTemplate

        def counted(*args, **kwargs):
            calls[0] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(cv2, "matchTemplate", counted)
        reg._build_candidates(image)
        single = calls[0]
        calls[0] = 0
        for m in reg.known_marks():
            m.detect(image, provenance=False)
            m.detect(image, provenance=True)
        # provenance=False skips provenance-only sub-scans such as PillEngine._label (3 ladder rungs).
        assert single * 2 <= calls[0] + 5, f"perception did {single} sweeps vs {calls[0]} for two passes"


class TestMarkKnowledgeIsOnTheRow:
    """Registering a mark is ONE edit: the row carries everything about it.

    Product family, manufacturer, label regime, the platform sentence and the metadata
    signals that confirm the vendor all used to live in separate hand-maintained tables
    across ``watermark_registry``, ``identify`` and ``api``.
    """

    def test_identify_platform_table_is_derived_from_the_rows(self):
        from remove_ai_watermarks.identify import _VISIBLE_MARK_PLATFORM

        assert {m.key: m.platform for m in reg.known_marks() if m.platform is not None} == _VISIBLE_MARK_PLATFORM

    def test_platformless_marks_do_not_attribute_a_product_on_their_own(self):
        """Gemini has the higher-confidence sparkle path; the pill is too weak to
        attribute. Everything else must name a platform or `identify` reports none."""
        assert {m.key for m in reg.known_marks() if m.platform is None} == {
            "gemini",
            "jimeng_pill",
            "liblib_pill",
        }

    def test_platform_scan_order_follows_the_registry(self):
        """`identify` takes the FIRST platform match, so the order is load-bearing and
        must stay the registry's specificity order rather than a dict literal's."""
        from remove_ai_watermarks.identify import _VISIBLE_MARK_PLATFORM

        assert list(_VISIBLE_MARK_PLATFORM) == [m.key for m in reg.known_marks() if m.platform is not None]

    def test_every_tc260_mark_declares_the_aigc_signal(self):
        for mark in reg.known_marks():
            if mark.label_regime == "tc260" and mark.key != "jimeng_pill":
                assert "aigc" in mark.provenance_signals, mark.key

    def test_tc260_marks_keep_distinct_manufacturers(self):
        manufacturers = {mark.key: mark.manufacturer for mark in reg.known_marks() if mark.label_regime == "tc260"}
        assert manufacturers["doubao"] == manufacturers["jimeng"] == "bytedance"
        assert manufacturers["qwen"] == "alibaba"
        assert manufacturers["kling"] == "kuaishou"
        assert manufacturers["yuanbao"] == "tencent"

    def test_tc260_producer_lookup_returns_the_registry_row(self):
        assert reg.tc260_producer_mark("91440101MA9Y9T4H7A") is reg.get_mark("qwen")
        assert reg.tc260_producer_mark("unknown") is None

    def test_platform_token_marks_are_the_c2pa_attributed_ones(self):
        # Gemini (Google C2PA), Kling (Kuaishou C2PA), Microsoft (issuer "Microsoft") and
        # Dola (ByteDance Dola C2PA) are the marks whose vendor a C2PA platform string can
        # confirm, plus vivo, whose platform also comes from its C2PA vendor row; every
        # other mark reaches its provenance through TC260 codes or product
        # signals instead.
        by_token = {m.key for m in reg.known_marks() if m.provenance_platform_tokens}
        assert by_token == {
            "gemini",
            "kling",
            "microsoft",
            "dola",
            "dreamina",
            "tiktok_ai",
            "vivo_ai",
        }

    def test_dola_c2pa_relaxes_only_the_dola_gate(self):
        # Two Dola exports with Dola C2PA carry the wordmark at NCC 0.494 on a bright
        # background, under the 0.50 strict gate; 3,000 corpus controls peak at 0.431.
        from types import SimpleNamespace

        from remove_ai_watermarks.api import _provenance_from_report

        report = SimpleNamespace(signals=[], platform="ByteDance Dola")
        assert _provenance_from_report(report, Path("dola.png")) == frozenset({"dola"})
        config = reg._engine("dola").config
        assert 0.47 < config.detect_ncc_threshold * config.provenance_ncc_factor < 0.49


class TestPillSuppressors:
    """The pill veto is derived from the Jimeng manufacturer's registry rows."""

    def test_other_bytedance_product_suppresses_the_pill(self):
        pill = reg.get_mark("jimeng_pill")
        expected = {
            m.key
            for m in reg.known_marks()
            if m.manufacturer == pill.manufacturer and m.product not in reg._PILL_COMPANION_PRODUCTS
        }
        assert reg._pill_suppressors() == expected
        assert expected == {"capcut", "dola", "doubao", "dreamina", "tiktok_ai"}

    def test_other_manufacturers_do_not_suppress_the_pill(self):
        assert reg._keep_pill({"qwen"}, provenance=frozenset({"jimeng"}), footprint_flat=1.0)
        assert reg._keep_pill({"liblib", "jimeng"}, provenance=frozenset(), footprint_flat=1.0)

    def test_verified_label_bypasses_texture_only_with_jimeng_provenance(self):
        assert reg._keep_pill(
            {"jimeng_pill"},
            provenance=frozenset({"jimeng"}),
            footprint_flat=False,
            verified_label=True,
        )
        assert not reg._keep_pill(
            {"jimeng_pill"},
            provenance=frozenset(),
            footprint_flat=False,
            verified_label=True,
        )

    def test_pill_survives_gemini_and_samsung(self):
        """Neither is a TC260 labeler, and neither can put "jimeng" into provenance,
        so neither may veto the arm it could not have enabled."""
        assert reg._keep_pill({"gemini", "jimeng"}, provenance=frozenset(), footprint_flat=1.0)
        assert reg._keep_pill({"samsung", "jimeng"}, provenance=frozenset(), footprint_flat=1.0)

    def test_product_map_is_derived_from_the_rows(self):
        assert {m.key: m.product for m in reg.known_marks()} == reg._PRODUCT_OF
        assert reg._PRODUCT_OF["jimeng_pill"] == "jimeng"  # the one shared product
        assert {m.key for m in reg.known_marks() if not m.can_corroborate} == reg._CANNOT_CORROBORATE


class TestProvenanceMaskThreading:
    """Regression for the provenance-relaxed Gemini no-op (#1) and the false 'removed'
    label (#2). Before the fix, footprint_mask re-detected WITHOUT trust_provenance, the
    FP gate demoted the sparkle to detected=False, the mask came back None, yet
    remove_auto_marks still reported the mark as removed."""

    def test_relaxed_sparkle_yields_mask(self, monkeypatch: pytest.MonkeyPatch):
        # A sparkle a strict re-detect would demote (detected False) but a
        # provenance-relaxed detect accepts must still produce a removal mask.
        from remove_ai_watermarks.gemini_engine import DetectionResult

        def fake(image, force_size=None, *, trust_provenance=False):
            return DetectionResult(
                detected=trust_provenance, confidence=0.42 if trust_provenance else 0.30, region=(400, 400, 60)
            )

        monkeypatch.setattr(reg._engine("gemini"), "detect_watermark", fake)
        img = np.full((512, 512, 3), 90, np.uint8)
        assert reg.get_mark("gemini").localize(img, provenance=True).mask is not None
        assert reg.get_mark("gemini").localize(img, provenance=False).mask is None

    def test_no_label_when_mask_none(self, monkeypatch: pytest.MonkeyPatch):
        # A decided mark whose mask comes back None must NOT be reported as removed.
        from remove_ai_watermarks.gemini_engine import DetectionResult

        eng = reg._engine("gemini")
        monkeypatch.setattr(
            eng,
            "detect_watermark",
            lambda image, force_size=None, *, trust_provenance=False: DetectionResult(True, 0.9, (10, 10, 40)),
        )
        monkeypatch.setattr(eng, "footprint_mask", lambda image, *, force=False, region=None, dilate=None: None)
        _, removed = reg.remove_auto_marks(np.zeros((256, 256, 3), np.uint8), sensitivity="strict", backend="cv2")
        assert "Google Gemini visible watermark (sparkle)" not in removed


class TestFrameMarkEngines:
    """Still-image gates over the video per-frame detectors."""

    @staticmethod
    def _fixed(confidence: float):
        from remove_ai_watermarks.video_visible import FrameLocalization

        return lambda image: FrameLocalization(0, confidence, (10, 20, 30, 12))

    def test_tiktok_pill_needs_provenance_below_the_strict_gate(self):
        from remove_ai_watermarks._frame_mark_engine import FrameMarkEngine
        from remove_ai_watermarks.tiktok_ai_engine import PROVENANCE_GATE, STRICT_GATE

        eng = FrameMarkEngine(self._fixed(0.62), strict=STRICT_GATE, relaxed=PROVENANCE_GATE, pad_frac=0.05)
        strict, relaxed = eng.detect_both(np.zeros((64, 64, 3), np.uint8))
        assert not strict.detected
        assert relaxed.detected
        assert relaxed.region == (10, 20, 30, 12)

    def test_mask_fills_the_padded_detector_region(self):
        from remove_ai_watermarks._frame_mark_engine import FrameMarkEngine

        eng = FrameMarkEngine(self._fixed(0.9), strict=0.5, relaxed=0.4, pad_frac=0.5)
        mask = eng.footprint_mask(np.zeros((64, 64, 3), np.uint8), dilate=0)
        assert mask is not None
        ys, xs = np.nonzero(mask)
        assert (xs.min(), ys.min(), xs.max(), ys.max()) == (4, 14, 45, 37)

    def test_dreamina_sizes_the_badge_search_by_image_width(self, monkeypatch):
        from remove_ai_watermarks import dreamina_engine, video_visible

        calls = []

        def fake(image, *, short):
            calls.append((image.shape[:2], short))
            return self._fixed(0)(image)

        monkeypatch.setattr(video_visible, "detect_dreamina_frame", fake)
        dreamina_engine._detect_badge(np.zeros((900, 1600, 3), np.uint8))
        dreamina_engine._detect_badge(np.zeros((1600, 900, 3), np.uint8))
        assert calls == [((160, 192), 1600), ((90, 108), 900)]

    def test_dreamina_wordmark_box_reaches_over_the_logo(self, monkeypatch):
        from remove_ai_watermarks import dreamina_engine

        monkeypatch.setattr(dreamina_engine, "find_wordmark", lambda image: (0.5, (600, 500, 200, 40)))
        eng = dreamina_engine.DreaminaEngine()
        det = eng._verdict(eng._scan(np.zeros((8, 8, 3), np.uint8)), provenance=False)
        det = type(det)(detected=True, confidence=0.6, region=(10, 10, 40, 30))
        boxes = eng._boxes(np.zeros((600, 900, 3), np.uint8), det)
        # The wordmark's own box, and the logo's box left of it that alone rises.
        assert boxes[1] == (600 - 10, 500 - 10, 200 + 20, 40 + 20)
        assert boxes[2] == (600 - 10 - 96, 500 - 10 - 20, 96 + 10, 40 + 20 + 20)
