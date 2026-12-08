"""Still-image engines built on the per-frame detectors of fixed-corner video marks.

A video mark's frame detector already localizes the mark on one decoded frame; the
video path adds temporal recurrence on top. A still image has no second frame, so
these adapters gate the single-frame score directly, with a stricter cut than the
video weak floor, and expose the registry's text-engine interface: ``detect``,
``detect_both`` and ``footprint_mask``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from remove_ai_watermarks._text_mark_engine import TextMarkDetection

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from remove_ai_watermarks.video_visible import FrameLocalization


class FrameMarkEngine:
    """Gate one video frame detector on a still image.

    ``strict`` is the score a mark needs on pixels alone. ``relaxed`` applies when
    the registry confirms the vendor, through provenance or a strict sibling mark.
    ``pad_frac`` widens the fill box by that fraction of its height on every side.
    """

    def __init__(
        self,
        detector: Callable[[NDArray[Any]], FrameLocalization],
        *,
        strict: float,
        relaxed: float,
        pad_frac: float,
    ) -> None:
        self._detector = detector
        self.strict = strict
        self.relaxed = relaxed
        self.pad_frac = pad_frac

    def _scan(self, image: NDArray[Any] | None) -> FrameLocalization | None:
        if image is None or image.size == 0:
            return None
        return self._detector(image)

    def _verdict(self, scan: FrameLocalization | None, *, provenance: bool) -> TextMarkDetection:
        if scan is None or scan.region is None:
            return TextMarkDetection(provenance=provenance)
        gate = self.relaxed if provenance else self.strict
        return TextMarkDetection(
            detected=scan.confidence >= gate,
            confidence=scan.confidence,
            region=scan.region,
            provenance=provenance,
        )

    def detect(self, image: NDArray[Any], *, provenance: bool = False) -> TextMarkDetection:
        return self._verdict(self._scan(image), provenance=provenance)

    def detect_both(self, image: NDArray[Any] | None) -> tuple[TextMarkDetection, TextMarkDetection]:
        scan = self._scan(image)
        return self._verdict(scan, provenance=False), self._verdict(scan, provenance=True)

    def _boxes(self, image: NDArray[Any], det: TextMarkDetection) -> list[tuple[int, int, int, int]]:
        x, y, w, h = det.region
        pad = round(h * self.pad_frac)
        return [(x - pad, y - pad, w + 2 * pad, h + 2 * pad)]

    def footprint_mask(
        self,
        image: NDArray[Any] | None,
        *,
        force: bool = False,
        dilate: int | None = None,
        detection: TextMarkDetection | None = None,
    ) -> NDArray[Any] | None:
        """Fill mask for an accepted detection; ``force`` takes the best region at any score."""
        if image is None or image.size == 0:
            return None
        det = detection
        if det is None or (force and not det.detected):
            scan = self._scan(image)
            det = self._verdict(scan, provenance=False)
            if force and scan is not None and scan.region is not None:
                det = TextMarkDetection(detected=True, confidence=scan.confidence, region=scan.region)
        if not det.detected:
            return None
        from remove_ai_watermarks import region_eraser

        return region_eraser.boxes_to_mask(
            image.shape[:2], self._boxes(image, det), dilate=2 if dilate is None else dilate
        )
