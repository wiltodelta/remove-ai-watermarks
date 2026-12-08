"""Dreamina still-image marks: the top-left italic ``AI`` badge and its wordmark.

Dreamina (ByteDance's international Jimeng) exports carry a rounded-box italic
``AI`` badge top-left and an italic ``Dreamina AI`` wordmark with a bird logo
bottom-right. The badge reuses the video path's synthetic badge detector. The
wordmark is searched only once the badge is accepted and is filled with it, so a
clean corner is never erased on the wordmark score alone.

Calibrated 2026-12-08 on the local evaluation corpus, with the search sized by
image width (see ``_detect_badge``): four Dreamina exports with Dreamina C2PA scored
0.507, 0.532, 0.570 and 0.590 on the badge, 3,000 unlabeled controls peaked at
0.378, and Dreamina C2PA files without a visible badge scored at most 0.128. The
strict gate is 0.48 and Dreamina provenance relaxes it to 0.42. The wordmark,
rendered from PIL's bundled font with a 0.15 shear, scored 0.488-0.532 on those
exports against <= 0.33 on controls.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from remove_ai_watermarks._frame_mark_engine import FrameMarkEngine

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from remove_ai_watermarks._text_mark_engine import TextMarkDetection
    from remove_ai_watermarks.video_visible import FrameLocalization

STRICT_GATE = 0.48
PROVENANCE_GATE = 0.42
WORDMARK_GATE = 0.42
_WORDMARK_WIDTHS = np.arange(0.14, 0.28, 0.005)  # fraction of image width
_WORDMARK_SHEAR = -0.15


@lru_cache(maxsize=1)
def _wordmark_template() -> NDArray[Any]:
    from PIL import Image, ImageDraw

    from remove_ai_watermarks import video_visible

    crop = video_visible._crop_nonzero  # pyright: ignore[reportPrivateUsage]
    font = video_visible._scalable_default_font  # pyright: ignore[reportPrivateUsage]

    canvas = Image.new("L", (1400, 260), 0)
    ImageDraw.Draw(canvas).text((40, 30), "Dreamina AI", font=font(150), fill=255)
    text = crop(np.asarray(canvas, dtype=np.uint8))
    h, w = text.shape
    extra = round(abs(_WORDMARK_SHEAR) * h)
    sheared = cv2.warpAffine(
        text, np.array([[1.0, _WORDMARK_SHEAR, extra], [0.0, 1.0, 0.0]], dtype=np.float32), (w + extra, h)
    )
    return crop(sheared).astype(np.float32)


def find_wordmark(image: NDArray[Any]) -> tuple[float, tuple[int, int, int, int] | None]:
    """Best ``Dreamina AI`` wordmark score and its ``(x, y, w, h)`` box in the bottom-right corner."""
    h, w = image.shape[:2]
    y0, x0 = int(h * 0.86), int(w * 0.55)
    corner = image[y0:, x0:]
    roi = (cv2.cvtColor(corner, cv2.COLOR_BGR2GRAY) if corner.ndim == 3 else corner).astype(np.float32)
    kernel = max(3, int(min(h, w) * 0.02)) | 1
    tophat = cv2.morphologyEx(roi, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel)))
    tmpl = _wordmark_template()
    best, box = 0.0, None
    for frac in _WORDMARK_WIDTHS:
        tw = int(w * frac)
        th = max(6, int(tw * tmpl.shape[0] / tmpl.shape[1]))
        if tw >= roi.shape[1] or th >= roi.shape[0]:
            continue
        scores = cv2.matchTemplate(
            tophat, cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED
        )
        _, score, _, (lx, ly) = cv2.minMaxLoc(scores)
        x, y = x0 + lx, y0 + ly
        near_corner = w - (x + tw) <= w * 0.06 and h - (y + th) <= h * 0.06
        if near_corner and score > best:
            best, box = float(score), (x, y, tw, th)
    return best, box


def _detect_badge(image: NDArray[Any]) -> FrameLocalization:
    """Run the video badge detector sized by the image WIDTH, on the top-left corner only.

    The image badge is about 4% of the image width, while video frames size it by the
    short side. Passing the width as ``short`` covers both orientations, and the crop is
    exactly the region the detector searches, so the rest of the image is never converted.
    """
    from remove_ai_watermarks.video_visible import detect_dreamina_frame

    w = image.shape[1]
    corner = image[: max(20, round(w * 0.10)), : max(24, round(w * 0.12))]
    return detect_dreamina_frame(corner, short=w)


class DreaminaEngine(FrameMarkEngine):
    """Detect the Dreamina badge; fill the badge and, when present, the wordmark."""

    def __init__(self) -> None:
        super().__init__(_detect_badge, strict=STRICT_GATE, relaxed=PROVENANCE_GATE, pad_frac=0.12)

    def _boxes(self, image: NDArray[Any], det: TextMarkDetection) -> list[tuple[int, int, int, int]]:
        boxes = super()._boxes(image, det)
        score, box = find_wordmark(image)
        if box is not None and score >= WORDMARK_GATE:
            # The bird logo left of the text is up to 2.4 text heights wide and rises
            # half a text height above it; the template covers only the text. Only the
            # logo's own box rises, so text set just above the wordmark is left alone.
            x, y, w, h = box
            pad, logo, rise = round(h * 0.25), round(h * 2.4), round(h * 0.5)
            boxes.append((x - pad, y - pad, w + 2 * pad, h + 2 * pad))
            boxes.append((x - pad - logo, y - pad - rise, logo + pad, h + 2 * pad + rise))
        return boxes
