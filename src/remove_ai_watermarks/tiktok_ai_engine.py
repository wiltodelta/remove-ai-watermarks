"""TikTok's bottom-left grey ``AI-generated`` pill on still images.

TikTok Ad Creative Toolbox stamps a translucent grey pill with white
``AI-generated`` text bottom-left. The still-image engine reuses the video path's
synthetic pill detector.

Calibrated 2026-12-08 on the local evaluation corpus: two exports with TikTok C2PA
scored 0.604 and 0.622, four TikTok C2PA files without the pill scored 0.0, and
3,000 unlabeled controls peaked at 0.527 on Samsung's ``AI-generated content``
label and 0.465 on a ``Send message`` UI button. The pill alone is therefore not
attributable: the strict gate 0.70 sits above every positive, and TikTok
provenance relaxes it to 0.55.
"""

from __future__ import annotations

from remove_ai_watermarks._frame_mark_engine import FrameMarkEngine

STRICT_GATE = 0.70
PROVENANCE_GATE = 0.55


class TikTokAiEngine(FrameMarkEngine):
    """Detect the TikTok ``AI-generated`` pill; its region already spans the pill."""

    def __init__(self) -> None:
        from remove_ai_watermarks.video_visible import detect_tiktok_ai_frame

        super().__init__(detect_tiktok_ai_frame, strict=STRICT_GATE, relaxed=PROVENANCE_GATE, pad_frac=0.05)
