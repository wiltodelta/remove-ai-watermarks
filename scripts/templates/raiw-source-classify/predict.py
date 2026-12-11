"""Replicate Cog predictor for ``wiltodelta/raiw-source-classify`` (CPU-only, no PyTorch)."""

from __future__ import annotations

from typing import Any

from cog import BasePredictor, Input, Path
from raiw_source_classify import SourceClassifier


class Predictor(BasePredictor):
    """Classify an image for synthetic origin and 10-provider generator/version attribution."""

    def setup(self) -> None:
        self.classifier = SourceClassifier.from_pretrained("wiltodelta/raiw-source-classify")

    def predict(
        self,
        image: Path = Input(  # noqa: B008 - Cog inspects Input(...) calls directly in the predict() signature
            description="Image file to classify (PNG, JPEG, WebP, HEIC; min 256x256)."
        ),
    ) -> dict[str, Any]:
        result = self.classifier.classify(str(image))
        return result.to_dict()
