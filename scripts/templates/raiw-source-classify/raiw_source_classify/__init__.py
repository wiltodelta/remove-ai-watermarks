"""Standalone CPU-only 10-provider AI image source-pipeline and synthetic-image classifier.

Requires only NumPy, Pillow, OpenCV, ONNX Runtime, and Hugging Face Hub (no PyTorch).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from raiw_source_classify import source_classify
from raiw_source_classify.source_classify import (
    ALL_PROVIDER_CLASSES,
    CONFIG_FILE,
    FEATURE_DIM_V4,
    GITHUB_WEIGHTS_REPO,
    GITHUB_WEIGHTS_TAG,
    MODEL_FILE,
    MODEL_SCHEMA,
    MODEL_SHA256,
    WEIGHTS_ENV,
    WEIGHTS_REPO,
    WEIGHTS_REVISION,
    SourceClassification,
    classify_source,
    is_available,
    resolve_weights_path,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

try:
    from huggingface_hub import ModelHubMixin as _BaseHubMixin
except ImportError:  # pragma: no cover - huggingface-hub is a runtime dependency

    class _BaseHubMixin:  # type: ignore[no-redef]
        pass


class SourceClassifier(_BaseHubMixin):
    """Stateful wrapper around ``classify_source`` with ``huggingface_hub.ModelHubMixin`` support.

    Example::

        from raiw_source_classify import SourceClassifier

        clf = SourceClassifier.from_pretrained("wiltodelta/raiw-source-classify")
        res = clf.classify("image.jpg")
        print(res.label, res.version_subfamily, res.synthetic_detected, res.synthetic_probability)
    """

    def __init__(self, weights_path: str | Path | None = None) -> None:
        super().__init__()
        self.weights_path: Path | None = Path(weights_path) if weights_path is not None else None

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: str | None,
        cache_dir: str | Path | None,
        force_download: bool,
        local_files_only: bool,
        token: str | bool | None,
        **model_kwargs: Any,
    ) -> SourceClassifier:
        explicit = model_kwargs.pop("weights_path", None)
        if explicit is not None:
            return cls(weights_path=explicit)

        local_candidate = Path(model_id)
        if local_candidate.is_file():
            return cls(weights_path=local_candidate)
        if local_candidate.is_dir() and (local_candidate / MODEL_FILE).is_file():
            return cls(weights_path=local_candidate / MODEL_FILE)

        if model_id == WEIGHTS_REPO and revision is None and cache_dir is None and not force_download and token is None:
            return cls(weights_path=resolve_weights_path())

        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=model_id,
                filename=MODEL_FILE,
                revision=revision or (WEIGHTS_REVISION if model_id == WEIGHTS_REPO else None),
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )
        )
        return cls(weights_path=downloaded)

    def _save_pretrained(self, save_directory: Path) -> None:
        import shutil

        save_directory.mkdir(parents=True, exist_ok=True)
        src = resolve_weights_path(self.weights_path)
        shutil.copy2(src, save_directory / MODEL_FILE)

    def classify(
        self,
        image: str | Path | bytes | Image.Image,
        *,
        return_heatmap: bool = False,
    ) -> SourceClassification:
        """Classify a single image path, raw bytes, or PIL image."""
        if isinstance(image, bytes):
            with Image.open(BytesIO(image)) as opened:
                return self.classify(opened, return_heatmap=return_heatmap)
        return classify_source(image, weights_path=self.weights_path, return_heatmap=return_heatmap)

    def classify_batch(
        self,
        images: Sequence[str | Path | bytes | Image.Image],
        *,
        max_workers: int = 1,
        return_heatmap: bool = False,
    ) -> list[SourceClassification]:
        """Classify a batch of images, preserving input order.

        Uses ``ThreadPoolExecutor`` when ``max_workers > 1`` (ONNX Runtime, OpenCV,
        and NumPy release the GIL while sharing the single in-memory model).
        """
        items = list(images)
        if not items:
            return []
        workers = max(1, int(max_workers))
        if workers == 1 or len(items) == 1:
            return [self.classify(img, return_heatmap=return_heatmap) for img in items]
        resolve_weights_path(self.weights_path)
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            return list(pool.map(lambda img: self.classify(img, return_heatmap=return_heatmap), items))

    def __call__(
        self,
        image: str | Path | bytes | Image.Image,
        *,
        return_heatmap: bool = False,
    ) -> SourceClassification:
        return self.classify(image, return_heatmap=return_heatmap)


__all__ = [
    "ALL_PROVIDER_CLASSES",
    "CONFIG_FILE",
    "FEATURE_DIM_V4",
    "GITHUB_WEIGHTS_REPO",
    "GITHUB_WEIGHTS_TAG",
    "MODEL_FILE",
    "MODEL_SCHEMA",
    "MODEL_SHA256",
    "WEIGHTS_ENV",
    "WEIGHTS_REPO",
    "WEIGHTS_REVISION",
    "SourceClassification",
    "SourceClassifier",
    "classify_source",
    "is_available",
    "resolve_weights_path",
    "source_classify",
]
try:
    __version__ = _package_version("raiw-source-classify")
except PackageNotFoundError:
    __version__ = "0.13.1"
