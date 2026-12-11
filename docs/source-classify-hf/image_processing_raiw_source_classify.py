"""Lossless image processor for ``wiltodelta/raiw-source-classify``.

Preserves native pixel resolution and RGB values without resizing so the 512-d
pixel-forensics branch (SRM, sublattice phase, DCT combs, Moisan spectrum) sees
unresampled pixels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image
from transformers import BaseImageProcessor, BatchFeature


def _to_rgb_uint8(image: Any) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return np.array(opened.convert("RGB"), dtype=np.uint8, copy=True)
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    arr = np.array(image, copy=True)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


class RaiwSourceClassifyImageProcessor(BaseImageProcessor):
    """Native-resolution RGB image processor for ``RaiwSourceClassifyForImageClassification``."""

    model_input_names: ClassVar[list[str]] = ["pixel_values"]

    def preprocess(
        self,
        images: Any,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> BatchFeature:
        _ = kwargs
        image_list = images if isinstance(images, (list, tuple)) else [images]
        arrays = [_to_rgb_uint8(img) for img in image_list]
        if len(arrays) == 1:
            batch: Any = np.expand_dims(arrays[0], axis=0)
            return BatchFeature(data={"pixel_values": batch}, tensor_type=return_tensors)
        if all(a.shape == arrays[0].shape for a in arrays):
            batch = np.stack(arrays, axis=0)
            return BatchFeature(data={"pixel_values": batch}, tensor_type=return_tensors)
        return BatchFeature(data={"pixel_values": arrays})
