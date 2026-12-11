"""Hugging Face ``transformers`` ``AutoModelForImageClassification`` wrapper for ``wiltodelta/raiw-source-classify``.

Enables standard 2-line ``transformers.pipeline("image-classification", ..., trust_remote_code=True)``
usage while delegating inference to the CPU-only NumPy + ONNX Runtime classifier.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import PreTrainedModel
from transformers.modeling_outputs import ImageClassifierOutput

from .configuration_raiw_source_classify import RaiwSourceClassifyConfig


def _load_classify_fn() -> Any:
    try:
        from raiw_source_classify import classify_source

        return classify_source
    except ImportError:
        try:
            from remove_ai_watermarks import classify_source

            return classify_source
        except ImportError as exc:
            raise ImportError(
                "Install `pip install raiw-source-classify` (or `remove-ai-watermarks[source-classify]`) "
                "to run wiltodelta/raiw-source-classify via transformers."
            ) from exc


def _prob_to_binary_logits(prob_ai: float) -> tuple[float, float]:
    p = min(max(float(prob_ai), 1e-6), 1.0 - 1e-6)
    return (0.0, math.log(p / (1.0 - p)))


class RaiwSourceClassifyForImageClassification(PreTrainedModel):
    """Binary synthetic-image classifier + 10-provider source-pipeline wrapper."""

    config_class = RaiwSourceClassifyConfig
    main_input_name = "pixel_values"

    def __init__(self, config: RaiwSourceClassifyConfig, weights_path: str | Path | None = None) -> None:
        super().__init__(config)
        self.weights_path: Path | None = Path(weights_path) if weights_path is not None else None
        # Register a 1-element frozen parameter so `model.device` / `model.dtype` behave like standard PyTorch models.
        self._device_anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path | None,
        *model_args: Any,
        config: RaiwSourceClassifyConfig | None = None,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        **kwargs: Any,
    ) -> RaiwSourceClassifyForImageClassification:
        _ = model_args
        explicit_weights = kwargs.pop("weights_path", None)
        if config is None:
            config = RaiwSourceClassifyConfig.from_pretrained(
                pretrained_model_name_or_path,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
                revision=revision,
                **kwargs,
            )

        resolved_weights: Path | None = Path(explicit_weights) if explicit_weights is not None else None
        if resolved_weights is None and pretrained_model_name_or_path is not None:
            candidate = Path(str(pretrained_model_name_or_path))
            if candidate.is_dir() and (candidate / config.artifact_file).is_file():
                resolved_weights = candidate / config.artifact_file
            elif candidate.is_file():
                resolved_weights = candidate
            else:
                from huggingface_hub import hf_hub_download

                resolved_weights = Path(
                    hf_hub_download(
                        repo_id=str(pretrained_model_name_or_path),
                        filename=config.artifact_file,
                        revision=revision,
                        cache_dir=cache_dir,
                        force_download=force_download,
                        local_files_only=local_files_only,
                        token=token,
                    )
                )

        model = cls(config, weights_path=resolved_weights)
        model.train(False)
        return model

    def classify_source(self, image: str | Path | bytes | Image.Image) -> Any:
        """Run full 10-provider + Stage-2 version attribution and binary synthetic detection."""
        classify_fn = _load_classify_fn()
        return classify_fn(image, weights_path=self.weights_path)

    def forward(
        self,
        pixel_values: torch.Tensor | list[np.ndarray] | np.ndarray,
        labels: torch.Tensor | None = None,
        return_dict: bool | None = None,
    ) -> ImageClassifierOutput | tuple[torch.Tensor, ...]:
        _ = labels
        use_return_dict = self.config.use_return_dict if return_dict is None else return_dict
        classify_fn = _load_classify_fn()

        if isinstance(pixel_values, torch.Tensor):
            arr = pixel_values.detach().cpu().numpy()
            batch_arrays = [arr[i] for i in range(arr.shape[0])] if arr.ndim == 4 else [arr]
        elif isinstance(pixel_values, np.ndarray):
            batch_arrays = (
                [pixel_values[i] for i in range(pixel_values.shape[0])] if pixel_values.ndim == 4 else [pixel_values]
            )
        else:
            batch_arrays = [np.asarray(item) for item in pixel_values]

        rows: list[tuple[float, float]] = []
        for img_arr in batch_arrays:
            pil_img = Image.fromarray(np.asarray(img_arr, dtype=np.uint8), mode="RGB")
            res = classify_fn(pil_img, weights_path=self.weights_path)
            rows.append(_prob_to_binary_logits(res.synthetic_probability))

        logits = torch.tensor(rows, dtype=torch.float32, device=self._device_anchor.device)
        if not use_return_dict:
            return (logits,)
        return ImageClassifierOutput(logits=logits)
