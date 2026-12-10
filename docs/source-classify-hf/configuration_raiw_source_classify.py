"""Hugging Face ``transformers`` configuration for ``wiltodelta/raiw-source-classify``."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


class RaiwSourceClassifyConfig(PretrainedConfig):
    """Configuration class for the CPU ONNX + 512-d pixel-forensics source classifier."""

    model_type = "raiw-source-classify"

    def __init__(
        self,
        schema: str = "multi-provider-source-v11",
        artifact_file: str = "multi-provider-source-v11.npz",
        artifact_sha256: str = "",
        feature_dimension: int = 512,
        stacked_stage2_dimension: int = 666,
        providers: list[str] | None = None,
        abstain_label: str = "unknown",
        id2label: dict[int | str, str] | None = None,
        label2id: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_id2label = id2label or {0: "human", 1: "ai"}
        resolved_label2id = label2id or {"human": 0, "ai": 1}
        super().__init__(id2label=resolved_id2label, label2id=resolved_label2id, **kwargs)
        self.schema = schema
        self.artifact_file = artifact_file
        self.artifact_sha256 = artifact_sha256
        self.feature_dimension = feature_dimension
        self.stacked_stage2_dimension = stacked_stage2_dimension
        self.providers = (
            list(providers)
            if providers is not None
            else [
                "openai",
                "google",
                "bytedance",
                "flux",
                "stable_diffusion",
                "meta",
                "midjourney",
                "ideogram",
                "firefly",
                "xai",
            ]
        )
        self.abstain_label = abstain_label
