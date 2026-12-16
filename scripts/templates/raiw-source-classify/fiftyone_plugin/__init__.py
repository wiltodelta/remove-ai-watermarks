"""FiftyOne operator plugin for ``raiw-source-classify``."""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


def _build_operator_class() -> type[Any]:
    import fiftyone.operators as foo
    import fiftyone.operators.types as types

    class ClassifyAIImageSource(foo.Operator):
        @property
        def config(self) -> Any:
            return foo.OperatorConfig(
                name="classify_ai_image_source",
                label="RAIW: Classify AI image source (CPU)",
                description=(
                    "Tag samples with synthetic probability, 10-provider attribution, and model version "
                    "using raiw-source-classify (Apache-2.0 CPU ONNX)."
                ),
                dynamic=True,
            )

        def resolve_input(self, ctx: Any) -> Any:
            inputs = types.Object()
            inputs.str(
                "field_prefix",
                default="raiw",
                label="Sample field prefix",
                description="Fields written: <prefix>_synthetic, <prefix>_prob, <prefix>_provider, <prefix>_version.",
            )
            inputs.bool(
                "use_view",
                default=True,
                label="Run on current view only",
                description="When unchecked, runs across the full dataset.",
            )
            return types.Property(inputs)

        def execute(self, ctx: Any) -> dict[str, Any]:
            from raiw_source_classify import classify_source

            prefix = str(ctx.params.get("field_prefix") or "raiw").strip() or "raiw"
            target = ctx.view if ctx.params.get("use_view", True) else ctx.dataset
            scanned = 0
            synthetic = 0
            for sample in target.iter_samples(autosave=True):
                res = classify_source(sample.filepath)
                sample[f"{prefix}_synthetic"] = bool(res.synthetic_detected)
                sample[f"{prefix}_prob"] = float(res.synthetic_probability)
                sample[f"{prefix}_provider"] = str(res.label)
                sample[f"{prefix}_version"] = res.version_subfamily
                scanned += 1
                if res.synthetic_detected:
                    synthetic += 1
            return {"scanned": scanned, "synthetic_detected": synthetic}

        def resolve_output(self, ctx: Any) -> Any:
            outputs = types.Object()
            outputs.int("scanned", label="Samples scanned")
            outputs.int("synthetic_detected", label="Samples flagged as synthetic")
            return types.Property(outputs)

    return ClassifyAIImageSource


def register(plugin: Any) -> None:
    """Register the RAIW source classification operator with FiftyOne."""
    plugin.register(_build_operator_class())
