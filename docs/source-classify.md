# Source-pipeline classification

Use `classify_source` or `classify-source` to check an image on CPU for
signs of AI generation and estimate which provider exported it. The model
can flag an image as synthetic while returning `unknown` for the provider.
It reads pixels without consulting metadata. Verify signed provenance
separately if you need to authenticate a source claim.

This is not a SynthID detector. It does not decode or verify a watermark
payload, and it must not be used to claim that SynthID is present or absent
(`watermark_truth="unknown"`). The model describes the complete source/export
pixel pipeline, where renderer, geometry, encoding, post-processing, and
watermark state can be confounded.

Install the runtime:

```bash
uv add "remove-ai-watermarks[source-classify]"
```

It evaluates a 512-dimensional physics-grounded forensic, sublattice, spectral,
sensor, and codec/geometry regime descriptor (`112-d` adaptive native-tile SRM
residuals + `128-d` phase-resolved modulo-8/16 sublattice and `8x8` DCT comb
features + `144-d` Moisan periodic-plus-smooth spectral and period-comb profiles
+ `96-d` CFA/shot-noise/chromatic-aberration sensor cues + `32-d` codec and
geometry regime features) together with an embedded selective weight-fp16
`OwensLab/commfor-model-384` (`ViT-S/16 @ 384`) dual-branch split-tail ONNX
visual backbone (`68-d` preserved `CommFor` `[cls, valid_patch_mean]` logits +
4-layer `RINE` + 4-teacher logit distillation + `24-d` Sub-Center ArcFace +
`24x24` `3x3` spatial patch head with `2x2 + 3x3` multi-scale anomaly pooling
via `onnxruntime` CPU, no PyTorch required) inside a single pickle-free `.npz`
bundle (`multi-provider-source-v12.npz`, `allow_pickle=False`). Two-tower
`512-d` Regime-FiLM residual MLP trunks and packed `HistGradientBoosting`
specialists drive regime-aware 10-provider acceptance and Stage-2 version
attribution, a `236-d` 3-view open-set multimodal provider head (`10` providers
vs `foreign_ai` and `real_non_ai`) and multimodal Stage-2 residual heads recover
exact family and version attribution on native and transcoded outputs while
keeping unseen generators as `unknown`, and a `180-d` global fusion head, a
`76-d` bidirectional 2-view gray-zone head (`syn_dual_head`, `_LocalEditHeadV9`), and a `42-d`
spatial-anomaly local-edit head (paired with coordinate-routed `1:1` unresampled
`384x384` Pass-2 native tiles) combine the ViT visual/spatial representations,
physics channels, regime indicators, and a `26-d` codec-invariant born-digital
graphics score.

It routes across all 10 canonical AI provider classes (`openai`, `google`,
`bytedance`, `flux`, `stable_diffusion`, `meta`, `midjourney`, `ideogram`,
`firefly`, `xai`) or abstains as `unknown`, while simultaneously returning a
calibrated binary synthetic verdict (`synthetic_detected`,
`synthetic_probability`) in a single call without extra flags.

Call the CLI command or Python API explicitly:

```bash
remove-ai-watermarks classify-source metadata-stripped.png
remove-ai-watermarks classify-source metadata-stripped.png --json
```

```python
import remove_ai_watermarks as raiw

result = raiw.classify_source("metadata-stripped.png")
print(result.label)                  # one of the 10 providers or "unknown"
print(result.version_subfamily)      # e.g. "google:gemini_3_pro_image", "openai:gpt_image_1_5", or None
print(result.synthetic_detected)     # calibrated binary synthetic verdict (bool)
print(result.synthetic_probability)  # calibrated binary synthetic probability (>= 0.5 iff True)
print(result.reason)                 # "classified" | "abstained" | "feature_unavailable"
print(result.margins)                # provider margins before thresholding
print(result.thresholds)             # calibrated provider thresholds
print(result.watermark_truth)        # always "unknown"
```

`feature_unavailable` is returned for images below the required 256x256
geometry or for a degenerate feature vector. `abstained` means the image did not
clear the calibrated 10-provider pixel-pipeline threshold. Pass
`return_heatmap=True` to `classify_source()` to attach the `24x24` spatial
`patch_heatmap` and normalized `suspicious_regions` bounding boxes at zero extra
ONNX forward-pass cost.

## Behavior after foreign resize and container transcoding

When an external platform resizes an AI output to a foreign canvas (such as a
square `1024x1024` JPEG or WebP container) and overwrites native quantization
tables, aspect ratios, and VAE sublattice phase, provider attribution
can return `unknown`, while the unified
multimodal synthetic head still evaluates `synthetic_detected` and
`synthetic_probability` in the same call:

- When a supported provider pipeline is accepted (`result.label != "unknown"`),
  `result.synthetic_detected` is guaranteed to be `True`
  (`result.synthetic_probability >= 0.5`).
- When container laundering or an unsupported generator prevents reliable
  10-provider family attribution, `result.label` stays `"unknown"`
  (`result.reason == "abstained"`) while `result.synthetic_detected` remains
  `True` whenever the multimodal synthetic head clears its calibrated threshold.
- False positives and missed detections are possible. For example, a
  negative result after recompression does not establish camera origin.

The first call downloads the exact pinned revision of
[`wiltodelta/raiw-source-classify`](https://huggingface.co/wiltodelta/raiw-source-classify)
(`multi-provider-source-v12.npz`, verified by SHA-256), falling back
automatically to the matching [GitHub Release](https://github.com/wiltodelta/raiw-source-classify/releases)
if Hugging Face Hub is unreachable. Set
`RAIW_SOURCE_CLASSIFY_WEIGHTS` to the `.npz` file itself or its parent directory
for an offline deployment.

This classifier is never invoked by `identify`, `has_invisible_target`, or `all`.
The [model card](source-classify-hf/README.md) records the evaluation and
robustness limits.

## Sync the model card, GitHub README and PyPI description

Edit [the model card](source-classify-hf/README.md) here. Keep the
`Model architecture` and `Evaluation` headings intact for the project site.
Check standalone CLI examples against `scripts/templates/raiw-source-classify/`
and evaluation claims against [the metrics manifest](source-classify-hf/metrics.json).

1. Preview the standalone repository locally from the project root with
   `uv run python scripts/publish_source_classify_hf.py --stage-github-only "$(mktemp -d)"`.
   Inspect the generated README. It should match the card without its YAML
   front matter. The weights ship separately.
2. On a push to `main` that changes the card, the
   [publication workflow](../.github/workflows/publish-source-classify-hf.yml)
   publishes the full card to the Hugging Face models
   `wiltodelta/raiw-source-classify` and `wiltodelta/ai-image-detector`
   and stages the stripped README for GitHub in `wiltodelta/raiw-source-classify`.
   Compare both model pages and the standalone README with the source.
3. The standalone [package metadata](../scripts/templates/raiw-source-classify/pyproject.toml)
   uses that README for PyPI. A README-only push does not trigger the
   [PyPI workflow](../scripts/templates/raiw-source-classify/pypi.yml),
   which skips an existing version only if its package code matches the wheel.
   Check the rendered description on PyPI after the next package release.
