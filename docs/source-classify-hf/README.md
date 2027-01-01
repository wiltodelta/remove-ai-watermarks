---
license: apache-2.0
library_name: transformers
pipeline_tag: image-classification
base_model: OwensLab/commfor-model-384
datasets:
  - wiltodelta/ai-image-detector-false-positives-bench
tags:
  - ai-detector
  - ai-image-detector
  - ai-image-detection
  - ai-generated-image-detection
  - synthetic-image-detection
  - deepfake-detection
  - image-forensics
  - source-attribution
  - open-set-classification
  - ai-generated-content
  - provider-attribution
  - onnx
  - cpu
  - openai
  - gpt-image
  - dall-e
  - google
  - imagen
  - flux
  - midjourney
  - stable-diffusion
  - ideogram
  - firefly
  - seedream
  - grok
model-index:
  - name: wiltodelta/raiw-source-classify
    results:
      - task:
          type: image-classification
          name: AI Image Detection
        dataset:
          name: Open 578-Image Multi-Regime AI Detector Benchmark (200 non-AI traps + 378 AI)
          type: raiw-open-578
        metrics:
          - name: Non-AI False Positive Rate (200 traps)
            type: fpr
            value: 0.0
          - name: Precision
            type: precision
            value: 100.0
          - name: Overall AI Recall (378)
            type: recall
            value: 84.9
          - name: Native AI Recall (125)
            type: recall
            value: 96.0
          - name: Transcoded Arena AI Recall (253)
            type: recall
            value: 79.4
      - task:
          type: image-classification
          name: Open-Set AI Image Detection (Sealed Test)
        dataset:
          name: Sealed Locked Test (4,421 parents)
          type: raiw-locked-test
        metrics:
          - name: ROC-AUC (Native)
            type: roc_auc
            value: 0.9996
          - name: Native Synthetic Recall
            type: recall
            value: 97.16
---

# RAIW multi-provider source-pipeline classifier

Run this AI image detector on your CPU to check a single image or scan a folder. The classifier reports a synthetic score and, when the pixel evidence is strong enough, a likely provider and sometimes a model version. A resized image can still look synthetic even when the provider is `unknown`.

The estimate comes from pixels. It cannot authenticate metadata or prove who created the image. If you need to confirm a signed origin claim, verify the content credentials separately.

By [Victor Kuznetsov](https://wiltodelta.com/) · [project page](https://wiltodelta.com/projects/raiw-source-classify/) · part of [remove-ai-watermarks](https://github.com/wiltodelta/remove-ai-watermarks) and [raiw.cc](https://raiw.cc).

## Check one image

```bash
pip install raiw-source-classify
raiw-source-classify image.jpg --json
```

For example, these fields can appear together in the JSON output:

```json
{
  "synthetic_detected": true,
  "label": "unknown",
  "version_subfamily": null,
  "reason": "abstained"
}
```

Here the image crossed the AI detection threshold, but the classifier could not name a provider or version. A negative result can miss AI images. If `reason` is `feature_unavailable`, the classifier could not evaluate the image.

**Which files do I need?**

- **Python or CLI:** The package downloads the weights on first use. Inference uses NumPy and ONNX Runtime on CPU.
- **Offline CPU:** Install the package and its dependencies in advance. Copy `multi-provider-source-v12.npz` from [Hugging Face](https://huggingface.co/wiltodelta/raiw-source-classify/tree/main) or [GitHub Releases](https://github.com/wiltodelta/raiw-source-classify/releases) and set `RAIW_SOURCE_CLASSIFY_WEIGHTS` to its path. The bundle includes the ONNX model.
- **Transformers:** Use the model ID in the pipeline example below so Transformers can load the configuration and custom Python modules. The weights file alone does not include those files.

![20-detector AI image detector benchmark card](benchmark-card.png)

This model is **not a SynthID detector** and does not decode or verify any cryptographic or invisible watermark payload (`watermark_truth="unknown"`). Its labels describe complete generation and export pixel pipelines, so renderer, geometry, encoding, post-processing, and watermark state may be confounded. `unknown` does not mean that SynthID is absent, and a provider label does not prove that SynthID is present.

## Why use this model? (20-detector open benchmark)

[![PyPI](https://img.shields.io/pypi/v/raiw-source-classify?logo=pypi&logoColor=white)](https://pypi.org/project/raiw-source-classify/)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-wiltodelta%2Fraiw--source--classify-yellow)](https://huggingface.co/wiltodelta/raiw-source-classify)
[![GitHub Release](https://img.shields.io/github/v/release/wiltodelta/raiw-source-classify?label=GitHub%20weights)](https://github.com/wiltodelta/raiw-source-classify/releases/latest)
[![Leaderboard](https://img.shields.io/badge/%F0%9F%A4%97%20Leaderboard-20%20detectors-blue)](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wiltodelta/raiw-source-classify/blob/main/demo.ipynb)

Evaluated on the reproducible 578-image open benchmark (`200` non-AI false-positive traps across camera photos, UI screenshots, science diagrams, and scanned documents + `378` native and transcoded AI images; full 20-model matrix on the [interactive leaderboard](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard)):

| Model | License | Weights | CPU ms | Non-AI FPR (200 traps) | AI Recall (378) | Provider + version |
|---|---|---:|---:|---:|---:|---|
| **`wiltodelta/raiw-source-classify`** | **Apache-2.0** | **61.3 MB** | **354 ms** | **0.0%** | **84.9%** (96.0% native) | **10 families + version** |
| `s-gehring/detectra-openfake` | CC-BY-NC-4.0 (non-commercial) | 29 MB | 305 ms | 0.0% | 91.5% | No |
| `OwensLab/commfor-model-384` | MIT | 83 MB | 260 ms | 0.0% | 57.1% | No |
| `abacusai/Smaug-AI-Image-Detector` | Apache-2.0 | 837 MB | 29,473 ms | 3.5% | 85.2% | No |
| `Sumsub/Sumsub-ffs-synthetic-2.0` | CC-BY-SA-3.0 | 758 MB | 2,537 ms | 31.5% | 89.7% | No |
| `umm-maybe/AI-image-detector` | CC-BY-4.0 | 332 MB | 1,079 ms | 27.0% | 14.0% | No |

## Quickstart (NumPy + ONNX Runtime CPU, no PyTorch required)

### 1. Standalone Python package (no `remove-ai-watermarks` required)

```python
from raiw_source_classify import SourceClassifier

clf = SourceClassifier.from_pretrained("wiltodelta/raiw-source-classify")
res = clf.classify("image.jpg")
print(res.label, res.version_subfamily, res.synthetic_detected, round(res.synthetic_probability, 4))
# e.g. 'openai' 'openai:gpt_image_1_5' True 0.9942  (native AI export)
# e.g. 'unknown' None True 0.9412                  (foreign 1024x1024 transcoded AI image)
# e.g. 'unknown' None False 0.0084                 (camera photo, UI screenshot, diagram, or scanned document)
```

Add a spatial `24x24` heatmap or scan a directory:

```bash
raiw-source-classify image.jpg --json --heatmap
raiw-source-classify scan ./dataset --recursive --workers 4 --out report.jsonl
```

For dataset filtering in Python (`SourceClassifier.classify_batch`), see `examples/filter_hf_dataset.py` (Hugging Face `datasets`) and `examples/fiftyone_tagger.py` (FiftyOne with `suspicious_regions` boxes).

### 2. Hugging Face `transformers` pipeline (`trust_remote_code=True`)

```bash
pip install raiw-source-classify transformers torch
```

```python
from transformers import pipeline

detector = pipeline("image-classification", model="wiltodelta/raiw-source-classify", trust_remote_code=True)
print(detector("image.jpg"))
# [{'label': 'ai', 'score': 0.9942}, {'label': 'human', 'score': 0.0058}]
```

The custom `RaiwSourceClassifyImageProcessor` passes native unresampled RGB pixels directly to the CPU ONNX + 512-d forensics runtime (no resizing distortion), and `model.classify_source("image.jpg")` returns the full 10-provider + Stage-2 version attribution object.

### 3. Docker HTTP microservice (any language: Go, Node, Rust, Java, n8n)

```bash
docker run -p 8000:8000 ghcr.io/wiltodelta/raiw-source-classify:latest
curl -X POST -F "file=@image.jpg" http://localhost:8000/classify
# add ?heatmap=true for 24x24 spatial patch_heatmap + suspicious_regions:
curl -X POST --data-binary @image.jpg "http://localhost:8000/classify?heatmap=true"
```

#### Try a local image in n8n

From the [standalone repository](https://github.com/wiltodelta/raiw-source-classify), run:

```bash
docker compose -f examples/compose.yaml up --build
```

After the initial downloads, open [the local form](http://127.0.0.1:5678/form/check-image).
Try [a generated image](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/943e790f76506bd02fb778a28393feb416cfb72a/data/fixtures/provenance/chatgpt-1.png)
for a score and heatmap, then [a tiny control](https://raw.githubusercontent.com/wiltodelta/remove-ai-watermarks/943e790f76506bd02fb778a28393feb416cfb72a/data/fixtures/synthetic/dola_hershey_simplex.png)
to see why some images get no score. The workflow runs locally without API keys.
Press Ctrl+C to stop.

### 4. Via `remove-ai-watermarks` or zero-setup `uv run`

```bash
pip install "remove-ai-watermarks[source-classify]"
```

```python
import remove_ai_watermarks as raiw

res = raiw.classify_source("image.jpg")
print(res.label, res.version_subfamily, res.synthetic_detected, round(res.synthetic_probability, 4))
```

Command line (installed CLI or zero-setup `uv run` with the bundled `infer.py` and open-detector `benchmark.py` from Hugging Face or GitHub):

```bash
remove-ai-watermarks classify-source image.jpg --json
uv run https://raw.githubusercontent.com/wiltodelta/raiw-source-classify/main/infer.py image.jpg --json
uv run https://raw.githubusercontent.com/wiltodelta/raiw-source-classify/main/infer.py --inspect-weights
uv run https://raw.githubusercontent.com/wiltodelta/raiw-source-classify/main/benchmark.py
uv run https://huggingface.co/wiltodelta/raiw-source-classify/resolve/main/benchmark.py --tier frontier
```

### 5. GitHub Action (CI) & FiftyOne Plugin

Scan repository images on free CPU GitHub Actions runners (no GPU or PyTorch):

```yaml
- uses: wiltodelta/raiw-source-classify@51eca03b6633fd79c71929eda538e25c2613d6bc
  with:
    paths: "assets/ docs/"
    fail-on-ai: "false"
```

Install as a [Voxel51 FiftyOne](https://github.com/voxel51/fiftyone-plugins) dataset-curation plugin:

```bash
fiftyone plugins download https://github.com/wiltodelta/raiw-source-classify
```

Before the first run, declare `raiw_version` as a FiftyOne string field so the first result can have an empty version. [Run the FiftyOne notebook](https://github.com/wiltodelta/raiw-source-classify/blob/main/examples/fiftyone.ipynb) to score ten illustrations and verify that two controls stay unscored. See the [plugin guide](https://github.com/wiltodelta/raiw-source-classify/blob/main/fiftyone_plugin/README.md) for setup and field definitions.

Run **RAIW: Classify AI image source (CPU)** with the default field prefix. In a Python session with the same FiftyOne `dataset`, select flagged images whose provider needs review:

```python
from fiftyone import ViewField as F

review = dataset.match((F("raiw_synthetic") == True) & (F("raiw_provider") == "unknown"))
```

The verified `multi-provider-source-v12.npz` bundle is published identically on [Hugging Face](https://huggingface.co/wiltodelta/raiw-source-classify) and [GitHub Releases](https://github.com/wiltodelta/raiw-source-classify/releases) (automatic SHA-256-verified fallback when Hugging Face is unreachable). Try it in your browser on the [Remove AI Watermarks Hugging Face Space](https://huggingface.co/spaces/wiltodelta/remove-ai-watermarks) or at [raiw.cc](https://raiw.cc). Set `RAIW_SOURCE_CLASSIFY_WEIGHTS` to `multi-provider-source-v12.npz` or its parent directory for air-gapped deployments.

## Model architecture

The Apache-2.0 bundle loads with `allow_pickle=False`. Its provider labels are `openai`, `google`, `bytedance`, `flux`, `stable_diffusion`, `meta`, `midjourney`, `ideogram`, `firefly`, `xai` and `unknown`. The same model is available at [wiltodelta/ai-image-detector](https://huggingface.co/wiltodelta/ai-image-detector).

- **Physics, sublattice, sensor, and codec branch (`512-d`, `extract_512d_v4_features`):**
  - `112-d` adaptive overlapping native-tile truncated SRM micro-residuals across flat and textured regions.
  - `128-d` phase-resolved modulo-8 / modulo-16 sublattice energy, cropped-grid secondary-phase detection, interior VAE modulation, and `8x8` block-DCT quantization comb statistics.
  - `144-d` Moisan periodic-plus-smooth (`p + s`) spectral decomposition, radial decay profile, and continuous scale-invariant period-comb scanner.
  - `96-d` patch-averaged cross-channel spectral phase coherence, Bayer/Quad-Bayer CFA periodicity, heteroscedastic shot-noise slope, and radial chromatic-aberration alignment.
  - `32-d` explicit codec, aspect-ratio, scale, and social-recompression regime vector (`x[480:512]`).
- **Dual-branch visual & spatial split-tail (`OwensLab/commfor-model-384` MIT `ViT-S/16 @ 384` selective weight-fp16 ONNX, `vit_onnx_bytes`, `68-d`):**
  - Permissive MIT `OwensLab/commfor-model-384` (`@ 6076002bf0d9`) frozen visual stem (`blocks[0..9]`) feeding Branch A (unadapted frozen `blocks[10..11]` preserving generalist `[orig_cf_cls, orig_cf_valid_patch_mean]` logits) and Branch B (adapted `blocks[10..11]` + 4-layer `RINE` intermediate gating + 4-teacher permissive logit distillation across `CommFor-MIT`, `DINOv2-Reg4-Large`, `SigLIP2-SO400M`, and `ConvNeXt-Large-CLIP` + `SubCenterArcFace-24d` with 24 open-set null prototypes + `24x24` `3x3` `SpatialPatchHead` with `2x2 + 3x3` multi-scale anomaly pooling), stored as a selective weight-fp16 -> fp32-compute ONNX graph inside the pickle-free `.npz` bundle and executed via `onnxruntime` on CPU, paired with coordinate-routed `1:1` unresampled `384x384` Pass-2 native tiles (`preprocess_vit_384_routed_2chw_v11`).
- **Stage 1 & 1.5 (`154` unit channels + `96` 2D gates + `236-d` 3-view open-set provider head + `180-d` global fusion + `76-d` bidirectional gray-zone head + `42-d` spatial-anomaly local edit head):**
  - Two-tower `512-d` ensemble in pure NumPy (`5` multi-seed Regime-FiLM `LayerNorm` + `SiLU` residual MLP trunks + `65` packed `HistGradientBoosting` specialist forests) feeding an `11`-channel regime-standardized acceptance detector, conditional attribution MLP, and a `236-d -> 112-d -> 12` 3-view open-set multimodal provider head (`10` providers vs `logsumexp(foreign_ai, real_non_ai)` with null-prototype margins) that recovers exact `label` on native and transcoded 10-provider images while keeping unseen generators as honest `unknown`.
  - Anchored `180-d -> 96-d -> 1` global synthetic fusion head (incorporating `57-d` Block-D camera sensor physics), a `76-d -> 48-d -> 1` bidirectional 2-view Pass-1/Pass-2 gray-zone rescue/veto head (`_SynDualHeadV11`), and a `42-d -> 40-d -> 1` `_LocalEditHeadV9` spatial-anomaly head combining the `68-d` dual-branch ViT output, Pass-2 tile contrast, bounded `11`-channel Stage-1.5 physics acceptance vector, the `26-d` codec-invariant born-digital graphics score, and the `32-d` regime block.
- **Stage 2 (`9` stacked blended + multimodal residual version heads, `666-d` + ArcFace/ViT residual):**
  - Vectorized `HistGradientBoosting` tree ensembles blended with standardized linear heads (`666-d`) and multimodal `_MMStage2HeadV8` residual version heads (`SubCenterArcFace` + ViT + regime) to predict the canonical model/export subfamily (`version_subfamily`).
- **Artifact:** `multi-provider-source-v12.npz` (`allow_pickle=False`, `61.34 MB`)
- **SHA-256:** `ea7cae972b4bd300653692a9a2ace5a88e6bd896a473c2424bf70cfdf2d53a77`

The artifact contains only learned parameters, weight-fp16 ONNX graph bytes, normalization constants, tree arrays, labels, and calibrated thresholds. It does not contain training images, paths, image hashes, embeddings, or a training catalog.

## Evaluation

### Open 578-image multi-regime benchmark (`benchmark.py`)

Interactive 20-model comparison matrix: [`wiltodelta/ai-image-detector-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard).

Evaluated end-to-end via `classify_source` on `200` non-AI false-positive traps (`50` camera photos, `50` UI screenshots, `50` science diagrams, `50` scanned documents), `125` untouched native AI exports (`25` each across FLUX.1-dev, GPT-Image-1, Gemini Nano Banana Pro, SDXL, Midjourney v6.1), and `253` square-resized/transcoded crowd-arena AI images (`Rapidata` and `bitmind` `1024x1024` JPEG/WebP/PNG):

- **Non-AI false-positive rate (`200` traps):** **`0.0%` (`0 / 200`)** across all four slices (`0%` camera photo, `0%` UI screenshot, `0%` science diagram, `0%` scanned document) and **`100.0%` precision**.
- **Overall AI detection (`378`):** **`84.9%` binary synthetic recall** (`321 / 378`) and **`41.0%` exact generator attribution** (`48.3%` when classified).
- **Native AI exports (`125`):** **`96.0%` binary synthetic recall** (`120 / 125`) and **`73.6%` exact generator attribution** (`92 / 125`; `76.7%` when classified).
- **Transcoded crowd-arena AI (`253`):** **`79.4%` binary synthetic recall** (`201 / 253`) and **`24.9%` exact generator attribution** (`63 / 253`, keeping honest `unknown` abstention when provider identity is unrecoverable).

### Internal locked test & external blind multi-variety verification

The operating point was selected strictly on parent-disjoint calibration partitions (`parent_sha256` grouped). Across sealed held-out benchmarks:

- **End-to-end RGB + ViT on `4,421` resolved `locked_test` parents (`2,074` supported AI + `2,347` real non-AI across 15 real varieties):** **`0.26%` real synthetic FPR** (`6 / 2,347` false positives; **`0.00%` real provider FPR**, `0 / 2,347`), **`97.16%` native synthetic recall** (**`93.54%` exact provider recall**; **`0.9996` ROC-AUC / `0.9995` PR-AUC**), and **`83.12%` synthetic recall** (**`56.56%` exact provider recall**) after forced `1024x1024` JPEG/WebP arena transcoding across all 10 provider families (`0.26%` transcoded real FPR, `6 / 2,347`, `0 / 2,347` transcoded real provider FPR, `0.9900` ROC-AUC).
- **Sealed 12-unseen-family open-world generator benchmark (`480` native + transcoded views across 12 unseen generator families):** **`82.92%` binary synthetic recall** with **`93.33%` honest `label="unknown"` abstention** (and `60.71%` recall / `96.43%` abstention on the `84`-view historical foreign-generator panel).
- **External `AI Detector Arena v0.1` (`2,038` images across 17 generators + 6 studio/real categories):** **`2.45%` real FPR** (`25 / 1,020`), **`93.24%` pixels-only F1** (**`93.78` combined score**; **`94.25` full combined score** with provenance/visible marks, **`0.9773` ROC-AUC**).
- **External blind `selective-v8` end-to-end RGB + ViT (`1,512` untouched real-variety parents):** **`0 / 965` (`0.00%` FPR)** across all camera photo (`0 / 25`), `diagram` (`0 / 305`), `document` (`0 / 308`), and `interface` (`0 / 327`) parents, `1 / 332` on `vector`, and **`1 / 215` on `game_art`** (**`2 / 1,512 = 0.13%` overall synthetic FPR**; **`0 / 1,512` provider FPR**; `1 / 2,267 = 0.04%` across all `2,267` `512-d` rows; `0 / 60` on real phone scanned documents).
- **External in-the-wild social/news benchmark (`WildAIGC-Bench V3`, `1,238` images):** **`1.41%` real FPR** (`9 / 638` real posts) with **`17.50%` pixels-only processed AI recall** (`18.17%` full processed recall, `19.17%` raw recall, **`0.7225` ROC-AUC**).
- **Full `10,585`-row `locked_test` `512-d` provider router:** `99.93%` `unknown` specificity (`3 / 4,538` false positives, `0.07%` FPR), `83.28%` exact provider recall (`92.45%` native, `92.95%` resized, `77.06%` social-recompressed), `99.94%` any-AI precision, and `95.93%` Stage-2 version accuracy given exact provider.

| Provider | Test count | Standalone ROC AUC | Router recall | Router precision | Stage-2 version accuracy |
|---|---:|---:|---:|---:|---:|
| `openai` | 1,478 | 0.9997 | 92.1% | 96.1% | 95.6% |
| `google` | 1,382 | 0.9996 | 86.4% | 97.5% | 97.0% |
| `bytedance` | 389 | 0.9863 | 72.0% | 98.9% | 96.8% |
| `flux` | 1,357 | 0.9993 | 80.8% | 95.2% | 95.0% |
| `stable_diffusion` | 955 | 0.9987 | 77.2% | 98.1% | 98.0% |
| `meta` | 94 | 0.9995 | 86.2% | 98.8% | - (`meta:imagine`) |
| `midjourney` | 123 | 1.0000 | 82.1% | 87.8% | 98.0% |
| `ideogram` | 118 | 0.9999 | 84.7% | 78.7% | 77.0% |
| `firefly` | 103 | 0.9948 | 61.2% | 91.3% | 100.0% |
| `xai` | 48 | 0.9990 | 45.8% | 91.7% | 77.3% |

## Intended use

Use the standalone `raiw_source_classify` package, the Docker HTTP microservice (`POST /classify`), or `remove-ai-watermarks[source-classify]` (`classify_source(path)` / `remove-ai-watermarks classify-source <IMAGE>`). `identify` in `remove-ai-watermarks` does not run this model. Set `RAIW_SOURCE_CLASSIFY_WEIGHTS` to the `.npz` file or its parent directory for offline deployments.

## Citation

```bibtex
@misc{kuznetsov2026raiwsourceclassify,
  author       = {Victor Kuznetsov},
  title        = {RAIW Multi-Provider Source-Pipeline and Synthetic-Image Classifier (v12)},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/wiltodelta/raiw-source-classify}},
  note         = {Open-set 10-provider CPU ONNX + 512-d pixel-forensics classifier, Apache-2.0}
}
```
