---
license: apache-2.0
task_categories:
  - image-classification
tags:
  - ai-detector
  - ai-image-detector
  - ai-image-detection
  - ai-generated-image-detection
  - false-positives
  - benchmark
  - image-forensics
  - synthetic-image-detection
  - open-set-classification
pretty_name: AI Image Detector False-Positives & Attribution Benchmark (578-image manifest)
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/slices.jsonl
---

# AI Image Detector False-Positives & Attribution Benchmark (578 Images)

Reproducible **578-image** open-weights benchmark manifest measuring **non-AI false-positive traps** (real camera photos, UI screenshots, science diagrams, and scanned documents) alongside **native AI exports** and **transcoded crowd-arena AI images**.

- **Interactive 20-detector leaderboard:** [`wiltodelta/ai-image-detector-leaderboard`](https://huggingface.co/spaces/wiltodelta/ai-image-detector-leaderboard)
- **Reference Apache-2.0 CPU model (`0.0%` FPR on all 200 traps):** [`wiltodelta/raiw-source-classify`](https://huggingface.co/wiltodelta/raiw-source-classify) / [`wiltodelta/ai-image-detector`](https://huggingface.co/wiltodelta/ai-image-detector)
- **Standalone benchmark runner:** [`benchmark.py`](https://huggingface.co/wiltodelta/raiw-source-classify/resolve/main/benchmark.py)
- **Author & project page:** [Victor Kuznetsov](https://wiltodelta.com/) · [`wiltodelta.com/projects/raiw-source-classify`](https://wiltodelta.com/projects/raiw-source-classify/) · [`raiw.cc`](https://raiw.cc)

## Why this benchmark exists

Most AI image detection benchmarks only test camera photographs against synthetic images. In real dataset-filtering, moderation, and forensic pipelines, false positives mostly come from born-digital graphics, UI screenshots, scientific diagrams, and scanned documents. On this 578-image suite, **17 of 20 popular open Hugging Face detectors** fire false positives on the 200 real non-AI traps (up to 99% FPR).

## Dataset structure (`data/slices.jsonl`)

To respect upstream image licenses without redistributing third-party binaries, this repository publishes the exact **pinned upstream Hub dataset manifest** (`dataset_id`, immutable commit `revision`, file/Parquet path, slice category, regime, and sample cap). Every sample is streamed deterministically over HTTP byte-ranges and SHA-256 deduplicated by `benchmark.py`:

| Group | Slice count | Images | Purpose |
|---|---:|---:|---|
| Real non-AI traps (`camera_photo`, `ui_screenshot`, `science_diagram`, `scanned_document`) | 4 | 200 | False-positive stress test (50 per slice) |
| Untouched native AI exports (`flux`, `openai`, `stable_diffusion`, `midjourney`, `google`) | 5 | 125 | Native synthetic recall + exact provider attribution (25 per family) |
| Transcoded crowd-arena AI (`Rapidata`, `bitmind/nano-banana`, `Seedream-3`) | 3 | 253 | Resized/recompressed synthetic recall + provider attribution |

## Reproduce locally in one command

```bash
uv run https://huggingface.co/wiltodelta/raiw-source-classify/resolve/main/benchmark.py --json-out benchmark_results.json
```

## Scope boundary

This benchmark evaluates **pixel-level synthetic detection and generator attribution** (`watermark_truth="unknown"`), not cryptographic provenance (`C2PA`) or invisible watermark decoding (`SynthID`).
