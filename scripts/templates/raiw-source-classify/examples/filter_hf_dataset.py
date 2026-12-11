#!/usr/bin/env python3
"""Filter or tag AI-generated images in a Hugging Face ``datasets`` split on CPU.

Example::

    pip install "raiw-source-classify>=0.12.0" datasets
    python examples/filter_hf_dataset.py --dataset visual-layer/imagenet-1k-vl-enriched --split validation --limit 200
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

from datasets import load_dataset
from raiw_source_classify import SourceClassifier

log = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter AI-generated images from a Hugging Face dataset split.")
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset repo ID.")
    parser.add_argument("--split", default="train", help="Dataset split (default: train).")
    parser.add_argument("--image-column", default="image", help="Column holding PIL images.")
    parser.add_argument("--limit", type=int, default=100, help="Maximum rows to inspect.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU worker threads.")
    parser.add_argument("--batch-size", type=int, default=32, help="Rows classified per batch.")
    parser.add_argument("--save-to-disk", default=None, help="Optional directory to save the filtered dataset.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    clf = SourceClassifier.from_pretrained("wiltodelta/raiw-source-classify")
    ds = load_dataset(args.dataset, split=args.split)
    if args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    def _score_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        results = clf.classify_batch(batch[args.image_column], max_workers=args.workers)
        return {
            "raiw_synthetic": [r.synthetic_detected for r in results],
            "raiw_probability": [round(float(r.synthetic_probability), 4) for r in results],
            "raiw_provider": [r.label for r in results],
            "raiw_version": [r.version_subfamily or "" for r in results],
        }

    scored = ds.map(_score_batch, batched=True, batch_size=args.batch_size)
    kept = scored.filter(lambda row: not row["raiw_synthetic"])
    flagged = len(scored) - len(kept)
    log.info("Inspected %d images: kept %d non-AI, flagged %d synthetic.", len(scored), len(kept), flagged)

    if args.save_to_disk:
        kept.save_to_disk(args.save_to_disk)
        log.info("Saved filtered dataset to %s", args.save_to_disk)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
