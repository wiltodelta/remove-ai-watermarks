#!/usr/bin/env python3
"""Score a FiftyOne image dataset with ``raiw-source-classify`` including spatial anomaly boxes.

Example::

    pip install "raiw-source-classify>=0.12.0" fiftyone
    python examples/fiftyone_tagger.py --dataset my-images --workers 4 --heatmap
"""

from __future__ import annotations

import argparse
import logging

import fiftyone as fo
from raiw_source_classify import SourceClassifier

log = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate a FiftyOne dataset with RAIW synthetic/source predictions.")
    parser.add_argument("--dataset", required=True, help="Existing FiftyOne dataset name.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU worker threads.")
    parser.add_argument("--batch-size", type=int, default=32, help="Samples per batch.")
    parser.add_argument("--heatmap", action="store_true", help="Attach suspicious_regions as FiftyOne Detections.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    clf = SourceClassifier.from_pretrained("wiltodelta/raiw-source-classify")
    dataset = fo.load_dataset(args.dataset)
    samples = list(dataset)

    flagged = 0
    for start in range(0, len(samples), args.batch_size):
        chunk = samples[start : start + args.batch_size]
        results = clf.classify_batch(
            [sample.filepath for sample in chunk],
            max_workers=args.workers,
            return_heatmap=args.heatmap,
        )
        for sample, res in zip(chunk, results, strict=True):
            sample["raiw_synthetic"] = bool(res.synthetic_detected)
            sample["raiw_probability"] = round(float(res.synthetic_probability), 4)
            sample["raiw_provider"] = res.label
            sample["raiw_version"] = res.version_subfamily
            if res.synthetic_detected:
                flagged += 1
            if args.heatmap and res.suspicious_regions:
                detections = [
                    fo.Detection(
                        label="synthetic_region",
                        bounding_box=[
                            reg["x0"],
                            reg["y0"],
                            max(0.0, reg["x1"] - reg["x0"]),
                            max(0.0, reg["y1"] - reg["y0"]),
                        ],
                        confidence=reg["score"],
                    )
                    for reg in res.suspicious_regions
                ]
                sample["raiw_regions"] = fo.Detections(detections=detections)
            sample.save()

    log.info("Annotated %d FiftyOne samples (%d synthetic).", len(samples), flagged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
