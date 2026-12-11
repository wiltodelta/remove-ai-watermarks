"""Standalone CLI entry point for ``raiw-source-classify``."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from raiw_source_classify import SourceClassifier, resolve_weights_path

if TYPE_CHECKING:
    from collections.abc import Sequence

log = logging.getLogger(__name__)

SUPPORTED_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".heic", ".heif", ".avif"}
)


def _expand_targets(targets: Sequence[Path], *, recursive: bool = False) -> list[Path]:
    expanded: list[Path] = []
    for target in targets:
        if target.is_dir():
            iterator = target.rglob("*") if recursive else target.iterdir()
            expanded.extend(
                sorted(path for path in iterator if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES)
            )
        else:
            expanded.append(target)
    return expanded


def _write_report(out_path: Path, rows: Sequence[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix == ".csv":
        fieldnames = [
            "path",
            "label",
            "version_subfamily",
            "synthetic_detected",
            "synthetic_probability",
            "confidence",
            "reason",
            "watermark_truth",
        ]
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in fieldnames})
        return
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _inspect_weights(weights_path: Path | None = None) -> dict[str, Any]:
    import numpy as np

    resolved = resolve_weights_path(weights_path)
    with resolved.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    with np.load(resolved, allow_pickle=False) as data:
        schema = str(np.asarray(data["schema"]).item())
        feature_dim = int(np.asarray(data["feature_dim"], dtype=np.int64).squeeze())
        cls_key = "provider_classes" if "provider_classes" in data else "all_ai_classes"
        providers = [str(item) for item in np.asarray(data[cls_key]).tolist()]
        array_count = len(data.files)
    return {
        "artifact_file": resolved.name,
        "resolved_path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256,
        "pickle_free": True,
        "schema": schema,
        "feature_dim": feature_dim,
        "array_count": array_count,
        "providers": providers,
        "abstain_label": "unknown",
        "watermark_truth": "unknown",
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run single-image, batch-directory, or weight-inspection CLI."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "scan":
        raw_argv = raw_argv[1:]
    parser = argparse.ArgumentParser(
        prog="raiw-source-classify",
        description="CPU-only 10-provider AI image source-pipeline and synthetic-image classifier.",
    )
    parser.add_argument("targets", nargs="*", type=Path, help="Image file(s) or directory(ies) to classify.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional local .npz file or directory override (defaults to Hub or RAIW_SOURCE_CLASSIFY_WEIGHTS).",
    )
    parser.add_argument("--inspect-weights", action="store_true", help="Inspect the pickle-free .npz artifact.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("-r", "--recursive", action="store_true", help="Recursively scan subdirectories.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker threads for batch scanning.")
    parser.add_argument("--out", type=Path, default=None, help="Write batch report to .jsonl or .csv.")
    parser.add_argument(
        "--heatmap",
        action="store_true",
        help="Include 24x24 patch_heatmap and normalized suspicious_regions in JSON/JSONL output.",
    )
    parser.add_argument(
        "--only-synthetic",
        action="store_true",
        help="Emit only images where synthetic_detected is True.",
    )
    args = parser.parse_args(raw_argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    if not args.inspect_weights and not args.targets:
        parser.print_usage(sys.stderr)
        log.error("Provide one or more image/directory targets, or pass --inspect-weights.")
        return 2

    missing = [str(p) for p in args.targets if not p.exists()]
    if missing:
        log.error("Target path does not exist: %s", ", ".join(missing))
        return 2

    if args.inspect_weights and not args.targets:
        summary = _inspect_weights(args.weights)
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0

    image_paths = _expand_targets(args.targets, recursive=args.recursive)
    classifier = SourceClassifier(weights_path=args.weights)
    results = classifier.classify_batch(image_paths, max_workers=args.workers, return_heatmap=args.heatmap)
    rows = [{"path": str(image_path), **res.to_dict()} for image_path, res in zip(image_paths, results, strict=True)]
    if args.only_synthetic:
        rows = [row for row in rows if row.get("synthetic_detected")]

    if args.out is not None:
        _write_report(args.out, rows)
        if not args.json:
            syn_count = sum(1 for row in rows if row.get("synthetic_detected"))
            sys.stdout.write(
                f"Scanned {len(image_paths)} images -> wrote {len(rows)} rows ({syn_count} synthetic) to {args.out}\n"
            )
            return 0

    if args.json:
        out: Any = rows[0] if len(rows) == 1 and args.targets[0].is_file() and not args.only_synthetic else rows
        sys.stdout.write(json.dumps(out, indent=2) + "\n")
        return 0

    for row in rows:
        sub = row.get("version_subfamily") or "-"
        conf = float(row.get("confidence", 0.0))
        syn_flag = "yes" if row.get("synthetic_detected") else "no"
        syn_prob = float(row.get("synthetic_probability", 0.0))
        sys.stdout.write(
            f"{row['path']}\tlabel={row['label']}\tversion={sub}\t"
            f"synthetic={syn_flag}({syn_prob:.4f})\t"
            f"confidence={conf:.4f}\treason={row['reason']}\twatermark_truth={row['watermark_truth']}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
