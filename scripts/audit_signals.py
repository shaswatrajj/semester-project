"""Audit extracted signal quality and fit train-only normalization statistics."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.phase4 import (
    audit_signal_archives,
    quality_summary,
    write_quality_csv,
)
from localphysformer.data.preprocessing import fit_rppg_normalizer
from localphysformer.data.window_dataset import load_split_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all extracted rPPG archives")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "splits.json")
    parser.add_argument("--signals-dir", type=Path, default=ROOT / "data" / "signals")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "signal_quality.csv")
    parser.add_argument(
        "--preprocessing-out",
        type=Path,
        default=ROOT / "data" / "preprocessing.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--train-val-only",
        action="store_true",
        help="Audit only train and validation archives; never inspect test signals.",
    )
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    train_ids = load_split_ids(args.splits, "train")
    val_ids = load_split_ids(args.splits, "val")
    if args.train_val_only:
        selected_ids = set(train_ids) | set(val_ids)
        manifest = [row for row in manifest if row["video_id"] in selected_ids]
    records = audit_signal_archives(manifest, args.signals_dir)
    write_quality_csv(records, args.out)
    summary = quality_summary(records)

    by_method = Counter(row["method"] for row in records if row["flagged"])
    by_label = Counter(row["is_fake"] for row in records if row["flagged"])
    print(f"Audited archives: {summary['archive_count']}")
    print(f"Flagged archives: {summary['flagged_count']}")
    print(f"Flagged by method: {dict(sorted(by_method.items()))}")
    print(f"Flagged by is_fake: {dict(sorted(by_label.items()))}")
    print(f"Duration min/median/max: {summary['duration_s_min_median_max']}")
    print(f"Effective FPS min/median/max: {summary['effective_fps_min_median_max']}")
    print(f"FPS counts: {summary['fps_counts']}")
    rng = random.Random(args.seed)
    for record in sorted(
        rng.sample(records, min(5, len(records))),
        key=lambda row: row["relative_path"],
    ):
        basic_stats = {
            region: {
                "mean": record[f"rppg_mean_{region}"],
                "std": record[f"rppg_std_{region}"],
            }
            for region in ("forehead", "left_cheek", "right_cheek")
        }
        print(
            "SANITY",
            record["relative_path"],
            "frames=",
            record["frame_count"],
            "fps=",
            record["fps"],
            "duration_s=",
            record["duration_s"],
            "shapes=",
            record["array_names_shapes"],
            "rppg_mean_std=",
            basic_stats,
        )

    parameters = fit_rppg_normalizer(
        train_ids,
        args.signals_dir,
        args.preprocessing_out,
    )
    print(f"Train-only fitted normalization saved: {args.preprocessing_out}")
    print("Fitted training IDs:", len(parameters["training_video_ids"]))
    print(f"Quality report saved: {args.out}")


if __name__ == "__main__":
    main()
