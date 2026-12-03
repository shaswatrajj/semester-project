"""Create deterministic train/validation/test splits from the manifest."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.splits import (
    SPLIT_RATIOS,
    create_splits,
    split_method_counts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create reproducible dataset splits")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "splits.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    splits, group_level = create_splits(rows, seed=args.seed)
    counts = split_method_counts(rows, splits)
    all_subject_ids_known = bool(rows) and all(
        str(row.get("subject_id", "")).strip() for row in rows
    )
    warning = (
        ""
        if all_subject_ids_known
        else "Subject/source IDs are absent for some or all videos; identity "
        "leakage cannot be excluded."
    )
    payload = {
        "seed": args.seed,
        "ratios": SPLIT_RATIOS,
        "grouping": "subject_id" if group_level else "video_id",
        "warning": warning,
        "class_counts": counts,
        "splits": splits,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if warning:
        print(f"WARNING: {warning}")
    for split, class_counts in counts.items():
        print(f"{split}: {len(splits[split])} videos; {class_counts}")
    print(f"Splits saved: {args.out}")


if __name__ == "__main__":
    main()
