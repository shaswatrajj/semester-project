"""Enrich manifest and create extraction-successful, inferred-group splits."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.phase4 import (
    candidate_group_overlap,
    enrich_manifest,
    write_enriched_manifest,
)
from localphysformer.data.splits import (
    SPLIT_RATIOS,
    create_inferred_group_splits,
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _counts(rows: list[dict[str, Any]], splits: dict[str, list[str]]) -> dict[str, Any]:
    by_id = {str(row["video_id"]): row for row in rows}
    result = {}
    for split_name, video_ids in splits.items():
        selected = [by_id[video_id] for video_id in video_ids]
        result[split_name] = {
            "total": len(selected),
            "is_fake": dict(sorted(Counter(row["is_fake"] for row in selected).items())),
            "method": dict(sorted(Counter(row["method"] for row in selected).items())),
            "source_dataset": dict(
                sorted(Counter(row["source_dataset"] for row in selected).items())
            ),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run filename-group leakage analysis and regenerate Phase 4 splits"
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument(
        "--extraction-report",
        type=Path,
        default=ROOT / "data" / "extraction_report.csv",
    )
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "splits.json")
    parser.add_argument(
        "--backup-splits",
        type=Path,
        default=ROOT / "data" / "splits_v1_video_level.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.backup_splits.exists():
        shutil.copy2(args.splits, args.backup_splits)
    old_splits = json.loads(args.backup_splits.read_text(encoding="utf-8"))
    manifest = _read_csv(args.manifest)
    report = _read_csv(args.extraction_report)
    enriched = enrich_manifest(manifest, report)

    original_overlap = candidate_group_overlap(enriched, old_splits["splits"])
    successful = [row for row in enriched if row["extraction_ok"]]
    new_splits = create_inferred_group_splits(successful, seed=args.seed)
    if any(not new_splits[name] for name in ("train", "val", "test")):
        raise RuntimeError("Grouped split assigned no videos to one or more partitions")
    new_ids = {video_id for values in new_splits.values() for video_id in values}
    failed_ids = {row["video_id"] for row in enriched if not row["extraction_ok"]}
    if new_ids & failed_ids:
        raise RuntimeError("Failed extraction rows were included in the new splits")
    if new_ids != {row["video_id"] for row in successful}:
        raise RuntimeError("New splits do not cover all extraction-successful videos")

    # The archive backup records the original split exactly; the active split
    # also keeps a copy of its prior split lists for an auditable transition.
    payload = {
        "seed": args.seed,
        "ratios": SPLIT_RATIOS,
        "grouping": "connected_components_of_inferred_filename_tokens",
        "group_ids_are_verified_subjects": False,
        "identity_warning": (
            "Filename tokens are inferred only. The real idNN and fake numeric/faNN "
            "naming schemes do not provide a verified mapping between real and fake "
            "identities; cross real/fake identity leakage cannot be excluded."
        ),
        "current_video_level_cross_split_group_count": original_overlap[
            "cross_split_group_count"
        ],
        "current_video_level_cross_split_component_count": original_overlap[
            "cross_split_component_count"
        ],
        "current_video_level_cross_split_groups_by_scheme": original_overlap["by_scheme"],
        "prior_split_backup": args.backup_splits.name,
        "excluded_failed": [
            {
                "video_id": row["video_id"],
                "relative_path": row["relative_path"],
                "method": row["method"],
                "source_dataset": row["source_dataset"],
                "error": row["extraction_error"],
            }
            for row in enriched
            if not row["extraction_ok"]
        ],
        "class_counts": {
            split: dict(sorted(Counter(
                next(row["method"] for row in successful if row["video_id"] == video_id)
                for video_id in ids
            ).items()))
            for split, ids in new_splits.items()
        },
        "counts": _counts(successful, new_splits),
        "splits": new_splits,
    }
    test_method_counts = payload["counts"]["test"]["method"]
    val_method_counts = payload["counts"]["val"]["method"]
    payload["methods_below_3_in_val_or_test"] = sorted(
        method
        for method in {row["method"] for row in successful}
        if val_method_counts.get(method, 0) < 3 or test_method_counts.get(method, 0) < 3
    )

    write_enriched_manifest(enriched, args.manifest)
    args.splits.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "Current video-level inferred-token groups spanning splits: "
        f"{original_overlap['cross_split_group_count']}"
    )
    print(
        "Current video-level connected inferred-group components spanning splits: "
        f"{original_overlap['cross_split_component_count']}"
    )
    print("Cross-split candidate groups by scheme:", original_overlap["by_scheme"])
    print(
        "Filename schemes do not establish a verified real/fake identity mapping; "
        "remaining cross-label identity leakage cannot be excluded."
    )
    print(f"Extraction-successful rows in new splits: {len(successful)}")
    print(f"Failed rows retained in manifest and excluded: {len(failed_ids)}")
    for split_name, counts in payload["counts"].items():
        print(f"{split_name}: {counts}")
    if payload["methods_below_3_in_val_or_test"]:
        print(
            "WARNING methods with fewer than 3 videos in val or test:",
            payload["methods_below_3_in_val_or_test"],
        )
    print(f"Manifest updated: {args.manifest}")
    print(f"Video-level backup: {args.backup_splits}")
    print(f"Grouped split saved: {args.splits}")


if __name__ == "__main__":
    main()
