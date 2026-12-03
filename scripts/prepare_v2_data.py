"""Create v2 manifest and failure-filtered splits after signal extraction."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.phase4 import (
    candidate_group_overlap,
    enrich_manifest,
    write_enriched_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "reencoded" / "manifest.csv",
    )
    parser.add_argument(
        "--source-splits",
        type=Path,
        default=ROOT / "data" / "splits.json",
    )
    parser.add_argument(
        "--extraction-report",
        type=Path,
        default=ROOT / "data" / "signals_v2" / "extraction_report.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "signals_v2",
    )
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    with args.extraction_report.open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        extraction_rows = list(csv.DictReader(stream))
    manifest_ids = {row["video_id"] for row in manifest_rows}
    outcomes = {row["video_id"]: row for row in extraction_rows}
    if len(outcomes) != len(extraction_rows) or set(outcomes) != manifest_ids:
        raise ValueError("v2 extraction report must contain each manifest ID exactly once")

    enriched = enrich_manifest(manifest_rows, extraction_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_enriched_manifest(enriched, args.output_dir / "manifest.csv")
    successful_ids = {
        video_id
        for video_id, row in outcomes.items()
        if row["status"] in {"success", "reused"}
    }
    split_document = json.loads(args.source_splits.read_text(encoding="utf-8"))
    original_splits = split_document.get("splits")
    if not isinstance(original_splits, dict):
        raise ValueError("Source splits file has no splits object")
    split_summary = {}
    rows_by_id = {row["video_id"]: row for row in enriched}
    split_by_id = {
        video_id: split_name
        for split_name, ids in original_splits.items()
        for video_id in ids
    }
    v2_counts = {}
    v2_class_counts = {}
    for split_name, ids in original_splits.items():
        if not isinstance(ids, list):
            raise ValueError(f"Split {split_name} is not an ID list")
        unknown = set(ids) - manifest_ids
        if unknown:
            raise ValueError(
                f"Split {split_name} references IDs absent from v2 manifest: "
                f"{sorted(unknown)[:3]}"
            )
        retained = [video_id for video_id in ids if video_id in successful_ids]
        original_splits[split_name] = retained
        retained_rows = [rows_by_id[video_id] for video_id in retained]
        by_method = Counter(row["method"] for row in retained_rows)
        by_source = Counter(row["source_dataset"] for row in retained_rows)
        by_label = Counter(str(row["is_fake"]) for row in retained_rows)
        v2_class_counts[split_name] = dict(sorted(by_method.items()))
        v2_counts[split_name] = {
            "is_fake": dict(sorted(by_label.items())),
            "method": dict(sorted(by_method.items())),
            "source_dataset": dict(sorted(by_source.items())),
            "total": len(retained),
        }
        split_summary[split_name] = {
            "retained": len(retained),
            "excluded": len(ids) - len(retained),
        }
    split_document["splits"] = original_splits
    split_document["counts"] = v2_counts
    split_document["class_counts"] = v2_class_counts
    group_overlap = candidate_group_overlap(enriched, original_splits)
    split_document["current_video_level_cross_split_component_count"] = (
        group_overlap["cross_split_component_count"]
    )
    split_document["current_video_level_cross_split_group_count"] = (
        group_overlap["cross_split_group_count"]
    )
    split_document["current_video_level_cross_split_groups_by_scheme"] = (
        group_overlap["by_scheme"]
    )
    split_document["methods_below_3_in_val_or_test"] = sorted(
        method
        for method in {row["method"] for row in enriched if row["is_fake"] == "1"}
        if v2_counts["val"]["method"].get(method, 0) < 3
        or v2_counts["test"]["method"].get(method, 0) < 3
    )
    split_document["excluded_failed_v2"] = [
        {
            "video_id": row["video_id"],
            "method": row["method"],
            "relative_path": row["relative_path"],
            "split": split_by_id[row["video_id"]],
            "error": row["error"],
        }
        for row in extraction_rows
        if row["status"] not in {"success", "reused"}
    ]
    (args.output_dir / "splits.json").write_text(
        json.dumps(split_document, indent=2) + "\n",
        encoding="utf-8",
    )

    failures_by_method: dict[str, Counter[str]] = {}
    failures = []
    for row in extraction_rows:
        if row["status"] in {"success", "reused"}:
            continue
        failures_by_method.setdefault(row["method"], Counter())[row["status"]] += 1
        failures.append(
            {
                "video_id": row["video_id"],
                "method": row["method"],
                "relative_path": row["relative_path"],
                "error": row["error"],
            }
        )
    summary = {
        "source_video_count": len(manifest_rows),
        "v2_success_count": len(successful_ids),
        "v2_failure_count": len(failures),
        "v2_failures_by_method": {
            method: dict(counts) for method, counts in sorted(failures_by_method.items())
        },
        "split_retained_and_excluded_counts": split_summary,
        "failed_videos": failures,
        "test_split_used_for_model_evaluation": False,
    }
    (args.output_dir / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
