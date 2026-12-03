"""Summarize dataset manifest counts, signal-relevant metadata, and quality."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def _number(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def summarize_manifest(manifest_path: str | Path) -> dict[str, Any]:
    with Path(manifest_path).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    real_count = sum(row.get("is_fake", "").strip() == "0" for row in rows)
    fake_count = sum(row.get("is_fake", "").strip() == "1" for row in rows)
    method_counts = Counter(row.get("method", "") for row in rows if row.get("method"))
    method_values = sorted(method_counts)
    method_imbalance = (
        max(method_counts.values()) / min(method_counts.values()) if method_counts else None
    )
    binary_imbalance = (
        max(real_count, fake_count) / min(real_count, fake_count)
        if min(real_count, fake_count)
        else None
    )

    durations = [
        value
        for row in rows
        if (value := _number(row.get("duration_s", ""))) is not None and value >= 0
    ]
    fps_counts = Counter(
        f"{value:g}"
        for row in rows
        if (value := _number(row.get("fps", ""))) is not None and value > 0
    )
    resolution_counts = Counter(
        f"{row['width']}x{row['height']}"
        for row in rows
        if row.get("width", "").isdigit()
        and row.get("height", "").isdigit()
        and int(row["width"]) > 0
        and int(row["height"]) > 0
    )
    widths = [
        int(row["width"])
        for row in rows
        if row.get("width", "").isdigit() and int(row["width"]) > 0
    ]
    heights = [
        int(row["height"])
        for row in rows
        if row.get("height", "").isdigit() and int(row["height"]) > 0
    ]

    unreadable = [
        {
            "relative_path": row.get("relative_path", ""),
            "error": row.get("error", ""),
        }
        for row in rows
        if row.get("readable", "").strip().casefold() not in {"true", "1", "yes"}
    ]

    hashes: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        file_hash = row.get("sha256", "").strip().lower()
        if file_hash:
            hashes[file_hash].append(row.get("relative_path", ""))
    duplicates = [
        {"sha256": file_hash, "relative_paths": sorted(paths)}
        for file_hash, paths in sorted(hashes.items())
        if len(paths) > 1
    ]

    known_subjects = {row.get("subject_id", "").strip() for row in rows}
    known_subjects.discard("")
    missing_subjects = sum(not row.get("subject_id", "").strip() for row in rows)
    warnings = []
    if not known_subjects:
        warnings.append(
            "No subject/source IDs were found; identity leakage cannot be excluded "
            "and video-level splits are used."
        )
    elif missing_subjects:
        warnings.append(
            f"{missing_subjects} video(s) have no subject/source ID; identity "
            "leakage cannot be excluded for those videos."
        )
    if method_imbalance is not None and method_imbalance > 1:
        warnings.append(
            "Method classes are imbalanced; report per-class results in later evaluation."
        )
    if unreadable:
        warnings.append(f"{len(unreadable)} video(s) are unreadable or corrupt.")
    short_count = sum(value < 5.0 for value in durations)
    if short_count:
        warnings.append(
            f"{short_count} video(s) with known duration are shorter than 5 seconds."
        )

    def distribution(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"min": None, "median": None, "max": None}
        return {
            "min": min(values),
            "median": median(values),
            "max": max(values),
        }

    return {
        "total_videos": len(rows),
        "real_count": real_count,
        "fake_count": fake_count,
        "method_counts": dict(sorted(method_counts.items())),
        "class_imbalance_ratio_max_over_min_method": method_imbalance,
        "binary_imbalance_ratio_max_over_min_real_fake": binary_imbalance,
        "duration_s": distribution(durations),
        "fps_distribution": distribution(
            [
                value
                for row in rows
                if (value := _number(row.get("fps", ""))) is not None and value > 0
            ]
        ),
        "resolution_distribution": {
            "width": distribution(widths),
            "height": distribution(heights),
        },
        "fps_counts": dict(sorted(fps_counts.items(), key=lambda item: float(item[0]))),
        "resolution_counts": dict(sorted(resolution_counts.items())),
        "shorter_than_5_seconds_count": short_count,
        "unreadable_files": unreadable,
        "duplicate_hashes": duplicates,
        "known_subject_id_count": len(known_subjects),
        "warnings": warnings,
    }


def write_statistics(stats: dict[str, Any], json_path: str | Path, markdown_path: str | Path) -> None:
    json_file = Path(json_path)
    markdown_file = Path(markdown_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    json_file.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Dataset statistics",
        "",
        f"- Total videos: {stats['total_videos']}",
        f"- Real: {stats['real_count']}",
        f"- Fake: {stats['fake_count']}",
        f"- Method-class imbalance (max/min): "
        f"{stats['class_imbalance_ratio_max_over_min_method']}",
        f"- Real/fake imbalance (max/min): "
        f"{stats['binary_imbalance_ratio_max_over_min_real_fake']}",
        f"- Videos shorter than 5 seconds: {stats['shorter_than_5_seconds_count']}",
        f"- Known subject/source IDs: {stats['known_subject_id_count']}",
        "",
        "## Method counts",
        "",
        "| Method | Videos |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {method} | {count} |"
        for method, count in stats["method_counts"].items()
    )
    lines.extend(
        [
            "",
            "## Signal metadata distributions",
            "",
            f"- Duration seconds (min/median/max): {stats['duration_s']}",
            f"- FPS (min/median/max): {stats['fps_distribution']}",
            f"- Resolution width (min/median/max): "
            f"{stats['resolution_distribution']['width']}",
            f"- Resolution height (min/median/max): "
            f"{stats['resolution_distribution']['height']}",
            "",
            "### Counts per FPS",
            "",
        ]
    )
    lines.extend(f"- {fps}: {count}" for fps, count in stats["fps_counts"].items())
    lines.extend(["", "### Counts per resolution", ""])
    lines.extend(
        f"- {resolution}: {count}"
        for resolution, count in stats["resolution_counts"].items()
    )
    lines.extend(["", "## Unreadable or corrupt files", ""])
    if stats["unreadable_files"]:
        lines.extend(
            f"- `{item['relative_path']}`: {item['error'] or 'no error detail'}"
            for item in stats["unreadable_files"]
        )
    else:
        lines.append("None.")
    lines.extend(["", "## Duplicate content hashes", ""])
    if stats["duplicate_hashes"]:
        for item in stats["duplicate_hashes"]:
            lines.append(f"- `{item['sha256']}`")
            lines.extend(f"  - `{path}`" for path in item["relative_paths"])
    else:
        lines.append("None.")
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in stats["warnings"])
    if not stats["warnings"]:
        lines.append("None.")
    markdown_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
