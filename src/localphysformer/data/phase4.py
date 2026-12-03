"""Phase 4 manifest enrichment and signal quality audit helpers."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from localphysformer import ROI_NAMES

PHASE4_FIELDS = (
    "source_dataset",
    "inferred_group",
    "extraction_ok",
    "extraction_error",
)
_REAL_ID_PATTERN = re.compile(r"^(id\d+)(?:[_\-.]|$)", re.IGNORECASE)
_FAKE_INDEX_PATTERN = re.compile(r"^(\d{3})(?:[_\-.])", re.IGNORECASE)
_FAKE_SOURCE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(fa\d+)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
FLAT_VARIANCE_THRESHOLD = 1e-12
LOW_FACE_RATIO_THRESHOLD = 0.8


def infer_filename_groups(relative_path: str, is_fake: str | int) -> tuple[str, str]:
    """Return source folder and explicitly INFERRED filename group candidates."""
    path = Path(relative_path)
    parts = path.parts
    if len(parts) < 2:
        return "", ""
    source_dataset = parts[1] if len(parts) > 2 else parts[0]
    stem = path.stem
    tokens: list[str] = []
    if str(is_fake) == "0" and parts[0].casefold() == "real":
        match = _REAL_ID_PATTERN.search(stem)
        if match:
            tokens.append(f"INFERRED:real:{match.group(1).casefold()}")
    elif (
        str(is_fake) == "1"
        and parts[0].casefold() == "fake"
        and source_dataset.endswith("_FS")
    ):
        index_match = _FAKE_INDEX_PATTERN.search(stem)
        if index_match:
            tokens.append(f"INFERRED:fake-index:{index_match.group(1)}")
        source_match = _FAKE_SOURCE_PATTERN.search(stem)
        if source_match:
            tokens.append(f"INFERRED:fake-source:{source_match.group(1).casefold()}")
    return source_dataset, ";".join(tokens)


def enrich_manifest(
    manifest_rows: list[dict[str, Any]],
    report_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add source grouping, inferred filename candidates, and extraction outcome."""
    outcomes = {str(row["video_id"]): row for row in report_rows}
    enriched = []
    for original in manifest_rows:
        row = dict(original)
        video_id = str(row["video_id"])
        outcome = outcomes.get(video_id)
        source_dataset, inferred_group = infer_filename_groups(
            str(row["relative_path"]), str(row["is_fake"])
        )
        row["source_dataset"] = source_dataset
        row["inferred_group"] = inferred_group
        row["extraction_ok"] = bool(
            outcome and outcome.get("status") in {"success", "reused"}
        )
        row["extraction_error"] = (
            outcome.get("error", "") if outcome else "No extraction report entry"
        )
        enriched.append(row)
    return sorted(
        enriched,
        key=lambda row: (str(row["relative_path"]).casefold(), str(row["relative_path"])),
    )


def write_enriched_manifest(
    rows: list[dict[str, Any]], output_path: str | Path
) -> None:
    if not rows:
        raise ValueError("Cannot write an empty manifest")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    for field in PHASE4_FIELDS:
        if field not in fields:
            fields.append(field)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        str(row.get(key, "")).lower()
                        if key in {"readable", "extraction_ok"}
                        else row.get(key, "")
                    )
                    for key in fields
                }
            )


def candidate_group_overlap(
    rows: list[dict[str, Any]], splits: dict[str, list[str]]
) -> dict[str, Any]:
    split_by_video = {
        video_id: split_name
        for split_name, video_ids in splits.items()
        for video_id in video_ids
    }
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_labels: dict[str, set[str]] = defaultdict(set)
    group_methods: dict[str, set[str]] = defaultdict(set)
    parent: dict[str, str] = {}

    def find(token: str) -> str:
        parent.setdefault(token, token)
        if parent[token] != token:
            parent[token] = find(parent[token])
        return parent[token]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    tokens_by_video: dict[str, list[str]] = {}
    for row in rows:
        video_id = str(row["video_id"])
        split_name = split_by_video.get(video_id)
        if split_name is None:
            continue
        tokens_by_video[video_id] = []
        for token in str(row.get("inferred_group", "")).split(";"):
            token = token.strip()
            if token:
                tokens_by_video[video_id].append(token)
                find(token)
                group_splits[token].add(split_name)
                group_labels[token].add(str(row.get("is_fake", "")))
                group_methods[token].add(str(row.get("method", "")))
        tokens = tokens_by_video[video_id]
        if tokens:
            for token in tokens[1:]:
                union(tokens[0], token)
    overlaps = {
        token: sorted(names)
        for token, names in group_splits.items()
        if len(names) > 1
    }
    by_scheme: dict[str, dict[str, int]] = {}
    for scheme in ("real", "fake-index", "fake-source"):
        tokens = [token for token in group_splits if f":{scheme}:" in token]
        by_scheme[scheme] = {
            "groups": len(tokens),
            "cross_split_groups": sum(token in overlaps for token in tokens),
            "multi_label_groups": sum(len(group_labels[token]) > 1 for token in tokens),
            "multi_method_groups": sum(len(group_methods[token]) > 1 for token in tokens),
        }
    component_splits: dict[str, set[str]] = defaultdict(set)
    for video_id, tokens in tokens_by_video.items():
        if tokens:
            component_splits[find(tokens[0])].add(split_by_video[video_id])
    return {
        "cross_split_group_count": len(overlaps),
        "cross_split_component_count": sum(
            len(names) > 1 for names in component_splits.values()
        ),
        "cross_split_groups": overlaps,
        "by_scheme": by_scheme,
    }


def signal_quality_record(
    archive_path: str | Path,
    *,
    video_id: str,
    relative_path: str,
    method: str,
    source_dataset: str,
    label: str,
) -> dict[str, Any]:
    """Inspect one signal archive and return a row suitable for a quality CSV."""
    path = Path(archive_path)
    reasons: list[str] = []
    arrays: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
        regions = [str(value) for value in arrays.get("regions", np.array([])).tolist()]
        fps_array = arrays.get("fps", np.array(np.nan))
        fps = float(fps_array.item()) if fps_array.ndim == 0 else math.nan
        lengths = {
            int(arrays[f"rppg_{region}"].shape[0])
            for region in ROI_NAMES
            if f"rppg_{region}" in arrays and arrays[f"rppg_{region}"].ndim == 1
        }
        frame_count = next(iter(lengths)) if len(lengths) == 1 else 0
        if len(lengths) > 1:
            reasons.append("region_length_mismatch")
        duration_s = frame_count / fps if frame_count and math.isfinite(fps) and fps > 0 else ""
        effective_fps = frame_count / duration_s if duration_s else ""
        shapes = {
            name: list(array.shape) for name, array in sorted(arrays.items())
        }

        record: dict[str, Any] = {
            "video_id": video_id,
            "relative_path": relative_path,
            "is_fake": label,
            "method": method,
            "source_dataset": source_dataset,
            "signal_path": path.as_posix(),
            "array_names_shapes": json.dumps(shapes, sort_keys=True, separators=(",", ":")),
            "frame_count": frame_count,
            "duration_s": duration_s,
            "fps": fps,
            "effective_fps": effective_fps,
        }
        for region in ROI_NAMES:
            rgb = arrays.get(f"rgb_{region}", np.array([]))
            pulse = arrays.get(f"rppg_{region}", np.array([]))
            face_ratio = (
                float(np.isfinite(rgb).all(axis=1).mean())
                if rgb.ndim == 2 and rgb.shape[1] == 3 and rgb.shape[0]
                else 0.0
            )
            rgb_nan = int(np.isnan(rgb).sum()) if np.issubdtype(rgb.dtype, np.number) else 0
            rgb_inf = int(np.isinf(rgb).sum()) if np.issubdtype(rgb.dtype, np.number) else 0
            pulse_nan = (
                int(np.isnan(pulse).sum())
                if np.issubdtype(pulse.dtype, np.number)
                else 0
            )
            pulse_inf = (
                int(np.isinf(pulse).sum())
                if np.issubdtype(pulse.dtype, np.number)
                else 0
            )
            finite_pulse = pulse[np.isfinite(pulse)] if pulse.ndim == 1 else np.array([])
            variance = float(np.var(finite_pulse)) if finite_pulse.size else math.nan
            flat = not math.isfinite(variance) or variance <= FLAT_VARIANCE_THRESHOLD
            record[f"rgb_{region}_length"] = int(rgb.shape[0]) if rgb.ndim else 0
            record[f"rppg_{region}_length"] = int(pulse.shape[0]) if pulse.ndim else 0
            record[f"face_ratio_{region}"] = face_ratio
            record[f"rgb_nan_count_{region}"] = rgb_nan
            record[f"rgb_inf_count_{region}"] = rgb_inf
            record[f"rppg_nan_count_{region}"] = pulse_nan
            record[f"rppg_inf_count_{region}"] = pulse_inf
            record[f"rppg_variance_{region}"] = variance
            record[f"rppg_mean_{region}"] = (
                float(np.mean(finite_pulse)) if finite_pulse.size else math.nan
            )
            record[f"rppg_std_{region}"] = (
                float(np.std(finite_pulse)) if finite_pulse.size else math.nan
            )
            record[f"flat_rppg_{region}"] = flat
            if face_ratio < LOW_FACE_RATIO_THRESHOLD:
                reasons.append(f"{region}:face_ratio_below_0.8")
            if pulse_nan or pulse_inf:
                reasons.append(f"{region}:nonfinite_rppg")
            if flat:
                reasons.append(f"{region}:flat_or_empty_rppg")
        record["flagged"] = bool(reasons)
        record["flag_reasons"] = ";".join(reasons)
    return record


def audit_signal_archives(
    rows: list[dict[str, Any]], signals_dir: str | Path
) -> list[dict[str, Any]]:
    signal_root = Path(signals_dir)
    records = []
    for row in sorted(rows, key=lambda item: str(item["relative_path"])):
        extraction_ok = row.get("extraction_ok", False)
        if str(extraction_ok).strip().casefold() not in {"true", "1", "yes"}:
            continue
        archive_path = signal_root / f"{row['video_id']}.npz"
        if not archive_path.is_file():
            raise FileNotFoundError(f"Missing signal archive for {row['relative_path']}: {archive_path}")
        records.append(
            signal_quality_record(
                archive_path,
                video_id=str(row["video_id"]),
                relative_path=str(row["relative_path"]),
                method=str(row["method"]),
                source_dataset=str(row.get("source_dataset", "")),
                label=str(row["is_fake"]),
            )
        )
    return records


def write_quality_csv(records: list[dict[str, Any]], output_path: str | Path) -> None:
    if not records:
        raise ValueError("No signal archives were available for quality audit")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    key: str(value).lower() if isinstance(value, bool) else value
                    for key, value in row.items()
                }
            )


def quality_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    flagged_by_method = Counter(row["method"] for row in records if row["flagged"])
    all_durations = [float(row["duration_s"]) for row in records if row["duration_s"]]
    all_fps = [float(row["effective_fps"]) for row in records if row["effective_fps"]]
    return {
        "archive_count": len(records),
        "flagged_count": sum(bool(row["flagged"]) for row in records),
        "flagged_by_method": dict(sorted(flagged_by_method.items())),
        "duration_s_min_median_max": (
            {
                "min": min(all_durations),
                "median": median(all_durations),
                "max": max(all_durations),
            }
            if all_durations
            else {}
        ),
        "effective_fps_min_median_max": (
            {
                "min": min(all_fps),
                "median": median(all_fps),
                "max": max(all_fps),
            }
            if all_fps
            else {}
        ),
        "fps_counts": dict(sorted(Counter(f"{value:g}" for value in all_fps).items())),
    }
