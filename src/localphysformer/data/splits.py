"""Deterministic, method-stratified dataset splits."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _allocate_counts(count: int, ratios: dict[str, float]) -> dict[str, int]:
    exact = {name: count * ratio for name, ratio in ratios.items()}
    allocated = {name: int(value) for name, value in exact.items()}
    remainder = count - sum(allocated.values())
    order = sorted(
        ratios,
        key=lambda name: (-(exact[name] - allocated[name]), list(ratios).index(name)),
    )
    for name in order[:remainder]:
        allocated[name] += 1
    if count >= len(ratios):
        for name in ratios:
            if allocated[name] == 0:
                donor = max(allocated, key=allocated.get)
                allocated[donor] -= 1
                allocated[name] = 1
    return allocated


def _video_level_split(
    rows: list[dict[str, Any]],
    ratios: dict[str, float],
    rng: random.Random,
) -> dict[str, list[str]]:
    by_method: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(str(row["video_id"]))
    output = {name: [] for name in ratios}
    for method in sorted(by_method):
        ids = sorted(by_method[method])
        rng.shuffle(ids)
        counts = _allocate_counts(len(ids), ratios)
        start = 0
        for split_name in ratios:
            end = start + counts[split_name]
            output[split_name].extend(ids[start:end])
            start = end
    return {name: sorted(ids) for name, ids in output.items()}


def _group_level_split(
    rows: list[dict[str, Any]],
    ratios: dict[str, float],
    rng: random.Random,
) -> dict[str, list[str]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        group = str(row.get("subject_id", "")).strip() or f"video:{row['video_id']}"
        groups[group].append(row)

    totals = Counter(str(row["method"]) for row in rows)
    targets = {
        split: {method: count * ratio for method, count in totals.items()}
        for split, ratio in ratios.items()
    }
    current = {split: Counter() for split in ratios}
    assigned = {split: [] for split in ratios}
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: -len(item[1]))

    def cost(split: str, group_rows: list[dict[str, Any]]) -> float:
        before = current[split]
        candidate = before.copy()
        group_counts = Counter(str(row["method"]) for row in group_rows)
        candidate.update(group_counts)
        class_cost = sum(
            (
                ((candidate[label] - targets[split][label]) / max(targets[split][label], 1.0))
                ** 2
                - ((before[label] - targets[split][label]) / max(targets[split][label], 1.0))
                ** 2
            )
            for label in totals
        )
        size_target = len(rows) * ratios[split]
        size_before = sum(before.values())
        size_after = size_before + len(group_rows)
        size_cost = (
            ((size_after - size_target) / max(size_target, 1.0)) ** 2
            - ((size_before - size_target) / max(size_target, 1.0)) ** 2
        )
        return class_cost + size_cost

    for group, group_rows in group_items:
        chosen = min(ratios, key=lambda split: (cost(split, group_rows), list(ratios).index(split)))
        current[chosen].update(Counter(str(row["method"]) for row in group_rows))
        assigned[chosen].extend(str(row["video_id"]) for row in group_rows)

    return {name: sorted(ids) for name, ids in assigned.items()}


def create_splits(
    rows: list[dict[str, Any]],
    seed: int = 42,
    ratios: dict[str, float] | None = None,
) -> tuple[dict[str, list[str]], bool]:
    """Split rows by method; use subject groups when any subject IDs are known.

    Returns the split ID lists and whether group-level splitting was used.
    """
    split_ratios = dict(ratios or SPLIT_RATIOS)
    if set(split_ratios) != {"train", "val", "test"}:
        raise ValueError("Split ratios must define train, val, and test")
    if any(value <= 0 for value in split_ratios.values()) or abs(
        sum(split_ratios.values()) - 1.0
    ) > 1e-9:
        raise ValueError("Split ratios must be positive and sum to 1")
    ids = [str(row.get("video_id", "")) for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Rows must have non-empty, unique video_id values")
    if any(not str(row.get("method", "")).strip() for row in rows):
        raise ValueError("Every row must have a method label")

    use_groups = any(str(row.get("subject_id", "")).strip() for row in rows)
    rng = random.Random(seed)
    if use_groups:
        splits = _group_level_split(rows, split_ratios, rng)
    else:
        splits = _video_level_split(rows, split_ratios, rng)
    return splits, use_groups


def split_method_counts(
    rows: list[dict[str, Any]], splits: dict[str, list[str]]
) -> dict[str, dict[str, int]]:
    method_by_id = {str(row["video_id"]): str(row["method"]) for row in rows}
    return {
        split: dict(sorted(Counter(method_by_id[video_id] for video_id in ids).items()))
        for split, ids in splits.items()
    }


def _inferred_group_tokens(value: str) -> list[str]:
    return [token.strip() for token in value.split(";") if token.strip()]


def create_inferred_group_splits(
    rows: list[dict[str, Any]],
    seed: int = 42,
    ratios: dict[str, float] | None = None,
) -> dict[str, list[str]]:
    """Group videos sharing filename-derived candidate IDs, then stratify by method.

    Rows without candidate groups remain individual video groups. Group values
    are explicitly inferred identifiers, not verified subject identities.
    """
    eligible = [
        row
        for row in rows
        if str(row.get("extraction_ok", "true")).strip().casefold()
        in {"true", "1", "yes"}
    ]
    if not eligible:
        raise ValueError("No extraction-successful rows are available for splitting")
    video_ids = [str(row.get("video_id", "")) for row in eligible]
    if not all(video_ids) or len(set(video_ids)) != len(video_ids):
        raise ValueError("Eligible rows must have non-empty unique video_id values")
    if any(not str(row.get("method", "")).strip() for row in eligible):
        raise ValueError("Every eligible row must have a method label")

    parents: dict[str, str] = {}

    def find(item: str) -> str:
        parents.setdefault(item, item)
        if parents[item] != item:
            parents[item] = find(parents[item])
        return parents[item]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    tokens_by_video: dict[str, list[str]] = {}
    token_owner: dict[str, str] = {}
    for row in eligible:
        video_id = str(row["video_id"])
        tokens = _inferred_group_tokens(str(row.get("inferred_group", "")))
        tokens_by_video[video_id] = tokens
        if tokens:
            for token in tokens[1:]:
                union(tokens[0], token)
        for token in tokens:
            find(token)
            if token in token_owner:
                union(token, token_owner[token])
            else:
                token_owner[token] = token

    prepared_rows = []
    for row in eligible:
        video_id = str(row["video_id"])
        tokens = tokens_by_video[video_id]
        group_key = find(tokens[0]) if tokens else f"video:{video_id}"
        prepared_rows.append({**row, "subject_id": group_key})

    split_ratios = dict(ratios or SPLIT_RATIOS)
    if set(split_ratios) != {"train", "val", "test"}:
        raise ValueError("Split ratios must define train, val, and test")
    if any(value <= 0 for value in split_ratios.values()) or abs(
        sum(split_ratios.values()) - 1.0
    ) > 1e-9:
        raise ValueError("Split ratios must be positive and sum to 1")
    return _group_level_split(
        prepared_rows,
        split_ratios,
        random.Random(seed),
    )


def validate_window_split_consistency(
    windows: list[dict[str, Any]], splits: dict[str, list[str]]
) -> None:
    """Raise if a video appears in multiple splits or a window is misassigned."""
    video_to_split: dict[str, str] = {}
    for split_name, video_ids in splits.items():
        for video_id in video_ids:
            if video_id in video_to_split:
                raise ValueError(f"Video {video_id} appears in multiple splits")
            video_to_split[video_id] = split_name
    for window in windows:
        video_id = str(window.get("video_id", ""))
        split_name = str(window.get("split", ""))
        if video_id not in video_to_split:
            raise ValueError(f"Window references unknown video_id: {video_id}")
        if split_name != video_to_split[video_id]:
            raise ValueError(
                f"Window for {video_id} assigned to {split_name}, "
                f"but its video belongs to {video_to_split[video_id]}"
            )


def leave_one_method_out_ids(
    train_ids: list[str],
    val_ids: list[str],
    manifest_rows: list[dict[str, Any]],
    held_out_method: str,
) -> tuple[list[str], list[str]]:
    """Exclude one fake method from train; evaluate it with all real val videos."""
    if not held_out_method.strip():
        raise ValueError("held_out_method must be non-empty")
    rows_by_id = {str(row["video_id"]): row for row in manifest_rows}
    required_ids = set(train_ids) | set(val_ids)
    missing = required_ids - rows_by_id.keys()
    if missing:
        raise ValueError(f"Manifest is missing split IDs: {sorted(missing)[:3]}")
    if not any(
        int(rows_by_id[video_id]["is_fake"]) == 1
        and rows_by_id[video_id]["method"] == held_out_method
        for video_id in train_ids
    ):
        raise ValueError(
            f"No training videos found for held-out method {held_out_method!r}"
        )
    train_selected = [
        video_id
        for video_id in train_ids
        if not (
            int(rows_by_id[video_id]["is_fake"]) == 1
            and rows_by_id[video_id]["method"] == held_out_method
        )
    ]
    val_selected = [
        video_id
        for video_id in val_ids
        if int(rows_by_id[video_id]["is_fake"]) == 0
        or (
            int(rows_by_id[video_id]["is_fake"]) == 1
            and rows_by_id[video_id]["method"] == held_out_method
        )
    ]
    if not any(int(rows_by_id[video_id]["is_fake"]) == 1 for video_id in val_selected):
        raise ValueError(f"No validation videos found for method {held_out_method!r}")
    if not any(int(rows_by_id[video_id]["is_fake"]) == 0 for video_id in val_selected):
        raise ValueError("Leave-one-method-out validation requires real videos")
    if not any(int(rows_by_id[video_id]["is_fake"]) == 1 for video_id in train_selected):
        raise ValueError("Leave-one-method-out training requires other fake methods")
    return train_selected, val_selected
