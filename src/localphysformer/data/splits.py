"""Deterministic, method-stratified dataset splits."""

from __future__ import annotations

import random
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
        candidate = current[split].copy()
        candidate.update(Counter(str(row["method"]) for row in group_rows))
        class_cost = sum(
            ((candidate[label] - targets[split][label]) / max(targets[split][label], 1.0))
            ** 2
            for label in totals
        )
        size_target = len(rows) * ratios[split]
        size_after = sum(current[split].values()) + len(group_rows)
        size_cost = ((size_after - size_target) / max(size_target, 1.0)) ** 2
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
