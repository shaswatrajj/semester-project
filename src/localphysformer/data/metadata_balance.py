"""Train-defined matching strata for metadata-balanced validation."""

from __future__ import annotations

from collections import Counter
from typing import Any


def metadata_stratum(
    row: dict[str, Any],
    *,
    fps_bucket_size: float = 1.0,
    height_bucket_size: int = 64,
) -> tuple[int, int]:
    if fps_bucket_size <= 0 or height_bucket_size <= 0:
        raise ValueError("Metadata bucket sizes must be positive")
    fps = float(row["fps"])
    height = int(row["height"])
    if fps <= 0 or height <= 0:
        raise ValueError("FPS and height must be positive")
    return (
        int(round(fps / fps_bucket_size)),
        int(height // height_bucket_size),
    )


def matched_metadata_ids(
    train_rows: list[dict[str, Any]],
    evaluation_rows: list[dict[str, Any]],
    *,
    evaluation_split: str,
    fps_bucket_size: float = 1.0,
    height_bucket_size: int = 64,
) -> dict[str, Any]:
    """Keep evaluation videos only in strata containing both train classes."""
    if evaluation_split not in {"train", "val"}:
        raise ValueError("Metadata-balanced matching is restricted to train/val")

    train_counts: dict[tuple[int, int], Counter[int]] = {}
    for row in train_rows:
        label = int(row["is_fake"])
        if label not in {0, 1}:
            raise ValueError(f"Invalid binary label: {label}")
        key = metadata_stratum(
            row,
            fps_bucket_size=fps_bucket_size,
            height_bucket_size=height_bucket_size,
        )
        train_counts.setdefault(key, Counter())[label] += 1
    matched_strata = {
        key
        for key, counts in train_counts.items()
        if counts[0] and counts[1]
    }
    selected = []
    evaluation_counts: dict[tuple[int, int], Counter[int]] = {}
    seen: set[str] = set()
    for row in evaluation_rows:
        video_id = str(row["video_id"])
        if not video_id or video_id in seen:
            raise ValueError("Evaluation rows must have unique non-empty video IDs")
        seen.add(video_id)
        label = int(row["is_fake"])
        if label not in {0, 1}:
            raise ValueError(f"Invalid binary label: {label}")
        key = metadata_stratum(
            row,
            fps_bucket_size=fps_bucket_size,
            height_bucket_size=height_bucket_size,
        )
        if key in matched_strata:
            selected.append(video_id)
            evaluation_counts.setdefault(key, Counter())[label] += 1
    return {
        "video_ids": selected,
        "matched_strata": [
            {
                "fps_bucket": key[0],
                "height_bucket": key[1],
                "train_counts": {
                    "real": train_counts[key][0],
                    "fake": train_counts[key][1],
                },
                "evaluation_counts": {
                    "real": evaluation_counts.get(key, Counter())[0],
                    "fake": evaluation_counts.get(key, Counter())[1],
                },
            }
            for key in sorted(matched_strata)
        ],
    }
