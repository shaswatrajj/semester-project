"""Window-to-video aggregation and binary classification metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)


def aggregate_video_probabilities(
    video_ids: list[str],
    labels: list[int],
    probabilities: list[float],
) -> tuple[list[str], list[int], list[float]]:
    if not (len(video_ids) == len(labels) == len(probabilities)):
        raise ValueError("Window IDs, labels and probabilities must have equal length")
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for video_id, label, probability in zip(video_ids, labels, probabilities):
        if not np.isfinite(probability):
            raise ValueError(f"Non-finite window probability for {video_id}")
        grouped[video_id].append((int(label), float(probability)))
    output_ids = sorted(grouped)
    output_labels = []
    output_probabilities = []
    for video_id in output_ids:
        entries = grouped[video_id]
        video_labels = {label for label, _ in entries}
        if len(video_labels) != 1:
            raise ValueError(f"Windows for {video_id} disagree on label")
        output_labels.append(next(iter(video_labels)))
        output_probabilities.append(float(np.mean([prob for _, prob in entries])))
    return output_ids, output_labels, output_probabilities


def binary_metrics(
    labels: list[int],
    probabilities: list[float],
) -> dict[str, float | None]:
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Metrics require equally sized, non-empty labels and scores")
    label_array = np.asarray(labels)
    predictions = (np.asarray(probabilities) >= 0.5).astype(np.int64)
    class_recalls = [
        float(np.mean(predictions[label_array == label] == label))
        for label in np.unique(label_array)
    ]
    values: dict[str, float | None] = {
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(np.mean(class_recalls)),
    }
    values["auc"] = (
        float(roc_auc_score(labels, probabilities))
        if len(set(labels)) == 2
        else None
    )
    return values


def evaluate_predictions(
    window_video_ids: list[str],
    window_labels: list[int],
    window_probabilities: list[float],
    methods_by_video: dict[str, str],
    *,
    metadata_balanced_video_ids: set[str] | None = None,
) -> dict[str, Any]:
    video_ids, video_labels, video_probabilities = aggregate_video_probabilities(
        window_video_ids,
        window_labels,
        window_probabilities,
    )
    method_report = {}
    label_by_video = dict(zip(video_ids, video_labels))
    video_predictions = {
        video_id: int(probability >= 0.5)
        for video_id, probability in zip(video_ids, video_probabilities)
    }
    for method in sorted({methods_by_video[video_id] for video_id in video_ids}):
        selected = [
            video_id
            for video_id in video_ids
            if methods_by_video[video_id] == method
        ]
        method_report[method] = {
            "count": len(selected),
            "accuracy": float(
                np.mean(
                    [
                        video_predictions[video_id]
                        == label_by_video[video_id]
                        for video_id in selected
                    ]
                )
            ),
            "label": "descriptive, small n",
        }
    result = {
        "window": binary_metrics(window_labels, window_probabilities),
        "video": binary_metrics(video_labels, video_probabilities),
        "per_method_video": method_report,
        "video_ids": video_ids,
        "video_labels": video_labels,
        "video_probabilities": video_probabilities,
    }
    if metadata_balanced_video_ids is not None:
        unknown_balanced_ids = metadata_balanced_video_ids - set(video_ids)
        if unknown_balanced_ids:
            raise ValueError(
                "Metadata-balanced IDs are missing video predictions: "
                f"{sorted(unknown_balanced_ids)[:3]}"
            )
        selected = [
            index
            for index, video_id in enumerate(video_ids)
            if video_id in metadata_balanced_video_ids
        ]
        balanced_ids = [video_ids[index] for index in selected]
        balanced_labels = [video_labels[index] for index in selected]
        balanced_probabilities = [video_probabilities[index] for index in selected]
        result["metadata_balanced_video"] = {
            "count": len(balanced_ids),
            "metrics": (
                binary_metrics(balanced_labels, balanced_probabilities)
                if balanced_labels
                else None
            ),
            "video_ids": balanced_ids,
        }
    return result
