"""Training-only fitted preprocessing for extracted rPPG arrays."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from localphysformer import ROI_NAMES


def fit_rppg_normalizer(
    train_video_ids: list[str],
    signals_dir: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Fit per-region mean/std from training IDs only and persist the parameters."""
    if not train_video_ids or len(train_video_ids) != len(set(train_video_ids)):
        raise ValueError("train_video_ids must be non-empty and unique")
    signal_root = Path(signals_dir)
    region_values: dict[str, list[np.ndarray]] = {region: [] for region in ROI_NAMES}
    for video_id in train_video_ids:
        archive_path = signal_root / f"{video_id}.npz"
        if not archive_path.is_file():
            raise FileNotFoundError(f"Missing training signal archive: {archive_path}")
        with np.load(archive_path, allow_pickle=False) as archive:
            for region in ROI_NAMES:
                key = f"rppg_{region}"
                if key not in archive:
                    raise ValueError(f"{archive_path} is missing {key}")
                signal = np.asarray(archive[key], dtype=np.float64)
                finite = signal[np.isfinite(signal)]
                if finite.size:
                    region_values[region].append(finite)
    parameters: dict[str, Any] = {
        "method": "per-region global z-score",
        "fitted_on": "train",
        "training_video_ids": list(train_video_ids),
        "regions": {},
    }
    for region, batches in region_values.items():
        if not batches:
            raise ValueError(f"No finite training samples available for {region}")
        values = np.concatenate(batches)
        mean = float(np.mean(values))
        std = float(np.std(values))
        if not math.isfinite(mean) or not math.isfinite(std):
            raise ValueError(f"Non-finite training statistics for {region}")
        parameters["regions"][region] = {
            "mean": mean,
            "std": std if std > 0 else 1.0,
            "finite_sample_count": int(values.size),
            "constant_training_data": std == 0,
        }

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(parameters, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return parameters


def apply_rppg_normalizer(
    signals: dict[str, np.ndarray], parameters: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Apply saved per-region train statistics without fitting on the input."""
    normalized = {}
    region_parameters = parameters.get("regions", {})
    for region in ROI_NAMES:
        if region not in signals or region not in region_parameters:
            raise ValueError(f"Missing signal or fitted parameters for {region}")
        mean = float(region_parameters[region]["mean"])
        std = float(region_parameters[region]["std"])
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid fitted normalization parameters for {region}")
        normalized[region] = (np.asarray(signals[region], dtype=np.float64) - mean) / std
    return normalized
