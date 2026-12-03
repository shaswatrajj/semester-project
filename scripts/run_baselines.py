"""Run validation-only metadata shortcut and classical POS baselines."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.window_dataset import load_split_ids
from localphysformer.models.metrics import binary_metrics
from localphysformer.models.training import current_commit_hash, set_seed


REGIONS = ("forehead", "left_cheek", "right_cheek")
METADATA_FEATURES = (
    "fps",
    "duration_s",
    "width",
    "height",
    "aspect_ratio",
    "n_frames",
    "face_ratio_forehead",
    "face_ratio_left_cheek",
    "face_ratio_right_cheek",
    "rgb_forehead_length",
    "rgb_left_cheek_length",
    "rgb_right_cheek_length",
    "rgb_nan_count_forehead",
    "rgb_nan_count_left_cheek",
    "rgb_nan_count_right_cheek",
    "rgb_inf_count_forehead",
    "rgb_inf_count_left_cheek",
    "rgb_inf_count_right_cheek",
)


def _read_csv_for_ids(path: Path, selected_ids: set[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if row["video_id"] in selected_ids
        ]


def _make_rows(
    ids: list[str],
    manifest: list[dict[str, str]],
    quality: list[dict[str, str]],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    manifest_by_id = {row["video_id"]: row for row in manifest}
    quality_by_id = {row["video_id"]: row for row in quality}
    feature_rows = []
    labels = []
    methods = []
    for video_id in ids:
        base = manifest_by_id[video_id]
        signal_quality = quality_by_id[video_id]
        features = []
        for name in METADATA_FEATURES:
            if name == "aspect_ratio":
                width = float(base["width"])
                height = float(base["height"])
                features.append(width / height if height > 0 else np.nan)
                continue
            value = signal_quality.get(name, "") if name in signal_quality else base.get(name, "")
            features.append(float(value) if value not in {"", "nan", "NaN"} else np.nan)
        feature_rows.append(features)
        labels.append(int(base["is_fake"]))
        methods.append(base["method"])
    return (
        np.asarray(feature_rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        methods,
        list(METADATA_FEATURES),
    )


def _spectral_features(
    signal: np.ndarray,
    fps: float,
    *,
    frequency_band: tuple[float, float],
    welch_window_seconds: float,
) -> tuple[float, float, float]:
    if signal.ndim != 1 or len(signal) < 8 or not np.isfinite(signal).all():
        return float("nan"), float("nan"), float("nan")
    frequencies, power = welch(
        signal,
        fs=fps,
        nperseg=min(len(signal), max(8, round(fps * welch_window_seconds))),
        detrend="constant",
    )
    band = (frequencies >= frequency_band[0]) & (frequencies <= frequency_band[1])
    band_power = power[band]
    band_frequencies = frequencies[band]
    if not len(band_power) or not np.isfinite(band_power).all():
        return float("nan"), float("nan"), float("nan")
    total = float(np.sum(band_power))
    if total <= 0:
        return float("nan"), float("nan"), float("nan")
    peak_index = int(np.argmax(band_power))
    distribution = band_power / total
    entropy = (
        float(-np.sum(distribution * np.log(distribution + 1e-12)) / np.log(len(distribution)))
        if len(distribution) > 1
        else 0.0
    )
    return float(band_frequencies[peak_index]), float(band_power[peak_index] / total), entropy


def _classical_rows(
    ids: list[str],
    manifest: list[dict[str, str]],
    signals_dir: Path,
    *,
    frequency_band: tuple[float, float],
    welch_window_seconds: float,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    manifest_by_id = {row["video_id"]: row for row in manifest}
    feature_rows = []
    labels = []
    methods = []
    feature_names = [
        f"{region}_{feature}"
        for region in REGIONS
        for feature in ("dominant_hz", "peak_to_total_power", "spectral_entropy")
    ] + ["cross_region_frequency_std_hz"]
    for video_id in ids:
        row = manifest_by_id[video_id]
        with np.load(signals_dir / f"{video_id}.npz", allow_pickle=False) as archive:
            fps_value = np.asarray(archive["fps"])
            if fps_value.ndim != 0:
                raise ValueError(f"Invalid fps metadata for {video_id}")
            fps = float(fps_value.item())
            region_features = [
                _spectral_features(
                    np.asarray(archive[f"rppg_{region}"], dtype=np.float64),
                    fps,
                    frequency_band=frequency_band,
                    welch_window_seconds=welch_window_seconds,
                )
                for region in REGIONS
            ]
        dominant = [features[0] for features in region_features]
        consistency = float(np.std(dominant)) if all(np.isfinite(dominant)) else np.nan
        feature_rows.append([value for features in region_features for value in features] + [consistency])
        labels.append(int(row["is_fake"]))
        methods.append(row["method"])
    return (
        np.asarray(feature_rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        methods,
        feature_names,
    )


def _score(
    model: Any,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(val_x)[:, 1]
    return binary_metrics(val_y.tolist(), probabilities.tolist()), probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--signals-dir", type=Path, default=None)
    parser.add_argument("--signal-quality", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "phase5.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="phase5-baselines")
    args = parser.parse_args()
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("run-id may contain only letters, numbers, hyphens and underscores")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    baseline_config = config["baseline"]
    set_seed(args.seed)
    random.seed(args.seed)
    manifest_path = args.manifest or args.data_dir / "manifest.csv"
    splits_path = args.splits or args.data_dir / "splits.json"
    signals_dir = args.signals_dir or args.data_dir / "signals"
    quality_path = args.signal_quality or args.data_dir / "signal_quality.csv"
    train_ids = load_split_ids(splits_path, "train")
    val_ids = load_split_ids(splits_path, "val")
    selected_ids = set(train_ids) | set(val_ids)
    manifest = _read_csv_for_ids(manifest_path, selected_ids)
    quality = _read_csv_for_ids(quality_path, selected_ids)
    train_meta_x, train_y, _, metadata_names = _make_rows(train_ids, manifest, quality)
    val_meta_x, val_y, _, _ = _make_rows(val_ids, manifest, quality)
    train_class_x, train_class_y, _, classical_names = _classical_rows(
        train_ids,
        manifest,
        signals_dir,
        frequency_band=tuple(baseline_config["heart_rate_band_hz"]),
        welch_window_seconds=float(baseline_config["welch_window_seconds"]),
    )
    val_class_x, val_class_y, _, _ = _classical_rows(
        val_ids,
        manifest,
        signals_dir,
        frequency_band=tuple(baseline_config["heart_rate_band_hz"]),
        welch_window_seconds=float(baseline_config["welch_window_seconds"]),
    )
    if not np.array_equal(train_y, train_class_y) or not np.array_equal(val_y, val_class_y):
        raise RuntimeError("Metadata and classical feature labels are inconsistent")

    models = {
        "metadata_logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=args.seed),
        ),
        "metadata_random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=int(baseline_config["random_forest_estimators"]),
                max_depth=int(baseline_config["random_forest_max_depth"]),
                min_samples_leaf=int(baseline_config["random_forest_min_samples_leaf"]),
                class_weight="balanced",
                random_state=args.seed,
                n_jobs=1,
            ),
        ),
        "classical_logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=args.seed),
        ),
        "classical_linear_svm": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            CalibratedClassifierCV(
                estimator=SVC(
                    kernel="linear",
                    class_weight="balanced",
                    random_state=args.seed,
                ),
                method="sigmoid",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed),
            ),
        ),
        "classical_rbf_svm": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            CalibratedClassifierCV(
                estimator=SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=args.seed,
                ),
                method="sigmoid",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed),
            ),
        ),
    }
    source_model = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=args.seed,
        ),
    )
    train_source_rows = {row["video_id"]: row for row in manifest}
    source_model.fit(
        [[train_source_rows[video_id]["source_dataset"]] for video_id in train_ids],
        train_y,
    )
    source_probabilities = source_model.predict_proba(
        [[train_source_rows[video_id]["source_dataset"]] for video_id in val_ids]
    )[:, 1]
    data_by_model = {
        "metadata_logistic_regression": (
            train_meta_x, train_y, val_meta_x, val_y, metadata_names
        ),
        "metadata_random_forest": (
            train_meta_x, train_y, val_meta_x, val_y, metadata_names
        ),
        "classical_logistic_regression": (
            train_class_x, train_y, val_class_x, val_y, classical_names
        ),
        "classical_linear_svm": (
            train_class_x, train_y, val_class_x, val_y, classical_names
        ),
        "classical_rbf_svm": (
            train_class_x, train_y, val_class_x, val_y, classical_names
        ),
    }
    results: dict[str, Any] = {}
    feature_drivers: dict[str, list[dict[str, float | str]]] = {}
    shortcut_auc_scores = []
    shortcut_balanced_accuracy_scores = []
    for name, model in models.items():
        train_x, model_train_y, val_x, model_val_y, feature_names = data_by_model[name]
        scores, probabilities = _score(model, train_x, model_train_y, val_x, model_val_y)
        results[name] = scores
        if name.startswith("metadata_"):
            shortcut_auc_scores.append(scores["auc"])
            shortcut_balanced_accuracy_scores.append(scores["balanced_accuracy"])
            importance = permutation_importance(
                model,
                val_x,
                model_val_y,
                scoring="roc_auc",
                n_repeats=10,
                random_state=args.seed,
                n_jobs=1,
            )
            feature_drivers[name] = [
                {"feature": feature_names[index], "importance": float(importance.importances_mean[index])}
                for index in np.argsort(importance.importances_mean)[::-1][:5]
            ]
    risk_threshold = float(baseline_config["metadata_shortcut_auc_threshold"])
    balanced_accuracy_threshold = float(
        baseline_config["metadata_shortcut_balanced_accuracy_threshold"]
    )
    high_risk = (
        max(shortcut_auc_scores) >= risk_threshold
        or max(shortcut_balanced_accuracy_scores) >= balanced_accuracy_threshold
    )
    report = {
        "seed": args.seed,
        "config": config,
        "git_commit_hash": current_commit_hash(),
        "evaluated_splits": ["train", "val"],
        "counts": {"train_videos": len(train_ids), "val_videos": len(val_ids)},
        "metadata_features": list(metadata_names),
        "metadata_features_excluded": [
            "rppg_* values and statistics",
            "flat_rppg_*",
            "rppg_nan_count_*",
            "rppg_inf_count_*",
            "flagged and flag_reasons (may encode rPPG quality)",
            "labels, methods, paths and identifiers",
        ],
        "metadata_shortcut_risk": {
            "verdict": "risk flagged" if high_risk else "not flagged by configured threshold",
            "threshold_auc": risk_threshold,
            "threshold_balanced_accuracy": balanced_accuracy_threshold,
            "feature_drivers_by_model": feature_drivers,
        },
        "validation_results": results,
        "source_only_validation": binary_metrics(
            val_y.tolist(),
            source_probabilities.tolist(),
        ),
        "classical_feature_names": classical_names,
        "note": "Validation-only baseline results; test split was not loaded.",
    }
    out_dir = ROOT / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baselines.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Saved: {out_dir / 'baselines.json'}")


if __name__ == "__main__":
    main()
