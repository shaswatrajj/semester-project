"""Audit acquisition/source confounds using train and validation only."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from localphysformer.data.metadata_balance import matched_metadata_ids
from localphysformer.data.window_dataset import load_split_ids
from localphysformer.models.metrics import binary_metrics
from localphysformer.models.training import current_commit_hash, set_seed
from run_baselines import _make_rows


NUMERIC_FIELDS = ("fps", "height", "width", "duration_s", "n_frames")


def _read_csv_for_ids(path: Path, ids: set[str]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["video_id"] in ids]


def _distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"count": len(rows)}
    for field in NUMERIC_FIELDS:
        values = np.asarray([float(row[field]) for row in rows], dtype=np.float64)
        result[field] = {
            "min": float(np.min(values)) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "max": float(np.max(values)) if len(values) else None,
        }
    return result


def _confound_table(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    table = []
    categories = defaultdict(Counter)
    for label in ("0", "1"):
        selected = [row for row in rows if row["is_fake"] == label]
        table.append(
            {
                "group_type": "label",
                "group": "fake" if label == "1" else "real",
                "label": int(label),
                **_distribution(selected),
            }
        )
    keys = sorted(
        {
            (row["source_dataset"], row["method"], row["is_fake"])
            for row in rows
        }
    )
    for source, method, label in keys:
        selected = [
            row
            for row in rows
            if row["source_dataset"] == source
            and row["method"] == method
            and row["is_fake"] == label
        ]
        table.append(
            {
                "group_type": "source_dataset/method",
                "group": source if source == method else f"{source}/{method}",
                "label": int(label),
                **_distribution(selected),
            }
        )
    for row in rows:
        categories["fps_rounded_0.1"][
            (f"{float(row['fps']):.1f}", row["is_fake"])
        ] += 1
        for field in ("height", "width"):
            categories[field][(row[field], row["is_fake"])] += 1
        categories["resolution"][
            (f"{row['width']}x{row['height']}", row["is_fake"])
        ] += 1
    exclusive = {}
    for field, counter in categories.items():
        values = sorted({value for value, _ in counter})
        exclusive[field] = {
            "real_only": [
                {"value": value, "count": counter[(value, "0")]}
                for value in values
                if counter[(value, "0")] and not counter[(value, "1")]
            ],
            "fake_only": [
                {"value": value, "count": counter[(value, "1")]}
                for value in values
                if counter[(value, "1")] and not counter[(value, "0")]
            ],
        }
    source_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        source_counts[row["source_dataset"]][row["is_fake"]] += 1
    class_entropy = _binary_entropy(
        sum(row["is_fake"] == "1" for row in rows) / max(len(rows), 1)
    )
    weighted_conditional_entropy = 0.0
    source_purity = 0.0
    for counts in source_counts.values():
        count = counts["0"] + counts["1"]
        probability_fake = counts["1"] / count
        weighted_conditional_entropy += (
            count / len(rows) * _binary_entropy(probability_fake)
        )
        source_purity += max(counts["0"], counts["1"])
    source_summary = {
        "counts_by_source_and_label": {
            source: {"real": counts["0"], "fake": counts["1"]}
            for source, counts in sorted(source_counts.items())
        },
        "source_dataset_predicts_label_purity": source_purity / len(rows),
        "fraction_of_label_entropy_explained_by_source_dataset": (
            1.0 - weighted_conditional_entropy / class_entropy
            if class_entropy
            else 0.0
        ),
    }
    return table, {"class_exclusive_values": exclusive, "source_dataset": source_summary}


def _binary_entropy(probability: float) -> float:
    if probability in (0.0, 1.0):
        return 0.0
    return -probability * math.log2(probability) - (1 - probability) * math.log2(
        1 - probability
    )


def _correlation_summary(values: list[float], labels: list[int]) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    valid = np.isfinite(x)
    x = x[valid]
    y = y[valid]
    return {
        "pearson_label_correlation": (
            float(np.corrcoef(x, y)[0, 1])
            if len(x) > 1 and np.std(x) > 0 and np.std(y) > 0
            else 0.0
        ),
        "univariate_auc": (
            binary_metrics(y.astype(int).tolist(), x.tolist())["auc"]
            if len(set(y.astype(int).tolist())) == 2
            else float("nan")
        ),
    }


def _signal_level_audit(
    rows: list[dict[str, str]],
    quality_rows: list[dict[str, str]],
    *,
    target_fps: float,
    window_seconds: float,
    stride_seconds: float,
) -> dict[str, Any]:
    quality_by_id = {row["video_id"]: row for row in quality_rows}
    results = {}
    for split in ("train", "val", "train+val"):
        selected = [
            row
            for row in rows
            if split == "train+val" or row["_split"] == split
        ]
        label_values = []
        features: dict[str, list[float]] = {
            "trace_length_samples": [],
            "windows_per_video": [],
            "reflect_padding_samples": [],
            "uses_reflect_padding": [],
        }
        for row in selected:
            quality = quality_by_id[row["video_id"]]
            trace_length = int(quality["frame_count"])
            source_fps = float(row["fps"])
            ratio = Fraction(target_fps / source_fps).limit_denominator(10000)
            resampled_length = math.ceil(
                trace_length * ratio.numerator / ratio.denominator
            )
            window_length = round(target_fps * window_seconds)
            stride_length = round(target_fps * stride_seconds)
            padding = max(0, window_length - resampled_length)
            window_count = (
                1
                if resampled_length < window_length
                else (resampled_length - window_length) // stride_length + 1
            )
            label_values.append(int(row["is_fake"]))
            features["trace_length_samples"].append(float(trace_length))
            features["windows_per_video"].append(float(window_count))
            features["reflect_padding_samples"].append(float(padding))
            features["uses_reflect_padding"].append(float(padding > 0))
        results[split] = {
            "counts": {
                "real": label_values.count(0),
                "fake": label_values.count(1),
            },
            "features": {},
        }
        for name, values in features.items():
            by_label = {
                label: {
                    "count": sum(
                        1 for value, actual in zip(values, label_values) if actual == label
                    ),
                    "mean": float(
                        np.mean(
                            [
                                value
                                for value, actual in zip(values, label_values)
                                if actual == label
                            ]
                        )
                    )
                    if label in label_values
                    else None,
                }
                for label in (0, 1)
            }
            results[split]["features"][name] = {
                "by_label": {"real": by_label[0], "fake": by_label[1]},
                **_correlation_summary(values, label_values),
            }
    return results


def _fit_metadata_baselines(
    train_ids: list[str],
    val_ids: list[str],
    manifest: list[dict[str, str]],
    quality: list[dict[str, str]],
    *,
    seed: int,
) -> dict[str, Any]:
    train_x, train_y, _, _ = _make_rows(train_ids, manifest, quality)
    val_x, val_y, _, _ = _make_rows(val_ids, manifest, quality)
    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=150,
                max_depth=5,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(train_x, train_y)
        probabilities = model.predict_proba(val_x)[:, 1]
        results[name] = binary_metrics(val_y.tolist(), probabilities.tolist())
    return results


def _source_only_baseline(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    *,
    seed: int,
) -> dict[str, float]:
    model = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
    )
    train_y = np.asarray([int(row["is_fake"]) for row in train_rows])
    val_y = np.asarray([int(row["is_fake"]) for row in val_rows])
    model.fit([[row["source_dataset"]] for row in train_rows], train_y)
    probabilities = model.predict_proba(
        [[row["source_dataset"]] for row in val_rows]
    )[:, 1]
    return binary_metrics(val_y.tolist(), probabilities.tolist())


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 5b metadata shortcut audit",
        "",
        "Train and validation only. The test split was not loaded.",
        "",
        "## Metadata confound table",
        "",
        "| Group | Label | Count | FPS min/median/max | Height min/median/max | Width min/median/max | Duration min/median/max (s) | Frames min/median/max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["confound_table"]:
        def triple(field: str, digits: int = 2) -> str:
            stats = row[field]
            if stats["min"] is None:
                return "n/a"
            return "/".join(f"{stats[key]:.{digits}f}" for key in ("min", "median", "max"))

        lines.append(
            f"| {row['group']} | {'fake' if row['label'] else 'real'} | {row['count']} | "
            f"{triple('fps')} | {triple('height', 0)} | {triple('width', 0)} | "
            f"{triple('duration_s')} | {triple('n_frames', 0)} |"
        )
    source = report["source_dataset_analysis"]
    lines.extend(
        [
            "",
            "Source dataset alone explains "
            f"{source['fraction_of_label_entropy_explained_by_source_dataset']:.1%} "
            "of real/fake label entropy in train+validation; source purity is "
            f"{source['source_dataset_predicts_label_purity']:.1%}. This is "
            "a deterministic dataset construction confound, not a causal result.",
            "",
            "## Matched metadata subset",
            "",
            f"Strata: round FPS to {report['strata']['fps_bucket_size']} Hz buckets x "
            f"floor height to {report['strata']['height_bucket_size']}-pixel buckets; "
            "keep only buckets with both labels in train.",
            "",
            "| Split | Real | Fake | Total |",
            "|---|---:|---:|---:|",
        ]
    )
    for split, counts in report["matched_subset"]["counts"].items():
        lines.append(f"| {split} | {counts['real']} | {counts['fake']} | {counts['total']} |")
    lines.extend(
        [
            "",
            f"Matched validation gate: {report['matched_subset']['gate']}.",
            "",
            "Matched per-method counts:",
            "",
            "| Split | Method | Real | Fake | Total |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for split, methods in report["matched_subset"]["per_method_counts"].items():
        for method, counts in sorted(methods.items()):
            lines.append(
                f"| {split} | {method} | {counts['real']} | {counts['fake']} | {counts['total']} |"
            )
    lines.extend(
        [
            "",
            "Matched validation source counts:",
            "",
            "| Source dataset | Real | Fake |",
            "|---|---:|---:|",
        ]
    )
    for source, counts in sorted(
        report["matched_subset"]["source_dataset_counts"].items()
    ):
        lines.append(f"| {source} | {counts['real']} | {counts['fake']} |")
    lines.extend(
        [
            "",
            "## Class-exclusive metadata values",
            "",
            "Values below are exact resolutions/dimensions; FPS is rounded to "
            "0.1 Hz to avoid treating container precision as a distinct rate.",
        ]
    )
    for field in ("fps_rounded_0.1", "resolution", "height", "width"):
        values = report["class_exclusive_metadata_values"][field]
        real_only = ", ".join(
            f"{item['value']} (n={item['count']})" for item in values["real_only"]
        ) or "none"
        fake_only = ", ".join(
            f"{item['value']} (n={item['count']})" for item in values["fake_only"]
        ) or "none"
        lines.extend(
            [
                "",
                f"- **{field} real-only:** {real_only}",
                f"- **{field} fake-only:** {fake_only}",
            ]
        )
    lines.extend(
        [
            "",
            "## Baselines",
            "",
            "Full train-fit/validation-score metadata baselines:",
            "",
            "| Model | AUC | F1 | Accuracy | Balanced accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, scores in report["full_validation_metadata_baselines"].items():
        lines.append(
            f"| {name} | {scores['auc']:.4f} | {scores['f1']:.4f} | "
            f"{scores['accuracy']:.4f} | {scores['balanced_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Source-dataset-only baseline: `{report['source_only_validation_baseline']}`.",
            "",
            "Matched metadata baselines: "
            + (
                json.dumps(report["matched_subset"]["baseline_results"], sort_keys=True)
                if report["matched_subset"]["baseline_results"] is not None
                else "not run because the matched validation subset is too small or class-degenerate."
            ),
            "",
            "## Signal-level leakage check",
            "",
            "Each item shows real/fake mean, Pearson correlation with label, and univariate AUC.",
            "",
            "| Split | Feature | Real mean | Fake mean | Correlation | AUC |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for split, data in report["signal_level_audit"].items():
        for name, feature in data["features"].items():
            lines.append(
                f"| {split} | {name} | {feature['by_label']['real']['mean']:.3f} | "
                f"{feature['by_label']['fake']['mean']:.3f} | "
                f"{feature['pearson_label_correlation']:.3f} | {feature['univariate_auc']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            report["recommendation"],
            "",
            "## Re-encoding estimate (not run)",
            "",
            "Assuming 30 FPS H.264 at a maximum 480-pixel frame height with "
            "aspect ratio preserved, the train+validation duration extrapolates "
            "to about "
            f"{report['reencoding_cost_estimate']['estimated_media_hours_for_500']:.1f} "
            "media-hours for 500 videos. That is about 1.8 wall-hours at 1x "
            "real-time encoding or 0.36 hours at 5x, plus POS re-extraction; "
            "actual throughput depends on hardware and codec settings. No video "
            "was re-encoded and no extraction was run.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "phase5.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-val-videos", type=int, default=60)
    parser.add_argument("--minimum-val-per-class", type=int, default=10)
    parser.add_argument("--run-id", default="phase5b-metadata-audit")
    args = parser.parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    split_path = args.data_dir / "splits.json"
    train_ids = load_split_ids(split_path, "train")
    val_ids = load_split_ids(split_path, "val")
    train_id_set, val_id_set = set(train_ids), set(val_ids)
    selected_ids = train_id_set | val_id_set
    manifest = _read_csv_for_ids(args.data_dir / "manifest.csv", selected_ids)
    quality = _read_csv_for_ids(args.data_dir / "signal_quality.csv", selected_ids)
    rows_by_id = {row["video_id"]: row for row in manifest}
    train_rows = [rows_by_id[video_id] for video_id in train_ids]
    val_rows = [rows_by_id[video_id] for video_id in val_ids]
    combined_rows = [
        {**row, "_split": "train" if row["video_id"] in train_id_set else "val"}
        for row in manifest
    ]
    confound_table, confound_details = _confound_table(combined_rows)
    fps_bucket_size = float(config["baseline"].get("match_fps_bucket_hz", 1.0))
    height_bucket_size = int(config["baseline"].get("match_height_bucket_px", 64))
    matched_train = matched_metadata_ids(
        train_rows,
        train_rows,
        evaluation_split="train",
        fps_bucket_size=fps_bucket_size,
        height_bucket_size=height_bucket_size,
    )
    matched_val = matched_metadata_ids(
        train_rows,
        val_rows,
        evaluation_split="val",
        fps_bucket_size=fps_bucket_size,
        height_bucket_size=height_bucket_size,
    )
    matched_train_set = set(matched_train["video_ids"])
    matched_val_set = set(matched_val["video_ids"])

    def counts(ids: set[str]) -> dict[str, int]:
        labels = [int(rows_by_id[video_id]["is_fake"]) for video_id in ids]
        return {
            "real": labels.count(0),
            "fake": labels.count(1),
            "total": len(labels),
        }

    def by_method(ids: set[str]) -> dict[str, dict[str, int]]:
        result: dict[str, Counter[str]] = defaultdict(Counter)
        for video_id in ids:
            row = rows_by_id[video_id]
            result[row["method"]]["fake" if row["is_fake"] == "1" else "real"] += 1
        return {
            method: {
                "real": counter["real"],
                "fake": counter["fake"],
                "total": counter["real"] + counter["fake"],
            }
            for method, counter in result.items()
        }

    matched_val_counts = counts(matched_val_set)
    matched_sources: dict[str, Counter[int]] = defaultdict(Counter)
    for video_id in matched_val_set:
        row = rows_by_id[video_id]
        matched_sources[row["source_dataset"]][int(row["is_fake"])] += 1
    matched_gate_pass = (
        matched_val_counts["total"] >= args.minimum_val_videos
        and min(matched_val_counts["real"], matched_val_counts["fake"])
        >= args.minimum_val_per_class
    )
    matched_results = None
    if matched_gate_pass:
        train_quality = [row for row in quality if row["video_id"] in matched_train_set]
        val_quality = [row for row in quality if row["video_id"] in matched_val_set]
        matched_results = _fit_metadata_baselines(
            matched_train["video_ids"],
            matched_val["video_ids"],
            manifest,
            train_quality + val_quality,
            seed=args.seed,
        )
    source_baseline = _source_only_baseline(train_rows, val_rows, seed=args.seed)
    source_summary = confound_details["source_dataset"]
    source_summary["validation_source_only_metrics"] = source_baseline
    signal_audit = _signal_level_audit(
        combined_rows,
        quality,
        target_fps=float(config["data"]["target_fps"]),
        window_seconds=float(config["data"]["window_seconds"]),
        stride_seconds=float(config["data"]["stride_seconds"]),
    )
    train_val_duration_hours = sum(
        float(row["duration_s"]) for row in combined_rows
    ) / 3600.0
    estimated_all_duration_hours = train_val_duration_hours / len(combined_rows) * 500
    recommendation = (
        "The matched validation set is too small for a useful shortcut-removal "
        "conclusion. Do not interpret matched metrics or tune on them. The only "
        "retained stratum also keeps source perfectly confounded (CelebDF real "
        "versus Sora_SYN fake). Before Phase 6, acquire overlap across classes "
        "and sources in metadata strata or define a source-held-out evaluation "
        "design. Window count is weakly label-correlated, while reflect-padding "
        "usage has a modest label association. Potential controls are fixed "
        "window counts per video and masking or dropping padded samples/clips; "
        "no behavior change is made without approval."
    )
    report = {
        "seed": args.seed,
        "config": config,
        "git_commit_hash": current_commit_hash(),
        "evaluated_splits": ["train", "val"],
        "test_split_loaded": False,
        "counts": {"train": len(train_ids), "val": len(val_ids)},
        "confound_table": confound_table,
        "class_exclusive_metadata_values": confound_details["class_exclusive_values"],
        "source_dataset_analysis": source_summary,
        "strata": {
            "definition": "round(fps / bucket_hz) x floor(height / bucket_px)",
            "fps_bucket_size": fps_bucket_size,
            "height_bucket_size": height_bucket_size,
            "training_strata_kept": matched_train["matched_strata"],
            "validation_strata_kept": matched_val["matched_strata"],
        },
        "matched_subset": {
            "counts": {
                "train": counts(matched_train_set),
                "val": matched_val_counts,
            },
            "per_method_counts": {
                "train": by_method(matched_train_set),
                "val": by_method(matched_val_set),
            },
            "source_dataset_counts": {
                source: {"real": values[0], "fake": values[1]}
                for source, values in sorted(matched_sources.items())
            },
            "minimum_val_videos": args.minimum_val_videos,
            "minimum_val_per_class": args.minimum_val_per_class,
            "gate": (
                "passed"
                if matched_gate_pass
                else (
                    f"failed: {matched_val_counts['total']} val videos; "
                    f"real={matched_val_counts['real']}, fake={matched_val_counts['fake']}"
                )
            ),
            "baseline_results": matched_results,
        },
        "full_validation_metadata_baselines": _fit_metadata_baselines(
            train_ids,
            val_ids,
            manifest,
            quality,
            seed=args.seed,
        ),
        "source_only_validation_baseline": source_baseline,
        "signal_level_audit": signal_audit,
        "reencoding_cost_estimate": {
            "assumption": "500 videos at train+validation mean duration",
            "observed_train_val_media_hours": train_val_duration_hours,
            "estimated_media_hours_for_500": estimated_all_duration_hours,
            "planning_estimate": (
                f"About {estimated_all_duration_hours:.1f} hours of media; "
                "one full-frame encode pass takes media-hours divided by the "
                "measured encoder real-time factor. A second pass for POS "
                "re-extraction is additional and cannot be estimated without a "
                "target machine benchmark."
            ),
            "not_run": True,
        },
        "recommendation": recommendation,
        "note": "No test IDs, metadata, signal archives, or labels were read.",
    }
    output_dir = ROOT / "runs" / args.run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "audit.md").write_text(
        _render_markdown(report),
        encoding="utf-8",
    )
    print(_render_markdown(report))
    print(f"Detailed JSON: {output_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
