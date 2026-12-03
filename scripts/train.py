"""Train LocalPhysFormer using train/validation splits only by default."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.splits import (
    leave_one_method_out_ids,
    validate_window_split_consistency,
)
from localphysformer.data.metadata_balance import matched_metadata_ids
from localphysformer.data.window_dataset import RPPGWindowDataset, load_split_ids
from localphysformer.models.training import (
    current_commit_hash,
    evaluate_model,
    set_seed,
    train_model,
)
from localphysformer.models.transformer import LocalPhysFormer, count_parameters


def _build_dataset(
    split_name: str,
    *,
    config: dict[str, Any],
    data_dir: Path,
    video_ids: list[str] | None = None,
    final_eval: bool = False,
) -> RPPGWindowDataset:
    data_config = config["data"]
    return RPPGWindowDataset(
        split_name=split_name,
        manifest_path=data_dir / Path(data_config["manifest"]).name,
        splits_path=data_dir / Path(data_config["splits"]).name,
        signals_dir=data_dir / Path(data_config["signals_dir"]).name,
        preprocessing_path=data_dir / Path(data_config["preprocessing"]).name,
        signal_type=data_config["signal_type"],
        regions=list(data_config["regions"]),
        target_fps=float(data_config["target_fps"]),
        resampling=data_config["resampling"],
        window_seconds=float(data_config["window_seconds"]),
        windows_per_video=int(data_config["windows_per_video"]),
        window_placement=data_config["window_placement"],
        video_ids=video_ids,
        final_eval=final_eval,
    )


def _make_model(config: dict[str, Any]) -> LocalPhysFormer:
    data_config = config["data"]
    model_config = config["model"]
    return LocalPhysFormer(
        sequence_length=round(
            float(data_config["target_fps"]) * float(data_config["window_seconds"])
        ),
        input_channels=len(data_config["regions"]),
        **model_config,
    )


def _loader(dataset: RPPGWindowDataset, batch_size: int, *, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "phase5.json")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", default="phase5-transformer")
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--metadata-balanced-eval",
        action="store_true",
        help="Also report validation metrics on train-defined FPS/height matched strata.",
    )
    parser.add_argument(
        "--leave-one-method-out",
        metavar="METHOD",
        help=(
            "Exclude this fake method from training and report its validation "
            "metrics alongside full-validation metrics."
        ),
    )
    parser.add_argument(
        "--final-eval",
        action="store_true",
        help="Explicitly opt in to loading the test split after training completes.",
    )
    args = parser.parse_args()
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("run-id may contain only letters, numbers, hyphens and underscores")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42) if args.seed is None else args.seed)
    config["seed"] = seed
    config["evaluation"] = {
        "leave_one_method_out": args.leave_one_method_out,
    }
    set_seed(seed)
    random.seed(seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

    official_train_ids = load_split_ids(args.data_dir / "splits.json", "train")
    official_val_ids = load_split_ids(args.data_dir / "splits.json", "val")
    train_ids = official_train_ids
    lomo_val_ids: list[str] | None = None
    manifest_rows: list[dict[str, str]] | None = None
    if args.leave_one_method_out:
        selected_ids = set(official_train_ids) | set(official_val_ids)
        with (args.data_dir / "manifest.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as stream:
            manifest_rows = [
                row
                for row in csv.DictReader(stream)
                if row["video_id"] in selected_ids
            ]
        train_ids, lomo_val_ids = leave_one_method_out_ids(
            official_train_ids,
            official_val_ids,
            manifest_rows,
            args.leave_one_method_out,
        )
    train_dataset = _build_dataset(
        "train",
        config=config,
        data_dir=args.data_dir,
        video_ids=train_ids if args.leave_one_method_out else None,
    )
    val_dataset = _build_dataset("val", config=config, data_dir=args.data_dir)
    lomo_val_dataset = (
        _build_dataset(
            "val",
            config=config,
            data_dir=args.data_dir,
            video_ids=lomo_val_ids,
        )
        if lomo_val_ids is not None
        else None
    )
    metadata_balanced_ids: set[str] | None = None
    metadata_balance_details = None
    if args.metadata_balanced_eval:
        selected_ids = set(train_ids) | set(official_val_ids)
        train_id_set = set(train_ids)
        val_id_set = set(official_val_ids)
        with (args.data_dir / "manifest.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as stream:
            selected_rows = [
                row
                for row in csv.DictReader(stream)
                if row["video_id"] in selected_ids
            ]
        train_rows = [
            row for row in selected_rows if row["video_id"] in train_id_set
        ]
        val_rows = [
            row for row in selected_rows if row["video_id"] in val_id_set
        ]
        metadata_balance_details = matched_metadata_ids(
            train_rows,
            val_rows,
            evaluation_split="val",
            fps_bucket_size=float(
                config["baseline"]["match_fps_bucket_hz"]
            ),
            height_bucket_size=int(
                config["baseline"]["match_height_bucket_px"]
            ),
        )
        metadata_balanced_ids = set(metadata_balance_details["video_ids"])
        if not metadata_balanced_ids:
            raise ValueError("No validation videos fall in train-defined matched strata")
    split_ids = {"train": official_train_ids, "val": official_val_ids}
    validate_window_split_consistency(
        train_dataset.window_assignments + val_dataset.window_assignments,
        split_ids,
    )
    batch_size = int(config["training"]["batch_size"])
    train_loader = _loader(
        train_dataset,
        batch_size,
        shuffle=True,
        seed=seed,
    )
    val_loader = _loader(
        val_dataset,
        batch_size,
        shuffle=False,
        seed=seed,
    )
    model = _make_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    run_dir = args.runs_dir / args.run_id
    if args.resume is None and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Run directory is not empty; choose another --run-id or pass --resume: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "seed": seed,
        "config": config,
        "git_commit_hash": current_commit_hash(),
        "device": str(device),
        "model_parameters": count_parameters(model),
        "leave_one_method_out": args.leave_one_method_out,
    }
    (run_dir / "run.json").write_text(
        json.dumps(run_metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    resume_path = None
    if args.resume is not None:
        resume_path = (
            run_dir / "last.pt"
            if args.resume == "auto"
            else Path(args.resume)
        )
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
    results = train_model(
        model,
        train_loader,
        val_loader,
        train_labels_by_video=train_dataset.labels_by_video,
        val_methods_by_video=val_dataset.methods_by_video,
        device=device,
        optimizer=optimizer,
        epochs=int(config["training"]["epochs"]),
        patience=int(config["training"]["patience"]),
        checkpoint_dir=run_dir,
        run_metadata=run_metadata,
        resume=resume_path,
    )
    best_val = evaluate_model(
        model,
        val_loader,
        device=device,
        methods_by_video=val_dataset.methods_by_video,
        metadata_balanced_video_ids=metadata_balanced_ids,
    )
    report: dict[str, Any] = {
        **run_metadata,
        "evaluated_splits": ["train", "val"],
        "parameter_count": count_parameters(model),
        "class_counts_train": results["class_counts_train"],
        "training_history": results["history"],
        "best_validation": best_val,
        "metadata_balanced_validation": (
            {
                "video_ids": sorted(metadata_balanced_ids),
                "strata": metadata_balance_details["matched_strata"],
                "metrics": best_val["metadata_balanced_video"],
                "warning": (
                    "Descriptive only: fewer than 60 matched validation videos "
                    "or fewer than 10 examples in a class."
                    if metadata_balanced_ids is not None
                    and (
                        len(metadata_balanced_ids) < 60
                        or min(
                            sum(
                                val_dataset.labels_by_video[video_id] == label
                                for video_id in metadata_balanced_ids
                            )
                            for label in (0, 1)
                        )
                        < 10
                    )
                    else None
                ),
            }
            if metadata_balanced_ids is not None
            else None
        ),
        "checkpoint_paths": {
            "best": results["best_checkpoint"],
            "last": results["last_checkpoint"],
        },
        "test_split_loaded": False,
    }
    if lomo_val_dataset is not None:
        lomo_val_loader = _loader(
            lomo_val_dataset,
            batch_size,
            shuffle=False,
            seed=seed,
        )
        report["leave_one_method_out_validation"] = {
            "held_out_method": args.leave_one_method_out,
            "metrics": evaluate_model(
                model,
                lomo_val_loader,
                device=device,
                methods_by_video=lomo_val_dataset.methods_by_video,
            ),
            "note": (
                "Validation-only diagnostic; full-validation metrics above "
                "remain the primary report."
            ),
        }
    if args.final_eval:
        test_dataset = _build_dataset(
            "test",
            config=config,
            data_dir=args.data_dir,
            final_eval=True,
        )
        test_loader = _loader(
            test_dataset,
            batch_size,
            shuffle=False,
            seed=seed,
        )
        test_results = evaluate_model(
            model,
            test_loader,
            device=device,
            methods_by_video=test_dataset.methods_by_video,
        )
        report["final_test_evaluation"] = test_results
        report["evaluated_splits"].append("test")
        report["test_split_loaded"] = True
    (run_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "seed": seed,
                "device": str(device),
                "parameters": count_parameters(model),
                "best_validation_video_metrics": best_val["video"],
                "test_split_loaded": report["test_split_loaded"],
                "run_dir": str(run_dir),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
