"""Train LocalPhysFormer using train/validation splits only by default."""

from __future__ import annotations

import argparse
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

from localphysformer.data.splits import validate_window_split_consistency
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
        stride_seconds=float(data_config["stride_seconds"]),
        short_clip_policy=data_config["short_clip_policy"],
        tail_window_policy=data_config["tail_window_policy"],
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
    set_seed(seed)
    random.seed(seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

    train_dataset = _build_dataset("train", config=config, data_dir=args.data_dir)
    val_dataset = _build_dataset("val", config=config, data_dir=args.data_dir)
    official_train_ids = load_split_ids(args.data_dir / "splits.json", "train")
    official_val_ids = load_split_ids(args.data_dir / "splits.json", "val")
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
    )
    report: dict[str, Any] = {
        **run_metadata,
        "evaluated_splits": ["train", "val"],
        "parameter_count": count_parameters(model),
        "class_counts_train": results["class_counts_train"],
        "training_history": results["history"],
        "best_validation": best_val,
        "checkpoint_paths": {
            "best": results["best_checkpoint"],
            "last": results["last_checkpoint"],
        },
        "test_split_loaded": False,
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
