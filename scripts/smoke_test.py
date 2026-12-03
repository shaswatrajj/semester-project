"""Run a small CPU-only, train/validation smoke check (not a benchmark)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from train import _build_dataset, _loader, _make_model

from localphysformer.data.window_dataset import load_split_ids
from localphysformer.models.metrics import aggregate_video_probabilities
from localphysformer.models.training import (
    current_commit_hash,
    load_checkpoint,
    set_seed,
    train_model,
)
from localphysformer.models.transformer import LocalPhysFormer


def _balanced_subset(
    ids: list[str],
    labels_by_id: dict[str, int],
    count: int,
    rng: random.Random,
) -> list[str]:
    by_label: dict[int, list[str]] = defaultdict(list)
    for video_id in ids:
        by_label[labels_by_id[video_id]].append(video_id)
    if any(len(values) < count // 2 for values in by_label.values()) or count % 2:
        raise ValueError("Requested balanced subset is not available")
    selected = []
    for label in (0, 1):
        candidates = sorted(by_label[label])
        rng.shuffle(candidates)
        selected.extend(candidates[: count // 2])
    return sorted(selected)


def _loss_overfit_check(
    dataset,
    *,
    seed: int,
    metadata: dict,
) -> dict:
    loader = _loader(dataset, batch_size=8, shuffle=True, seed=seed)
    eval_loader = _loader(dataset, batch_size=8, shuffle=False, seed=seed)
    model = LocalPhysFormer(
        sequence_length=dataset.window_length,
        input_channels=3,
        d_model=16,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    counts = np.bincount(list(dataset.labels_by_video.values()), minlength=2)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(counts[0] / counts[1]))
    )

    def mean_loss() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for windows, _video_ids, labels in eval_loader:
                losses.append(float(criterion(model(windows), labels)))
        return float(np.mean(losses))

    initial_loss = mean_loss()
    losses = [initial_loss]
    for _ in range(20):
        model.train()
        for windows, _video_ids, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(windows), labels)
            loss.backward()
            optimizer.step()
        losses.append(mean_loss())
        if losses[-1] < initial_loss * 0.75:
            break
    return {
        **metadata,
        "check": "tiny_train_subset_overfit",
        "train_video_count": len(dataset.video_ids),
        "initial_loss": initial_loss,
        "final_loss": losses[-1],
        "loss_decreased": losses[-1] < initial_loss,
        "loss_history": losses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "phase5.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="phase5-smoke")
    args = parser.parse_args()
    device = torch.device("cpu")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["seed"] = args.seed
    set_seed(args.seed)
    rng = random.Random(args.seed)
    train_ids = load_split_ids(args.data_dir / "splits.json", "train")
    val_ids = load_split_ids(args.data_dir / "splits.json", "val")
    selected_split_ids = set(train_ids) | set(val_ids)
    with (args.data_dir / "manifest.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        manifest = [
            row
            for row in csv.DictReader(stream)
            if row["video_id"] in selected_split_ids
        ]
    labels_by_id = {
        row["video_id"]: int(row["is_fake"])
        for row in manifest
    }
    selected_train = _balanced_subset(train_ids, labels_by_id, 16, rng)
    selected_val = _balanced_subset(val_ids, labels_by_id, 8, rng)
    train_dataset = _build_dataset(
        "train",
        config=config,
        data_dir=args.data_dir,
        video_ids=selected_train,
    )
    val_dataset = _build_dataset(
        "val",
        config=config,
        data_dir=args.data_dir,
        video_ids=selected_val,
    )
    train_loader = _loader(train_dataset, 8, shuffle=True, seed=args.seed)
    val_loader = _loader(val_dataset, 8, shuffle=False, seed=args.seed)
    model = _make_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "seed": args.seed,
        "config": config,
        "git_commit_hash": current_commit_hash(),
        "device": str(device),
        "smoke_test_only": True,
    }
    (run_dir / "run.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    first = train_model(
        model,
        train_loader,
        val_loader,
        train_labels_by_video=train_dataset.labels_by_video,
        val_methods_by_video=val_dataset.methods_by_video,
        device=device,
        optimizer=optimizer,
        epochs=2,
        patience=4,
        checkpoint_dir=run_dir,
        run_metadata=metadata,
    )
    resumed_model = _make_model(config).to(device)
    resumed_optimizer = torch.optim.AdamW(
        resumed_model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    resumed = train_model(
        resumed_model,
        train_loader,
        val_loader,
        train_labels_by_video=train_dataset.labels_by_video,
        val_methods_by_video=val_dataset.methods_by_video,
        device=device,
        optimizer=resumed_optimizer,
        epochs=3,
        patience=4,
        checkpoint_dir=run_dir,
        run_metadata=metadata,
        resume=run_dir / "last.pt",
    )
    loaded_checkpoint = load_checkpoint(
        run_dir / "last.pt",
        resumed_model,
        device=device,
    )
    if len(resumed["history"]) < 3 or int(loaded_checkpoint["epoch"]) < 2:
        raise AssertionError("Checkpoint resume did not continue after the saved epoch")
    window_ids = ["clip-a", "clip-a", "clip-b"]
    _, video_labels, video_probabilities = aggregate_video_probabilities(
        window_ids,
        [1, 1, 0],
        [0.2, 0.8, 0.1],
    )
    if len(video_labels) != 2 or video_probabilities != [0.5, 0.1]:
        raise AssertionError("Video-level mean aggregation failed")

    overfit = _loss_overfit_check(
        train_dataset,
        seed=args.seed,
        metadata=metadata,
    )
    if not overfit["loss_decreased"]:
        raise AssertionError(
            f"Tiny-subset loss did not decrease: {overfit['loss_history']}"
        )
    report = {
        **metadata,
        "classification_metrics_are_benchmark_results": False,
        "train_subset_video_count": len(selected_train),
        "val_subset_video_count": len(selected_val),
        "train_windows": len(train_dataset),
        "val_windows": len(val_dataset),
        "initial_epochs": len(first["history"]),
        "resumed_total_epochs": len(resumed["history"]),
        "checkpoint_resume_epoch": int(loaded_checkpoint["epoch"]) + 1,
        "checkpoint_saved": Path(first["best_checkpoint"]).is_file(),
        "video_level_aggregation": {
            "video_ids": ["clip-a", "clip-b"],
            "mean_probabilities": video_probabilities,
        },
        "tiny_subset_overfit": overfit,
        "test_split_loaded": False,
        "note": "Smoke-only checks; these values are not model performance results.",
    }
    (run_dir / "smoke_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
