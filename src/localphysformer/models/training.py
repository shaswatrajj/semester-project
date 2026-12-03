"""Deterministic training, evaluation, and checkpoint helpers."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from localphysformer.models.metrics import evaluate_predictions
from localphysformer.models.transformer import LocalPhysFormer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def current_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Unable to record the current git commit hash") from error


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)


def load_checkpoint(
    path: str | Path,
    model: LocalPhysFormer,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def evaluate_model(
    model: LocalPhysFormer,
    loader: DataLoader,
    *,
    device: torch.device,
    methods_by_video: dict[str, str],
    metadata_balanced_video_ids: set[str] | None = None,
) -> dict[str, Any]:
    model.eval()
    video_ids: list[str] = []
    labels: list[int] = []
    probabilities: list[float] = []
    with torch.no_grad():
        for windows, batch_video_ids, batch_labels in loader:
            logits = model(windows.to(device))
            batch_probabilities = torch.sigmoid(logits).cpu().tolist()
            probabilities.extend(float(value) for value in batch_probabilities)
            video_ids.extend(batch_video_ids)
            labels.extend(int(value) for value in batch_labels.tolist())
    return evaluate_predictions(
        video_ids,
        labels,
        probabilities,
        methods_by_video,
        metadata_balanced_video_ids=metadata_balanced_video_ids,
    )


def train_model(
    model: LocalPhysFormer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    train_labels_by_video: dict[str, int],
    val_methods_by_video: dict[str, str],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    patience: int,
    checkpoint_dir: str | Path,
    run_metadata: dict[str, Any],
    resume: str | Path | None = None,
) -> dict[str, Any]:
    if epochs <= 0 or patience <= 0:
        raise ValueError("epochs and patience must be positive")
    counts = np.bincount(list(train_labels_by_video.values()), minlength=2)
    if len(train_labels_by_video) == 0 or np.any(counts == 0):
        raise ValueError("Training requires both classes in the train split")
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(counts[0] / counts[1], device=device)
    )
    output_dir = Path(checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_auc = float("-inf")
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    if resume is not None:
        checkpoint = load_checkpoint(
            resume,
            model,
            optimizer,
            device=device,
        )
        if checkpoint.get("seed") != run_metadata.get("seed") or checkpoint.get(
            "config"
        ) != run_metadata.get("config"):
            raise ValueError("Resume checkpoint seed/config does not match this run")
        best_path = output_dir / "best.pt"
        if not best_path.is_file():
            source_best = Path(resume).parent / "best.pt"
            if not source_best.is_file():
                raise FileNotFoundError(
                    "Resume requires the corresponding best.pt checkpoint"
                )
            shutil.copy2(source_best, best_path)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_auc = float(checkpoint["best_auc"])
        stale_epochs = int(checkpoint["stale_epochs"])
        history = list(checkpoint.get("history", []))

    for epoch in range(start_epoch, epochs):
        model.train()
        losses = []
        for windows, _video_ids, labels in train_loader:
            windows = windows.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(windows)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if not losses:
            raise ValueError("Training loader produced no windows")
        validation = evaluate_model(
            model,
            val_loader,
            device=device,
            methods_by_video=val_methods_by_video,
        )
        val_auc = validation["video"]["auc"]
        if val_auc is None or not np.isfinite(val_auc):
            raise ValueError("Validation video-level AUC is not finite")
        improved = val_auc > best_auc
        if improved:
            best_auc = val_auc
            stale_epochs = 0
        else:
            stale_epochs += 1
        entry = {
            **run_metadata,
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "validation": validation,
        }
        history.append(entry)
        state = {
            **run_metadata,
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_auc": best_auc,
            "stale_epochs": stale_epochs,
            "history": history,
        }
        save_checkpoint(output_dir / "last.pt", state)
        if improved:
            save_checkpoint(output_dir / "best.pt", state)
        with (output_dir / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        if stale_epochs >= patience:
            break
    best_path = output_dir / "best.pt"
    if best_path.is_file():
        load_checkpoint(best_path, model, device=device)
    return {
        "history": history,
        "best_auc": best_auc,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(output_dir / "last.pt"),
        "stopped_epoch": history[-1]["epoch"] if history else start_epoch,
        "class_counts_train": {"real": int(counts[0]), "fake": int(counts[1])},
    }
