"""Leakage-safe loading and windowing of POS signal archives."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset


def _skip_json_value(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text):
        raise ValueError("Unexpected end of JSON document")
    if text[index] in "[{":
        opening = text[index]
        closing = "]" if opening == "[" else "}"
        depth = 0
        in_string = False
        escaped = False
        for position in range(index, len(text)):
            char = text[position]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opening:
                depth += 1
            elif char == closing:
                depth -= 1
                if depth == 0:
                    return position + 1
        raise ValueError("Unterminated JSON value")
    if text[index] == '"':
        _, end = json.JSONDecoder().raw_decode(text, index)
        return end
    end = index
    while end < len(text) and text[end] not in ",}] \t\r\n":
        end += 1
    if end == index:
        raise ValueError("Invalid JSON value")
    return end


def _read_one_split(path: Path, split_name: str) -> Any:
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text) or text[index] != "{":
        raise ValueError("Split document must be a JSON object")
    index += 1
    while True:
        while index < len(text) and text[index].isspace():
            index += 1
        if index < len(text) and text[index] == "}":
            break
        key, index = decoder.raw_decode(text, index)
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text) or text[index] != ":":
            raise ValueError("Malformed split document")
        index += 1
        while index < len(text) and text[index].isspace():
            index += 1
        if key != "splits":
            index = _skip_json_value(text, index)
        else:
            if text[index] != "{":
                raise ValueError("Split IDs must be stored in a JSON object")
            index += 1
            while True:
                while index < len(text) and text[index].isspace():
                    index += 1
                if index < len(text) and text[index] == "}":
                    break
                name, index = decoder.raw_decode(text, index)
                while index < len(text) and text[index].isspace():
                    index += 1
                if index >= len(text) or text[index] != ":":
                    raise ValueError("Malformed splits object")
                index += 1
                while index < len(text) and text[index].isspace():
                    index += 1
                if name == split_name:
                    return decoder.raw_decode(text, index)[0]
                index = _skip_json_value(text, index)
                while index < len(text) and text[index].isspace():
                    index += 1
                if index < len(text) and text[index] == ",":
                    index += 1
                    continue
                if index < len(text) and text[index] == "}":
                    break
                raise ValueError("Malformed splits object")
        while index < len(text) and text[index].isspace():
            index += 1
        if index < len(text) and text[index] == ",":
            index += 1
            continue
        if index < len(text) and text[index] == "}":
            break
        raise ValueError("Malformed split document")
    raise ValueError(f"Split {split_name!r} is missing from the document")


def load_split_ids(
    splits_path: str | Path,
    split_name: str,
    *,
    final_eval: bool = False,
) -> list[str]:
    """Load IDs for one split; test requires an explicit final-eval opt-in."""
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split_name}")
    if split_name == "test" and not final_eval:
        raise PermissionError("The test split requires explicit final_eval=True")
    ids = _read_one_split(Path(splits_path), split_name)
    if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
        raise ValueError(f"Split {split_name!r} must contain non-empty video IDs")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Split {split_name!r} contains duplicate video IDs")
    return ids


def _read_signal_archive(
    path: Path,
    signal_type: str,
    regions: list[str],
    target_fps: float,
    resampling: str,
    normalization: dict[str, Any],
) -> np.ndarray:
    if signal_type != "rppg":
        raise ValueError(f"Unsupported signal type: {signal_type}")
    if resampling != "polyphase":
        raise ValueError(f"Unsupported resampling method: {resampling}")
    with np.load(path, allow_pickle=False) as archive:
        fps_array = np.asarray(archive["fps"])
        if fps_array.ndim != 0:
            raise ValueError(f"{path} has a non-scalar fps value")
        source_fps = float(fps_array.item())
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"{path} has invalid fps: {source_fps}")
        signals = []
        for region in regions:
            key = f"{signal_type}_{region}"
            if key not in archive:
                raise ValueError(f"{path} is missing {key}")
            signal = np.asarray(archive[key], dtype=np.float64)
            if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
                raise ValueError(f"{path} has invalid samples in {key}")
            ratio = Fraction(target_fps / source_fps).limit_denominator(10000)
            resampled = resample_poly(
                signal,
                ratio.numerator,
                ratio.denominator,
                padtype="line",
            )
            parameters = normalization["regions"].get(region)
            if not isinstance(parameters, dict):
                raise ValueError(f"Missing train-fitted normalization for {region}")
            mean = float(parameters["mean"])
            std = float(parameters["std"])
            if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
                raise ValueError(f"Invalid train-fitted normalization for {region}")
            signals.append((resampled - mean) / std)
    lengths = {len(signal) for signal in signals}
    if len(lengths) != 1:
        raise ValueError(f"Resampled region lengths differ in {path}")
    return np.stack(signals, axis=1).astype(np.float32, copy=False)


class RPPGWindowDataset(Dataset[tuple[torch.Tensor, str, torch.Tensor]]):
    """Create fixed-size normalized windows for a single requested split."""

    def __init__(
        self,
        *,
        split_name: str,
        manifest_path: str | Path,
        splits_path: str | Path,
        signals_dir: str | Path,
        preprocessing_path: str | Path,
        signal_type: str,
        regions: list[str],
        target_fps: float,
        resampling: str,
        window_seconds: float,
        windows_per_video: int,
        window_placement: str,
        video_ids: list[str] | None = None,
        final_eval: bool = False,
    ) -> None:
        import csv

        if window_placement != "evenly_spaced":
            raise ValueError(f"Unsupported window placement: {window_placement}")
        if not regions or len(regions) != len(set(regions)):
            raise ValueError("regions must be non-empty and unique")
        if target_fps <= 0 or window_seconds <= 0 or windows_per_video <= 0:
            raise ValueError("fps, window duration, and window count must be positive")
        self.split_name = split_name
        split_ids = load_split_ids(
            splits_path,
            split_name,
            final_eval=final_eval,
        )
        self.video_ids = split_ids if video_ids is None else list(video_ids)
        if not self.video_ids or len(set(self.video_ids)) != len(self.video_ids):
            raise ValueError("Selected video IDs must be non-empty and unique")
        if not set(self.video_ids).issubset(split_ids):
            raise ValueError("Selected video IDs do not belong to the requested split")
        train_ids = load_split_ids(splits_path, "train")
        preprocessing = json.loads(
            Path(preprocessing_path).read_text(encoding="utf-8")
        )
        if preprocessing.get("fitted_on") != "train":
            raise ValueError("Preprocessing parameters must be fitted on train only")
        if set(preprocessing.get("training_video_ids", [])) != set(train_ids):
            raise ValueError("Preprocessing IDs do not match the current train split")
        self.window_length = round(window_seconds * target_fps)
        self.windows_per_video = windows_per_video
        if self.window_length <= 0:
            raise ValueError("Window must contain at least one sample")

        with Path(manifest_path).open("r", encoding="utf-8-sig", newline="") as stream:
            requested_ids = set(self.video_ids)
            rows = {
                row["video_id"]: row
                for row in csv.DictReader(stream)
                if row["video_id"] in requested_ids
            }
        missing = set(self.video_ids) - rows.keys()
        if missing:
            raise ValueError(f"Split references IDs missing from manifest: {sorted(missing)[:3]}")

        self.windows: list[np.ndarray] = []
        self.video_ids_by_window: list[str] = []
        self.labels_by_window: list[int] = []
        self.window_assignments: list[dict[str, str]] = []
        self.padding_samples_by_video: dict[str, int] = {}
        self.window_starts_by_video: dict[str, list[int]] = {}
        signal_root = Path(signals_dir)
        labels: dict[str, int] = {}
        methods: dict[str, str] = {}
        for video_id in self.video_ids:
            row = rows[video_id]
            if row.get("extraction_ok", "").casefold() not in {"true", "1", "yes"}:
                raise ValueError(f"Split contains unsuccessful extraction: {video_id}")
            label = int(row["is_fake"])
            if label not in {0, 1}:
                raise ValueError(f"Invalid binary label for {video_id}: {label}")
            labels[video_id] = label
            methods[video_id] = row["method"]
            sequence = _read_signal_archive(
                signal_root / f"{video_id}.npz",
                signal_type,
                regions,
                target_fps,
                resampling,
                preprocessing,
            )
            if len(sequence) < self.window_length:
                raise ValueError(
                    f"{video_id} has {len(sequence)} samples, shorter than the "
                    f"{self.window_length}-sample window; padding is disabled"
                )
            max_start = len(sequence) - self.window_length
            starts = np.rint(
                np.linspace(0, max_start, num=self.windows_per_video)
            ).astype(np.int64).tolist()
            self.padding_samples_by_video[video_id] = 0
            self.window_starts_by_video[video_id] = starts
            for start in starts:
                window = sequence[start : start + self.window_length]
                if len(window) != self.window_length:
                    raise RuntimeError("Window generation produced an invalid length")
                self.windows.append(window)
                self.video_ids_by_window.append(video_id)
                self.labels_by_window.append(label)
                self.window_assignments.append(
                    {"video_id": video_id, "split": split_name}
                )
        self.labels_by_video = labels
        self.methods_by_video = methods

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str, torch.Tensor]:
        return (
            torch.from_numpy(self.windows[index]),
            self.video_ids_by_window[index],
            torch.tensor(self.labels_by_window[index], dtype=torch.float32),
        )
