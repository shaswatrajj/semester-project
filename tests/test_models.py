"""Tests for Phase 5 window data, model shape, metrics, and checkpoints."""

from __future__ import annotations

import json
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer import ROI_NAMES
from localphysformer.data.metadata_balance import matched_metadata_ids
from localphysformer.data.splits import (
    leave_one_method_out_ids,
    validate_window_split_consistency,
)
from localphysformer.data.window_dataset import RPPGWindowDataset, load_split_ids
from localphysformer.models.metrics import (
    aggregate_video_probabilities,
    evaluate_predictions,
)
from localphysformer.models.training import load_checkpoint, save_checkpoint
from localphysformer.models.transformer import LocalPhysFormer


class TestPhase5Dataset(unittest.TestCase):
    def _write_inputs(self, root: Path) -> tuple[Path, Path, Path, Path]:
        signals = root / "signals"
        signals.mkdir(exist_ok=True)
        rows = []
        for video_id, label, value in (
            ("train-a", 0, 2.0),
            ("val-a", 1, 10.0),
        ):
            rows.append(
                {
                    "video_id": video_id,
                    "is_fake": str(label),
                    "method": "real" if label == 0 else "fake",
                    "extraction_ok": "true",
                }
            )
            np.savez_compressed(
                signals / f"{video_id}.npz",
                fps=np.array(10.0),
                **{
                    f"rppg_{region}": np.full(15, value, dtype=np.float64)
                    for region in ROI_NAMES
                },
            )
        manifest = root / "manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            stream.write("video_id,is_fake,method,extraction_ok\n")
            for row in rows:
                stream.write(
                    f"{row['video_id']},{row['is_fake']},{row['method']},{row['extraction_ok']}\n"
                )
        splits = root / "splits.json"
        splits.write_text(
            json.dumps({"splits": {"train": ["train-a"], "val": ["val-a"], "test": ["unused"]}}),
            encoding="utf-8",
        )
        preprocessing = root / "preprocessing.json"
        preprocessing.write_text(
            json.dumps(
                {
                    "fitted_on": "train",
                    "training_video_ids": ["train-a"],
                    "regions": {
                        region: {"mean": 2.0, "std": 4.0} for region in ROI_NAMES
                    },
                }
            ),
            encoding="utf-8",
        )
        return manifest, splits, signals, preprocessing

    def _dataset(self, root: Path, split: str) -> RPPGWindowDataset:
        manifest, splits, signals, preprocessing = self._write_inputs(root)
        return RPPGWindowDataset(
            split_name=split,
            manifest_path=manifest,
            splits_path=splits,
            signals_dir=signals,
            preprocessing_path=preprocessing,
            signal_type="rppg",
            regions=list(ROI_NAMES),
            target_fps=10.0,
            resampling="polyphase",
            window_seconds=1.0,
            windows_per_video=2,
            window_placement="evenly_spaced",
        )

    def test_test_split_guard_fails_before_opening_split_file(self) -> None:
        with self.assertRaisesRegex(PermissionError, "explicit final_eval"):
            load_split_ids("path-that-does-not-exist.json", "test")

    def test_train_fitted_normalization_and_window_split_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train = self._dataset(root, "train")
            val = self._dataset(root, "val")
            self.assertEqual(len(train), 2)
            self.assertEqual(len(val), 2)
            window, video_id, label = val[0]
            self.assertEqual(video_id, "val-a")
            self.assertEqual(float(label), 1.0)
            self.assertTrue(torch.allclose(window, torch.full_like(window, 2.0)))
            validate_window_split_consistency(
                train.window_assignments + val.window_assignments,
                {"train": ["train-a"], "val": ["val-a"]},
            )
            with self.assertRaisesRegex(ValueError, "belongs to train"):
                validate_window_split_consistency(
                    [{"video_id": "train-a", "split": "val"}],
                    {"train": ["train-a"], "val": ["val-a"]},
                )

    def test_three_evenly_spaced_windows_without_padding_for_short_clips(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            signal_dir = root / "signals"
            signal_dir.mkdir()
            clips = [
                ("real-550", 0, "real", 165, "train"),
                ("fake-train", 1, "MethodA", 240, "train"),
                ("real-593", 0, "real", 178, "val"),
                ("fake-val", 1, "MethodB", 240, "val"),
            ]
            rows = []
            for video_id, label, method, length, _split in clips:
                rows.append(
                    {
                        "video_id": video_id,
                        "is_fake": str(label),
                        "method": method,
                        "extraction_ok": "true",
                    }
                )
                np.savez_compressed(
                    signal_dir / f"{video_id}.npz",
                    fps=np.array(30.0),
                    **{
                        f"rppg_{region}": np.linspace(0, 1, length)
                        for region in ROI_NAMES
                    },
                )
            manifest = root / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            train_ids = [item[0] for item in clips if item[4] == "train"]
            val_ids = [item[0] for item in clips if item[4] == "val"]
            splits = root / "splits.json"
            splits.write_text(
                json.dumps(
                    {
                        "splits": {
                            "train": train_ids,
                            "val": val_ids,
                            "test": ["test-unloaded"],
                        }
                    }
                ),
                encoding="utf-8",
            )
            preprocessing = root / "preprocessing.json"
            preprocessing.write_text(
                json.dumps(
                    {
                        "fitted_on": "train",
                        "training_video_ids": train_ids,
                        "regions": {
                            region: {"mean": 0.0, "std": 1.0}
                            for region in ROI_NAMES
                        },
                    }
                ),
                encoding="utf-8",
            )
            datasets = []
            for split_name in ("train", "val"):
                datasets.append(
                    RPPGWindowDataset(
                        split_name=split_name,
                        manifest_path=manifest,
                        splits_path=splits,
                        signals_dir=signal_dir,
                        preprocessing_path=preprocessing,
                        signal_type="rppg",
                        regions=list(ROI_NAMES),
                        target_fps=30.0,
                        resampling="polyphase",
                        window_seconds=5.0,
                        windows_per_video=3,
                        window_placement="evenly_spaced",
                    )
                )
            for dataset in datasets:
                self.assertEqual(len(dataset), 3 * len(dataset.video_ids))
                self.assertEqual(set(dataset.padding_samples_by_video.values()), {0})
                self.assertTrue(
                    all(
                        sum(video_id == window_id for window_id in dataset.video_ids_by_window)
                        == 3
                        for video_id in dataset.video_ids
                    )
                )
                self.assertTrue(
                    all(window.shape == (150, 3) for window in dataset.windows)
                )
            self.assertEqual(datasets[0].window_starts_by_video["real-550"], [0, 8, 15])
            self.assertEqual(datasets[1].window_starts_by_video["real-593"], [0, 14, 28])
            validate_window_split_consistency(
                datasets[0].window_assignments + datasets[1].window_assignments,
                {"train": train_ids, "val": val_ids},
            )


class TestPhase5Model(unittest.TestCase):
    def test_leave_one_method_out_ids_keep_real_and_hold_out_fake_method(self) -> None:
        train_ids = ["tr-real", "tr-a", "tr-b"]
        val_ids = ["val-real", "val-a", "val-b"]
        manifest = [
            {"video_id": "tr-real", "is_fake": "0", "method": "real"},
            {"video_id": "tr-a", "is_fake": "1", "method": "MethodA"},
            {"video_id": "tr-b", "is_fake": "1", "method": "MethodB"},
            {"video_id": "val-real", "is_fake": "0", "method": "real"},
            {"video_id": "val-a", "is_fake": "1", "method": "MethodA"},
            {"video_id": "val-b", "is_fake": "1", "method": "MethodB"},
        ]
        selected_train, selected_val = leave_one_method_out_ids(
            train_ids,
            val_ids,
            manifest,
            "MethodA",
        )
        self.assertEqual(selected_train, ["tr-real", "tr-b"])
        self.assertEqual(selected_val, ["val-real", "val-a"])
        self.assertNotIn("tr-a", selected_train)
        with self.assertRaisesRegex(ValueError, "No training videos"):
            leave_one_method_out_ids(train_ids, val_ids, manifest, "Unknown")

    def test_transformer_output_shape(self) -> None:
        model = LocalPhysFormer(
            sequence_length=30,
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
        )
        output = model(torch.randn(4, 30, 3))
        self.assertEqual(tuple(output.shape), (4,))
        with self.assertRaisesRegex(ValueError, "timesteps"):
            model(torch.randn(4, 29, 3))

    def test_video_probabilities_are_mean_aggregated(self) -> None:
        ids, labels, probabilities = aggregate_video_probabilities(
            ["a", "a", "b"],
            [1, 1, 0],
            [0.2, 0.8, 0.3],
        )
        self.assertEqual(ids, ["a", "b"])
        self.assertEqual(labels, [1, 0])
        self.assertEqual(probabilities, [0.5, 0.3])
        with self.assertRaisesRegex(ValueError, "disagree on label"):
            aggregate_video_probabilities(["a", "a"], [0, 1], [0.2, 0.8])

    def test_metadata_balanced_evaluation(self) -> None:
        result = evaluate_predictions(
            ["a", "b", "c"],
            [0, 1, 1],
            [0.2, 0.8, 0.3],
            {"a": "real", "b": "fake", "c": "fake"},
            metadata_balanced_video_ids={"a", "b"},
        )
        self.assertEqual(result["metadata_balanced_video"]["count"], 2)
        self.assertEqual(
            result["metadata_balanced_video"]["metrics"]["accuracy"],
            1.0,
        )
        self.assertEqual(result["video"]["accuracy"], 2 / 3)

    def test_metadata_balanced_evaluation_reports_auc_unavailable_for_one_class(self) -> None:
        result = evaluate_predictions(
            ["a", "b"],
            [1, 1],
            [0.2, 0.8],
            {"a": "fake", "b": "fake"},
            metadata_balanced_video_ids={"a", "b"},
        )
        self.assertIsNone(
            result["metadata_balanced_video"]["metrics"]["auc"]
        )

    def test_matching_strata_require_both_train_labels_and_never_test(self) -> None:
        train = [
            {"video_id": "tr-real", "is_fake": "0", "fps": "30", "height": "500"},
            {"video_id": "tr-fake", "is_fake": "1", "fps": "30.1", "height": "511"},
            {"video_id": "single-class", "is_fake": "0", "fps": "24", "height": "720"},
        ]
        validation = [
            {"video_id": "val-real", "is_fake": "0", "fps": "30", "height": "500"},
            {"video_id": "val-fake", "is_fake": "1", "fps": "30.2", "height": "510"},
            {"video_id": "val-unmatched", "is_fake": "1", "fps": "24", "height": "720"},
        ]
        result = matched_metadata_ids(
            train,
            validation,
            evaluation_split="val",
            fps_bucket_size=1,
            height_bucket_size=64,
        )
        self.assertEqual(result["video_ids"], ["val-real", "val-fake"])
        self.assertEqual(len(result["matched_strata"]), 1)
        self.assertEqual(
            result["matched_strata"][0]["train_counts"],
            {"real": 1, "fake": 1},
        )
        for row in result["matched_strata"]:
            self.assertGreater(row["train_counts"]["real"], 0)
            self.assertGreater(row["train_counts"]["fake"], 0)
        with self.assertRaisesRegex(ValueError, "train/val"):
            matched_metadata_ids(
                train,
                [{**validation[0], "video_id": "test-should-not-be-used"}],
                evaluation_split="test",
            )

    def test_checkpoint_save_and_resume(self) -> None:
        model = LocalPhysFormer(
            sequence_length=8,
            d_model=16,
            nhead=2,
            num_layers=1,
            dim_feedforward=32,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        original = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        optimizer.zero_grad()
        model(torch.randn(2, 8, 3)).sum().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "last.pt"
            save_checkpoint(
                checkpoint,
                {
                    "epoch": 2,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_auc": 0.7,
                    "stale_epochs": 0,
                    "history": [],
                },
            )
            expected = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(10)
            state = load_checkpoint(
                checkpoint,
                model,
                optimizer,
                device=torch.device("cpu"),
            )
            self.assertEqual(state["epoch"], 2)
            self.assertTrue(
                all(
                    torch.equal(model.state_dict()[key], expected[key])
                    for key in expected
                )
            )
            self.assertTrue(
                any(not torch.equal(original[key], expected[key]) for key in original)
            )


if __name__ == "__main__":
    unittest.main()
