"""Tests for manifest generation and deterministic dataset splitting."""

from __future__ import annotations

import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.manifest import MANIFEST_FIELDS, build_manifest, write_manifest
from localphysformer.data.splits import create_splits
from localphysformer.data.splits import (
    create_inferred_group_splits,
    validate_window_split_consistency,
)
from localphysformer import ROI_NAMES
from localphysformer.data.extraction import (
    PILOT_SIZE,
    run_batch,
    run_pilot,
    select_pilot_rows,
    validate_signal_archive,
)
from localphysformer.data.preprocessing import fit_rppg_normalizer
from localphysformer.data.phase4 import enrich_manifest, infer_filename_groups


class TestManifest(unittest.TestCase):
    def test_schema_and_deterministic_ordering(self) -> None:
        properties = {
            "duration_s": 2.0,
            "fps": 25.0,
            "width": 16,
            "height": 12,
            "n_frames": 50,
            "readable": True,
            "error": "",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "fake" / "Sora_SYN").mkdir(parents=True)
            (root / "real" / "CelebDF").mkdir(parents=True)
            (root / "fake" / "Sora_SYN" / "z.mp4").write_bytes(b"z")
            (root / "real" / "CelebDF" / "a.mp4").write_bytes(b"a")
            with patch(
                "localphysformer.data.manifest._inspect_video",
                return_value=properties,
            ):
                rows = build_manifest(root)

            self.assertEqual(
                [row["relative_path"] for row in rows],
                ["fake/Sora_SYN/z.mp4", "real/CelebDF/a.mp4"],
            )
            self.assertTrue(set(MANIFEST_FIELDS).issubset(rows[0]))
            self.assertEqual(len({row["video_id"] for row in rows}), 2)

            output = root / "manifest.csv"
            write_manifest(rows, output)
            with output.open("r", encoding="utf-8", newline="") as stream:
                saved_rows = list(csv.DictReader(stream))
            self.assertEqual(tuple(saved_rows[0]), MANIFEST_FIELDS)
            self.assertEqual(
                [row["relative_path"] for row in saved_rows],
                ["fake/Sora_SYN/z.mp4", "real/CelebDF/a.mp4"],
            )

    def test_phase4_inferred_groups_and_failed_status(self) -> None:
        source, real_group = infer_filename_groups("real/CelebDF/id0_0000.mp4", "0")
        self.assertEqual(source, "CelebDF")
        self.assertEqual(real_group, "INFERRED:real:id0")
        _, fake_group = infer_filename_groups(
            "fake/AkoolAI_FS/001_AkoolAI_fa021.mp4", "1"
        )
        self.assertEqual(
            fake_group,
            "INFERRED:fake-index:001;INFERRED:fake-source:fa021",
        )
        enriched = enrich_manifest(
            [
                {
                    "video_id": "failed-id",
                    "relative_path": "real/CelebDF/id0_0000.mp4",
                    "is_fake": "0",
                    "method": "real",
                }
            ],
            [
                {
                    "video_id": "failed-id",
                    "status": "failed",
                    "error": "No face detected",
                }
            ],
        )
        self.assertFalse(enriched[0]["extraction_ok"])
        self.assertEqual(enriched[0]["extraction_error"], "No face detected")


class TestSplits(unittest.TestCase):
    def _rows(self) -> list[dict[str, str]]:
        return [
            {
                "video_id": f"{method}-{index}",
                "method": method,
                "subject_id": "",
            }
            for method in ("real", "Sora_SYN")
            for index in range(20)
        ]

    def test_splits_are_disjoint_and_stratified(self) -> None:
        rows = self._rows()
        first, used_groups = create_splits(rows, seed=42)
        second, _ = create_splits(rows, seed=42)
        self.assertEqual(first, second)
        self.assertFalse(used_groups)
        sets = {name: set(ids) for name, ids in first.items()}
        self.assertFalse(sets["train"] & sets["val"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["val"] & sets["test"])
        self.assertEqual(set.union(*sets.values()), {row["video_id"] for row in rows})
        for split_ids in first.values():
            methods = [row["method"] for row in rows if row["video_id"] in split_ids]
            self.assertEqual(methods.count("real"), methods.count("Sora_SYN"))

    def test_subject_groups_do_not_cross_splits(self) -> None:
        rows = [
            {
                "video_id": f"video-{index}",
                "method": "real" if index % 2 == 0 else "Sora_SYN",
                "subject_id": f"subject-{index // 2}",
            }
            for index in range(60)
        ]
        splits, used_groups = create_splits(rows, seed=42)
        self.assertTrue(used_groups)
        split_for_video = {
            video_id: name for name, ids in splits.items() for video_id in ids
        }
        subject_splits: dict[str, set[str]] = {}
        for row in rows:
            subject_splits.setdefault(row["subject_id"], set()).add(
                split_for_video[row["video_id"]]
            )
        self.assertTrue(all(len(names) == 1 for names in subject_splits.values()))

    def test_inferred_group_splits_are_disjoint_and_exclude_failures(self) -> None:
        rows = [
            {
                "video_id": f"video-{index}",
                "method": "real" if index % 2 == 0 else "Sora_SYN",
                "extraction_ok": "false" if index == 0 else "true",
                "inferred_group": f"INFERRED:group:{index // 2}",
            }
            for index in range(60)
        ]
        rows.append(
            {
                "video_id": "failed-video",
                "method": "real",
                "extraction_ok": "false",
                "inferred_group": "INFERRED:group:2",
            }
        )
        splits = create_inferred_group_splits(rows, seed=42)
        sets = {name: set(ids) for name, ids in splits.items()}
        self.assertFalse(sets["train"] & sets["val"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["val"] & sets["test"])
        self.assertNotIn("failed-video", set.union(*sets.values()))
        self.assertNotIn("video-0", set.union(*sets.values()))
        split_by_id = {video_id: name for name, ids in splits.items() for video_id in ids}
        for group in range(1, 30):
            assigned = {
                split_by_id[f"video-{index}"]
                for index in range(60)
                if index // 2 == group and f"video-{index}" in split_by_id
            }
            self.assertLessEqual(len(assigned), 1)

    def test_multiple_inferred_filename_tokens_stay_together(self) -> None:
        rows = [
            {
                "video_id": f"video-{index}",
                "method": "method-a" if index % 2 == 0 else "method-b",
                "extraction_ok": True,
                "inferred_group": f"INFERRED:index:{index};INFERRED:source:{index // 2}",
            }
            for index in range(60)
        ]
        splits = create_inferred_group_splits(rows, seed=42)
        split_for_id = {video_id: name for name, ids in splits.items() for video_id in ids}
        for index in range(0, 60, 2):
            self.assertEqual(
                split_for_id[f"video-{index}"],
                split_for_id[f"video-{index + 1}"],
            )

    def test_window_assignments_must_follow_video_split(self) -> None:
        splits = {"train": ["a"], "val": ["b"], "test": ["c"]}
        windows = [
            {"video_id": "a", "split": "train", "start": 0},
            {"video_id": "a", "split": "train", "start": 5},
            {"video_id": "b", "split": "val", "start": 0},
        ]
        validate_window_split_consistency(windows, splits)
        windows[-1]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "belongs to val"):
            validate_window_split_consistency(windows, splits)


class TestPilotExtraction(unittest.TestCase):
    def _pilot_rows(self, root: Path) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for index in range(PILOT_SIZE):
            label = index % 2
            method = "real" if label == 0 else f"method-{index // 2}"
            relative = f"{'fake' if label else 'real'}/{method}/video-{index}.mp4"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"video-{index}".encode("ascii"))
            rows.append(
                {
                    "video_id": f"video-id-{index}",
                    "relative_path": relative,
                    "is_fake": str(label),
                    "method": method,
                    "subject_id": "",
                    "n_frames": "30",
                    "readable": "true",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        return rows

    def _fake_extractor(self, video_path: Path):
        rgb = {
            region: np.full((30, 3), 100.0 + index)
            for index, region in enumerate(ROI_NAMES)
        }
        pulse = {
            region: np.sin(np.arange(30, dtype=np.float64) / 3.0 + index)
            for index, region in enumerate(ROI_NAMES)
        }
        return rgb, pulse, 30.0

    def test_pilot_selection_is_fixed_size_balanced_and_repeatable(self) -> None:
        rows = [
            {
                "video_id": f"{method}-{index}",
                "relative_path": f"{label}/{method}/{index}.mp4",
                "is_fake": label,
                "method": method,
            }
            for label, methods in (
                ("0", ("real",)),
                ("1", ("A", "B", "C", "D", "E", "F")),
            )
            for method in methods
            for index in range(10)
        ]
        first = select_pilot_rows(rows, seed=42)
        second = select_pilot_rows(rows, seed=42)
        self.assertEqual([r["video_id"] for r in first], [r["video_id"] for r in second])
        self.assertEqual(len(first), PILOT_SIZE)
        self.assertEqual(sum(row["is_fake"] == "0" for row in first), 5)
        self.assertEqual(sum(row["is_fake"] == "1" for row in first), 5)
        self.assertEqual(len({row["method"] for row in first if row["is_fake"] == "1"}), 5)

    def test_pilot_outputs_validate_and_are_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            rows = self._pilot_rows(raw_dir)
            signals_dir = root / "data" / "signals"
            report_path = root / "data" / "pilot_report.csv"
            first = run_pilot(
                rows,
                raw_dir=raw_dir,
                signals_dir=signals_dir,
                report_path=report_path,
                project_root=root,
                extractor=self._fake_extractor,
            )
            self.assertEqual({item["status"] for item in first}, {"success"})
            for row, result in zip(select_pilot_rows(rows), first):
                valid, error = validate_signal_archive(
                    root / result["signal_path"],
                    video_id=row["video_id"],
                    source_sha256=row["sha256"],
                    expected_frames=30,
                )
                self.assertTrue(valid, error)

            def unexpected_extractor(_video_path):
                self.fail("valid signal archive should have been reused")

            resumed = run_pilot(
                rows,
                raw_dir=raw_dir,
                signals_dir=signals_dir,
                report_path=report_path,
                project_root=root,
                extractor=unexpected_extractor,
            )
            self.assertEqual({item["status"] for item in resumed}, {"reused"})

    def test_failed_extraction_is_written_to_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            rows = self._pilot_rows(raw_dir)

            def failing_extractor(_video_path):
                raise RuntimeError("synthetic extraction failure")

            report_path = root / "data" / "pilot_report.csv"
            report = run_pilot(
                rows,
                raw_dir=raw_dir,
                signals_dir=root / "data" / "signals",
                report_path=report_path,
                project_root=root,
                extractor=failing_extractor,
            )
            self.assertEqual(len(report), PILOT_SIZE)
            self.assertEqual({item["status"] for item in report}, {"failed"})
            self.assertTrue(
                all("synthetic extraction failure" in item["error"] for item in report)
            )
            with report_path.open("r", encoding="utf-8", newline="") as stream:
                saved_report = list(csv.DictReader(stream))
            self.assertEqual(len(saved_report), PILOT_SIZE)
            self.assertTrue(all(row["status"] == "failed" for row in saved_report))

    def test_batch_processes_all_rows_and_reuses_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            rows = self._pilot_rows(raw_dir)
            report_path = root / "data" / "extraction_report.csv"
            first = run_batch(
                rows,
                raw_dir=raw_dir,
                signals_dir=root / "data" / "signals",
                report_path=report_path,
                project_root=root,
                extractor=self._fake_extractor,
            )
            self.assertEqual(len(first), len(rows))
            self.assertEqual({item["status"] for item in first}, {"success"})
            self.assertEqual(
                {(item["is_fake"], item["method"]) for item in first},
                {(row["is_fake"], row["method"]) for row in rows},
            )

            def unexpected_extractor(_video_path):
                self.fail("valid signal archive should have been reused")

            resumed = run_batch(
                rows,
                raw_dir=raw_dir,
                signals_dir=root / "data" / "signals",
                report_path=report_path,
                project_root=root,
                extractor=unexpected_extractor,
            )
            self.assertEqual(len(resumed), len(rows))
            self.assertEqual({item["status"] for item in resumed}, {"reused"})

    def test_preprocessing_fits_training_ids_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            signals = root / "signals"
            signals.mkdir()
            for video_id, value in (("train-a", 1.0), ("train-b", 3.0), ("val", 1000.0)):
                payload = {
                    f"rppg_{region}": np.full(8, value, dtype=np.float64)
                    for region in ROI_NAMES
                }
                np.savez_compressed(signals / f"{video_id}.npz", **payload)
            parameters = fit_rppg_normalizer(
                ["train-a", "train-b"],
                signals,
                root / "preprocessing.json",
            )
            self.assertEqual(parameters["training_video_ids"], ["train-a", "train-b"])
            self.assertEqual(parameters["regions"]["forehead"]["mean"], 2.0)
            self.assertAlmostEqual(parameters["regions"]["forehead"]["std"], 1.0)
            self.assertNotIn("val", parameters["training_video_ids"])


if __name__ == "__main__":
    unittest.main()
