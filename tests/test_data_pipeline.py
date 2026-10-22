"""Tests for manifest generation and deterministic dataset splitting."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.manifest import MANIFEST_FIELDS, build_manifest, write_manifest
from localphysformer.data.splits import create_splits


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


if __name__ == "__main__":
    unittest.main()
