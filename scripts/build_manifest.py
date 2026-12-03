"""Build data/manifest.csv from data/raw without changing source videos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.config import RAW_VIDEO_DIR
from localphysformer.data.manifest import build_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a video dataset manifest")
    parser.add_argument("--raw-dir", type=Path, default=RAW_VIDEO_DIR)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "manifest.csv")
    args = parser.parse_args()

    records = build_manifest(args.raw_dir)
    write_manifest(records, args.out)
    unreadable = sum(not row["readable"] for row in records)
    no_subject = sum(not row["subject_id"] for row in records)
    print(f"Videos recorded: {len(records)}")
    print(f"Unreadable/corrupt: {unreadable}")
    print(f"Without subject/source ID: {no_subject}")
    print(f"Manifest saved: {args.out}")
    if records and no_subject == len(records):
        print("WARNING: no subject/source IDs found; identity leakage cannot be excluded.")


if __name__ == "__main__":
    main()
