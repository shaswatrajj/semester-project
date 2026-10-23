"""Run the rPPG pilot or sequential full-dataset extraction."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.config import RAW_VIDEO_DIR, SIGNALS_DIR
from localphysformer.data.extraction import PILOT_SIZE, run_batch, run_pilot


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the rPPG pilot or resumable full-dataset extraction"
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--raw-dir", type=Path, default=RAW_VIDEO_DIR)
    parser.add_argument("--signals-dir", type=Path, default=SIGNALS_DIR)
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all manifest videos instead of the balanced ten-video pilot",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract selected items even when a valid matching artifact exists",
    )
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    if not manifest_rows:
        parser.error(f"Manifest has no rows: {args.manifest}")

    report_path = args.report or (
        ROOT / "data" / ("extraction_report.csv" if args.all else "pilot_report.csv")
    )
    started = time.monotonic()
    if args.all:
        report = run_batch(
            manifest_rows,
            raw_dir=args.raw_dir,
            signals_dir=args.signals_dir,
            report_path=report_path,
            project_root=ROOT,
            force=args.force,
        )
    else:
        report = run_pilot(
            manifest_rows,
            raw_dir=args.raw_dir,
            signals_dir=args.signals_dir,
            report_path=report_path,
            project_root=ROOT,
            seed=args.seed,
            force=args.force,
        )
    counts = Counter(item["status"] for item in report)
    run_label = "Full dataset" if args.all else "Pilot"
    print(
        f"{run_label} complete: "
        + ", ".join(f"{status}={counts.get(status, 0)}" for status in ("success", "reused", "failed"))
    )
    print(f"Elapsed seconds: {time.monotonic() - started:.1f}")
    print("Numerical arrays are saved as .npz files; no plots are generated.")
    print(f"Report saved: {report_path}")
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
