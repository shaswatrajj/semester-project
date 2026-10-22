"""Generate JSON and Markdown summaries from data/manifest.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from localphysformer.data.statistics import summarize_manifest, write_statistics


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the video manifest")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--json-out", type=Path, default=ROOT / "data" / "stats.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "data" / "stats.md")
    args = parser.parse_args()

    stats = summarize_manifest(args.manifest)
    write_statistics(stats, args.json_out, args.md_out)
    print(f"Videos: {stats['total_videos']}")
    print(f"Real: {stats['real_count']}; fake: {stats['fake_count']}")
    print(f"Unreadable/corrupt: {len(stats['unreadable_files'])}")
    print(f"Shorter than 5 seconds: {stats['shorter_than_5_seconds_count']}")
    print(f"Duplicate hash groups: {len(stats['duplicate_hashes'])}")
    for warning in stats["warnings"]:
        print(f"WARNING: {warning}")
    print(f"JSON stats saved: {args.json_out}")
    print(f"Markdown stats saved: {args.md_out}")


if __name__ == "__main__":
    main()
