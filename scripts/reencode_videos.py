"""Sequentially re-encode extraction-successful source videos for Phase 5c."""

from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data"
DEFAULT_PRESET = "medium"
DEFAULT_CRF = 20
REPORT_FIELDS = (
    "video_id",
    "relative_path",
    "is_fake",
    "method",
    "status",
    "error",
    "source_sha256",
    "output_sha256",
    "command",
    "ffmpeg_version",
)


def _release_run_lock(path: Path, descriptor: int, owner: int) -> None:
    os.close(descriptor)
    try:
        if path.read_text(encoding="ascii").strip() == str(owner):
            path.unlink()
    except FileNotFoundError:
        pass


def _acquire_run_lock(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = int(path.read_text(encoding="ascii").strip())
                os.kill(owner, 0)
            except (OSError, ValueError):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                continue
            raise RuntimeError(f"Another re-encode process is active (PID {owner})")
        owner = os.getpid()
        os.write(descriptor, str(owner).encode("ascii"))
        atexit.register(_release_run_lock, path, descriptor, owner)
        return


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{path.stem}.",
            suffix=".csv",
            dir=path.parent,
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        for attempt in range(8):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.2)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _run_command(command: list[str]) -> str:
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout


def _probe(ffprobe: str, path: Path) -> dict[str, Any]:
    output = _run_command(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    document = json.loads(output)
    streams = document.get("streams", [])
    if len(streams) != 1 or streams[0].get("codec_type") != "video":
        raise ValueError(f"Expected a video-only stream in {path}")
    stream = streams[0]
    if stream.get("codec_name") != "h264" or int(stream.get("height", 0)) != 480:
        raise ValueError(f"Output is not H.264 at 480-pixel height: {path}")
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    numerator, denominator = (int(part) for part in rate.split("/", 1))
    fps = numerator / denominator
    if abs(fps - 30.0) > 1e-6:
        raise ValueError(f"Output is not 30 FPS: {path} ({fps})")
    return {
        "fps": fps,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "n_frames": int(stream["nb_frames"]) if stream.get("nb_frames", "").isdigit() else "",
        "duration_s": float(document["format"]["duration"]),
    }


def _ffmpeg_command(
    ffmpeg: str,
    source: Path,
    destination: Path,
    *,
    crf: int,
    preset: str,
) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-vf",
        "fps=30,scale=-2:480",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(destination),
    ]


def _make_reencoded_manifest(
    source_rows: list[dict[str, str]],
    report_rows: list[dict[str, str]],
    output_dir: Path,
    ffprobe: str,
    manifest_path: Path,
) -> None:
    status_by_id = {row["video_id"]: row for row in report_rows}
    manifest_rows: list[dict[str, str]] = []
    for source_row in source_rows:
        report = status_by_id[source_row["video_id"]]
        if report["status"] not in {"success", "reused"}:
            continue
        relative = Path(source_row["relative_path"]).with_suffix(".mp4")
        output_path = output_dir / relative
        properties = _probe(ffprobe, output_path)
        manifest_rows.append(
            {
                **source_row,
                "relative_path": relative.as_posix(),
                "duration_s": str(properties["duration_s"]),
                "fps": str(properties["fps"]),
                "width": str(properties["width"]),
                "height": str(properties["height"]),
                "n_frames": str(properties["n_frames"]),
                "sha256": report["output_sha256"],
                "readable": "true",
                "error": "",
                "source_dataset": source_row.get("source_dataset", ""),
                "inferred_group": source_row.get("inferred_group", ""),
                "extraction_ok": "true",
                "extraction_error": "",
            }
        )
    fields = list(source_rows[0])
    for field in (
        "duration_s",
        "fps",
        "width",
        "height",
        "n_frames",
        "sha256",
        "readable",
        "error",
        "source_dataset",
        "inferred_group",
        "extraction_ok",
        "extraction_error",
    ):
        if field not in fields:
            fields.append(field)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATA / "manifest.csv")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_DATA / "raw")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA / "reencoded")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF)
    parser.add_argument(
        "--adopt-existing",
        action="store_true",
        help="Resume an uncheckpointed output after verifying its encode properties.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.crf <= 51:
        parser.error("--crf must be between 0 and 51")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _acquire_run_lock(args.output_dir / ".reencode.lock")
    ffmpeg = (
        str(Path(args.ffmpeg).resolve())
        if Path(args.ffmpeg).is_file()
        else shutil.which(args.ffmpeg) or args.ffmpeg
    )
    ffprobe_candidate = (
        str(Path(args.ffprobe).resolve())
        if Path(args.ffprobe).is_file()
        else shutil.which(args.ffprobe)
    )
    if ffprobe_candidate is None:
        sibling_probe = Path(ffmpeg).with_name("ffprobe.exe")
        if not sibling_probe.is_file():
            raise FileNotFoundError("ffprobe was not found next to ffmpeg or on PATH")
        ffprobe_candidate = str(sibling_probe)
    ffprobe = ffprobe_candidate
    version = _run_command([ffmpeg, "-version"]).splitlines()[0]
    report_path = args.report or args.output_dir / "reencode_report.csv"
    metadata_path = args.output_dir / "reencode_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "ffmpeg_version": version,
                "settings": {
                    "fps": 30,
                    "height": 480,
                    "aspect_ratio": "preserved; width rounded to even pixels",
                    "codec": "libx264",
                    "crf": args.crf,
                    "preset": DEFAULT_PRESET,
                    "audio": "none",
                },
                "command_template": _ffmpeg_command(
                    ffmpeg,
                    Path("<source>"),
                    Path("<destination>"),
                    crf=args.crf,
                    preset=DEFAULT_PRESET,
                ),
                "execution": "sequential; resumable per video",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        source_rows = [
            row
            for row in csv.DictReader(stream)
            if row.get("extraction_ok", "").casefold() in {"true", "1", "yes"}
        ]
    if not source_rows:
        raise ValueError(f"No extraction-successful videos in {args.manifest}")

    prior: dict[str, dict[str, str]] = {}
    if report_path.is_file():
        with report_path.open("r", encoding="utf-8-sig", newline="") as stream:
            prior = {row["video_id"]: row for row in csv.DictReader(stream)}
    report_rows = []
    started = time.monotonic()
    for row in source_rows:
        video_id = row["video_id"]
        relative_source = Path(row["relative_path"])
        source = args.raw_dir / relative_source
        relative_output = relative_source.with_suffix(".mp4")
        destination = args.output_dir / relative_output
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_hash = row.get("sha256", "") or _sha256(source)
        temporary = destination.with_name(f".{destination.stem}.partial.mp4")
        command = _ffmpeg_command(
            ffmpeg,
            source,
            temporary,
            crf=args.crf,
            preset=DEFAULT_PRESET,
        )
        command_text = json.dumps(command)
        existing = prior.get(video_id)
        reusable = (
            not args.force
            and existing is not None
            and existing.get("source_sha256") == source_hash
            and existing.get("command") == command_text
            and destination.is_file()
            and existing.get("output_sha256") == _sha256(destination)
        )
        status = "failed"
        error = ""
        output_hash = ""
        try:
            if reusable:
                _probe(ffprobe, destination)
                status = "reused"
                output_hash = existing["output_sha256"]
            elif destination.exists() and args.adopt_existing and not args.force:
                properties = _probe(ffprobe, destination)
                source_duration = float(row["duration_s"])
                if abs(float(properties["duration_s"]) - source_duration) > 0.1:
                    raise ValueError(
                        f"Uncheckpointed output duration does not match source: {destination}"
                    )
                status = "reused"
                output_hash = _sha256(destination)
            else:
                if not source.is_file():
                    raise FileNotFoundError(f"Source video missing: {source}")
                if destination.exists() and not args.force:
                    raise FileExistsError(
                        f"Output exists without a matching checkpoint: {destination}; "
                        "use --force only if it is safe to replace this output"
                    )
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if result.returncode:
                    raise RuntimeError(
                        f"ffmpeg exited {result.returncode}: {result.stderr.strip()}"
                    )
                _probe(ffprobe, temporary)
                os.replace(temporary, destination)
                output_hash = _sha256(destination)
                status = "success"
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if temporary.exists():
                temporary.unlink()
        report_rows.append(
            {
                "video_id": video_id,
                "relative_path": relative_output.as_posix(),
                "is_fake": row["is_fake"],
                "method": row["method"],
                "status": status,
                "error": error,
                "source_sha256": source_hash,
                "output_sha256": output_hash,
                "command": command_text,
                "ffmpeg_version": version,
            }
        )
        _atomic_csv(report_path, report_rows)
        print(
            f"{status}: {relative_source.as_posix()}"
            + (f" ({error})" if error else "")
        )

    if not report_rows or any(row["status"] == "failed" for row in report_rows):
        raise SystemExit(1)
    _make_reencoded_manifest(
        source_rows,
        report_rows,
        args.output_dir,
        ffprobe,
        args.output_dir / "manifest.csv",
    )
    elapsed = time.monotonic() - started
    print(f"Videos: {len(report_rows)}")
    print(f"Elapsed seconds: {elapsed:.1f}")
    print(f"Report: {report_path}")
    print(f"Manifest: {args.output_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()
