"""Build deterministic video manifests from a real/fake folder tree."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg", ".m4v"}

MANIFEST_FIELDS = (
    "video_id",
    "relative_path",
    "is_fake",
    "method",
    "subject_id",
    "duration_s",
    "fps",
    "width",
    "height",
    "n_frames",
    "sha256",
    "readable",
    "error",
)

_SUBJECT_FIELDS = {
    "subject_id",
    "subject",
    "person_id",
    "identity_id",
    "source_video_id",
    "source_id",
    "original_video_id",
}
_VIDEO_FIELDS = {"relative_path", "video_path", "filename", "file_name", "video", "path"}
_SUBJECT_PATTERN = re.compile(
    r"(?:^|[_\-.])(?:subject|subj|person|identity|source)(?:[_\-.]?id)?"
    r"[_\-.]+([A-Za-z0-9]+)(?:$|[_\-.])",
    re.IGNORECASE,
)


def _normalized_key(value: str) -> str:
    return value.replace("\\", "/").strip("./").casefold()


def _subject_value(record: Any) -> str:
    if not isinstance(record, dict):
        return ""
    for key, value in record.items():
        if key.casefold() in _SUBJECT_FIELDS and value not in (None, ""):
            return str(value)
    return ""


def _load_subject_metadata(raw_dir: Path) -> dict[str, str]:
    """Read explicit subject/source IDs from CSV or JSON metadata, if present."""
    result: dict[str, str] = {}
    for metadata_path in sorted(raw_dir.rglob("*")):
        if not metadata_path.is_file() or any(
            part.startswith(".") for part in metadata_path.relative_to(raw_dir).parts
        ):
            continue
        suffix = metadata_path.suffix.casefold()
        if suffix == ".json":
            try:
                content = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            records = content.items() if isinstance(content, dict) else ()
            for key, record in records:
                subject_id = _subject_value(record)
                if subject_id:
                    normalized = _normalized_key(str(key))
                    result[normalized] = subject_id
                    result[Path(str(key)).name.casefold()] = subject_id
        elif suffix == ".csv":
            try:
                with metadata_path.open("r", encoding="utf-8-sig", newline="") as stream:
                    for record in csv.DictReader(stream):
                        subject_id = _subject_value(record)
                        if not subject_id:
                            continue
                        video_key = next(
                            (
                                value
                                for key, value in record.items()
                                if key and key.casefold() in _VIDEO_FIELDS and value
                            ),
                            "",
                        )
                        if video_key:
                            result[_normalized_key(video_key)] = subject_id
                            result[Path(video_key).name.casefold()] = subject_id
            except (OSError, UnicodeError, csv.Error):
                continue
    return result


def _subject_id_for(video_path: Path, relative_path: str, metadata: dict[str, str]) -> str:
    for key in (_normalized_key(relative_path), video_path.name.casefold()):
        if key in metadata:
            return metadata[key]
    match = _SUBJECT_PATTERN.search(video_path.stem)
    return match.group(1) if match else ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return {
            "duration_s": "",
            "fps": "",
            "width": "",
            "height": "",
            "n_frames": 0,
            "readable": False,
            "error": "OpenCV could not open the video",
        }

    reported_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    decoded_frames = 0
    first_frame_shape: tuple[int, int] | None = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded_frames += 1
        if first_frame_shape is None:
            first_frame_shape = (int(frame.shape[1]), int(frame.shape[0]))
    capture.release()

    if first_frame_shape is not None:
        width, height = first_frame_shape

    errors = []
    if decoded_frames == 0:
        errors.append("No frames could be decoded")
    if reported_frames > decoded_frames:
        errors.append(
            f"Decoded {decoded_frames} of {reported_frames} reported frames"
        )
    if not math.isfinite(fps) or fps <= 0:
        errors.append("Invalid or missing FPS")
        fps = 0.0
    if width <= 0 or height <= 0:
        errors.append("Invalid or missing frame dimensions")

    readable = not errors
    duration = decoded_frames / fps if decoded_frames and fps > 0 else ""
    return {
        "duration_s": duration,
        "fps": fps if fps > 0 else "",
        "width": width if width > 0 else "",
        "height": height if height > 0 else "",
        "n_frames": decoded_frames,
        "readable": readable,
        "error": "; ".join(errors),
    }


def _label_from_path(relative_path: Path) -> tuple[int, str]:
    parts = relative_path.parts
    if not parts or parts[0].casefold() not in {"real", "fake"}:
        raise ValueError(
            f"Video must be inside a real/ or fake/ folder: {relative_path.as_posix()}"
        )
    is_fake = int(parts[0].casefold() == "fake")
    if not is_fake:
        return 0, "real"
    method = parts[1] if len(parts) > 2 else "fake"
    return 1, method


def discover_videos(raw_dir: str | Path) -> list[Path]:
    """Return supported video files in stable relative-path order."""
    root = Path(raw_dir)
    videos = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in VIDEO_EXTENSIONS
        and not any(part.startswith(".") for part in path.relative_to(root).parts)
    ]
    return sorted(
        videos,
        key=lambda path: (path.relative_to(root).as_posix().casefold(),
                          path.relative_to(root).as_posix()),
    )


def build_manifest(raw_dir: str | Path) -> list[dict[str, Any]]:
    """Inspect each video and return manifest records sorted by relative path."""
    root = Path(raw_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Raw video directory not found: {root}")

    metadata = _load_subject_metadata(root)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in discover_videos(root):
        relative = path.relative_to(root).as_posix()
        is_fake, method = _label_from_path(Path(relative))
        video_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]
        if video_id in seen_ids:
            raise ValueError(f"Video ID collision for {relative}")
        seen_ids.add(video_id)

        file_hash = ""
        file_error = ""
        try:
            file_hash = _sha256(path)
        except OSError as exc:
            file_error = f"Could not hash file: {exc}"

        properties = _inspect_video(path)
        if file_error:
            properties["readable"] = False
            properties["error"] = "; ".join(
                message for message in (properties["error"], file_error) if message
            )

        record = {
            "video_id": video_id,
            "relative_path": relative,
            "is_fake": is_fake,
            "method": method,
            "subject_id": _subject_id_for(path, relative, metadata),
            "sha256": file_hash,
            **properties,
        }
        records.append(record)
    return records


def write_manifest(records: list[dict[str, Any]], output_path: str | Path) -> None:
    """Write records as a deterministic UTF-8 CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda row: row["relative_path"])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in ordered:
            writer.writerow(
                {
                    field: (
                        str(row[field]).lower()
                        if field == "readable"
                        else row.get(field, "")
                    )
                    for field in MANIFEST_FIELDS
                }
            )
