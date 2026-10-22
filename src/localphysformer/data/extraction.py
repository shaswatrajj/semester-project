"""Sequential, resumable rPPG extraction for pilot and full-dataset runs."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from localphysformer import ROI_NAMES
from localphysformer.pipeline import extract_video_rppg

PILOT_SIZE = 10
SIGNAL_SCHEMA_VERSION = 1
REPORT_FIELDS = (
    "video_id",
    "relative_path",
    "is_fake",
    "method",
    "status",
    "signal_path",
    "error",
    "source_sha256",
)

Extractor = Callable[
    [str | Path],
    tuple[dict[str, np.ndarray], dict[str, np.ndarray], float],
]


def select_pilot_rows(
    rows: list[dict[str, Any]], seed: int = 42
) -> list[dict[str, Any]]:
    """Pick ten videos, balanced by real/fake and spread across methods."""
    if len(rows) < PILOT_SIZE:
        raise ValueError(f"Pilot needs at least {PILOT_SIZE} manifest rows")
    video_ids = [str(row.get("video_id", "")) for row in rows]
    if not all(video_ids) or len(set(video_ids)) != len(video_ids):
        raise ValueError("Manifest rows must have non-empty unique video_id values")
    if any(str(row.get("is_fake", "")) not in {"0", "1"} for row in rows):
        raise ValueError("Every pilot row must have is_fake equal to 0 or 1")
    if any(not str(row.get("method", "")).strip() for row in rows):
        raise ValueError("Every pilot row must have a method label")

    by_label_method: dict[str, dict[str, list[dict[str, Any]]]] = {
        "0": defaultdict(list),
        "1": defaultdict(list),
    }
    for row in rows:
        by_label_method[str(row["is_fake"])][str(row["method"])].append(row)

    label_counts = {label: sum(map(len, methods.values())) for label, methods in by_label_method.items()}
    if not label_counts["0"] or not label_counts["1"]:
        raise ValueError("Pilot manifest must contain both real and fake videos")

    real_quota = PILOT_SIZE // 2
    fake_quota = PILOT_SIZE - real_quota
    quotas = {"0": real_quota, "1": fake_quota}
    if label_counts["0"] < real_quota or label_counts["1"] < fake_quota:
        raise ValueError("Manifest does not contain enough videos for a balanced pilot")

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for label in ("0", "1"):
        groups = by_label_method[label]
        method_names = sorted(groups)
        for method in method_names:
            rng.shuffle(groups[method])
        picked = 0
        while picked < quotas[label]:
            made_progress = False
            rng.shuffle(method_names)
            for method in method_names:
                if groups[method] and picked < quotas[label]:
                    selected.append(groups[method].pop())
                    picked += 1
                    made_progress = True
            if not made_progress:
                raise ValueError("Could not select the requested balanced pilot")
    return sorted(selected, key=lambda row: str(row["relative_path"]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scalar_text(archive: Any, key: str) -> str:
    value = np.asarray(archive[key])
    if value.ndim != 0:
        raise ValueError(f"{key} must be a scalar")
    return str(value.item())


def validate_signal_archive(
    archive_path: str | Path,
    *,
    video_id: str,
    source_sha256: str,
    expected_frames: int | None = None,
) -> tuple[bool, str]:
    """Check schema, provenance, alignment, and basic signal usability."""
    path = Path(archive_path)
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {
                "schema_version",
                "video_id",
                "source_sha256",
                "relative_path",
                "fps",
                "regions",
                *(f"rgb_{region}" for region in ROI_NAMES),
                *(f"rppg_{region}" for region in ROI_NAMES),
            }
            missing = sorted(required.difference(archive.files))
            if missing:
                return False, f"Missing archive keys: {', '.join(missing)}"
            if _scalar_text(archive, "schema_version") != str(SIGNAL_SCHEMA_VERSION):
                return False, "Unsupported signal archive schema version"
            if _scalar_text(archive, "video_id") != video_id:
                return False, "Signal archive video_id does not match the manifest"
            if _scalar_text(archive, "source_sha256") != source_sha256:
                return False, "Signal archive source hash does not match the video"

            fps_array = np.asarray(archive["fps"])
            if fps_array.ndim != 0:
                return False, "fps must be a scalar"
            fps = float(fps_array.item())
            if not math.isfinite(fps) or fps <= 0:
                return False, "fps must be finite and positive"

            regions = [str(region) for region in np.asarray(archive["regions"]).tolist()]
            if regions != list(ROI_NAMES):
                return False, "Archive regions do not match the configured ROI order"

            lengths: set[int] = set()
            for region in ROI_NAMES:
                rgb = np.asarray(archive[f"rgb_{region}"])
                pulse = np.asarray(archive[f"rppg_{region}"])
                if rgb.ndim != 2 or rgb.shape[1] != 3:
                    return False, f"rgb_{region} must have shape (frames, 3)"
                if pulse.ndim != 1:
                    return False, f"rppg_{region} must have shape (frames,)"
                if not np.issubdtype(rgb.dtype, np.number) or not np.issubdtype(
                    pulse.dtype, np.number
                ):
                    return False, f"Signal arrays for {region} must be numeric"
                lengths.update((rgb.shape[0], pulse.shape[0]))
                if not np.isfinite(rgb).all(axis=1).any():
                    return False, f"No face RGB samples were detected for {region}"
                if not np.isfinite(pulse).any():
                    return False, f"rPPG signal for {region} has no finite samples"

            if len(lengths) != 1:
                return False, "RGB and rPPG arrays are not temporally aligned"
            frame_count = next(iter(lengths))
            if frame_count == 0:
                return False, "Signal arrays are empty"
            if expected_frames is not None and frame_count != expected_frames:
                return False, (
                    f"Expected {expected_frames} frames, found {frame_count}"
                )
    except (OSError, ValueError, KeyError, EOFError) as exc:
        return False, f"Could not validate signal archive: {exc}"
    return True, ""


def _write_archive_atomic(
    output_path: Path,
    payload: dict[str, Any],
    *,
    video_id: str,
    source_sha256: str,
    expected_frames: int | None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.stem}.",
            suffix=".npz",
            dir=output_path.parent,
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
        np.savez_compressed(temporary_path, **payload)
        valid, error = validate_signal_archive(
            temporary_path,
            video_id=video_id,
            source_sha256=source_sha256,
            expected_frames=expected_frames,
        )
        if not valid:
            raise ValueError(f"Generated signal archive failed validation: {error}")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _write_report_atomic(report_path: Path, rows: list[dict[str, str]]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{report_path.stem}.",
            suffix=".csv",
            dir=report_path.parent,
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, report_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _run_rows(
    rows: list[dict[str, Any]],
    *,
    raw_dir: str | Path,
    signals_dir: str | Path,
    report_path: str | Path,
    project_root: str | Path,
    force: bool = False,
    extractor: Extractor = extract_video_rppg,
) -> list[dict[str, str]]:
    """Process selected manifest rows and atomically checkpoint each result."""
    raw_root = Path(raw_dir).resolve()
    signal_root = Path(signals_dir).resolve()
    project_root = Path(project_root).resolve()
    report_file = Path(report_path)
    report: list[dict[str, str]] = []

    for manifest_row in rows:
        video_id = str(manifest_row["video_id"])
        relative_path = str(manifest_row["relative_path"])
        signal_path = signal_root / f"{video_id}.npz"
        try:
            report_signal_path = signal_path.relative_to(project_root).as_posix()
        except ValueError:
            report_signal_path = str(signal_path)
        source_hash = str(manifest_row.get("sha256", "")).strip().lower()
        status = "failed"
        error = ""

        candidate = (raw_root / Path(relative_path)).resolve()
        if not candidate.is_relative_to(raw_root):
            error = "Manifest relative_path resolves outside raw directory"
        elif str(manifest_row.get("readable", "true")).casefold() not in {
            "true",
            "1",
            "yes",
        }:
            error = "Manifest marks the video unreadable"
        elif not candidate.is_file():
            error = f"Video file not found: {candidate}"
        else:
            try:
                current_hash = _sha256(candidate)
                if source_hash and current_hash != source_hash:
                    error = "Video SHA-256 differs from the manifest"
                else:
                    source_hash = current_hash
                    expected_frames_text = str(manifest_row.get("n_frames", "")).strip()
                    expected_frames = int(expected_frames_text) if expected_frames_text else None
                    valid_existing = False
                    if signal_path.is_file() and not force:
                        valid_existing, _ = validate_signal_archive(
                            signal_path,
                            video_id=video_id,
                            source_sha256=source_hash,
                            expected_frames=expected_frames,
                        )
                    if valid_existing:
                        status = "reused"
                    else:
                        rgb_traces, rppg_signals, fps = extractor(candidate)
                        payload: dict[str, Any] = {
                            "schema_version": np.array(SIGNAL_SCHEMA_VERSION),
                            "video_id": np.array(video_id),
                            "source_sha256": np.array(source_hash),
                            "relative_path": np.array(relative_path),
                            "fps": np.array(fps),
                            "regions": np.array(ROI_NAMES),
                        }
                        for region in ROI_NAMES:
                            if region not in rgb_traces or region not in rppg_signals:
                                raise ValueError(f"Extractor output is missing region {region}")
                            payload[f"rgb_{region}"] = np.asarray(
                                rgb_traces[region], dtype=np.float64
                            )
                            payload[f"rppg_{region}"] = np.asarray(
                                rppg_signals[region], dtype=np.float64
                            )
                        _write_archive_atomic(
                            signal_path,
                            payload,
                            video_id=video_id,
                            source_sha256=source_hash,
                            expected_frames=expected_frames,
                        )
                        status = "success"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        entry = {
            "video_id": video_id,
            "relative_path": relative_path,
            "is_fake": str(manifest_row.get("is_fake", "")),
            "method": str(manifest_row.get("method", "")),
            "status": status,
            "signal_path": report_signal_path,
            "error": error,
            "source_sha256": source_hash,
        }
        report.append(entry)
        _write_report_atomic(report_file, report)
        print(f"{status}: {relative_path}" + (f" ({error})" if error else ""))

    return report


def run_pilot(
    rows: list[dict[str, Any]],
    *,
    raw_dir: str | Path,
    signals_dir: str | Path,
    report_path: str | Path,
    project_root: str | Path,
    seed: int = 42,
    force: bool = False,
    extractor: Extractor = extract_video_rppg,
) -> list[dict[str, str]]:
    """Run/reuse the fixed ten-video pilot and checkpoint its report per item."""
    pilot_rows = select_pilot_rows(rows, seed=seed)
    return _run_rows(
        pilot_rows,
        raw_dir=raw_dir,
        signals_dir=signals_dir,
        report_path=report_path,
        project_root=project_root,
        force=force,
        extractor=extractor,
    )


def run_batch(
    rows: list[dict[str, Any]],
    *,
    raw_dir: str | Path,
    signals_dir: str | Path,
    report_path: str | Path,
    project_root: str | Path,
    force: bool = False,
    extractor: Extractor = extract_video_rppg,
) -> list[dict[str, str]]:
    """Extract every manifest row sequentially, reusing valid existing output."""
    if not rows:
        raise ValueError("Manifest contains no videos")
    video_ids = [str(row.get("video_id", "")) for row in rows]
    paths = [str(row.get("relative_path", "")) for row in rows]
    if not all(video_ids) or len(video_ids) != len(set(video_ids)):
        raise ValueError("Manifest must contain non-empty unique video_id values")
    if not all(paths) or len(paths) != len(set(paths)):
        raise ValueError("Manifest must contain non-empty unique relative_path values")
    if any(str(row.get("is_fake", "")) not in {"0", "1"} for row in rows):
        raise ValueError("Every manifest row must have is_fake equal to 0 or 1")
    if any(not str(row.get("method", "")).strip() for row in rows):
        raise ValueError("Every manifest row must have a method label")

    ordered_rows = sorted(
        rows,
        key=lambda row: (str(row["relative_path"]).casefold(), str(row["relative_path"])),
    )
    return _run_rows(
        ordered_rows,
        raw_dir=raw_dir,
        signals_dir=signals_dir,
        report_path=report_path,
        project_root=project_root,
        force=force,
        extractor=extractor,
    )
