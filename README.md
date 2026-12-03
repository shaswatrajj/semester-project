# LocalPhysFormer

Research project for rPPG-based deepfake video detection. The pipeline extracts
three facial-region RGB traces and POS rPPG signals, and includes metadata and
classical baselines plus a temporal Transformer training workflow.

## Dataset inspection (Phase 1)

Put videos under `data/raw/real/` and `data/raw/fake/<method>/`. The manifest
uses the folder label (`real` for real videos and the fake-method directory for
fake videos); `is_fake` is 0 for real and 1 for fake. Supported extensions are
MP4, AVI, MOV, MKV, WebM, MPEG, MPG, and M4V. The raw video directory remains
gitignored.

Run from the repository root in the project virtual environment:

```powershell
python scripts\build_manifest.py
python scripts\dataset_stats.py
python scripts\make_splits.py
python -m unittest discover -s tests -v
```

Outputs are `data/manifest.csv`, `data/stats.json`, `data/stats.md`, and
`data/splits.json`. The manifest is sorted by relative video path and includes
OpenCV video properties, a content SHA-256, and a readable flag. `method` is
derived from the folder structure, with the real class named `real`. Explicit
subject/source IDs are used for grouped splits when present in recognized
metadata fields or filenames. Otherwise the split is video-level and warns
that identity leakage cannot be excluded. Splits use seed 42 and proportions
70% train, 15% validation, and 15% test.

These commands do not extract rPPG or train a classifier.

## Phase 2: ten-video extraction pilot

After generating `data/manifest.csv`, run the fixed-size sequential pilot:

```powershell
python scripts\extract_signals.py
```

The script selects ten manifest videos reproducibly with seed 42, balancing
real and fake examples and spreading fake examples across method folders where
possible. It saves one numerical `.npz` artifact per selected video under
`data/signals/`, keyed by stable `video_id`, and checkpoints outcomes to
`data/pilot_report.csv`. Existing artifacts are reused only when their schema,
video ID, source hash, frame count, region arrays, and basic numeric validity
checks pass. Use `--force` to explicitly rerun the pilot. Failures are recorded
in the report and cause a non-zero process exit. The pilot does not generate
plots and does not process the full dataset.

The signal archive contains `rgb_<region>` arrays shaped `(frames, 3)`,
`rppg_<region>` arrays shaped `(frames,)`, `fps`, `regions`, and provenance
metadata. The PNG visualizations used for manual inspection are distinct from
these numeric training inputs.

## Phase 3: full dataset extraction

After the ten-video pilot passes validation, process the manifest sequentially:

```powershell
python scripts\extract_signals.py --all
```

This creates or resumes one `.npz` per manifest video in `data/signals/` and
checkpoints `data/extraction_report.csv` after each video. Valid artifacts with
matching source hashes are reused. Failed attempts stay in the report with
their error message, and the command exits non-zero if any video failed. Rerun
the same command to retry failures; use `--force` only when all existing
artifacts should be regenerated. The report includes each video ID, relative
path, binary label, method class, signal path, status, and source hash, so
outputs can be joined back to the manifest without using labels as model
inputs.

This phase remains single-worker and sequential; the face-landmarker extractor
has not been made concurrent. Batch extraction produces numerical arrays, not
visualization plots.

## Phase 4: inferred-group splits and signal audit

After full extraction, enrich the manifest with inferred filename-group
candidates, exclude failed extractions from the active splits, and audit the
successful signal archives:

```powershell
python scripts\prepare_phase4.py
python scripts\audit_signals.py
python -m unittest discover -s tests -v
```

`prepare_phase4.py` backs up the prior video-level split once, reports
cross-split inferred-group overlap, and writes grouped splits to
`data/splits.json`. Filename-derived groups are explicitly heuristic and do
not prove cross-label identity matches. `audit_signals.py` writes per-archive
array shapes and quality measures to `data/signal_quality.csv`, prints
deterministic sample statistics, and fits per-region POS normalization using
only the current training IDs in `data/preprocessing.json`. This phase does
not resample or window signals and does not implement or train a classifier.
See [the signal specification](docs/signal_spec.md) for measured dataset
characteristics and unresolved model-input decisions.

## Phase 5: baselines and Transformer

Install the expanded dependencies, then run the metadata shortcut and
classical POS baselines. Both use train for fitting and validation for
reporting; neither reads test:

```powershell
python -m pip install -r requirements.txt
python scripts\run_baselines.py --seed 42 --run-id phase5-baselines
python scripts\train.py --config configs\phase5.json --seed 42 --run-id phase5-transformer --device auto
python scripts\smoke_test.py --seed 42
python -m unittest discover -s tests -v
```

Training checkpoints, configuration, commit hash, and metrics are written to
`runs/<run-id>/` (ignored by git). Training uses the Phase 4 train-fitted
normalizer, creates windows only after assigning each video to its split, and
selects checkpoints using validation video-level AUC. Test-video signal data
is protected by a loader guard and is not loaded unless `--final-eval` is
explicitly provided. Do not use that flag during Phase 5. See [Colab instructions](docs/colab_run.md)
for the Phase 6 training environment setup.

To additionally report validation metrics on strata containing both classes
in train, pass `--metadata-balanced-eval`. Full-validation metrics and early
stopping remain unchanged; the matched metric is diagnostic and should not be
interpreted when its sample or class counts are small. Audit metadata
confounds with:

```powershell
python scripts\audit_metadata_confound.py --seed 42 --run-id phase5b-metadata-audit
```

Phase 5c uses uniformly re-encoded inputs and fixed-count windows. The
re-encode and extraction passes are sequential and resumable; they process
the same 494 extraction-successful source videos, including test-partition
inputs, without scoring or tuning on test:

```powershell
python scripts\reencode_videos.py
python scripts\extract_signals.py --all --manifest data\reencoded\manifest.csv --raw-dir data\reencoded --signals-dir data\signals_v2\signals --report data\signals_v2\extraction_report.csv
python scripts\prepare_v2_data.py
python scripts\audit_signals.py --manifest data\signals_v2\manifest.csv --splits data\signals_v2\splits.json --signals-dir data\signals_v2\signals --out data\signals_v2\signal_quality.csv --preprocessing-out data\signals_v2\preprocessing.json --train-val-only
```

Use `--leave-one-method-out METHOD` with `scripts\train.py` for an additional
validation-only holdout diagnostic. The primary full-validation metrics are
still reported; this option does not grant access to test data. For example,
to hold out `Sora_SYN` on v2 data:

```powershell
python scripts\train.py --data-dir data\signals_v2 --leave-one-method-out Sora_SYN --run-id phase5c-lomo-sora
```
