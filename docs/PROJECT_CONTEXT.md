# LocalPhysFormer project handoff

This document is for setting up the pushed repository on another computer and
running it on a different labeled video dataset. Commands below use Windows
PowerShell and should be run from the repository root.

## What the project does

LocalPhysFormer extracts RGB traces from three facial regions (forehead, left
cheek, right cheek), converts them to POS rPPG signals, and feeds those signals
to a small temporal Transformer for real/fake classification. The current
implementation includes manifest creation, deterministic train/validation/test
splits, resumable signal extraction, signal audits and train-only
normalization, metadata and classical rPPG baselines, and Transformer training.

The model input is POS rPPG, not RGB: three channels in the order
`forehead`, `left_cheek`, `right_cheek`. The current configuration resamples to
30 Hz and creates three evenly spaced, unpadded windows of 5 seconds (150
samples) per video. Clips shorter than five seconds cannot be used by this
windowing setup.

## Get the code and prepare Python

The project was pushed on branch `till-rppg-no-model`:

```powershell
git clone --branch till-rppg-no-model https://github.com/shaswatrajj/semester-project.git
cd semester-project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use a Python version for which PyTorch and MediaPipe provide compatible
packages; Python 3.11 is a practical starting point. If installation fails,
check the package's supported Python/platform versions before changing
dependency pins. The default device is selected automatically; CPU works, and
CUDA requires a compatible PyTorch/CUDA installation on the host.

Verify the checkout and test environment:

```powershell
git status --short
python -m unittest discover -s tests -v
```

## Put the different dataset in the expected layout

The manifest builder infers labels from the first directory below `data/raw`:

```text
data/
  raw/
    real/
      <real videos, optionally in subfolders>/
    fake/
      <fake method or source name>/
        <fake videos, optionally in subfolders>/
```

Use the exact top-level names `real` and `fake`. Put each fake method/source
under its own folder so its name is retained as the method label. Real videos
may be arranged in subfolders; the real label is always `0` and its method is
recorded as `real`. Supported video extensions are MP4, AVI, MOV, MKV, WebM,
MPEG, MPG, and M4V. Avoid renaming or flattening files if their names encode
identity or source information.

The automatic manifest builder scans video files recursively and records
video ID, relative path, label, method, file hash, FPS, dimensions, frame count,
duration, and readability. It tries to discover subject/source IDs from
recognized CSV/JSON metadata fields or filename tokens. This inference is
heuristic. If the new dataset has an authoritative identity mapping, preserve
it in metadata and inspect the generated manifest; do not assume filename
grouping proves that real and fake videos show the same people.

The raw video files, generated signals, and training runs are gitignored. They
must be copied to the friend's machine separately; cloning the GitHub
repository does not download the dataset.

## Build splits, extract signals, and prepare training data

Start from a clean `data` directory for the new dataset. These commands create
the manifest, initial split, pilot signals, then full signals:

```powershell
python scripts\build_manifest.py
python scripts\dataset_stats.py
python scripts\make_splits.py --seed 42

# Check a balanced ten-video pilot before processing the entire collection.
python scripts\extract_signals.py

# Continue only after inspecting the pilot report/signals.
python scripts\extract_signals.py --all

# Exclude extraction failures and create filename-group-aware splits.
python scripts\prepare_phase4.py --seed 42

# Audit train/validation signals and fit normalization on train only.
python scripts\audit_signals.py --train-val-only

# Check for collection/source shortcuts using only train and validation.
python scripts\audit_metadata_confound.py --seed 42 --run-id otherdata-metadata-audit
```

The extraction step uses the existing ROI + POS algorithm. It saves numeric
`.npz` archives under `data/signals` and checkpoints per-video outcomes in
`data/extraction_report.csv`. Re-running the same full extraction command
reuses valid outputs and retries failures; `--force` regenerates selected
outputs and should be used deliberately. Review failures and the generated
`data/manifest.csv`, `data/splits.json`, `data/signal_quality.csv`, and
`data/preprocessing.json` before training.

`prepare_phase4.py` enriches the manifest and replaces the initial split with
splits that keep inferred filename groups together. It saves a backup of the
previous split. Review its warning and counts: group inference cannot guarantee
identity separation when the dataset lacks reliable identity metadata.

The audit uses only train and validation videos when `--train-val-only` is
passed. The saved normalization parameters are fitted using training IDs only;
never fit normalization on validation or test signals.

## Run baselines and the Transformer

Run the train-fit/validation-report baselines first:

```powershell
python scripts\run_baselines.py --seed 42 --run-id otherdata-baselines
```

Then train the Transformer:

```powershell
python scripts\train.py --config configs\phase5.json --data-dir data --seed 42 --run-id otherdata-transformer --device auto
```

The model and training settings are in `configs/phase5.json`. The current
starting architecture uses a 2-layer Transformer encoder, model width 32,
4 attention heads, feed-forward width 64, and dropout 0.2. Training uses
training videos only for optimization and class weights, validation video-level
AUC for checkpoint selection/early stopping, and aggregates window
probabilities by video. Runs, checkpoints, config snapshots, and metrics are
written to `runs/<run-id>/`, which is ignored by Git. CPU is supported; `auto`
uses CUDA when available.

The train/validation pipeline is the default. Do not add `--final-eval` while
developing or selecting models. The test split should only be opened for a
deliberate final evaluation after model and settings are fixed:

```powershell
python scripts\train.py --config configs\phase5.json --data-dir data --run-id otherdata-final --device auto --final-eval
```

This project is a research baseline, not evidence of cross-dataset
generalization. In the original dataset, source dataset perfectly predicted
the real/fake label in train and validation, and metadata-only models performed
well above chance. A different dataset may have the same confound if authentic
and manipulated videos come from different sources, cameras, codecs, or
collection processes. Run the metadata audit and inspect source/method counts
before interpreting model scores. Per-method metrics can be unstable for
methods with few videos.

## Useful commands

```powershell
# Inspect options before changing the default workflow.
python scripts\build_manifest.py --help
python scripts\extract_signals.py --help
python scripts\audit_signals.py --help
python scripts\run_baselines.py --help
python scripts\train.py --help

# Run the local test suite.
python -m unittest discover -s tests -v
```

See [README.md](../README.md) for phase-by-phase project notes and
[signal_spec.md](signal_spec.md) for the signal and windowing contract.
