# Colab setup for LocalPhysFormer

These are environment-preparation steps for Phase 6. They do not authorize
full multi-seed training or test evaluation in Phase 5.

## 1. Prepare the Drive data folder

Create this layout in Google Drive:

```text
MyDrive/LocalPhysFormer/data/
  manifest.csv
  splits.json
  preprocessing.json
  signals/
    <video_id>.npz
```

Copy exactly these dataset files:

- `data/manifest.csv`
- `data/splits.json`
- `data/preprocessing.json`
- All **494** `data/signals/<video_id>.npz` files whose IDs are listed as
  extraction-successful in `manifest.csv`.

The dataset payload is **17,563,537 bytes (about 16.75 MiB)** total: 98,083
bytes for the manifest, 19,765 bytes for the splits, 8,988 bytes for
preprocessing parameters, and 17,436,701 bytes for the 494 signal archives.
Do not copy `data/raw/`, videos, temporary plots, or local `runs/`. The model
uses the already-fitted train-only parameters from `preprocessing.json`.

## 2. Clone the Phase 5 code branch and mount Drive

In a Colab cell:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Then clone the repository branch used for this implementation:

```bash
!git clone --branch till-rppg-no-model https://github.com/shaswatrajj/semester-project.git /content/semester-project
%cd /content/semester-project
```

Copy the Drive data into the repository's expected data layout:

```bash
!mkdir -p data
!cp -r /content/drive/MyDrive/LocalPhysFormer/data/signals data/signals
!cp /content/drive/MyDrive/LocalPhysFormer/data/manifest.csv data/manifest.csv
!cp /content/drive/MyDrive/LocalPhysFormer/data/splits.json data/splits.json
!cp /content/drive/MyDrive/LocalPhysFormer/data/preprocessing.json data/preprocessing.json
```

The config and requirements are already present in the cloned branch:
`configs/phase5.json` and `requirements.txt`.

## 3. Install dependencies and select the device

```bash
!python -m pip install -r requirements.txt
!python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

In Colab, select **Runtime > Change runtime type > T4 GPU** (or another
available accelerator) for GPU training. The CLI's `--device auto` selects
CUDA when PyTorch reports it available and otherwise uses CPU. Use `--device
cpu` to force CPU.

## 4. Run validation-only baselines and training

The metadata and classical baselines fit on train and report on validation:

```bash
!python scripts/run_baselines.py --data-dir /content/semester-project/data --seed 42 --run-id phase5-baselines
```

For a single training run, write checkpoints directly to Drive so `last.pt`
persists between sessions:

```bash
!python scripts/train.py \
  --config configs/phase5.json \
  --seed 42 \
  --run-id phase6-seed42 \
  --device auto \
  --data-dir /content/semester-project/data \
  --runs-dir /content/drive/MyDrive/LocalPhysFormer/runs
```

Outputs are stored in
`MyDrive/LocalPhysFormer/runs/phase6-seed42/` (`best.pt`, `last.pt`,
`run.json`, `metrics.json`, and epoch logs). Resume a stopped run with:

```bash
!python scripts/train.py \
  --config configs/phase5.json \
  --seed 42 \
  --run-id phase6-seed42 \
  --resume \
  --device auto \
  --data-dir /content/semester-project/data \
  --runs-dir /content/drive/MyDrive/LocalPhysFormer/runs
```

For final evaluation, test-video data must be used only after model selection
and training are complete, by explicitly adding `--final-eval`. Do not use
that flag for baselines, smoke checks, or model selection.
