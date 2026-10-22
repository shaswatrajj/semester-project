# LocalPhysFormer

Research project for rPPG-based deepfake video detection. The current implemented
pipeline extracts three facial-region RGB traces and POS rPPG signals; a
classifier and training workflow are not implemented yet.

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
