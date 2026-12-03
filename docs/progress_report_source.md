# LocalPhysFormer progress report (source-evidence pass)

**Scope.** This report was assembled from existing repository files, reports, run logs, signal archives, and Git history. No extraction, training, test-split evaluation, or test-split signal read was performed for this report. Exact source paths are given inline.

## 1. Project overview

**Title:** LocalPhysFormer: rPPG-based deepfake video detection.

**Objective:** Extract pulse-like physiological traces from face videos using MediaPipe facial landmarks/ROIs and the POS algorithm, then classify videos as real or fake with a small temporal Transformer.

The motivation is that a live face contains small, periodic color changes caused by blood-volume changes. These changes are not normally visible as a person watches a video, but they can be estimated from skin-region RGB traces. A manipulation may alter, weaken, desynchronize, or spatially inconsistently reproduce those changes. LocalPhysFormer extracts the signal independently from the forehead, left cheek, and right cheek. POS transforms each region's RGB trace into an rPPG signal, and the Transformer models its temporal pattern. This is a physiological signal-processing hypothesis, not proof that every deepfake disrupts pulse information. The repository evidence establishes an implemented pipeline and validation diagnostics; it does not establish real-world detection performance.

### Technology stack

Versions are specified as minimum/maximum requirement ranges, not as the exact versions used in every run. Exact installed versions are **NOT VERIFIED** from a committed environment lock file.

| Package | Requirement | Source |
|---|---|---|
| Python | **NOT VERIFIED**; existing local venv reports Python 3.13.9 | `.venv/pyvenv.cfg` |
| NumPy | >=1.26,<3 | `requirements.txt` |
| OpenCV | opencv-python >=4.8,<5 | `requirements.txt` |
| SciPy | >=1.11,<2 | `requirements.txt` |
| MediaPipe | >=0.10,<0.11 | `requirements.txt` |
| scikit-learn | >=1.4,<2 | `requirements.txt` |
| PyTorch | >=2.2,<3 | `requirements.txt` |
| Matplotlib | present in local environment; requirement entry **NOT VERIFIED** | local environment only |

### Repository structure

| Path | Purpose |
|---|---|
| `src/localphysformer/` | Package code for manifesting, extraction, preprocessing, data loading, metrics, and models. |
| `src/localphysformer/data/` | Manifest, split, POS-signal audit, normalization, and window dataset helpers. |
| `src/localphysformer/models/` | Transformer, metrics, parameter counting, training, evaluation, and checkpoints. |
| `scripts/` | Command-line entry points for manifests, splits, extraction, audits, baselines, re-encoding, and training. |
| `configs/phase5.json` | Seed, signal, window, model, training, and baseline configuration. |
| `tests/` | Unit tests for extraction helpers, POS/ROI behavior, data rules, metrics, and model behavior. |
| `data/` | Local manifests, splits, preprocessing, reports, and ignored video/signal data. |
| `runs/` | Ignored run logs, checkpoints, smoke reports, and baseline/audit reports. |
| `docs/` | Signal specification, Colab setup, and project handoff/report documentation. |
| `models/face_landmarker.task` | MediaPipe face-landmarker model asset. |

## 2. Implemented pipeline

### Face/ROI extraction and POS

The extractor uses three ROIs in this order: `forehead`, `left_cheek`, `right_cheek`. It records RGB traces with shape `(frames, 3)` and computes one POS rPPG trace per region with shape `(frames,)`. The implementation is in `src/localphysformer/data/extraction.py`, with ROI definitions in `src/localphysformer/data/roi.py` and POS processing in `src/localphysformer/data/pos.py`. The signal specification confirms the order and shapes (`docs/signal_spec.md`). The exact MediaPipe package version is constrained by `requirements.txt` but the run-specific version is **NOT VERIFIED**.

### Re-encoding

Phase 5c's re-encoding report records: 30 FPS, height 480 while preserving aspect ratio, H.264/libx264, CRF 20, `medium` preset, no audio, and sequential resumable processing. Sources: `data/reencoded/reencode_metadata.json` and `scripts/reencode_videos.py`. The report records 494 videos and elapsed time 638.1 seconds (`data/reencoded/reencode_report.csv`/run log evidence).

### Signal archives

Each `.npz` archive contains `fps`, `regions`, `schema_version`, `video_id`, `relative_path`, `source_sha256`, `rgb_forehead`, `rgb_left_cheek`, `rgb_right_cheek`, `rppg_forehead`, `rppg_left_cheek`, and `rppg_right_cheek`. The shape contract is `rgb_*: (frames, 3)` and `rppg_*: (frames,)`; sampling rate is stored in scalar `fps`. The v2 audit reports 412 train/validation archives audited, all at effective 30 FPS, while the full v2 extraction report records 494 successful archives. Sources: `docs/signal_spec.md`, `data/signals_v2/signal_quality.csv`, and `data/signals_v2/extraction_report.csv`.

### Manifest and grouped splits

`build_manifest.py` scans `data/raw/real` and `data/raw/fake/<method>`, records video metadata and hashes, and writes `data/manifest.csv`. The initial split uses seed 42. Phase 4/5 grouping uses connected components of inferred filename tokens: real `idNN`, and fake `_FS` filename tokens for numeric index and `faNN`; this is explicitly heuristic. The active v1 split is documented in `data/splits.json` and has 333 train, 79 validation, and 82 test videos. The original video-level split is backed up in `data/splits_v1_video_level.json`.

### Preprocessing and windowing

Normalization is per-region global z-score fitted from train IDs only (`data/preprocessing.json`; v2 copy: `data/signals_v2/preprocessing.json`). Phase 5c configuration uses target FPS 30, SciPy polyphase resampling, 5-second windows (150 samples), exactly 3 windows per video, evenly spaced from start 0 through the final valid start, and no reflect padding (`configs/phase5.json`, `docs/signal_spec.md`). The current config does not use a fixed stride; the earlier smoke configurations used 10-second windows, 5-second stride, and reflect padding, as recorded in `runs/phase5-smoke/run.json` and `runs/phase5-final-smoke/run.json`.

### Baselines

Metadata-only features include FPS, duration, width, height, aspect ratio, frame count, face-detection ratios, and RGB trace lengths/quality counts; rPPG content is excluded. Models are logistic regression and random forest. The source-only classifier uses `source_dataset` only. Classical rPPG features are per-region dominant frequency in 0.7-3.0 Hz, peak-to-total spectral power, spectral entropy, and cross-region dominant-frequency standard deviation. Classifiers are logistic regression and linear/RBF SVM with class weighting. Source: `scripts/run_baselines.py`, `configs/phase5.json`, and the baseline JSON reports.

### Transformer

The configured model has 2 Transformer encoder layers, 4 attention heads, embedding width 32, feed-forward width 64, dropout 0.2, a learned class token and positional embedding, and a binary linear head. For a 150-sample, 3-channel input, the verified trainable parameter count is **22,177** (`src/localphysformer/models/transformer.py`, configured parameter calculation). The loss is weighted binary cross-entropy with positive weight equal to train-real/train-fake counts. The optimizer is AdamW; learning rate is 0.0003 and weight decay is 0.0001. Early stopping monitors validation video-level AUC with patience 8; checkpoints are `best.pt` and `last.pt`. Sources: `configs/phase5.json` and `src/localphysformer/models/training.py`.

### Controls

Implemented controls include: test split access requires explicit `final_eval=True`/`--final-eval`; DataLoader shuffle uses a seeded `torch.Generator`; heart-rate band is config-controlled at 0.7-3.0 Hz; leave-one-method-out support is available through `--leave-one-method-out METHOD`; train-only normalization; fixed seeds (42 by default); resumable extraction and checkpoint resume; and video-level aggregation by mean window probability. Sources: `src/localphysformer/data/window_dataset.py`, `scripts/train.py`, `scripts/run_baselines.py`, and `src/localphysformer/models/training.py`.

### Data-flow diagram

```text
labeled videos
  -> manifest + hashes + metadata
  -> deterministic/group-aware train/val/test split
  -> MediaPipe landmarks and three facial ROIs
  -> RGB traces per ROI
  -> POS rPPG per ROI
  -> train-only normalization and 30 Hz resampling
  -> three 5-second windows per video
  -> Transformer (train windows)
  -> mean window probability per video
  -> validation metrics / descriptive per-method accuracy
```

## 3. First dataset used

The requested source name, `NetherlandsForensicInstitute/rppg-deepfake-detection` on Hugging Face, is **NOT VERIFIED** anywhere in the repository files inspected. The repository's existing reports verify a first dataset of 500 videos: 290 real and 210 fake, with 12 method/source labels including `real`. Source: `data/stats.json` and `data/stats.md`.

- Total videos: 500.
- Real/fake: 290 real, 210 fake.
- Methods: 12 labels; counts are in `docs/report_tables/method_counts.csv` and `data/stats.json`.
- Duration: min 5.5 s, median 11.1666666667 s, max 33.1333333333 s.
- FPS: min 24.0, median 30.0, max 31.579.
- Resolution: width min 276, median 856, max 1920; height min 164, median 500, max 1920.
- Total dataset byte size: **NOT VERIFIED**. The Colab document reports only the copied signal payload size, not the original video dataset size.
- Active split sizes: 333 train, 79 validation, 82 test (`data/splits.json`).
- Initial extraction report: 484 success, 10 reused, 6 failed (`data/extraction_report.csv`). The six failures were five real CelebDF videos and one Sora_SYN fake; the errors were four ?No face RGB samples were detected for forehead? cases, one ?rPPG signal for forehead has no finite samples,? and one additional no-face-forehead case. Exact records are in `data/extraction_report.csv`.

The generated metadata table intentionally uses train+validation only because test data must not be loaded for this report: `docs/report_tables/metadata_stats_by_class_train_val.csv`.

## 4. Validation-only results

All metrics below are validation metrics. No test metrics are reported. Unless stated otherwise, the baseline reports use 333 train videos for fitting and 79 validation videos for scoring.

### Metadata-only baselines

| Model | AUC | F1 | Accuracy | Balanced accuracy | Signals/scope |
|---|---:|---:|---:|---:|---|
| Logistic regression, before re-encoding | 0.7990777339 | 0.8620689655 | 0.8987341772 | 0.8787878788 | v1 metadata; train/val; `runs/phase5b-metadata-audit/audit.json` |
| Random forest, before re-encoding | 0.9973649539 | 0.9354838710 | 0.9493670886 | 0.9393939394 | v1 metadata; train/val; same source |
| Logistic regression, after re-encoding | 0.7167325428 | 0.3728813559 | 0.5316455696 | 0.5036231884 | v2 metadata; train/val; `runs/phase5c-v2-baselines/baselines.json` |
| Random forest, after re-encoding | 0.9657444005 | 0.9032258065 | 0.9240506329 | 0.9133728590 | v2 metadata; train/val; same source |

Re-encoding reduced the metadata AUCs but did not make the shortcut disappear.

### Source-only classifier

| Classifier | AUC | F1 | Accuracy | Balanced accuracy | Scope |
|---|---:|---:|---:|---:|---|
| Source dataset only | 1.0 | 1.0 | 1.0 | 1.0 | v2 train/val; `runs/phase5c-v2-baselines/baselines.json` |

The metadata audit states that source dataset explains 100.0% of observed train+validation label entropy and has 100.0% purity (`runs/phase5c-metadata-audit/audit.md`).

### Classical rPPG baselines

| Model | AUC v1 | F1 v1 | Accuracy v1 | Balanced accuracy v1 | AUC v2 | F1 v2 | Accuracy v2 | Balanced accuracy v2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.5849802372 | 0.5714285714 | 0.5822784810 | 0.5942028986 | 0.6594202899 | 0.5454545455 | 0.6202531646 | 0.6096837945 |
| Linear SVM | 0.5704874835 | 0.3272727273 | 0.5316455696 | 0.4950592885 | 0.6475625823 | 0.5384615385 | 0.6962025316 | 0.6577733860 |
| RBF SVM | 0.5474308300 | 0.2380952381 | 0.5949367089 | 0.5322793149 | 0.7121212121 | 0.4897959184 | 0.6835443038 | 0.6383399206 |

v1 uses original successful signal archives; v2 uses standardized/re-extracted archives. Both are train-fit/validation-scored and are not test results. Sources: `runs/phase5c-v1-baselines/baselines.json` and `runs/phase5c-v2-baselines/baselines.json`.

### Leakage checks

| Split | Feature | Real mean | Fake mean | Correlation | AUC | Source |
|---|---|---:|---:|---:|---:|---|
| train+val | trace length samples | 389.157 | 381.330 | -0.034 | 0.353 | `runs/phase5c-metadata-audit/audit.md` |
| train+val | windows per video | 3.000 | 3.000 | 0.000 | 0.500 | same |
| train+val | reflect padding samples | 0.000 | 0.000 | 0.000 | 0.500 | same |
| train+val | uses reflect padding | 0.000 | 0.000 | 0.000 | 0.500 | same |

The corresponding train-only and validation-only rows are preserved in the source audit report. These checks use v2 windowing metadata and do not load test data.

### Transformer status

A full Transformer training run on the complete dataset is **NOT VERIFIED / not recorded as run**. Existing smoke logs explicitly label their numbers as not model performance. The latest smoke report records: 16 train-subset videos, 8 validation-subset videos, checkpoint save/resume, video-level aggregation, and a tiny-subset loss decrease from 0.7124958038 to 0.5165789326 over the recorded overfit check. This is a **pipeline check, not performance**. Source: `runs/phase5-final-smoke/smoke_report.json`; it also records `test_split_loaded: false`.

## 5. Problems found and handling

1. **Source confound.** Train+validation source purity was 100.0%, with source-only AUC/accuracy/F1/balanced accuracy all 1.0. This means source can identify the label and makes model scores non-causal. It was documented and retained as a risk; it was not solved by re-encoding. Source: `runs/phase5c-metadata-audit/audit.md`.
2. **Metadata shortcut.** Before re-encoding, metadata LR/RF AUCs were 0.7990777339/0.9973649539. After re-encoding they were 0.7167325428/0.9657444005. Width/aspect ratio remained important. Re-encoding reduced but did not remove the shortcut. Sources: phase 5b/5c reports.
3. **Identity leakage in first split.** The original audit found 58 distinct inferred filename tokens crossing partitions: 30 real `idNN`, 17 fake numeric-index, and 11 fake `faNN`. Group-aware connected-component splitting was implemented, producing the active split. Source: `docs/signal_spec.md`, `data/splits.json`, and `scripts/prepare_phase4.py`.
4. **Short clips versus window length.** The minimum duration was 5.5 s, while the initially considered 6-second window assumption was false. The implementation was changed to 5-second windows at 30 Hz (150 samples), three evenly spaced starts, no padding. Source: `docs/signal_spec.md`, `configs/phase5.json`.
5. **Padding/window-count leakage.** The audit found the intended fixed v2 behavior: exactly 3 windows per video, zero reflect padding, and AUC 0.5 for window count and padding indicators. Source: `runs/phase5c-metadata-audit/audit.md`.
6. **Small per-method counts.** The audit reports small validation counts such as Kaggle_FS with 2 videos and other methods with 3?4 in v2 validation. Per-method results are therefore labeled descriptive/small-n. Source: `runs/phase5c-metadata-audit/audit.md` and `src/localphysformer/models/metrics.py`.
7. **Double compression risk.** The repository records re-encoding with H.264, CRF 20, medium preset and separately records that the ROI+POS extractor was run on the re-encoded videos. Whether the original videos had prior compression and the scientific effect of a second compression pass are **NOT VERIFIED**. Source: `data/reencoded/reencode_metadata.json`.
8. **Re-encoding effect.** Standardization made FPS and height uniform and lowered metadata baseline AUC, but width/aspect ratio and source confounding remained; classical v2 AUCs were higher than v1 for all three classifiers. Sources: `runs/phase5c-metadata-audit/audit.md`, v1/v2 baseline JSON files.

## 6. Decisions and engineering practices

- 30 Hz target with SciPy polyphase resampling: consistent temporal sampling with anti-alias filtering (`configs/phase5.json`).
- POS-only input: keeps the model focused on physiological traces and limits RGB nuisance content (`docs/signal_spec.md`).
- Fixed region order: forehead, left cheek, right cheek, preserving channel semantics (`docs/signal_spec.md`).
- 5-second, 150-sample windows and exactly three evenly spaced windows: fixed model input and equal video contribution without padding (`docs/signal_spec.md`).
- Train-only normalization: prevents validation/test distribution information entering preprocessing (`data/preprocessing.json`, `src/localphysformer/data/preprocessing.py`).
- Test-split guard: test access requires explicit final-evaluation opt-in (`src/localphysformer/data/window_dataset.py`).
- Seeds: 42 by default; random, NumPy, Torch, CUDA, and DataLoader generator controls are implemented (`configs/phase5.json`, `src/localphysformer/models/training.py`).
- Resumable extraction/checkpoints: reports are written per video and model checkpoints include optimizer/config/seed/history (`src/localphysformer/data/extraction.py`, `src/localphysformer/models/training.py`).
- Video-level evaluation: mean probability across windows before metrics (`src/localphysformer/models/metrics.py`).
- Tests: the latest known full suite result is **31 tests passed**, recorded from the prior implementation pass. This report did not rerun tests. The test suite was not run for this report because the request prohibited running the test split and the report relies on existing logs.

## 7. Current conclusion

The repository contains an implemented ROI+POS extraction pipeline, leakage-aware data loading, baselines, and a small Transformer with smoke-tested checkpointing and aggregation. The original dataset has severe source confounding, and metadata-only baselines remain strong after re-encoding. Fixed-count, no-padding windows neutralized the measured window-count/padding shortcut, while trace length showed weak aggregate association. No evidence in the repository establishes real-world deepfake detection performance or source-independent generalization, and full Transformer benchmark training is not recorded.

## 8. Next steps

- Candidate replacement dataset: FaceForensics++ c0 subset - status **NOT VERIFIED** in the repository.
- Backup candidate: Google DeepFakeDetection - status **NOT VERIFIED** in the repository.
- Access request pending/not yet requested: **status unknown**.
- Pre-flight checks: verify license/access, real/fake labels, subject identity metadata, method/source balance, clip duration, FPS, resolution, decodeability, face visibility, and whether real/fake samples share acquisition sources. Build the manifest and inspect source/method cross-tabs before extraction.
- Final-run controls: preserve train-only normalization, group identities where authoritative metadata exists, fixed target FPS/windowing, no test access before final lock, fixed seeds, resumable checkpoints, video-level aggregation, metadata/source shortcut audit, and leave-one-method-out diagnostics.
- Ground-truth pulse validation (UBFC-rPPG or PURE): status **NOT VERIFIED** as planned or completed in repository docs/logs.
- Existing documented workflow: the handoff and Colab setup are in `docs/PROJECT_CONTEXT.md` and `docs/colab_run.md`; signal/window choices are in `docs/signal_spec.md`.

## 9. Visual material for slides

Figures were generated only from existing data. All newly generated figures use train+validation metadata or TRAIN signal archives only. No test signal archive was read. The full-manifest method counts remain available in the CSV table from `data/stats.json`.

| Figure | Caption |
|---|---|
| `docs/figures/class_method_counts.png` | Train+validation counts by real/fake method label; test data not used. |
| `docs/figures/fps_train_val_real_fake.png` | FPS distributions for real and fake videos using train+validation metadata only. |
| `docs/figures/height_train_val_real_fake.png` | Height distributions for real and fake videos using train+validation metadata only. |
| `docs/figures/example_pos_traces_train_only.png` | Six forehead POS traces: three real and three fake, selected from TRAIN only. |
| `docs/figures/baseline_auc_validation.png` | Validation-only AUC comparison for metadata, classical rPPG, and source-only baselines. |

## 10. Git history summary

Phase labels are mapped from commit messages and the repository's documented phases. Commits whose phase cannot be established from the message are marked **NOT VERIFIED**.

| Phase | Hash | Date | Message |
|---|---|---|---|
| Phase 0 | `ce4a4f9` | 2026-09-01 | Initial commit |
| Phase 0 | `b8b6623` | 2026-09-01 | Initial project structure |
| Phase 1 | `40b2a75` | 2026-10-22 | Add dataset manifest and reproducible splits |
| Phase 2 | `9df5a4a` | 2026-10-21 | Add rPPG extraction pipeline, classifier not implemented yet |
| Phase 3/4 | `37c6b06` | 2026-10-22 | Add full dataset extraction and signal audit |
| Phase 5 | `9a74041` | 2026-10-22 | Implement Phase 5 baselines and Transformer |
| Phase 5b | `f3144a3` | 2026-10-22 | Audit metadata shortcuts and add matched evaluation |
| Phase 5c | `fa78f08` | 2026-10-23 | Standardize v2 inputs and add fixed-window evaluation |
| Phase assignment | **NOT VERIFIED** | 2026-09-02 | Add face detection and video processing |
| Phase assignment | **NOT VERIFIED** | 2026-10-14 | add video upload interface |

The full hashes and additional session/checkpoint commits are available from `git log`; the table uses the short hashes for slide readability.

## 11. Open questions and risks

- The original dataset's external name/source is not recorded in the repo; verify the citation and license before presenting it.
- The original video dataset total disk size is not recorded in the inspected reports.
- Exact runtime package versions are not pinned by a lock file.
- Source and identity confounding remain unresolved; filename grouping is heuristic and no known subject IDs were found in the initial manifest.
- Re-encoding may introduce a second compression stage; its effect is not isolated.
- Full Transformer training and a final test evaluation are not recorded.
- The candidate replacement datasets and access status are not recorded.
- UBFC-rPPG/PURE validation is not recorded.
- The first smoke logs use an earlier 10-second/reflect-padding configuration; they are pipeline checks, not evidence for the final 5-second v2 model.

## Verification checklist

- **NOT VERIFIED:** external dataset name/source on Hugging Face; original video dataset byte size; exact run-time package versions; FaceForensics++ access/request status; Google DeepFakeDetection access/request status; UBFC-rPPG/PURE validation status; double-compression scientific effect; full Transformer benchmark training; real-world or source-independent detection performance.
- Created files: `docs/progress_report_source.md`, `docs/report_tables/method_counts.csv`, `docs/report_tables/metadata_stats_by_class_train_val.csv`, `docs/report_tables/split_counts.csv`, `docs/figures/class_method_counts.png`, `docs/figures/fps_train_val_real_fake.png`, `docs/figures/height_train_val_real_fake.png`, `docs/figures/example_pos_traces_train_only.png`, `docs/figures/baseline_auc_validation.png`.
- No code, configuration, raw data, signal archives, or Git history was modified by this report pass. Existing local documentation changes were present before this pass and were not reverted.
- The test split was not loaded or scored; only existing full-dataset metadata statistics from `data/stats.json` were quoted, and newly generated distributions/traces used train/validation metadata or TRAIN signals only.
