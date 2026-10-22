# Signal specification (Phase 4 audit)

## Verified current extraction format

- Regions, in tensor order: `forehead`, `left_cheek`, `right_cheek`
- `rgb_<region>`: numeric array with shape `(frames, 3)`, RGB channel order
- `rppg_<region>`: numeric array with shape `(frames,)`, POS output
- All three region arrays in a video archive are temporally aligned.
- The archive stores the video's frame rate in `fps`; there is no resampling
  step in the current extractor.
- Effective sampling rate is therefore the recorded video FPS, which varies
  across the dataset. In the 494 extraction-successful videos, FPS ranged from
  24 to 31.579 Hz (median and mode: 30 Hz); 360 videos are 30 FPS and 98 are
  24 FPS. The remaining 36 videos use other rates between 25 and 31.579 FPS.
- Duration is measured as `frames / fps`.
- The extracted clips are 5.5 to 33.133 seconds long (median: 11.167 seconds).
  The per-video measurements and FPS counts are in `data/signal_quality.csv`.

## Phase 4 audit findings

- All 494 extraction-successful signal archives are represented in the
  quality report. Six videos failed extraction and remain in the manifest with
  their errors; they are excluded from the active splits.
- Four archives are flagged because all three regions have a face-detection
  ratio below 0.8: one KlingAI_SYN, two Luma_SYN, and one Sora_SYN. They remain
  in the report and splits rather than being silently removed.
- POS values contain no NaN or Inf samples and no region was flagged as flat.
  RGB arrays contain 8,370 NaN channel values, reflecting frames where no
  finite RGB trace was available; these are counted per archive in the report.
- The active seed-42 splits are grouped by connected components of inferred
  filename tokens and contain 333 train, 79 validation, and 82 test videos.
  The previous video-level split had 58 distinct inferred candidate tokens
  crossing partitions: 30 real `idNN`, 17 fake numeric-index, and 11 fake
  `faNN` candidates. These are filename heuristics, not verified identities.
  No real-to-fake identity mapping is established by the available metadata,
  so cross-label identity leakage cannot be ruled out.
- `AkoolAI_FS` has two test examples and `Kaggle_FS` has two validation
  examples; per-method split counts are recorded in `data/splits.json`.

## Phase 5 model input contract

| Choice | Implemented setting | Status |
|---|---|---|
| Target sampling rate | 30 Hz, SciPy polyphase resampling | Implemented and config-driven |
| Signal type | POS `rppg_*` only | Implemented and config-driven |
| Region order | Forehead, left cheek, right cheek | Implemented and config-driven |
| Tensor shape | `(time, 3 regions)` | Implemented |
| Window length | 10 seconds / 300 samples | Implemented and config-driven |
| Window stride and trailing partial windows | 5 seconds / 150 samples; discard only the trailing partial window | Implemented and config-driven |
| Clips shorter than one window | Reflect-pad one window | Implemented and config-driven |

The configured values are starter choices, not claims of physiological
validity. See the decision table below for options and rationale.

## Phase 5 input decisions

| Decision | Options and trade-offs | Implemented choice |
|---|---|---|
| Target sampling rate and resampling | Preserve each FPS (no resampling; mixed temporal scales); interpolate to 30 Hz (simple, no anti-alias filter); polyphase resample to 30 Hz (anti-alias filtering, modest edge effects) | 30 Hz with SciPy polyphase resampling. The archive FPS is used as the source rate; the target and method are config values. |
| Signal channels | POS rPPG only (compact and physiological focus); RGB traces only (retain color dynamics but larger nuisance variation); both (more information but more parameters and shortcut opportunity) | POS rPPG only, following the original proposal and keeping the first model small. |
| Region order | Fixed extractor order; alphabetic order; configurable arbitrary order (requires checkpoints to preserve channel semantics) | `forehead`, `left_cheek`, `right_cheek`, matching `ROI_NAMES`; explicitly set in config. |
| Window length | Short windows (more samples, fewer cardiac cycles); 10 seconds (about 7–30 cycles in the target band and close to median clip duration); longer windows (more cycles, fewer windows and clips usable) | 10 seconds / 300 samples. Config-driven. |
| Window stride | Non-overlapping 10 seconds (less redundancy); 5 seconds (more training examples but correlated); smaller stride (still more correlation and compute) | 5 seconds / 150 samples. Config-driven. Only complete windows are emitted for clips at least 10 seconds long. |
| Short clips | Drop clips (selection bias); zero/edge/reflect padding (preserve clips but add synthetic samples); variable-length masked attention (more implementation complexity) | Keep the clip and reflect-pad one window when it is shorter than 10 seconds. The policy is explicit in config. Current train/validation clips shorter than 10 seconds are therefore retained. |
| Train normalization weighting | Pool finite frames (long clips contribute more); average per-video statistics (equal video influence but a different fitted parameterization) | Reuse Phase 4 train-only pooled per-frame mean/std exactly, as required; no statistics are refit in Phase 5. |

These choices are starter baselines, not validated physiological or scientific
claims. RGB is not used by the Transformer or the classical rPPG baseline.

## Leakage-safe normalization

`fit_rppg_normalizer` fits one mean and standard deviation per region using
finite POS samples from the supplied training video IDs only. It writes the
training IDs and fitted values to `data/preprocessing.json`. Validation and test
data must use those saved values unchanged; do not refit on either split. The
statistics currently pool finite training frames, so longer clips contribute
more samples. Phase 5 preserves this existing Phase 4 choice; equal-video
weighting is not implemented.

## Quality flags

The audit retains all extraction-successful files and flags, rather than
drops, files with a region face-detection ratio below 0.8, non-finite POS
values, or flat/empty POS signals. Per-file counts and reasons are stored in
`data/signal_quality.csv`.
