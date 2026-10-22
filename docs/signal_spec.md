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

## Proposed model input (not implemented)

| Choice | Proposal | Status |
|---|---|---|
| Target sampling rate | 30 Hz, matching the observed modal and median FPS | Decision needed: choose and validate a resampling/filtering method before use |
| Signal type | Start with POS `rppg_*` only; retain `rgb_*` for inspection or a separately approved comparison | Decision needed: confirm whether RGB traces should also become model channels |
| Region order | Forehead, left cheek, right cheek | Supported by the extractor's `ROI_NAMES` order |
| Tensor shape | `(time, 3 regions)` for a single rPPG stream | Proposed; model input contract not implemented |
| Window length | 10 seconds as a starting candidate, given the observed clip-duration distribution | Decision needed: validate against the task and data; not hard-coded |
| Window stride | 5 seconds as a starting candidate for overlapping training windows | Decision needed: confirm; all windows from a video must inherit its split |
| Clips shorter than one window | Do not silently pad or discard; report them and choose an explicit policy | Decision needed: pad with a mask or skip |

No resampling, windowing, padding, or model tensor creation is performed by this
phase. The values above are proposals only, not claims of physiological
validity.

## Leakage-safe normalization

`fit_rppg_normalizer` fits one mean and standard deviation per region using
finite POS samples from the supplied training video IDs only. It writes the
training IDs and fitted values to `data/preprocessing.json`. Validation and test
data must use those saved values unchanged; do not refit on either split. The
statistics currently pool finite training frames, so longer clips contribute
more samples. Whether to instead weight videos equally is a decision needed
before training.

## Quality flags

The audit retains all extraction-successful files and flags, rather than
drops, files with a region face-detection ratio below 0.8, non-finite POS
values, or flat/empty POS signals. Per-file counts and reasons are stored in
`data/signal_quality.csv`.
