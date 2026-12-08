# Phase 8: Final integration and evaluation

Branch `feature/final-evaluation`, on top of `feature/any-object` (2026-12-07). Not yet committed.

## 1. Where Phase 8 stands

**Integration is done.** Every phase is in `main.py`: speech (#9), label + barcode (#10), session
recording (#11), food lookup (#12), tracking (#13), pooling (#14, fix #15), automatic announcements
(#17), frame quality (#18) and reading any object (#19).

**The evaluation needs data that doesn't exist yet:** no recorded sessions, every photo UNREVIEWED,
no profiled runs, no blindfolded trials. This phase builds the step from data to results: one
command that writes the final evaluation report from whatever data exists, and says plainly what
is not measured and how to measure it.

## 2. The report

```bash
python -m research.final_report                     # reads research/results/, writes final-report-<time>.md
python -m research.final_report --init-task-sheet   # creates task_test.csv for the blindfolded test
python -m research.final_report --no-save           # print only
```

**Sources**, all optional, found under `research/results/` (gitignored) unless given:

| Source | Made by | Option |
|---|---|---|
| Recorded sessions | `VA_RECORD=on python main.py` + your `labels.csv` ([session-recording](../session-recording/README.md)) | `--sessions` |
| Photo evaluation | `python -m vision.products.evaluate --labels research/datasets/photos-v1/labels.json --inputs full,truth_crop,yolo_crop --save`, after the photos are annotated and reconciled (Phase 2) | `--evaluation` (default: the newest `evaluation-*.json`) |
| Speed | `VA_PROFILE=on python main.py` (PR #8 profiler CSVs) | `--profiles` |
| Blindfolded test | `task_test.csv`, one row per trial, timed by hand | `--task-sheet` |

**What's in it:** a table with one row per proposal metric:

| Metric | Owner | From |
|---|---|---|
| Detection accuracy (annotated bottles found) | Riday | photo evaluation, best tier available |
| OCR accuracy (all strengths read) | Riday | photo evaluation, `truth_crop` |
| Product identity from photos (VERIFIED correct / false) | Riday | photo evaluation, `yolo_crop` |
| Robustness: label reading by angle / glare / distance / motion | Riday | recorded `i` presses, by condition |
| Speed: FPS and loop time | Riday | profiled runs |
| Barcode decode rate by angle / glare / distance | Caden | recorded `b` presses |
| Lookup hit rate (openFDA / OFF) | Caden | recorded barcodes |
| Identity gain: OCR alone vs OCR + barcode | Caden | recorded `i` presses: label alone, label pooled, app |
| Wrong product names (safety) | Caden | recorded labelled presses |
| Speech latency (press to spoken result) | Caden | recorded speech timings |
| Blindfolded user finds a named item | Caden | task sheet |

Each row is a result with its sample size and evidence tier, or `not measured: <reason>` with the
command that would measure it. Below the table: the full session report, the photo-evaluation
summary at its best tier, each profiled run and the task-test summary.

**Rules** (the project's evaluation rules, unchanged):
- **Nothing is estimated or filled in.** For example, speech latency needs phrases that were actually spoken.
- **Photo tiers are never pooled.** REVIEWED (two people agreed) is primary, SINGLE_REVIEWED is
  exploratory, and UNREVIEWED is never scored. The report uses the best tier available and names it.
- **Intervals only for products, and only with at least 5** (`MIN_PRODUCTS_FOR_INTERVAL`). With fewer
  products a row says "descriptive only".
- **Recorded sessions are single-review truth:** the person testing fills in `labels.csv`.
- **Wrong product names are always shown**, next to the correct ones.
- **A report is never overwritten**, and neither is a task sheet.

### Added to the session report

`research/session_report.py` gained what the final report needs:
- **3b, reading a label by condition:** for each angle, glare, distance, motion and lighting value,
  how often the app and the label alone named the expected product, and how often wrongly (Riday's
  robustness metric).
- **Crop-quality problems** (Phase 5) on the crops that were read.
- **Speech latency split** by key press vs automatic reads.

## 3. Files

| File | Change |
|---|---|
| `research/final_report.py` | new |
| `research/session_report.py` | `identity_by_condition`, `quality_problems`; latency split by trigger |
| `tests/test_final_report.py` | new, 9 tests |

## 4. Tests

Full suite with the FDA cache: 562 passed, 1 skipped; 3 runs in a row without a failure.

- **No data:** all 11 metrics say "not measured" with the command to fix it; `--no-save` writes nothing.
- **With data** (a recorded `main.py` session with tags and profiling, a REVIEWED photo evaluation
  from the evaluator's own fixtures, two task trials):
  - 10 of 11 metrics filled;
  - photo metrics at the REVIEWED tier, with detection counted in bottles;
  - barcode decode and label reading by angle and glare;
  - lookup hits split FDA / food;
  - identity gain (label alone 0/1, app 1/1);
  - 0 wrong names;
  - FPS from the profile;
  - the task summary;
  - speech latency "not measured", because the test speaker never speaks;
  - the task sheet is never overwritten.

## 5. What's left of Phase 8

Collecting the data: a few sessions of at least 5 medicines and some food items, with the
conditions grid; the photo annotation review with Riday; a `VA_PROFILE=on` run with and without
`VA_ASYNC_OCR`; a blindfolded trial. Then run the report. See
[session-recording](../session-recording/README.md) for the test plan.
