# Phase 5: Frame quality assessment

Branch `feature/frame-quality` (commit `b69f671`), merged with pull request #18 (2026-12-07). The
"too small" hint was reworded to "Move it closer" with [any-object](../any-object/README.md). **On by default**; `VA_QUALITY=off` turns it off.

Part of Phase 5 was already merged with pull request #8 (Riday): `VA_BEST_FRAME=on` reads the
sharpest of the target's last 8 crops (`vision/best_frame.py`). Its docstring refers to a fuller
frame-quality study (`vision/quality.py`, `research/ocr_quality_study.py` on a branch
`exp/frame-quality-ocr`) that isn't on GitHub. This phase doesn't use or replace it; the two should be
reconciled when that branch is shared.

## 1. Objective

When a reading names nothing, the user heard the same hint whatever the reason ("Product not
confirmed. Show the barcode, or turn the label toward the camera"), even when the camera was
looking at the blank back of the bottle, the room was dark, or the bottle was too far away. In
automatic mode (`VA_AUTO=on`) such crops also used up one of the 4 readings per bottle, and about a
second of OCR each.

## 2. Method

`vision/frame_quality.py`, `assess(crop)` → `Quality` with problems, most important first:

| Problem | Test | Threshold and why | Hint |
|---|---|---|---|
| `too_small` | shorter crop side | < 60 px | "Move it closer" |
| `too_dark` | mean grey level (crop at analysis scale) | < 50 of 255; a label at a quarter of normal brightness measured 54 | "Too dark. Turn on a light" |
| `no_print` | local contrast: 99th percentile of \|grey − 31-px local mean\| | < 18; measured on synthetic crops (camera noise σ 6): every crop with print ≥ 25 (7 lines 132, 1 small line 25, dark label 34, label blurred σ 5 40); blank side, even or shaded, 10.5 | "No print visible. Turn the label toward the camera" |

**Not checked, on purpose**, because the measurements showed no reliable threshold:
- **Blur.** Laplacian variance (`best_frame`'s sharpness) is dominated by camera noise: a blank white
  crop scored 324 and a label blurred with σ 5 scored 325–329, while a sharp label scored 1423–4980
  depending on its size. "Too blurry" can't be a fixed number; `best_frame`'s relative choice (the
  sharpest recent crop) stays.
- **Glare.** The share of clipped (≥ 250) pixels was 0.44 for a white label in bright light without
  glare and 0.29 for a label with a glare spot: higher without glare.

**How it's used**, never blocking a key press:

| Where | Behaviour |
|---|---|
| `i` (foreground or background) | Always reads. If the result names nothing (no VERIFIED label, no CONFIRMED combination) and the crop had a problem, the hint names it: "Product not confirmed. No print visible. Turn the label toward the camera, right." A name is never replaced by a hint. A known barcode with an unclear label still gets the Phase 7 hint ("Barcode remembered, …") |
| Automatic mode | A crop with a problem isn't read: no OCR, no attempt used. The hint (without "Product not confirmed") is spoken once per bottle, and the bottle is read as soon as the crop is fine |
| Recording | `quality` (problems, width, height, mean, contrast) in `presses.jsonl` |

`speech.names_product` treats the three hints as hints, not names.

## 3. Files

| File | Change |
|---|---|
| `vision/frame_quality.py` | new: `assess`, `Quality`, `local_contrast` |
| `vision/speech.py` | `quality_phrase`; the hints added to `NOT_NAMING_PREFIXES` |
| `main.py` | `VA_QUALITY` (default on); `crop_quality` on every crop `i` reads (foreground, best frame, background); the hint when nothing was named; automatic reads skip problem crops |
| `tests/test_frame_quality.py` | new, 13 tests |
| `tests/test_main_integration.py` | the fake camera's bottles now carry a few lines of print (blank bottles are now "no print", as they should be) |

## 4. Tests

Full suite with the FDA cache: 540 passed, 1 skipped; 5 runs in a row without a failure.

- `assess`: labels with 7, 2 or 1 small line, heavily blurred, or at 0.3× size → no problem; blank
  sides, even or shaded → `no_print`; ×0.15 brightness → `too_dark`; 40 × 80 px, empty or missing →
  `too_small` first; grey input.
- Phrases, and that no hint counts as naming a product.
- Real `main.py`: `i` on a blank side still reads once and says "No print visible…"; with
  `VA_QUALITY=off` the generic hint; a dark frame → "Too dark…"; a dark frame whose text still names
  the product → the name; automatic mode says "No print visible…" once without reading, then reads
  and names the bottle as soon as its print shows (one OCR read in total); recorded; a bad value
  stops before the camera opens.

**Cost:** `assess` takes about 1.9 ms for a 350 × 700 crop (development machine), once per reading.

## 5. Limitations

- **Thresholds from synthetic crops only.** Real lighting, real labels and real camera noise may need
  other values; the recorded `quality` metrics are there to check them.
- **No blur or glare detection** (see above). A glary or blurred label still gets the generic hint.
- **One hint**: only the most important problem is said.
