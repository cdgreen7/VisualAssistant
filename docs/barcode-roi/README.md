# Barcode from the product crop

Outside the numbered phases (2026-12-06). Covers the proposal item "Barcode decode:
UPC / NDC from the ROI crop" (Caden). Commit `2aa747f`; **merged into `main` with pull request #7 (`672df18`).**

## 1. Objective

Before this change, `b` decoded the **whole frame**. That has three problems:

- **Wrong product.** Any barcode in view was reported, including one on a box in the
  background or on another item in the user's hand. A second barcode also triggered the
  CONFLICT message even when the user meant only one item.
- **Small barcodes missed.** zxing-cpp needs about 2 pixels per bar. A barcode 120 px wide
  in a 1920×1080 frame does not decode (measured on a synthetic UPC-A).
- **Not the proposal's pipeline.** The proposal reads the barcode from the same
  region of interest (ROI) that OCR reads, so the barcode and the label text describe
  the same object. Phase 7 (combining the two) depends on this.

## 2. Method

`scan_detection()` in `vision/barcode_scan.py`, called by `main.py` on `b`:

```
detections -> target (same choice as 'i') -> crop + 15% margin -> enlarge if small
           -> decode_barcodes -> lookup_barcode
```

| Step | Rule | Why |
|---|---|---|
| Target | `selector` if `VA_TARGET_SELECTION` is set, else the highest-confidence `bottle` (identical to `i`) | Barcode and OCR read the same object |
| Margin | Box widened by `CROP_MARGIN` = 0.15 of its width/height on each side, clamped to the frame | YOLO boxes are tight; barcodes often sit at the package edge or wrap around it |
| Enlarging | If the crop's longer side is under `MIN_CROP_SIDE` = 1000 px, bicubic resize by `1000 / side`, at most `MAX_UPSCALE` = 4× | Gives small or distant barcodes enough pixels per bar |
| Coordinates | Barcode boxes are mapped back to frame pixels | Callers never see crop coordinates |
| Fallback | Whole frame if no target is detected, or if the crop holds no decodable barcode | COCO has no "box" class, so medicine cartons are often not detected; nothing is lost compared with before |

The output now starts with where the barcode was read:

```
Read from: selected bottle (CENTER)
Read from: whole frame (no bottle detected)
Read from: whole frame (no barcode in the selected bottle)
```

Unchanged: decoding (`vision/barcode.py`), the FDA lookup and its statuses, and the
rule that a barcode alone is never VERIFIED. `scan_frame()` is kept as it was.

## 3. Files

| File | Change |
|---|---|
| `vision/barcode_scan.py` | `ScanResult`, `expand_box`, `upscale_factor`, `decode_crop`, `scan_detection`, `describe_source`; `format_scan` takes an optional source line |
| `main.py` | `run_barcode_scan(frame, detections)` uses `scan_detection` and prints the source |
| `tests/test_barcode_roi.py` | new, 11 tests |
| `tests/test_main_integration.py` | `BarcodeKeyTests`: `b` in the real `main.py` passes the enlarged crop, then the whole frame, to the decoder |

No new dependencies (OpenCV is already required).

## 4. Tests

`tests/test_barcode_roi.py`, on synthetic 1920×1080 frames with generated UPC-A symbols:

- The selected bottle's barcode is read; another object's barcode is ignored (the whole frame would report both).
- A 120 px barcode fails on the whole frame and decodes from the enlarged crop.
- The margin catches a barcode that extends past the box.
- Reported boxes are in frame pixels.
- Fallbacks: no bottle detected; bottle detected but its crop has no barcode.
- `selector` decides the target, as for `i`.
- The frame is not modified; the output names its source and never says VERIFIED.
- `expand_box` clamping and `upscale_factor` limits.

Full suite: 254 passed, 44 skipped (skips need the full FDA cache).

## 5. Limitations and what is unproven

- **Synthetic only.** Flat, sharp, front-on symbols. Curved bottles, glare, blur and
  angle are untested. The proposal's "decode success rate by angle, glare, distance"
  still needs real photos (see the annotation track in `docs/README.md`).
- **Fixed parameters.** The 0.15 margin and 1000 px target were chosen by reasoning and
  one synthetic size sweep, not tuned on data. Below about 100 px wide, enlarging does not help.
- **One target.** The crop is the one object `i` would read. If target selection picks
  the wrong bottle, the fallback reads the whole frame, which can return the other bottle's
  barcode; `Read from:` shows when that happened.
- **Barcode on a non-bottle.** Cartons fall back to the whole frame, so their barcode is
  read but not tied to a detection.
- **Cost.** Enlarging adds a resize (a few ms); the fallback can mean two decodes. Not timed
  in `research/benchmark.py` yet.
