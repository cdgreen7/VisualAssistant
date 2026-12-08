# Phase 6: Multi-frame evidence aggregation

Branch `feature/multi-frame-aggregation` (commit `3880662`), on top of `feature/object-tracking` (2026-12-07).
Not merged. **On by default**; `VA_MULTI_FRAME=off` turns it off. Needs tracking
(Phase 4): without track ids nothing is pooled.

## 1. Objective

One reading often shows only part of a label: the brand in one frame, "200 mg" in the next once
the bottle is turned. Each reading alone stays UNCERTAIN ("Product not confirmed. … turn the
label toward the camera"), even though together they name the product. Before this phase every
`i` press started from scratch.

## 2. Method

**Across presses, not across frames of one press.** EasyOCR takes about a second per read, so
reading several frames per press would make `i` several times slower. Instead, each `i` result
is kept with its track id, and the next `i` on the **same tracked bottle** pools them. To the
user: press `i`, hear "not confirmed, turn the label", turn it, press `i` again. No extra OCR.
(PR #8's best-frame option still chooses which crop each press reads.)

**Which readings are pooled** (`vision/evidence_memory.py`): the last `MAX_READINGS` = 4 raw
readings of the selected track. They're kept only with a track id, and dropped by the same rules
as the Phase 7 evidence: a different track, colours changed past 0.5, older than 30 s, target
missing > 0.5 s.

**How** (`vision/products/aggregate.py`, `aggregate(readings, matcher)`):

1. One reading: returned unchanged.
2. Several: their OCR results are pooled (identical texts counted once, at the highest
   confidence) and matched again with `identification.match_ocr` (matcher + strength guard).
3. The pooled result stays VERIFIED only if:
   - **for a combination product, each amount was read next to its ingredient** in one
     high-confidence line (the guard's strict rule, whatever `VA_STRENGTH_GUARD` says), so an
     amount from one frame is never paired with an ingredient from another; and
   - **every reading that matched anything has the pooled formulation among its own
     candidates**: no reading points at a different product. A reading with no product text
     (NO_MATCH) is neutral.
4. If the pooled result isn't VERIFIED but the current reading alone was, the current reading is
   **downgraded** to UNCERTAIN ("an earlier reading of this bottle disagrees"). A disagreement
   never becomes a named product.
5. Otherwise the pooled result is used (usually fewer candidates than any single reading).

The pooled result is what's spoken, what Phase 7 combines with a barcode, and what's remembered
for `b`. The single reading is still printed first; a `--- N READINGS OF THIS BOTTLE ---` block
follows when readings were pooled.

## 3. Files

| File | Change |
|---|---|
| `vision/products/aggregate.py` | new: `aggregate`, `pool_ocr`, `format_aggregate` |
| `vision/evidence_memory.py` | `remember_reading` / `readings_for` (raw readings per track, at most 4) |
| `main.py` | `VA_MULTI_FRAME` (default on); `announce_label` pools, then combines with a barcode and speaks |
| `research/session_report.py` | new identity signal "label pooled"; the app's `i` result uses it |
| `tests/test_aggregate.py` | new, 11 tests |
| `tests/test_evidence_memory.py` | 3 tests for readings |
| `tests/test_main_multi_frame.py` | new, 6 tests through the real `main.py` |
| `tests/test_main_integration.py` | `Run.ocr_script`: what each fake OCR read returns, in order |

## 4. Tests

Full suite with the FDA cache: 491 passed, 1 skipped; 5 runs in a row without a failure.

- **Pooling helps:** "Motrin IB" then "Ibuprofen 200 mg" (each UNCERTAIN) → VERIFIED; Advil PM
  split across two readings, each amount next to its ingredient → VERIFIED.
- **Never named:** an Advil PM label with the amounts on their own lines, split across readings
  (the matcher alone would accept it as one reading); "Ibuprofen 400 mg" before or after a
  VERIFIED Motrin reading; a famotidine reading of the "same" bottle.
- A reading with no product text is neutral; identical texts count once; only the last 4
  readings are used; inputs aren't modified.
- **Real `main.py`:** two `i` presses on one bottle say "not confirmed", then "Ibuprofen 200
  milligrams, right"; with `VA_MULTI_FRAME=off` or `VA_TRACKING=off` both say "not confirmed"; a
  contradicting earlier reading blocks a name the second reading alone would have given; a bad
  value stops before the camera opens; recordings keep both the single and pooled result, and the
  report counts "label alone" 0/2 vs "label pooled" 1/2 correct.

**Cost:** on the real FDA catalog, pooling three readings takes about 5 ms (this machine). There
are no extra OCR reads.

**Real-catalog check:** three Kirkland ibuprofen label readings pooled are still UNCERTAIN, as
expected: label text can't rule out combination products, so store brands still need their
barcode (Phase 7).

## 5. Limitations

- **Synthetic tests only.** How often real presses get pooled into a name is what the session
  report's "label pooled" row is for; no sessions are recorded yet.
- **Depends on the tracker.** Two different bottles that stay one track (a look-alike swapped in
  place) would have their readings pooled. Rule 3b catches most of that (a reading of another
  product disagrees), but not two products whose readings are each compatible with a third.
- **Fixed values.** 4 readings and 30 s are chosen, not tuned.
- **No automatic reading.** Pooling needs the user to press `i` again; reading new frames by
  itself is the "automatic announcements" work (Phase 8).
