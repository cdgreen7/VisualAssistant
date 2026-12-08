# Reading any object, and the centre of the frame

Branch `feature/any-object`, on top of `feature/frame-quality` (2026-12-07). Not yet committed.
The centre fallback is **on by default**; `VA_CENTER_FALLBACK=off` turns it off.

## 1. Objective

Everything read only YOLO detections of class `bottle` (`TARGET_CLASS` in
`vision/identification.py` and `vision/target_selection.py`), the project's first goal being
medicine bottles. But the YOLO model (COCO, 80 classes) has no "box" or "package" class: a medicine
carton, a cereal box or a bag of food is detected as something else (a book, a phone, a remote) or
not at all. `i` then said "No bottle detected" with a box in the user's hand. Only `b` worked,
because it falls back to the whole frame.

## 2. Method

**1. More classes.** `TARGET_CLASSES` = bottle, cup, wine glass, bowl, vase, book, cell phone,
remote: COCO classes a printed label or barcode is commonly on and that are held up to a camera.
People, furniture, screens and the like are still never read. The choice is unchanged: highest
confidence among them (Phase 3's opt-in selectors use the same list).

**2. The centre of the frame when nothing readable is detected.** `main.py` adds a stand-in detection,
`center region`, covering the middle 35% × 60% of the frame (`CENTER_WIDTH`, `CENTER_HEIGHT`: roughly
where something held up at arm's length appears; not measured), with confidence 0.0 and
`"synthetic": True`, so it's never preferred over a real detection. It goes through the tracker like
any object. Its track id follows what's in it: turning an item keeps the id, swapping for another item
gives a new one. So pooling (Phase 6) and label + barcode pairing (Phase 7) work for it too. The
display outlines it with "nothing detected: reading the centre"; speech gives its position as "center".

**3. Automatic mode never reads the centre stand-in.** It's always "steady" and could be a poster on
the wall. Automatic mode reads real detections of all the readable classes.

**Spoken wording.** Phrases no longer assume a bottle: "Nothing to read in view." (was "No bottle
detected."), "Move it closer.", "Reading discarded. Hold it still and try again." Printed pooled
results say "READINGS OF THIS OBJECT". Console messages from pull request #8 ("Reading the bottle at…")
are unchanged.

**Unchanged on purpose:** the safety rules. A product is named only when the matcher (VERIFIED), the
barcode (RESOLVED) or the combination (CONFIRMED) says so, whatever object the text came from. The
Phase 2 evaluator still scores bottle detection on its medicine photo set (`NO_BOTTLE_DETECTED`): that's
a research measurement with its own definitions.

## 3. Files

| File | Change |
|---|---|
| `vision/identification.py` | `TARGET_CLASSES`, `CENTER_CLASS`, `class_set`, `make_center_region`, `with_center_region`; `select_best_detection` takes one class or several |
| `vision/target_selection.py` | eligibility uses `TARGET_CLASSES` ("class is not readable") |
| `vision/barcode_scan.py` | default classes; "no object detected" wording |
| `main.py` | `VA_CENTER_FALLBACK` (default on); stand-in added before tracking; outlined on the display; automatic mode skips it; wording |
| `vision/speech.py`, `vision/frame_quality.py`, `vision/products/aggregate.py`, `vision/auto_announce.py` | wording |
| `tests/test_any_object.py` | new, 12 tests |
| `tests/test_target_selection.py` | its "other class" example was a cup, now readable: changed to a chair |
| `tests/test_main_reconcile.py` | two tests that remove every bottle run with the fallback off (what they test); one new test for a barcode on the centre region |

## 4. Tests

Full suite with the FDA cache: 553 passed, 1 skipped.

- Every readable class is chosen over a person; furniture, screens and people are never read; highest
  confidence among readable classes; a single class still works.
- The stand-in is added only when nothing readable is detected, centred, confidence 0, synthetic; its
  track keeps the id while still and changes when a different item is held up in its place.
- Real `main.py`: a book is read (its exact crop) and named; with nothing detected the centre crop is
  read and named "…, center"; with the fallback off "Nothing to read in view."; `b` reads a barcode held
  in the centre; two `i` presses on the centre are pooled; automatic mode reads a book but never the
  centre; the outline is drawn; a bad value stops before the camera opens; a barcode on the centre
  region isn't combined with a bottle's label.

## 5. Limitations

- **The class list is a guess**, not measured: which COCO class YOLO gives real cartons and bags is for
  recorded sessions to show.
- **The centre box is fixed.** Something held off-centre and not detected is missed or cut.
- **The centre may contain background.** With nothing held up, `i` reads whatever is in the middle
  (Phase 5 says "No print visible" for a plain wall).
- **One object at a time**, as before.
