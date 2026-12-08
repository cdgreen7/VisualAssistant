# Phase 4: Object tracking

Branch `feature/object-tracking` (commit `44e1777`), on top of `feature/open-food-facts` (2026-12-07). Merged with pull request #13 (2026-12-07); the fix in §6 merged with pull request #15.
**On by default**; `VA_TRACKING=off` turns it off.

## 1. Objective

Several parts of the system ask "is this still the same physical bottle?" and, before this
phase, each answered it with box overlap and colour alone:

| Where | Question | Before Phase 4 |
|---|---|---|
| `vision/best_frame.py` (PR #8) | May the sharpest of the last 8 crops be read? | box IoU ≥ 0.5 and colour |
| `vision/ocr_worker.py` (PR #8) | Is a background reading still for the selected bottle? | box IoU ≥ 0.3 with the box at the press |
| `vision/evidence_memory.py` (Phase 7) | May this label and this barcode be combined? | colour, time, target not missing > 0.5 s |

Box overlap fails both ways. A bottle **moved** across the view during a reading stops
overlapping its old box and is wrongly dropped. A **different** bottle put down in the same
place overlaps and is only caught by colour. `best_frame` and `ocr_worker` were already written
to use a `track_id` on detections when one exists (`same_target`, `_change_reason`), but nothing
produced one.

## 2. Method

`vision/tracker.py`: `Tracker.update(detections, frame)` returns the detections, each copied
with a `track_id`. `main.py` calls it on every frame, right after YOLO, so every later step
sees track ids.

A detection continues an existing track when all of these hold:

| Rule | Value | Why |
|---|---|---|
| Same class | — | A cup never continues a bottle |
| Box overlap with the track's **last** box or its **predicted** box | IoU ≥ `MIN_IOU` = 0.2 | The prediction moves the last box by the track's velocity (smoothed, `VELOCITY_SMOOTHING` = 0.5), capped at one box size, so a bottle carried across the view keeps its id. The last box still counts, so a stalled frame (e.g. a foreground OCR read) can't throw the prediction off |
| Colour | Bhattacharyya distance of `colour_histogram` ≤ 0.9 if the track was seen in the previous frame, ≤ 0.5 after a gap (changed 2026-12-07, see §6) | A different-looking bottle in the same place gets a **new** id |

Pairs are matched greedily, highest overlap first, one detection per track; ties are broken by
track id and detection order, so results are deterministic. Unmatched detections start new
tracks. A track not seen for `MAX_MISSING_S` = 1.0 s (0.5 s before §6) ends, so an object that comes back later
gets a new id. The track's colour histogram is updated every frame, so slow changes (turning a
bottle) keep the id and a sudden change (a swap) doesn't.

**Why not Ultralytics' tracker:** `model.track()` (ByteTrack / BoT-SORT) is part of the already
installed package, but it needs the `lap` package, which Ultralytics installs itself at run time.
That would break constraints 5 (no new requirements) and 6 (no network use when running).

### What uses the track ids

Every use can only make "same bottle" stricter or more accurate; none accepts something the
colour and time checks refuse:

- **best_frame:** the crop history restarts when the selected track changes (its existing rule),
  and still on a colour change.
- **Background reading (`VA_ASYNC_OCR=on`):** `same_target` compares track ids instead of
  boxes. A reading follows its bottle while it moves; it's dropped (TARGET_CHANGED) as soon as
  a different track is selected, including a different bottle swapped in place, before the
  reading even finishes. The colour check at delivery stays as a backstop.
- **Label + barcode memory (Phase 7):** evidence carries the track id it came from and pairs
  only with the same track; colour, 30 s age and 0.5 s missing still apply.
- **Display:** each box shows `#<track id> LEFT/CENTER/RIGHT`.
- **Session recording:** `target.track_id` in `presses.jsonl`.

The OCR result cache in `ocr_worker` (per track id) stays **off** (`cache_s` = 0): reusing a
reading because the track id matches is a separate decision, not part of this phase.

## 3. Files

| File | Change |
|---|---|
| `vision/tracker.py` | new: `Tracker`, `Track`, `iou`, `crop_histogram` |
| `vision/evidence_memory.py` | evidence keeps its `track_id`; a different track gets nothing and is forgotten on `observe` |
| `vision/session_recorder.py` | `summarize_detection` records `track_id` |
| `main.py` | `VA_TRACKING` (default on); `tracker.update` after YOLO; track ids passed to the evidence memory; `#id` on the display |
| `tests/test_tracker.py` | new, 11 tests |
| `tests/test_evidence_memory.py` | 2 tests for track ids |
| `tests/test_main_tracking.py` | new, 5 tests through the real `main.py` |
| `tests/test_main_combined.py` | Riday's in-place-swap test pinned to `VA_TRACKING=off` (it checks the colour backstop, still true), plus a new test for the same swap with tracking |

## 4. Tests

Full suite with the FDA cache: 471 passed, 1 skipped; 5 runs in a row without a failure.

- **Tracker:** one object keeps its id; two objects get two ids in detection order; class must
  match; a different colour in the same box → new id; a slow colour drift keeps the id; an
  accelerating object keeps its id through the prediction (the last jump alone overlaps less
  than `MIN_IOU`); a 0.3 s gap keeps the id, a > 0.5 s gap doesn't; one detection per track;
  inputs not modified; off-frame boxes; no frame → boxes only; a stalled frame after fast
  motion keeps the id (this case was found and fixed while writing the `main.py` test).
- **Real `main.py`:** `#1 RIGHT` / `#2 CENTER` drawn, none with `VA_TRACKING=off`; a bad value
  stops before the camera opens; **a bottle moved 350 px during a background reading keeps its
  reading with tracking, and loses it (TARGET_CHANGED) without**; a bottle swapped in place
  during a reading is dropped as TARGET_CHANGED; label + barcode still pair within one track;
  recordings include the track id.

**Cost** (this development machine, synthetic 1920×1080 frame): `Tracker.update` takes 0.03 ms
for 1 detection and 0.2 ms for 5 (median of 200), mostly the colour histograms. Negligible next
to YOLO.

## 5. Limitations

- **Synthetic tests only.** Not yet tried with a live camera and real hands moving bottles.
- **Look-alike swaps.** A same-class object with similar colours swapped in place within one
  frame keeps the id; colour is the only cue a box tracker has.
- **Occlusion.** A bottle hidden behind a hand for more than 0.5 s comes back with a new id.
  This loses label/barcode pairings and background readings (safe, but annoying).
- **Fixed values.** 0.2, 0.5 and 0.5 s are chosen, not tuned on data.
- **No re-identification.** An object that left and came back is a new track by design.

## 6. Fix after the first real test (2026-12-07)

**Reported:** `b` on a barcode said "Show the front label"; after turning the bottle and pressing
`i`, it said "Show the barcode" again.

**Cause:** the tracker compared hue and saturation between frames. White and grey have almost no
saturation, so their "hue" is noise: as a white barcode side turned to a coloured front, every frame
looked like a different object, the tracker started a new track on each frame, and the label/barcode
memory forgot the barcode. Reproduced in `tests/test_main_turn_bottle.py` before fixing.

**Changes:**

| What | Before | After |
|---|---|---|
| Colour description | hue × saturation (`best_frame.hs_histogram`) | `colour_histogram`: hue × saturation for coloured pixels plus brightness bins for grey/white/black pixels |
| Colour limit when the track was seen in the previous frame | 0.5 | `CONTINUOUS_RESET` = 0.9: a turn is gradual; a swap for a different-coloured object is a jump |
| Colour limit after a gap | 0.5 | 0.5 (unchanged) |
| Track kept while unseen | 0.5 s | `MAX_MISSING_S` = 1.0 s: YOLO often loses a bottle for a moment while it's turned in the hand |

Measured on flat synthetic crops (the hardest case for this comparison): the worst single step of a
white-to-red turn over 4 / 5 / 6 frames is 0.86 / 0.73 / 0.68, so turns of 4 or more frames keep their
track. Swaps white→red, red→blue, white→grey and blue→green are 0.98–1.0, so they still get a new
track. **Trade-offs:** a 3-frame turn (0.97) still starts a new track, which only loses a pairing;
an instant swap between similar colours (red→orange 0.83) is not caught by the tracker (before:
caught at 0.5). Phase 7 (the label must show the barcode record's contents) and Phase 6 (every
reading must agree) still refuse to name evidence that comes from two different products.

The label/barcode memory changed too: see [Phase 7](../phase-07-reconciliation/README.md#fix-after-the-first-real-test-2026-12-07).

## 7. Fix: a read with the video paused ended the track (2026-12-08)

**Reported:** in hands-free mode, holding up a phone gave "Forgot the earlier label reading: a
different object is selected (new track)" and a new reading after every reading, with the track
number climbing (track 41).

**Cause:** a label read without `VA_ASYNC_OCR=on` stops the loop for a few seconds. The tracker only
looked at the clock, so the phone counted as unseen for over `MAX_MISSING_S` (1 s) and its track
ended. Each read therefore produced a new track, and automatic mode reads each new track, so it
never stopped. The same happened to bottles.

**Fix (`vision/tracker.py`):** a track ends only when it is unseen for over 1 s **and** missed in at
least `MIN_MISSED_FRAMES` (3) frames; a pause is one frame. After a pause the stricter after-a-gap
colour limit (0.5) applies, so a different-looking object put there during the read still gets a
new id. Tests: `test_a_paused_loop_does_not_end_the_track`,
`test_a_different_object_after_a_pause_gets_a_new_id`, `test_a_pause_counts_as_one_missed_frame_at_most`.

**Phrase (`vision/speech.py`):** when the text reader found nothing at all, `i` now says "No text
read" instead of "No medicine label read" (which suggested a medicine was expected). "No medicine
label read" remains for text that isn't a medicine label when printed-text reading is off.
Not yet re-tested with the camera.
