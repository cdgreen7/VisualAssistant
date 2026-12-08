# Visual Assistant development documentation

The Visual Assistant helps blind and low-vision users. A camera frame goes through YOLO
object detection and object tracking, with a left/centre/right position. On request it
reads the selected bottle's label (EasyOCR, matched against a local copy of the FDA's
over-the-counter drug catalog) or its barcode (FDA catalog, then an offline Open Food Facts
lookup for food), combines label and barcode of the same bottle, and speaks the result.
`main.py` is the entry point. This folder records each piece of work: what changed, why,
how it was tested and what is still unproven.

Status as of 2026-12-08. "Merged" means in `main` on GitHub as of the last fetch.

## Roadmap and progress

| Phase | Goal | Status |
|---|---|---|
| [1. Matcher safety](phase-01-matcher-safety/README.md) | Restore the improved, more conservative medicine matcher with regression tests | **Merged** (`dffc40d`, pull request #4, 2026-11-30) |
| [2. Evaluation baseline](phase-02-evaluation-baseline/README.md) | Reproducible, review-gated measurement of detection, OCR and matching | **Merged** (`d86243f`, pull request #4, 2026-11-30). No accuracy numbers yet: every photo is UNREVIEWED (see Annotation status) |
| [3. Intelligent target selection](phase-03-target-selection/README.md) | Read the medicine package rather than simply the most confident YOLO bottle | **Merged** (`9a52941`, pull request #5, 2026-12-03). Confidence selection stays the default; weighted selection is opt-in (`VA_TARGET_SELECTION`). Real-world benefit not shown |
| [4. Object tracking](phase-04-object-tracking/README.md) | Follow the same physical object from frame to frame | **Merged** (`44e1777`, pull request #13, 2026-12-07). On by default (`VA_TRACKING=off` to disable). Synthetic tests only |
| [5. Frame quality assessment](phase-05-frame-quality/README.md) | Score frames (sharpness, size, exposure) so OCR runs on usable ones | Sharpest-crop selection merged with #8 (Riday, `VA_BEST_FRAME=on`). Size, darkness and "no print visible" checks **merged** with #18 (on by default, `VA_QUALITY=off`): a specific hint, and automatic mode skips such crops. Blur and glare deliberately not checked (no reliable threshold measured). Synthetic tests only |
| [6. Multi-frame evidence aggregation](phase-06-multi-frame/README.md) | Combine matcher evidence from several frames of one tracked package | **Merged** (`3880662`, pull request #14, 2026-12-07). Pools the label readings of repeated `i` presses on one tracked bottle; on by default (`VA_MULTI_FRAME=off`). Synthetic tests only |
| [7. Barcode and OCR reconciliation](phase-07-reconciliation/README.md) | Combine barcode lookup and label matching; disagreement must never become a named product | **Merged** (`5aa9637`, pull request #10, 2026-12-07). Done before Phases 5–6. Checked on the real FDA catalog for the Kirkland ibuprofen case; no real camera sessions measured |
| [8. Final integration and evaluation](phase-08-final-evaluation/README.md) | Bring the phases into `main.py` with speech output; final review-gated evaluation | Integration done. Final report tool **implemented** on `feature/final-evaluation` (`python -m research.final_report`, not yet committed); waiting for data. Before that: speech output is integrated ([speech-output](speech-output/README.md), merged #9), and session recording + report exist ([session-recording](session-recording/README.md), merged #11). Automatic announcements merged with #17 (opt-in `VA_AUTO=on`, [auto-announce](auto-announce/README.md)). No sessions recorded, no final evaluation |

**In parallel (not a phase):** human annotation of the existing photos with the Phase 2
review workflow, and collection of new photographs and recorded sessions.

Every phase now has its README. Restoring reverted
research code in any phase needs explicit approval; see the constraints below.

## Branches and pull requests

Merged into `main`, in order:

| Pull request | Branch | Contents |
|---|---|---|
| #4 (2026-11-30) | `feature/evaluation-baseline` | Phases 1 and 2 |
| #5 (2026-12-03) | `feature/intelligent-target-selection` | Phase 3 |
| #6 (2026-12-03) | `fix/camera-reliability` | Camera start-up and frame capture: clear errors, brief dropouts retried, `VA_CAMERA_INDEX` |
| #7 (2026-12-06) | `feature/barcode-roi` | zxing-cpp 3.x UPC-A fix; barcode read from the product crop ([barcode-roi](barcode-roi/README.md)) |
| #8 (2026-12-07) | `feature/verification-guard-async-ocr` (Riday) | Strength guard, best frame, background OCR, loop profiler (see below) |
| #9 (2026-12-07) | `feature/speech-output` | Spoken results ([speech-output](speech-output/README.md)); tests without the deprecated zxing-cpp writer |
| #10 (2026-12-07) | `feature/barcode-ocr-reconciliation` | [Phase 7](phase-07-reconciliation/README.md) |
| #11 (2026-12-07) | `feature/session-recording` | [Session recording and report](session-recording/README.md) |
| #12 (2026-12-07) | `feature/open-food-facts` | [Open Food Facts lookup](food-database/README.md) |
| #13 (2026-12-07) | `feature/object-tracking` | [Phase 4](phase-04-object-tracking/README.md); docs brought up to date |
| #14 (2026-12-07) | `feature/multi-frame-aggregation` | [Phase 6](phase-06-multi-frame/README.md) |
| #15 (2026-12-07) | `feature/multi-frame-aggregation` | The fix after the first real test (`36855fa`, below) |
| #16 (2026-12-07) | `docs/merged-status` | These docs updated for #9–#15 |
| #17 (2026-12-07) | `feature/auto-announce` | [Automatic announcements](auto-announce/README.md) (`cac48dc`) |
| #18 (2026-12-07) | `feature/frame-quality` | [Phase 5 frame quality](phase-05-frame-quality/README.md) (`b69f671`) |
| #19 (2026-12-07) | `feature/any-object` | [Reading any object and the centre of the frame](any-object/README.md) (`3f2d97e`) |

Not yet merged:

| Branch | Contents |
|---|---|
| `feature/final-evaluation` | [Phase 8 final report](phase-08-final-evaluation/README.md); docs updated for #19 (`3729afc`, pushed, no pull request yet) |
| `feature/objects-and-text` | [Objects, printed text, more product databases](objects-and-text/README.md), on top of `feature/final-evaluation` (`73d34cc`, pushed, no pull request yet) |
| `feature/settings-gui` | [Settings window](settings-gui/README.md) (`python launcher.py`), on top of `feature/objects-and-text`; not yet committed |

## Work outside the numbered phases

**zxing-cpp 3.x reports UPC-A as EAN-13 (2026-12-06, merged in #7).** `requirements.txt`
doesn't pin `zxing-cpp`, and 3.x reads a UPC-A symbol as an EAN-13 with a leading `0`.
`vision/barcode.py` (`_format_name`) reports a valid 13-digit EAN-13 starting with `0` as
`UPC_A` with 12 digits, which is what 2.x returned, so both versions give the same output.

**Barcode from the product crop (2026-12-06, merged in #7).** `b` reads the barcode from
the same object `i` reads (crop with a 15% margin, enlarged when small), and falls back to
the whole frame. [barcode-roi/README.md](barcode-roi/README.md).

**Pull request #8 (Riday, merged 2026-12-07).** Four parts, each documented in its module
docstring (there is no README for it in this folder):
- **Strength guard** (`vision/products/verification_guard.py`): can only downgrade a VERIFIED
  result, e.g. when the label pairs an ingredient with a different amount. `VA_STRENGTH_GUARD`
  = `contradiction` (default) / `strict` / `off`. Every OCR path goes through
  `identification.match_ocr`, so the guard can't be bypassed.
- **Best frame** (`vision/best_frame.py`, `VA_BEST_FRAME=on`): reads the sharpest of the
  target's last 8 clean crops.
- **Background OCR** (`vision/ocr_worker.py`, `VA_ASYNC_OCR=on`): `i` reads on a background
  thread so the video keeps running; stale results are discarded.
- **Loop profiler** (`vision/profiler.py`, `VA_PROFILE=on`): per-frame timings and press-to-result
  times to CSV. `VA_OCR_WARMUP=on` runs one OCR read at start-up.

**Spoken results (2026-12-07, merged #9).** `main.py` speaks `i` and `b` results through the
existing Speaker. A product is named aloud only when VERIFIED (label), RESOLVED (barcode) or
CONFIRMED (label + barcode); otherwise "not confirmed". `VA_SPEECH=0` turns it off.
[speech-output/README.md](speech-output/README.md).

**Tests without the deprecated zxing-cpp writer (2026-12-07, merged #9).**
`tests/barcode_images.py` draws test barcodes with `create_barcode` + `write_barcode_to_image`
on 3.x (`write_barcode` on 2.x). Test-only.

**Session recording for the evaluation (2026-12-07, merged #11).** `VA_RECORD=on` records each
`i`/`b` press (crops, results, what was spoken and when) and a `labels.csv` to fill in.
`python -m research.session_report` prints barcode decode rate by condition, lookup hit rate,
identity gain and speech latency. [session-recording/README.md](session-recording/README.md).

**Fix after the first real test (2026-12-07, merged #15).** `b` then
turning the bottle and `i` asked for the barcode again. The tracker treated each frame of the turn as
a new object (white has no reliable hue), and the label/barcode memory compared colours across the
turn. Now the tracker compares colours in a way that handles white and grey, allows a gradual turn,
and keeps a track through 1 s out of view; the memory follows the track instead of comparing
colours; the hint says what's actually missing; and `main.py` prints why evidence was forgotten.
Details: [Phase 4 §6](phase-04-object-tracking/README.md), [Phase 7](phase-07-reconciliation/README.md).

**Hands-free reads repeated forever (2026-12-08, `feature/settings-gui`, not yet committed).** A
read with the video paused ended the object's track, so each read made a "new object" and was read
again. Tracks now survive a paused loop; "No text read" replaces "No medicine label read" when no
text was found. [Phase 4 §7](phase-04-object-tracking/README.md).

**Settings window (2026-12-08, `feature/settings-gui`, not yet committed).** `python launcher.py`
shows every setting as a checkbox or list, starts and stops `main.py` with them, saves defaults to
`va_settings.json` and shows the matching terminal command. `main.py` is unchanged.
[settings-gui/README.md](settings-gui/README.md).

**Objects, printed text, more product databases (2026-12-07, `feature/objects-and-text`, `73d34cc`,
pushed).** With `VA_AUTO=on`, confidently detected objects are announced once ("Cup, left."),
never people or the room; `o` lists everything in view. A non-medicine label's printed text is read
aloud, never text that looks like a medicine label. `b` also looks barcodes up in Open Beauty Facts
and Open Products Facts when built. [objects-and-text/README.md](objects-and-text/README.md).

**Reading any object (2026-12-07, merged #19).** `i`, `b` and
automatic mode read bottles, cups, bowls, vases, books, phones and remotes (cartons and food packages are
usually detected as one of these), and when nothing readable is detected, `i` and `b` read the centre of
the frame (`VA_CENTER_FALLBACK=off` turns that off). Before, only bottles were read.
[any-object/README.md](any-object/README.md).

**Automatic announcements (2026-12-07, merged #17).** With
`VA_AUTO=on`, the bottle held still in front of the camera is read without a key press: barcode
checks, then the label, read again only after the bottle is turned, at most 4 times. A product name
is spoken once per bottle; each hint once; "Reading." and "nothing found" never. Keys still work and
pause it for 2 s. [auto-announce/README.md](auto-announce/README.md).

**Open Food Facts for food barcodes (2026-12-07, merged #12).** `b` names food barcodes the FDA
data doesn't know, from an offline SQLite lookup (`python -m vision.products.build_food_cache`).
FDA results always win; food data never takes part in medicine identification. Built from the
real export on 2026-12-07: 3,784,476 products. [food-database/README.md](food-database/README.md).

## Annotation status (parallel track)

As of 2026-12-07 all 7 photos in `research/datasets/photos-v1` are **UNREVIEWED**: there are
no reviewer files, and the photo files themselves are not in this clone (they are gitignored).
No accuracy metric from the Phase 2 tools can be reported yet. Next steps:

1. Put the photo files back at the paths `labels.json` lists (`VA-photos/converted/IMG_9764.jpg`
   to `IMG_9769.jpg`, and `vision/advil_front.jpg`). The reviewer tool checks their SHA-256, so
   they must be the original files.
2. Caden and Riday each annotate every photo on their own, without looking at the other's file:
   `python -m research.annotation_review annotate <id> --reviewer "<initials>"`.
3. `python -m research.annotation_review reconcile` promotes agreeing photos to REVIEWED.
4. Collect more data: at least 5 medicine products, with planned variations in angle, glare,
   distance and motion. Recorded sessions ([session-recording](session-recording/README.md)) cover
   the barcode and identity metrics; detection accuracy still needs reviewed photos.

No sessions have been recorded yet (`research/results/sessions/` is empty).

## Coverage of the project proposal

What the class proposal ("Visual Assistant for Low-Vision Users") promised, and where each item
stands on 2026-12-07. "Built" means the code exists and passes its tests; "measured" would mean
numbers from real use, which no item has yet.

| Proposal item | Owner | Status |
|---|---|---|
| OpenCV camera pipeline + FPS | Riday | Built, merged (`main.py`, `vision/camera.py`; reliability fixes in #6) |
| YOLO classes, confidence, boxes | Riday | Built, merged (`vision/detector.py`); track ids added by Phase 4 (merged #13) |
| LEFT / CENTER / RIGHT | Riday | Built, merged (`vision/spatial.py`) |
| ROI cropping + EasyOCR | Riday | Built, merged (`vision/identification.py`, `vision/ocr.py`); sharpest-crop option and background reading in #8 |
| Detection, OCR, identity accuracy | Riday | Tools built (Phase 2); **not measured**: no REVIEWED photos |
| Robustness: angle, glare, distance, motion | Riday | **Not measured.** Barcode decoding by condition is in the session report; label reading and detection by condition are not (no tool yet) |
| Speed: latency / FPS | Riday | Tools built: `VA_PROFILE` (#8) records per-frame loop times and press-to-result; session recording records press-to-speech. **No measurements recorded**, no summary script for the profiler CSVs |
| Barcode decode (UPC / NDC) from the ROI crop | Caden | Built, merged (#7); synthetic tests only |
| openFDA lookup | Caden | Built, merged (`vision/products/barcode_lookup.py`) |
| Open Food Facts lookup | Caden | Built, merged #12 ([food-database](food-database/README.md)); database built from the real export (3.78 M products) |
| Combining barcode + OCR identity | Caden | Built, merged #10 ([Phase 7](phase-07-reconciliation/README.md)); checked on the real FDA catalog for Kirkland ibuprofen |
| Spoken feedback ("Ibuprofen 200 mg, center") | Caden | Built, merged #9 ([speech-output](speech-output/README.md)); not yet listened to with a user |
| Speak only when useful | Caden | Built, merged #17 ([auto-announce](auto-announce/README.md), `VA_AUTO=on`): reads the held-up bottle without a key, names it once, each hint once, never "Reading.". Not tried with a person |
| Barcode decode rate by angle / glare / distance | Caden | Tool built, merged #11 ([session-recording](session-recording/README.md)); **not measured** |
| Lookup hit rate (openFDA / OFF) | Caden | Tool built for both, merged #11/#12; **not measured** |
| Identity gain: OCR alone vs OCR + barcode | Caden | Tool built, merged #11; **not measured** (needs sessions of ≥ 5 products) |
| Speech latency (item in view to spoken name) | Caden | Tool built: key press to speech start; **not measured** |
| Blindfolded user finds a named item | Caden | Procedure and sheet written ([session-recording](session-recording/README.md)); **not run** |

## Architectural constraints (apply to every phase)

The approved system is a local Python application:

| Part | Implementation |
|---|---|
| Camera and display | OpenCV (`vision/camera.py`, `main.py`) |
| Object detection | Ultralytics YOLO, `yolo26n.pt` (`vision/detector.py`) |
| Object tracking | `vision/tracker.py` (box overlap + colour, no extra package); on by default, `VA_TRACKING=off` |
| Target selection | highest-confidence bottle by default; geometric scoring opt-in (`vision/target_selection.py`) |
| Text reading | EasyOCR (`vision/ocr.py`); optional sharpest-crop selection and background reading (`vision/best_frame.py`, `vision/ocr_worker.py`) |
| Product identification | `ProductMatcher` on the local FDA NDC catalog from openFDA, then the strength guard (`vision/products/`); label + barcode combination (`vision/products/reconcile.py`, `vision/evidence_memory.py`) |
| Barcodes | zxing-cpp decoding of the target's crop, whole-frame fallback, FDA catalog lookup, then the offline Open Food Facts lookup for barcodes the FDA doesn't know (`vision/barcode.py`, `vision/barcode_scan.py`, `vision/products/barcode_lookup.py`, `vision/products/food_catalog.py`) |
| Speech | the threaded TTS speaker (`vision/audio/speaker.py`: macOS `say`, otherwise pyttsx3); phrases and set-up in `vision/speech.py` |

Every phase must keep to these rules:

1. **No Qwen, Ollama or other LLM or vision-language model** for identification or
   anything else: no imports, API calls, model loading or runtime dependency.
2. **No Flask, web server, browser interface or JavaScript.**
3. **No restoring reverted experimental code without explicit approval.** The
   integration merged in pull request #2 was reverted in #3. Approved, reviewed
   pieces are restored file by file (`git checkout <branch> -- <path>`), never by
   merging or reverting the revert. Phase 1 (matcher) and Phase 2 (DailyMed pilot,
   trimmed benchmark) are the approved restorations so far.
4. **Production behaviour changes only in a phase that says so**, with tests. Don't
   modify a teammate's implementation (e.g. the speaker, `README.md` content)
   without their agreement; add, don't rewrite.
5. **No new entries in `requirements.txt`** unless a phase needs them and the team
   approves. Evaluation code uses only what the pipeline already installs.
6. **Network use is opt-in and research-only.** Running `main.py`, the tests and the
   evaluator needs no network. Downloads (catalog build, DailyMed `fetch`) are
   explicit commands.
7. **Nothing is shown as VERIFIED unless the matcher's rules are met.** Unreviewed or
   AI-generated annotations are never treated as ground truth (see Phase 2 review levels).
8. **Private data stays out of Git:** photographs, certificates and keys, generated
   results.
9. **Each phase is checked before commit:** a search for excluded technologies, an
   import check, the full test suite, and a `git merge-tree` conflict check against
   `main` and `dev`.

Documents may mention excluded technologies only as history (what was removed and
why), never as part of the current system.

## Phase dependencies

The original plan ran Phases 1 to 8 in order. What actually happened:

```
main
 ├─ #4  Phases 1 + 2 (merged)
 ├─ #5  Phase 3 (merged)
 ├─ #6  camera reliability (merged)
 ├─ #7  barcode from the crop (merged)
 ├─ #8  strength guard, best frame (part of Phase 5), background OCR, profiler (merged)
 ├─ #9  speech output, part of Phase 8 (merged)
 ├─ #10 Phase 7, barcode + label (merged)
 ├─ #11 session recording and report, part of Phase 8 (merged)
 ├─ #12 Open Food Facts lookup (merged)
 ├─ #13 Phase 4, object tracking (merged)
 ├─ #14 Phase 6, multi-frame pooling (merged)
 ├─ #15 fix after the first real test (merged)
 ├─ #16 docs for #9–#15 (merged)
 ├─ #17 automatic announcements, part of Phase 8 (merged)
 ├─ #18 Phase 5 size / darkness / no-print checks (merged)
 ├─ #19 any label-carrying object, centre of the frame (merged)
 └─ feature/final-evaluation: Phase 8 final report (not yet merged)
     └─ feature/objects-and-text: objects, printed text, more databases (pushed, not merged)
         └─ feature/settings-gui: settings window (not yet committed)

Still to do: the data for Phase 8 (recorded sessions, photo review, a profiled run, a blindfolded
trial), then `python -m research.final_report`. Reconcile Phase 5
with Riday's frame-quality study when its branch is shared.
Parallel track: annotation (Phase 2 review workflow) and recorded sessions.
```

Phase 7 was done before 4–6 because store-brand products (the Kirkland case) couldn't be
named at all without it. It borrowed the colour test from `best_frame` for "same bottle";
Phase 4 now adds track ids to that test.

## Related documents

- [research/EVALUATION.md](../research/EVALUATION.md): evaluation tools, metrics and reproducibility (reference)
- [research/datasets/photos-v1/README.md](../research/datasets/photos-v1/README.md): real photographs and the human-review steps
- [research/datasets/dailymed-pilot/README.md](../research/datasets/dailymed-pilot/README.md): official label artwork pilot

## Background

Phase 1 started from a read-only audit of the `main`, `dev` and
`Visual-assistant-research` branches. The research branch had been merged into
`main` (pull request #2) and then reverted (#3), so its commits are already in
`main`'s history while their changes are not. `git merge` of that branch does
nothing. Each phase therefore restores selected files with
`git checkout origin/Visual-assistant-research -- <paths>` and reviews them
individually. The web application and the Qwen vision-language model from that
branch are deliberately not brought back.
