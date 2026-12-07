# Visual Assistant development documentation

The Visual Assistant helps blind and low-vision users: a camera frame goes through
YOLO object detection, a left/centre/right position, and, on request, EasyOCR
label reading or barcode decoding. The text is then matched against a local copy
of the FDA's over-the-counter drug catalog (openFDA NDC data). `main.py` is the
entry point. This folder records each development phase: what changed, why, how
it was tested and what is still unproven.

## Roadmap and progress

| Phase | Goal | Status |
|---|---|---|
| [1. Matcher safety](phase-01-matcher-safety/README.md) | Restore the improved, more conservative medicine matcher with regression tests | Done. Commit `dffc40d` (`feature/matcher-safety-improvements`); included in pull request #4; not yet in `main` |
| [2. Evaluation baseline](phase-02-evaluation-baseline/README.md) | Reproducible, review-gated measurement of detection, OCR and matching before changing the pipeline | Done. Commit `d86243f` (`feature/evaluation-baseline`), pull request #4 (open) |
| [3. Intelligent target selection](phase-03-target-selection/README.md) | Read the medicine package rather than simply the most confident YOLO bottle (Phase 2 scores this as target selection) | Implemented on `feature/intelligent-target-selection`: the original confidence selection stays the default, and the weighted method is opt-in. In review, not committed. Real-world benefit not yet shown: needs reviewed boxes and intended targets |
| 4. Object tracking | Follow the same physical object from frame to frame | Planned |
| 5. Frame quality assessment | Score frames (sharpness, size, exposure) so OCR runs on usable ones | Planned |
| 6. Multi-frame evidence aggregation | Combine matcher evidence from several frames of one tracked package | Planned |
| [7. Barcode and OCR reconciliation](phase-07-reconciliation/README.md) | Combine barcode lookup and label matching; disagreement must never become VERIFIED | Implemented on `feature/barcode-ocr-reconciliation`, ahead of Phases 4–6. Synthetic tests only; not yet measured on real packages |
| 8. Final integration and evaluation | Bring the phases into `main.py` with speech output; final review-gated evaluation | Planned |

**In parallel (not a phase):** human annotation of the existing photos with the
Phase 2 review workflow, and collection of new photographs and webcam clips. Each
later phase is measured on reviewed data from this track.

Phases 4–6 and 8 are plans, and each gets its own README only once it is implemented.
Restoring reverted research code in any phase (for example earlier tracking or UPC
registry code) needs explicit approval; see the constraints below.

## Changes outside the phases

**zxing-cpp 3.x reports UPC-A as EAN-13 (2026-12-06).** `requirements.txt` doesn't
pin `zxing-cpp`, so a fresh install gets 3.x, which reads a UPC-A symbol as an EAN-13
with a leading `0` (`305730150200` came back as `EAN_13 0305730150200`). Five tests
in `tests/test_barcode.py` and `tests/test_barcode_scan.py` failed. The bars of a
UPC-A and an EAN-13 starting with `0` are identical, so `vision/barcode.py`
(`_format_name`) now reports a valid 13-digit EAN-13 that starts with `0` as `UPC_A`
with 12 digits. That is what zxing-cpp 2.x returned, so both versions give the same
output. Full suite after the fix: 242 passed, 44 skipped (the skips need the full
FDA cache: `python -m vision.products.build_cache`).

**Barcode from the product crop (2026-12-06).** `b` now reads the barcode from the
same object `i` reads (crop with a 15% margin, enlarged when small) instead of the
whole frame, and falls back to the whole frame when there is no detected target or
no barcode in its crop. The output says which it used. Details, tests and limitations:
[barcode-roi/README.md](barcode-roi/README.md).

**Spoken results (2026-12-07).** `main.py` now says the result of `i` and `b`
through the existing Speaker ("Ibuprofen 200 milligrams, center."), including
background readings (`VA_ASYNC_OCR=on`: "Reading." on the press, the result when it
arrives). A product is named aloud only when the matcher says VERIFIED or the barcode
lookup says RESOLVED; anything uncertain is spoken as "not confirmed" with no name.
`VA_SPEECH=0` turns it off. This is the speech part of Phase 8, taken early. Details:
[speech-output/README.md](speech-output/README.md).

**Tests without the deprecated zxing-cpp writer (2026-12-07).** zxing-cpp 3.x deprecates
`write_barcode`, which three test files used to draw barcodes (20 warnings per run).
`tests/barcode_images.py` draws them with `create_barcode` + `write_barcode_to_image`
on 3.x and still uses `write_barcode` on 2.x. Test-only; no warnings remain.

**Session recording for the evaluation (2026-12-07).** `VA_RECORD=on` records every `i`
and `b` press (crops, OCR, label and barcode results, the combination, what was spoken
and when) to `research/results/sessions/`. You fill in the expected product and conditions in
`labels.csv`, and `python -m research.session_report` prints barcode decode rate by
condition, lookup hit rate, identity gain and speech latency. Details and test plan:
[session-recording/README.md](session-recording/README.md).

**Open Food Facts for food barcodes (2026-12-07).** `b` now names food and grocery
barcodes the FDA data doesn't know ("Food database: Honey Nut Cheerios, by General
Mills"), from an offline SQLite lookup built once with
`python -m vision.products.build_food_cache`. FDA results always win; food data never
takes part in medicine identification. Details: [food-database/README.md](food-database/README.md).

## Annotation status (parallel track)

As of 2026-12-06 all 7 photos in `research/datasets/photos-v1` are **UNREVIEWED**,
with no reviewer files yet, so no accuracy metric can be reported. Next steps:

1. Put the photo files back at the paths `labels.json` lists (`VA-photos/converted/IMG_9764.jpg`
   to `IMG_9769.jpg`, and `vision/advil_front.jpg`). They aren't in Git; the reviewer
   tool checks their SHA-256, so they must be the original files.
2. Caden and Riday each annotate every photo on their own, without looking at the
   other's file: `python -m research.annotation_review annotate <id> --reviewer "<initials>"`.
3. `python -m research.annotation_review reconcile` promotes agreeing photos to REVIEWED.
4. Collect more data: at least 5 medicine products, plus planned variations in
   angle, glare, distance and motion for the robustness metrics. Annotate those the same way.

## Coverage of the project proposal

What the class proposal ("Visual Assistant for Low-Vision Users") promised, and
where each item stands (2026-12-06):

| Proposal item | Owner | Status |
|---|---|---|
| OpenCV camera pipeline + FPS | Riday | Done (`main.py`, `vision/camera.py`) |
| YOLO classes, confidence, boxes | Riday | Done (`vision/detector.py`) |
| LEFT / CENTER / RIGHT | Riday | Done (`vision/spatial.py`) |
| ROI cropping + EasyOCR | Riday | Done (`vision/identification.py`, `vision/ocr.py`) |
| Detection, OCR, identity accuracy | Riday | Tools done (Phase 2); no numbers until photos are REVIEWED |
| Robustness: angle, glare, distance, motion | Riday | Not started; needs new photos that vary these |
| Speed: latency / FPS | Riday | Component timings in `research/benchmark.py`; no end-to-end measure |
| Barcode decode (UPC / NDC) from the ROI crop | Caden | Done: `b` reads the selected target's crop, whole-frame fallback ([barcode-roi](barcode-roi/README.md)); tested on synthetic frames only |
| openFDA lookup | Caden | Done (`vision/products/barcode_lookup.py`) |
| Open Food Facts lookup | Caden | Done: offline lookup for barcodes the FDA data doesn't know ([food-database](food-database/README.md)); not yet built from the real export |
| Combining barcode + OCR identity | Caden | Done: `i` and `b` combine label and barcode of the same bottle ([Phase 7](phase-07-reconciliation/README.md)); synthetic tests only |
| Spoken feedback ("Ibuprofen 200 mg, center") | Caden | Done for `i` and `b`, foreground and background ([speech-output](speech-output/README.md)); names a product only when VERIFIED / RESOLVED |
| Speak only when useful | Caden | Partly: speaks only on `i` / `b`, never names unconfirmed products. Automatic, non-repeating announcements need Phases 4–5 |
| Barcode decode rate by angle / glare / distance | Caden | Tooling done ([session-recording](session-recording/README.md)); no sessions recorded yet |
| Lookup hit rate (openFDA / OFF) | Caden | Tooling done for both ([session-recording](session-recording/README.md), [food-database](food-database/README.md)); no sessions yet |
| Identity gain: OCR alone vs OCR + barcode | Caden | Tooling done ([session-recording](session-recording/README.md)); needs recorded sessions of ≥ 5 products |
| Speech latency (item in view to spoken name) | Caden | Tooling done: press → speech start ([session-recording](session-recording/README.md)); no sessions yet |
| Blindfolded user finds a named item | Caden | Procedure and sheet in [session-recording](session-recording/README.md); not run |

## Architectural constraints (apply to every phase)

The approved system is a local Python application:

| Part | Implementation |
|---|---|
| Camera and display | OpenCV (`vision/camera.py`, `main.py`) |
| Object detection | Ultralytics YOLO, `yolo26n.pt` (`vision/detector.py`) |
| Target selection | highest-confidence bottle by default; geometric scoring opt-in (`vision/target_selection.py`) |
| Text reading | EasyOCR (`vision/ocr.py`) |
| Product identification | `ProductMatcher` on the local FDA NDC catalog from openFDA (`vision/products/`) |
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

```
main (d6020fa)
 └─ Phase 1: feature/matcher-safety-improvements (dffc40d)
     └─ Phase 2: feature/evaluation-baseline (d86243f; pull request #4 carries Phases 1 and 2)
         └─ Phase 3: feature/intelligent-target-selection (branched from d86243f)
             └─ Phase 4  object tracking
                 └─ Phase 5  frame quality assessment
                     └─ Phase 6  multi-frame aggregation (uses tracks from 4, frames chosen by 5)
                         └─ Phase 7  barcode and OCR reconciliation
                             └─ Phase 8  final integration and evaluation

Parallel track: annotation (Phase 2 review workflow) and data collection,
needed to measure Phases 3–8 on reviewed data.
```

Merge Phase 1 before Phase 2. Phase 2's diff against `main` otherwise also
contains the matcher commit.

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
