# Spoken results for `i` and `b`

Branch `feature/speech-output` (commit `e55619b`), merged with pull request #9 (2026-12-07). Outside the numbered phases (2026-12-07), on top of pull requests #7 (barcode from the
crop) and #8 (strength guard, best frame, background OCR). Covers the proposal item
"Spoken feedback: offline TTS, 'Ibuprofen 200 mg, center'" (Caden). Takes the speech
part of Phase 8 early; the rest of Phase 8 (final evaluation) is unchanged.

## 1. Objective

`main.py` printed every result. A blind or low-vision user can't read the console,
so the app needs to say what it found. The threaded `Speaker`
(`vision/audio/speaker.py`) already existed but was not connected to `main.py`.

## 2. What is said

New module `vision/speech.py` turns results into short phrases. `main.py` prints
exactly as before and also says the phrase.

| Event | Spoken |
|---|---|
| Start-up, FDA cache loaded | "Visual assistant ready." |
| FDA cache missing / key pressed without it | "Product lookup unavailable." |
| `i`, **VERIFIED** | "Ibuprofen 200 milligrams, center." |
| `i`, UNCERTAIN | "Product not confirmed. Turn the label toward the camera, center." |
| `i`, NO_MATCH | "No medicine label read, center." |
| `i`, nothing to read | "Nothing to read in view." (was "No bottle detected."; with the centre fallback, [any-object](../any-object/README.md), rarely said) |
| `b`, **RESOLVED** | "Barcode: Advil, ibuprofen 200 milligrams, center." |
| `b`, CANDIDATE / AMBIGUOUS / CONFLICT | "Barcode found, product not confirmed, center." |
| `b`, UNRESOLVED | "Barcode not in the medicine list." (with the food database built: its product, or "Barcode not in the medicine or food lists."; see [food-database](../food-database/README.md)) |
| `b`, two barcodes naming different records | "Barcodes disagree. Product not confirmed." |
| `b`, nothing decoded | "No barcode found. Move closer or turn the package." |
| `i`, not a medicine (NO_MATCH) and text not medicine-like | "Printed text: …" ([objects-and-text](../objects-and-text/README.md)) |
| `o` | "Person, left. Cup, right." or "Nothing detected." |
| `i` or `b` raised an error | "Identification failed." / "Barcode scan failed." |
| `i`: barcode of this bottle remembered, label not clear enough to combine | "Barcode remembered, but the label is not clear yet. Turn the label toward the camera, center." (added 2026-12-07) |
| `b`: label of this bottle remembered, not clear enough to combine | "Barcode found. The label read earlier is not clear enough. Show the front label again, center." (added 2026-12-07) |

With background OCR (`VA_ASYNC_OCR=on`):

| Event | Spoken |
|---|---|
| `i` pressed, reading started | "Reading." |
| Reading finished | the `i` phrase above |
| Reading dropped: bottle left, a different bottle is selected, looks different, too old | "Reading discarded. Hold it still and try again." |
| Reading raised an error | "Identification failed." |
| Reading replaced by a newer `i` press (SUPERSEDED) | nothing; the newer reading speaks |
| `i` pressed again on the same bottle while reading | nothing (already "Reading.") |

**Safety rule: a product is named aloud only for VERIFIED (`i`, after the strength
guard) or RESOLVED (`b`).** The printed output lists candidates for uncertain results,
but a spoken "possibly ibuprofen" is easy to hear as an answer, and for a medicine
that is the costly error. Uncertain results are spoken as "not confirmed" with no name.
Nothing spoken says "verified".

Other choices:

- **Ingredients, not brand, for `i`.** A VERIFIED FORMULATION result can cover many brands
  (Advil and Motrin IB are both ibuprofen 200 mg), so only ingredients and strength are said.
  A RESOLVED barcode points at one FDA record, so its brand is said too.
- **Units spelled out** ("mg/5mL" → "milligrams per 5 milliliters", FDA's "/1" dropped,
  "HCl" → "hydrochloride"), so `say` and pyttsx3 read them the same way.
- **Position** (left/center/right) ends the phrase. For `b` it is said only when the barcode
  came from the selected bottle's crop; a whole-frame fallback has no position.

## 3. Turning it on and off

- On by default. `VA_SPEECH=0 python main.py` turns it off.
- macOS uses the built-in `say`. Other systems need `pip install pyttsx3`. It is not added to
  `requirements.txt` (constraint 5: needs team approval).
- `speech_available()` checks the engine **before** the Speaker starts. Without that check, a
  missing pyttsx3 would crash the Speaker's background thread silently and the app would
  just never talk. `main.py` prints `Speech on.` or `Speech off: <reason>.` at start-up.
- On `q`, `main.py` lets the last phrase finish before exiting.

`vision/audio/speaker.py` is unchanged.

## 4. Files

| File | Change |
|---|---|
| `vision/speech.py` | new: phrases, unit spelling, `make_speaker`, `speech_available`, `shutdown` |
| `main.py` | creates the speaker; `say()` after start-up, `i` (foreground and background), `b`, errors; shutdown on exit |
| `tests/test_speech.py` | new, 15 tests |
| `tests/test_main_integration.py` | a fake speaker for every run of `main.py` (tests never talk; `test_main_realtime` and `test_main_combined` use the same `Run`); `SpeechTests` (3) |
| `tests/test_main_realtime.py` | `BackgroundSpeechTests` (3) |

Full suite without the FDA cache: 338 passed, 47 skipped. The background tests were run 15 times in a row without a failure.

## 5. Tests

- Unit spelling for common FDA strengths; salt names; multi-ingredient phrases.
- VERIFIED → ingredients + position; UNCERTAIN, NO_MATCH, no bottle → no product name.
- RESOLVED → brand + ingredients; CANDIDATE, AMBIGUOUS, CONFLICT, disagreeing barcodes → no product name; no phrase ever says "verified".
- `VA_SPEECH=0`, a missing engine and missing macOS `say` leave speech off without errors.
- In the real `main.py`: start-up says "ready"; `i` on the fixture's Advil text (UNCERTAIN because Advil PM competes) says "not confirmed", not "ibuprofen"; `b` says the no-barcode phrase; with speech off the app still prints results.
- Background OCR: "Reading." then the result; a superseded reading is not announced as discarded; a bottle that left the view is.

## 6. Limitations

- **Store brands were never named.** A Kirkland ibuprofen barcode is CANDIDATE, not RESOLVED,
  and its label text stays UNCERTAIN. Fixed by combining the two in
  [Phase 7](../phase-07-reconciliation/README.md), which also changed two phrases to say which
  side to show next.
- **Still key-driven.** Speech happens only after `i` or `b`. The proposal's "speak only
  when useful" (automatic announcements without repeating) needs automatic triggering, which
  depends on tracking (Phase 4) and frame quality (Phase 5).
- **No speech-latency measure yet.** Proposal metric "time from item in view to spoken name"
  needs an end-to-end timing; `VA_PROFILE` records press-to-result, not press-to-speech.
- **Not tested with a listener.** Wording, speed (`rate=200`) and the blindfolded task test
  are still to be tried with a person.
- **pyttsx3 untested here.** Only the macOS `say` path is used day to day.
