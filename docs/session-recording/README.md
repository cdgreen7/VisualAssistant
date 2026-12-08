# Recording test sessions for the evaluation

Branch `feature/session-recording` (commit `55cdff8`), merged with pull request #11 (2026-12-07). Outside the numbered phases (2026-12-07), on top of Phase 7. Provides the data for the
proposal's evaluation (Caden's part): barcode decode rate by angle / glare / distance,
lookup hit rate, identity gain (OCR alone vs OCR + barcode), speech latency, and support
for the blindfolded task test.

## 1. What it does

`VA_RECORD=on python main.py` records every `i` and `b` press to
`research/results/sessions/<date-time>/` (gitignored: the crops are photographs).

| File | Contents |
|---|---|
| `presses.jsonl` | One line per press: key, target (box, position), OCR text, label result, barcode lookups and where they were read, the label + barcode combination, the phrases queued, timings (press → result, press → speech queued, background submit), crop file names |
| `speech.jsonl` | One line per phrase **actually spoken**, with start and end time (from `TimedSpeaker`) |
| `labels.csv` | One row per press for you to fill in: expected `product_ndc` and `upc`, `angle`, `glare`, `distance_cm`, `motion`, `lighting`, `excluded`, `notes` |
| `crops/` | The crop OCR read (`_label.jpg`), the crop the barcode was read from (`_barcode.jpg`), or the whole frame for a fallback scan (`_frame.jpg`) |

Settings:

- `VA_RECORD_DIR`: another folder (default `research/results/sessions`).
- `VA_RECORD_TAGS`: pre-fills `labels.csv` for every press, e.g.
  `VA_RECORD_TAGS="product_ndc=63981-604 upc=096619355402 angle=0 glare=none distance_cm=30"`.
  Unknown keys stop the app before the camera opens.

Then:

```bash
python -m research.session_report research/results/sessions            # every session
python -m research.session_report research/results/sessions/20261207-* --json report.json
```

### Timing

`TimedSpeaker` (in `vision/speech.py`) subclasses the existing `Speaker` without changing
it: phrases are queued with the press they belong to, and the engine is wrapped to note
when each phrase starts and ends. "Press to speech" is key press → start of the first
spoken phrase, including OCR, matching and the speech queue. Phrases dropped from the
speaker's queue (it keeps at most 2 waiting) are counted as "phrases not spoken". All
times are `time.perf_counter()` differences within one session.

## 2. Test plan

Use real packages. Find each one's product NDC (printed on the label, e.g. `NDC 63981-604-90`
→ `63981-604`) and the digits under its barcode.

**One run per product and condition**, so `VA_RECORD_TAGS` is right for every press:

```bash
VA_RECORD=on VA_RECORD_TAGS="product_ndc=63981-604 upc=096619355402 angle=0 glare=none distance_cm=30" python main.py
```

| Metric | Procedure | Suggested grid |
|---|---|---|
| Barcode decode rate | Barcode toward the camera, press `b` ~5 times, moving slightly between presses | angle 0 / 30 / 60°; glare none / some / strong (desk lamp); distance 20 / 40 / 60 cm; motion still / moving |
| Lookup hit rate | Comes from every decoded barcode; scan as many different medicines (and a few food items) as you can | ≥ 10 products |
| Identity gain | Per product: `i` on the front, turn, `b` on the barcode (and the reverse order) | ≥ 5 products, incl. a store brand and a combination product (e.g. a PM) |
| Speech latency | From every press; for background OCR run once with `VA_ASYNC_OCR=on` too | — |
| Blindfolded task test | See below | 3+ named items, 3+ trials |

After each run, open `labels.csv` and fix anything that was wrong: if the wrong bottle was
in view, set `excluded=yes`; add notes. **Only what you write there counts as truth**; the
report never takes the system's own output as the right answer.

### Blindfolded task test

The app can't judge this one; it's timed by hand. Put 3–5 items on a table, one of them
named (e.g. "ibuprofen"). The blindfolded person uses the app (keys `i` / `b`, by touch)
to find it. Record with `VA_RECORD=on` and keep a sheet:

| trial | person | target item | items on table | found (y/n) | time (s) | wrong item picked first (y/n) | notes |
|---|---|---|---|---|---|---|---|

The session files then show what the app said during each trial.

## 3. The report

`research/session_report.py` prints four sections:

1. **Barcode decode**: `b` presses with an expected `upc`: decoded the expected value /
   another value / nothing, overall and per condition.
2. **Lookup hit rate**: decoded barcodes the FDA data knows (any status except UNRESOLVED),
   else the Open Food Facts lookup, per scan and per distinct barcode, plus the values neither knows.
3. **Identity**: per press, what each signal alone would name and what the app named, as
   correct / **WRONG** / not named. Label alone: a VERIFIED label is correct if the expected
   product is in the named formulation. Label pooled: the same after pooling earlier readings of
   the bottle ([Phase 6](../phase-06-multi-frame/README.md)). Barcode alone: a RESOLVED lookup. App: the CONFIRMED
   combination, else the press's own result, which is what was spoken. **Identity gain** = app
   correct rate − label-alone correct rate on the same `i` presses.
4. **Speech latency**: median, p90, max of press → result and press → speech start, per key,
   foreground/background and key press vs automatic (`trigger: auto`).

Section 3b (added with [Phase 8](../phase-08-final-evaluation/README.md)): reading a label by
condition, and the Phase 5 crop-quality problems on the crops that were read. The final report
(`python -m research.final_report`) puts these together with the photo evaluation, speed and the
blindfolded test.

Presses of one product aren't independent, so a 95% Wilson interval is shown only for
products, and only with at least 5 (`MIN_PRODUCTS_FOR_INTERVAL`, as in Phase 2). With fewer,
the numbers are descriptive only.

## 4. Files

| File | Change |
|---|---|
| `vision/session_recorder.py` | new: `SessionRecorder`, `Press`, `NULL_PRESS`, summaries |
| `vision/speech.py` | `timed_speaker_class()`; `make_speaker(on_spoken=...)` returns a `TimedSpeaker` |
| `main.py` | `VA_RECORD`: one `Press` per `i`/`b`, background readings finish when delivered or discarded; `say()` files phrases under the current press |
| `research/session_report.py` | new: the report |
| `tests/test_session_recorder.py` | new, 9 tests (recorder, tags, timed speaker) |
| `tests/test_session_report.py` | new, 10 tests (metric arithmetic on a hand-made session; `main.py` → session → report end to end, foreground and background; recording off writes nothing; bad tags stop before the camera) |
| `tests/test_main_integration.py` | the fake speaker accepts the new arguments |

Full suite with the FDA cache: 438 passed, 1 skipped; 5 runs in a row without a failure.

## 5. Limitations

- **Truth is single-review.** `labels.csv` is filled in by the person testing. That's
  enough for the course evaluation, but it is the Phase 2 SINGLE_REVIEWED level, not REVIEWED.
- **Conditions are set per run, not measured.** "angle=30" is what you intended. Keep the
  crops to check.
- **Formulation-level correctness for the label.** A VERIFIED label names ingredients, not
  a brand, so it counts as correct when the expected product has that formulation.
- **Recording costs a JPEG write per crop** (a few ms on the key press, not every frame).
- **No speech timing for pyttsx3 errors.** A phrase whose engine call fails isn't reported
  (the Speaker's thread stops, as before).
