# Automatic announcements ("speak only when useful")

Branch `feature/auto-announce` (commit `cac48dc`), merged with pull request #17 (2026-12-07).
Part of Phase 8. **Off by default**: `VA_AUTO=on python main.py` (best with `VA_ASYNC_OCR=on`).
Needs tracking (Phase 4, on by default).

Since [objects-and-text](../objects-and-text/README.md), automatic mode also announces objects in
view once ("Cup, left."; `VA_AUTO_OBJECTS=off` to disable) and reads the printed text of
non-medicine labels.

## 1. Objective

The proposal's last unfinished item: "audio that only speaks when it's useful". Until now every
result needed a key press (`i` or `b`), which is hard for a blind user to find, and every press
spoke, even to say what it had already said.

## 2. Method

`vision/auto_announce.py`, `AutoAnnouncer`. `main.py` calls `update()` on every frame without a
key press, with the selected target (its track id), the frame size, the target crop's colours
and whether a background reading is running. It answers what to try now.

**When the assistant acts by itself:**

| Rule | Value | Why |
|---|---|---|
| The target is "steady" | its box centre moves less than `STEADY_MOVE` = 5% of the box diagonal per frame | Someone holding a bottle up to read, not passing it by |
| …and close enough | box ≥ `MIN_AREA` = 2% of the frame | Too small to read |
| …and a real detection | not the centre-of-frame stand-in ([any-object](../any-object/README.md)) | The centre is always "steady" and may be background |
| …and the crop is usable | [Phase 5](../phase-05-frame-quality/README.md): not too small, not too dark, print visible | Otherwise the hint is said once and nothing is read (added with Phase 5) |
| Barcode check | after `STEADY_S`/2, at most every `BARCODE_EVERY_S` = 0.5 s, crop only (no whole-frame fallback) | Cheap: ~30 ms per check measured on a noisy 1080p frame on the development machine |
| Label read | after `STEADY_S` = 0.6 s steady, when nothing is being read | The same path as `i`: silent crop barcode check, pooling (Phase 6), label + barcode (Phase 7) |
| Read again | only after the bottle **changed** (colour distance ≥ `CHANGE_MIN` = 0.12 since the last read: it was turned), at most every `RETRY_S` = 2.5 s, at most `MAX_ATTEMPTS` = 4 per track | No re-reading a bottle that's sitting still; each new view adds to the pooled reading |
| Stop | once a product has been named for this track | Nothing more to say |
| Key pressed | no automatic reads for `MANUAL_HOLD_S` = 2 s | The user is in control |

**What it says** (per track, `allow_speech`):

| Phrase | Automatically |
|---|---|
| Names a product ("Ibuprofen 200 milligrams…", "Barcode: Advil…", "Label and barcode match: …", "Food database: …") | **Once**; then the bottle counts as named |
| A hint ("Product not confirmed…", "Barcode found, product not confirmed. Show the front label", "Label and barcode disagree…", "Barcode remembered, but the label is not clear yet…") | Each distinct hint **once** |
| "Reading.", "Nothing to read in view." (was "No bottle detected."), "No barcode found…", "Reading discarded…", failures, "Product lookup unavailable." | **Never** (printed as `(auto: not spoken: …)`) |

The position at the end ("…, left.") is ignored when comparing, so moving a bottle doesn't repeat
its name. Which phrases name a product is decided by `speech.names_product` (everything except a
fixed list of hint and status openings). Key presses keep their behaviour and always speak.

**Recording:** automatic reads are recorded like key presses (`key` = `i` or `b`) with
`"trigger": "auto"`.

## 3. Files

| File | Change |
|---|---|
| `vision/auto_announce.py` | new: `AutoAnnouncer`, `Decision`, `strip_position` |
| `vision/speech.py` | `names_product`, `NOT_NAMING_PREFIXES`, `NEVER_AUTO_PREFIXES` |
| `main.py` | `VA_AUTO`; `run_auto` each frame; `say()` filters automatic phrases; automatic background reads filtered when their result arrives; `run_barcode_scan` can reuse a scan |
| `tests/test_auto_announce.py` | new, 17 tests |
| `tests/test_main_auto.py` | new, 10 tests through the real `main.py` |

## 4. Tests

Full suite with the FDA cache: 527 passed, 1 skipped; 5 runs in a row without a failure.

- **When:** a steady bottle is read after `STEADY_S` (barcode tried earlier); a moving bottle, a
  too-small box, an untracked target or no target aren't read; nothing while a reading runs; an
  unchanged bottle is never read again; a turned one is; at most 4 reads in a minute of turning
  back and forth; nothing after a name; a key pauses reads for 2 s; each barcode value once per
  track; a new track starts over; the change threshold separates a still bottle (different camera
  noise) from a turned one.
- **What's said:** a name once, even after moving; each hint once; the never-automatic phrases;
  an unknown track; `names_product` on every phrase type.
- **Real `main.py`:** a held-up bottle is named once without a key, and OCR runs once; "not
  confirmed" then turned then named (hint once, then the pooled name); an unchanged bottle is read
  once; a barcode names the product and the label isn't read; off by default; a key press still
  speaks and pauses auto; with background OCR, "Reading." isn't spoken; needs tracking; a bad
  value stops before the camera opens; recordings mark `trigger: auto`.

**Cost:** `update()` with the crop's colour histogram takes about 0.4 ms per frame; a barcode check
about 30 ms every 0.5 s while a bottle is held still (development machine). A label read is the
usual OCR cost, at most 4 per bottle. Without `VA_ASYNC_OCR=on` each one freezes the video
for about a second, as `i` does.

## 5. Limitations

- **Not tried with a person yet.** The values (0.6 s, 5%, 2%, 0.12, 2.5 s, 4) are chosen, not
  tuned. Too eager or too slow will only show in real use and the blindfolded test.
- **One bottle at a time:** the selected target (Phase 3 rule). Other bottles in view aren't announced.
- **No "what's in front of me" for non-bottles.** Only the medicine/food flow is automatic.
- **Hints once per bottle.** If the user didn't hear a hint, a key press repeats it.
- **No sound while reading.** "Reading." is suppressed in auto mode; with synchronous OCR the
  video just pauses.
