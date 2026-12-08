# Phase 7: Barcode and OCR reconciliation

Branch `feature/barcode-ocr-reconciliation` (commit `5aa9637`), merged with pull request #10 (2026-12-07); on top of `feature/speech-output`. Done
before Phases 4–6 (see §7). Covers the proposal's "Identity gain: OCR alone vs OCR +
barcode" signal (Caden); the measurement itself is not done yet.

## 1. Objective

Many real packages can't be named by either signal alone. A Kirkland Signature ibuprofen
bottle (Costco) was the trigger:

- **Barcode alone: CANDIDATE.** Its UPC (096619355402) is on exactly one FDA label
  (product NDC 63981-604), but Costco's UPCs contain no NDC, so the lookup can't pin a
  package and never reaches RESOLVED. Store brands generally stay CANDIDATE.
- **Label alone: UNCERTAIN.** "KIRKLAND" is part of a labeler (company) name, so it is
  never a distinctive brand word. "Ibuprofen 200 mg" keeps combination products
  (ibuprofen + diphenhydramine, + pseudoephedrine, ...) as candidates, because missing
  ingredients never remove a candidate (OCR may have missed them). On the real
  2026-10-30 export, 10 formulations remain.

Each conservative rule is right on its own. Together the signals are strong: the barcode
names one record, which is single-ingredient ibuprofen 200 mg, and the label shows
ibuprofen 200 mg. The barcode rules out the combination products the label can't.

Roadmap requirement: **disagreement must never become a named product.**

## 2. Method

### 2.1 Combining (`vision/products/reconcile.py`)

`reconcile(label_result, ocr_results, lookups)` → `Reconciliation` with one outcome:

| Outcome | When | Named? |
|---|---|---|
| **CONFIRMED** | The barcode lookups settled on exactly one FDA record R (RESOLVED or CANDIDATE), and either the label is VERIFIED with R in its formulation, or the label is UNCERTAIN, R is in one of its candidates, and that candidate passes checks 1–4 below | Yes: R's brand and ingredients |
| **DISAGREE** | The barcodes on the package name different records, or no label candidate contains any record the barcode points at | **No**, even if the label alone was VERIFIED or the barcode alone RESOLVED |
| **INSUFFICIENT** | No barcode record (UNRESOLVED/undecoded), several records (AMBIGUOUS), no label evidence (NO_MATCH), or the label doesn't show everything R contains | Each signal keeps its own result |

Checks for the UNCERTAIN path (the label alone wasn't enough):

1. Every catalog ingredient of R's formulation was read (none missing, no base name read
   without its salt), and every catalog strength was read.
2. The matcher reported no conflict (e.g. a strength that matches no record).
3. No ingredient or strength evidence came only from an OCR correction ("2oomg").
4. The strength guard (`verification_guard.strength_association_check`) passes on the
   would-be result: no ingredient printed beside a different amount, and for a
   **combination product** each amount read next to its ingredient in one high-confidence
   line. This "strict" pairing applies here whatever `VA_STRENGTH_GUARD` says: the barcode
   settles which product it is, but only the label text can show the label agrees.

For a single-ingredient record, check 4 doesn't require ingredient and amount on one line
("Ibuprofen" and "200 mg" on separate lines is enough): there is only one ingredient
the amount can belong to.

`reconcile` never modifies a `MatchResult` or `BarcodeLookup`, never calls anything
VERIFIED, and runs the guard only on its own would-be result.

### 2.2 Remembering evidence (`vision/evidence_memory.py`)

The front label and the barcode are rarely visible together, so the last label reading
and the last barcode scan of the selected bottle are kept and paired. They are paired
only while plausibly the same package. Evidence is forgotten when:

| Rule | Value | Why |
|---|---|---|
| Older than | `MAX_AGE_S` = 30 s | Time to turn a bottle and press the other key |
| Target missing from view for longer than | `LOST_S` = 0.5 s (checked every frame) | Putting one bottle down and picking up another |
| Target's colours differ by more than | `APPEARANCE_RESET` = 0.5 (Bhattacharyya distance, hue-saturation histogram) | The same test and threshold as `vision/best_frame.py` |
| Same kind of evidence read again | — | Only the newest label and newest barcode are kept |
| Selected target is a different track (since [Phase 4](../phase-04-object-tracking/README.md)) | — | With track ids this replaces the colour and missing-target rules (see the fix below) |

Only a barcode read from the **selected bottle's crop** is remembered or combined. A
barcode from the whole-frame fallback could belong to anything in view.

### 2.3 In `main.py`

- **`i`:** also decodes a barcode in the selected bottle's crop, silently and without
  the whole-frame fallback, and remembers it. When the label result is ready
  (immediately, or when the background reader delivers it with `VA_ASYNC_OCR=on`), it is
  combined with a remembered barcode of the same-looking bottle.
- **`b`:** unchanged output, then the scan is remembered and combined with a
  remembered label reading.
- Every frame: `evidence.observe()` with the selected target's histogram (computed
  only while something is remembered).
- Printed: a `--- LABEL + BARCODE ---` block with the outcome, the reason and, when
  CONFIRMED, the record and its package (or "Package size not established").

### 2.4 Spoken

| Situation | Spoken |
|---|---|
| CONFIRMED | "Label and barcode match: Kirkland Signature Ibuprofen, ibuprofen 200 milligrams, center." |
| DISAGREE | "Label and barcode disagree. Product not confirmed." |
| INSUFFICIENT / nothing to combine | the single result's phrase |
| `i` alone UNCERTAIN (changed) | "Product not confirmed. Show the barcode, or turn the label toward the camera, center." |
| `b` alone CANDIDATE (changed) | "Barcode found, product not confirmed. Show the front label, center." |

The two changed phrases tell the user which side to show next.

## 3. Files

| File | Change |
|---|---|
| `vision/products/reconcile.py` | new: `reconcile`, `Outcome`, `Reconciliation`, `format_reconciliation` |
| `vision/evidence_memory.py` | new: `EvidenceMemory` |
| `vision/barcode_scan.py` | `scan_detection(..., fallback=True)`: `fallback=False` skips the whole-frame read |
| `vision/speech.py` | `combined_phrase`; the two hint phrases above |
| `main.py` | evidence memory, silent crop scan on `i`, `announce_label` (foreground and background), combining on `b`, per-frame `observe` |
| `tests/catalog_with_store_brand.py` | new: the sample catalog plus a Kirkland-style record (copy of Motrin IB with Costco's labeler, NDC 63981-604 and UPC 0096619355402) |
| `tests/test_reconcile.py` | new, 15 tests (2 more run only with the real FDA cache) |
| `tests/test_evidence_memory.py` | new, 8 tests |
| `tests/test_main_reconcile.py` | new, 8 tests through the real `main.py` |
| `tests/test_speech.py` | 2 tests for combined phrases; hint phrases updated |
| `tests/test_main_integration.py`, `tests/test_main_realtime.py` | expected hint phrase updated |

No new dependencies.

## 4. Tests

Full suite without the FDA cache: 371 passed, 49 skipped; 10 runs in a row without a failure.

`tests/test_reconcile.py` (sample catalog + Kirkland-style record):

- Store-brand CANDIDATE barcode + UNCERTAIN label → CONFIRMED, no package. Also with ingredient and amount on separate lines.
- RESOLVED barcode + label → CONFIRMED with the package.
- VERIFIED label (Motrin IB) + Motrin barcode → CONFIRMED; + Advil barcode (RESOLVED alone) → DISAGREE.
- **Never confirmed:** Advil PM barcode + "Ibuprofen 200 mg" (diphenhydramine not read); Advil PM with amounts on their own lines; swapped amounts; "Ibuprofen 400 mg"; a strength read only as "2oomg"; Motrin IB label + Advil barcode (DISAGREE); famotidine label + Advil barcode (DISAGREE); two barcodes naming different records (DISAGREE).
- No barcode record, no label text, no barcode → INSUFFICIENT. Inputs are not modified. The printed output never says VERIFIED.
- With the real cache (skipped without it): the real Kirkland UPC is CANDIDATE → 63981-604; with "KIRKLAND / SIGNATURE / IBUPROFEN TABLETS USP, 200 mg" or "Ibuprofen / 200 mg" → CONFIRMED; with an Advil PM label → not confirmed.

`tests/test_evidence_memory.py`: pairs a same-looking package; refuses a different-looking
one; 30 s expiry; forgotten after the target is missing > `LOST_S`, a brief dropout tolerated;
forgotten when the selected bottle's colours change (and not restored when it comes back);
nothing kept without a histogram or a decoded barcode; newer replaces older.

`tests/test_main_reconcile.py` (real `main.py`, fake decoder printing a chosen barcode on the crop):
`b` then `i` and `i` then `b` → "Label and barcode match: Advil, …"; `i` alone finds the barcode in
the crop (one decode, of the crop only); a different product's barcode → "disagree"; no barcode →
the label phrase; a whole-frame barcode is never combined; evidence forgotten when the bottle
leaves (control run: with the normal `LOST_S` the same script combines); background OCR combines
when the reading arrives.

## 5. Results

None on real data yet. The two `RealCatalogTests` need the 2026-10-30 FDA cache, which
couldn't be downloaded in the development environment (openFDA blocked by its network
allowlist); run them locally. Then try the Kirkland bottle: `b` on the barcode, `i` on the front.

## 6. Limitations

- **Synthetic tests only.** No real photos or camera sessions measured. The proposal's
  "identity gain" (accuracy OCR alone vs OCR + barcode) still needs reviewed photos with
  both the front and barcode of each package.
- **AMBIGUOUS barcodes aren't used.** A UPC listed on several records could be narrowed by
  the label (intersection), but this phase only combines a barcode that settled on one record.
- **Colour pairing is a heuristic.** A look-alike package swapped in place without leaving
  the view isn't detected (the same residual risk as `best_frame`). Turning a bottle can
  change its colours enough to forget the evidence; that only loses a pairing.
  Object tracking (Phase 4) would replace this with a track identity.
- **Fixed values.** 30 s, 0.5 s and 0.5 are chosen, not measured.
- **Brand comes from the barcode.** The record named is the barcode's; the label must
  contain it among its candidates, so a label whose distinctive brand rules it out
  disagrees. A label with no readable brand doesn't check the brand at all.
- **Cost.** `i` adds one crop decode (a few ms, plus an enlarging resize for small crops).
  While evidence is remembered, each frame computes one histogram (~0.1 ms). Not yet in
  `research/benchmark.py`.

## 7. Order and dependencies

The roadmap put Phase 7 after tracking (4), frame quality (5) and multi-frame aggregation
(6). It was done first because the Kirkland case showed store brands can't be named
at all without it, and the speech output depends on it. Where it borrows from those
phases, it says so: same-package pairing uses the `best_frame` colour test until Phase 4
provides track identities, and each side is a single reading until Phase 6 aggregates frames.

## Fix after the first real test (2026-12-07)

Commit `36855fa`, merged with pull request #15 (2026-12-07).

**Reported:** `b` on the barcode, then turning the bottle and pressing `i`, asked for the barcode
again instead of combining.

**Causes and changes** (reproduced first in `tests/test_main_turn_bottle.py`):

1. **The memory compared colours with the crop the evidence came from.** A bottle's barcode side and
   front have different colours, so turning it, which is what the app asks for, forgot the evidence.
   With track ids (the default) evidence now follows its **track**: it's forgotten when another
   track is selected or after 30 s, and colours are not compared. The tracker follows the bottle
   frame by frame instead ([Phase 4 §6](../phase-04-object-tracking/README.md)). Without tracking the
   old colour and 0.5 s rules apply.
2. **The tracker split the turn into new tracks**, fixed in Phase 4 §6.
3. **The wrong hint.** When a barcode was remembered but the label didn't show enough to combine
   (INSUFFICIENT), `i` still said "Show the barcode". It now says "Barcode remembered, but the label
   is not clear yet. Turn the label toward the camera." For `b` with an unclear remembered label:
   "Barcode found. The label read earlier is not clear enough. Show the front label again."
4. **No way to tell why.** `main.py` now prints `Forgot the earlier barcode reading: <reason>.`
   whenever evidence is dropped (new track, older than 30 s, colours changed or nothing selected
   without tracking).

`ocr_worker`'s colour check at delivery and `best_frame`'s history reset (PR #8) still use the
earlier hue-saturation comparison: turning a bottle during a background reading can discard that
reading, and best-frame restarts its crop history. Both are safe (a reading is lost, nothing is
wrongly named) and were left unchanged.
