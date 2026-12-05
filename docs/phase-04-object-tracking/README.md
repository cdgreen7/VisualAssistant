# Phase 4: Object tracking

Branch `feature/object-tracking`, branched from `main` (`ce4fc03`). Not yet committed.
`main.py`'s default behaviour is unchanged: tracking is off unless `VA_TRACKING=on`.

## 1. Objective

Follow the same physical object from frame to frame, so the target chosen in Phase 3
stays stable instead of being re-chosen in every frame. Later phases (frame quality,
multi-frame aggregation) need to know which frames show the same package.

## 2. Previous implementation and its limits

`main.py` handled every frame on its own. With two bottles of similar confidence the
choice could flip between frames, so which bottle `i` read depended on the frame the key
happened to land on. Nothing linked a box in one frame to a box in the next.

## 3. Method

**Association** (`IoUTracker`). A detection can extend a track when
`IoU(track's last box, detection) ≥ 0.3`. Pairs are assigned greedily, highest IoU first,
one detection per track. Only valid `bottle` detections are tracked (the same validation
as Phase 3). Detections are never edited or re-thresholded.

| Rule | Behaviour |
|---|---|
| Ambiguity | A rival pair (sharing the track or the detection) within 0.1 IoU: every track involved ends, and the detections involved get new IDs |
| Missed frames | A track survives 10 consecutive frames without a detection, then ends |
| IDs | Never reused, including after a reset |
| Frame size change | All tracks are dropped |

**Target lock** (`TargetFollower`). It uses whichever selector `main.py` is configured with
(`confidence` by default, or any Phase 3 method).

| Situation | Target |
|---|---|
| Nothing locked | The selector's choice, immediately |
| Locked track detected | Kept |
| Locked track alive but not detected | None. `i` reads nothing and says so; no other bottle is substituted |
| Locked track ended | The selector's choice among what is visible, in the same frame |
| Selector prefers one other track for 15 consecutive frames | Switch to it |

The four thresholds (0.3, 0.1, 10, 15) are experimental starting values, **not fitted or
validated**. They are counted in frames, so their duration depends on the frame rate.

**Why not an existing tracker.** Ultralytics' built-in trackers need an extra package
(`lap`), which would be a new requirement (rule 5). The earlier tracking code on the
research branch was not restored or reused (rule 3). A box-overlap tracker is small,
deterministic and easy to inspect.

## 4. Changes and files

| File | Status | Purpose |
|---|---|---|
| `vision/tracking.py` | new | `IoUTracker`, `TargetFollower`, `describe`. Pure Python; no new dependency |
| `main.py` | modified | Opt-in `VA_TRACKING=on`: updates the follower every frame, labels tracks `#n` / `TARGET #n` on the display copy, and `i` reads the tracked target. An unknown value stops before the camera opens |
| `research/tracking_study.py` | new | Synthetic sequences, crossing sweep, optional descriptive run on a video file |
| `research/benchmark.py` | modified | Latency component `tracking` |
| `tests/test_tracking.py` | new (26 tests) | Association, ambiguity, missed frames, target lock, edge cases, study |
| `tests/test_main_integration.py` | modified (+6 tests) | The real `main.py` with tracking off and on, mocked camera, YOLO and OCR |
| `tests/test_benchmark.py` | modified | The new component in the expected list |

Not changed: `identification.py`, target selection, `ProductMatcher`, EasyOCR, the YOLO
model and threshold, barcode code, speaker, camera capture and `requirements.txt`.

## 5. Usage

```sh
VA_TRACKING=on python main.py                                   # with the default selection
VA_TRACKING=on VA_TARGET_SELECTION=weighted python main.py      # with a Phase 3 method
python -m research.tracking_study                               # synthetic sequences and sweep
python -m research.tracking_study --video clip.mov --save       # a local clip, descriptive only
```

## 6. Measured results (2026-12-03)

**Synthetic sequences** (confidence selection). Objects and intent are defined by each
hand-written sequence, so this shows behaviour, not accuracy. "Read" is the number of
frames in which the intended object / another object / nothing would be read; "changes"
counts how often the object being read changes.

| Sequence | Frames | Per-frame read | Changes | Tracked read | Changes |
|---|---|---|---|---|---|
| steady | 40 | 40/0/0 | 0 | 40/0/0 | 0 |
| confidence flicker between two bottles | 40 | 20/20/0 | 39 | 40/0/0 | 0 |
| target undetected for 5 frames | 40 | 35/5/0 | 2 | 35/0/5 | 0 |
| target undetected for 25 frames | 70 | 45/25/0 | 2 | 31/29/10 | 2 |
| confident distractor for 6 frames | 40 | 34/6/0 | 2 | 40/0/0 | 0 |
| user moves to another bottle | 60 | 60/0/0 | 1 | 46/14/0 | 1 |
| two bottles cross (one timing) | 41 | 41/0/0 | 0 | 41/0/0 | 0 |
| fast motion | 30 | 30/0/0 | 0 | 15/0/15 | 0 |
| bottle swapped in the same place | 40 | 20/16/4 | 1 | 20/16/4 | 1 |

- **Where it helps:** flicker, short dropouts and brief distractors.
- **Where it is worse than per-frame selection:**
  - After a long dropout it locks the other bottle and holds it for 15 frames after the target returns (29 wrong frames against 25).
  - A real change of target is followed 14 frames late.
  - Fast motion leaves half the frames with nothing to read.
- **Where it makes no difference:** a bottle swapped in place keeps the same ID, so one track covers two objects.
- With `--selection weighted` only the flicker and distractor rows change: per-frame selection already reads the intended bottle there.

**Crossing sweep.** The single crossing sequence above produces no mixed track, but that
is luck of timing. Over 1600 scripted crossings (40 speeds from 5 to 200 px per frame,
box width 220 px, several timings), one track ID ended up on both bottles in:

| Vertical offset of the second bottle | Runs with a mixed track |
|---|---|
| 0 px | 310 of 400 |
| 40 px | 260 of 400 |
| 100 px | 205 of 400 |
| 200 px | 128 of 400 |

The ambiguity rule catches near-ties only. When the other bottle's new box overlaps a
track's last box clearly better than the track's own object does, the ID moves across.
The sweep is geometric: it has both boxes detected throughout, while a real detector may
lose the hidden bottle. Real-world frequency is unknown.

**Latency** (`research/benchmark.py`, `tracking`, 6 bottles and 4 other detections, 200
warm calls, Apple M4 Pro, two runs): warm median 0.03 ms, p95 0.03 ms, maximum 0.04 ms.

**Real YOLO.** `--video` was run on a 60-frame clip made by shifting one local 1080p
still. It ran to the end, but YOLO found no bottle in it, so **tracking has not been
exercised on real detections**.

## 7. Testing

```sh
.venv/bin/python -m unittest discover -s tests
```

Results (2026-12-03): 312 tests; **263 passed, 5 failed, 44 skipped**.

- **The 5 failures also happen without this phase** (same 5 on `main` before any change), in
  `test_barcode` and `test_barcode_scan`. With zxing-cpp 3.2.1 a UPC-A barcode is reported
  as `EAN_13` with a leading zero. `requirements.txt` doesn't pin a version.
- **The 44 skips** need the full openFDA catalog, which isn't built on this machine. For the
  same reason `research.dailymed_pilot verify` could not run.
- **zxing-cpp was missing from `.venv`**; it was installed into a temporary directory for
  these runs. Run `pip install -r requirements.txt` to add it.
- All 44 tests in `tests.test_tracking` and `tests.test_main_integration` pass.

**Checks:** no excluded technologies in the new or changed code; imports succeed;
`git merge-tree` of the working tree against `main` and `origin/dev` reports no conflicts.

## 8. Limitations and what remains unvalidated

- **A track ID is not proof of identity.** IDs can swap when bottles cross, and a different
  bottle put where one just was inherits its ID. There is no appearance model.
- **No motion model.** Fast hand movement or a low frame rate breaks tracks.
- **OCR pauses the loop.** After `i`, the scene may have changed a lot before the next
  frame, and only box overlap decides whether the track continues.
- **No real-world result.** No reviewed video exists, and the evaluator scores single
  photos, so tracking has no reviewed metric yet.
- **Not tested with a live camera.**
- **Duplicate boxes** for one bottle count as ambiguous and give new IDs.
- **Holding a wrong target:** the lock keeps a wrong first choice until the selector
  disagrees for 15 frames or the track ends. Tracking does not improve selection itself.
- **No spoken feedback** for a hidden or changed target; that belongs to Phase 8.

## 9. Next phase: frame quality assessment

Phase 5 will score frames (sharpness, size, exposure) so OCR runs on usable ones. It can
collect those scores per track ID.

**Before Phase 6 combines evidence across frames,** the identity limits above must be
addressed: evidence from two different packages under one ID could support a false
VERIFIED. Options to measure are an appearance check on the crops, a motion model,
ending tracks whenever boxes overlap, or requiring each product's evidence to agree on
its own. Record webcam clips (including two bottles crossing and one swapped for another)
and annotate which object is which, so this can be measured.
