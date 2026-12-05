"""Phase 4 study: per-frame selection vs a tracked target.

    .venv/bin/python -m research.tracking_study
    .venv/bin/python -m research.tracking_study --video clip.mov --selection weighted --save

Two separate parts, never pooled:

1. Synthetic sequences: hand-made boxes where the sequence itself defines which object
   each box is and which one is intended. Several are built to make tracking fail. They
   show behaviour, not accuracy, and must not be used to choose thresholds.
2. A video file (optional): real YOLO detections, per-frame selection and tracking side
   by side. Descriptive only: nobody has annotated which object is which, so it counts
   changes and track lengths and cannot say whether they are right.

Latency comes from research/benchmark.py (component "tracking"). Nothing here tunes the
thresholds, and no camera or network is used.
"""
import argparse
import os
import sys

from vision.identification import select_best_detection
from vision.target_selection import BASELINE, METHODS, make_selector
from vision.tracking import (AMBIGUITY_MARGIN, IOU_THRESHOLD, MAX_MISSED, SWITCH_AFTER,
                             TargetFollower, box_iou)

W, H = 1920, 1080


def selector_for(method):
    """main.py's per-frame selector for a VA_TARGET_SELECTION value."""
    if method == BASELINE:
        return lambda detections, frame_size: select_best_detection(detections)
    return make_selector(method)


def seen(name, confidence, x, y=280, width=220, height=520):
    """(object name, detection) for a bottle whose box starts at (x, y)."""
    return name, {"class_id": 39, "class_name": "bottle", "confidence": confidence,
                  "box": (x, y, x + width, y + height)}


def flicker(i):
    """Two bottles apart whose confidence order alternates every frame."""
    a, b = (0.76, 0.72) if i % 2 == 0 else (0.71, 0.75)
    return [seen("medicine", a, 700 + i % 3), seen("water", b, 1300 - i % 3)]


def steady(i):
    return [seen("medicine", 0.8, 800 + (i % 5) * 4)]


def short_dropout(i):
    water = seen("water", 0.7, 1400)
    return [water] if 20 <= i < 25 else [seen("medicine", 0.8, 700), water]


def long_dropout(i):
    water = seen("water", 0.7, 1400)
    return [water] if 20 <= i < 45 else [seen("medicine", 0.8, 700), water]


def brief_distractor(i):
    medicine = seen("medicine", 0.7, 700)
    return [medicine, seen("water", 0.9, 1400)] if 20 <= i < 26 else [medicine]


def user_changes_object(i):
    """From frame 20 the person means the second bottle, which is then more confident."""
    first, second = (0.8, 0.7) if i < 20 else (0.65, 0.85)
    return [seen("first", first, 600), seen("second", second, 1300)]


def crossing(i):
    """Two equal bottles pass through each other."""
    return [seen("medicine", 0.8, 500 + 20 * i), seen("water", 0.7, 1300 - 20 * i)]


def fast_motion(i):
    """The only bottle jumps more than its own width between frames."""
    return [seen("medicine", 0.8, 100 if i % 2 == 0 else 600)]


def swapped_in_place(i):
    """The medicine is taken away and a water bottle put in the same place 4 frames later."""
    if i < 20:
        return [seen("medicine", 0.8, 800)]
    return [] if i < 24 else [seen("water", 0.8, 800)]


def intended_medicine(i):
    return "medicine"


# (name, description, frames, frame function, intended object per frame)
SEQUENCES = [
    ("steady", "one bottle with a few pixels of jitter", 40, steady, intended_medicine),
    ("confidence_flicker", "two bottles whose confidence order alternates", 40, flicker, intended_medicine),
    ("short_dropout", "target undetected for 5 frames, another bottle stays", 40, short_dropout, intended_medicine),
    ("long_dropout", "target undetected for 25 frames, another bottle stays", 70, long_dropout, intended_medicine),
    ("brief_distractor", "a more confident bottle appears for 6 frames", 40, brief_distractor, intended_medicine),
    ("user_changes_object", "intent and selection move to a second bottle at frame 20", 60, user_changes_object,
     lambda i: "first" if i < 20 else "second"),
    ("crossing", "two equal bottles pass through each other", 41, crossing, intended_medicine),
    ("fast_motion", "the bottle moves further than its width every frame", 30, fast_motion, intended_medicine),
    ("swapped_in_place", "another bottle takes the target's place within a few frames", 40, swapped_in_place,
     intended_medicine),
]


def _reading_counts(read, intended):
    """read: per frame, the object name that would be read, or None."""
    objects = [name for name in read if name is not None]
    return {"intended": sum(r == want for r, want in zip(read, intended)),
            "other": sum(r is not None and r != want for r, want in zip(read, intended)),
            "nothing": sum(r is None for r in read),
            "target_changes": sum(a != b for a, b in zip(objects, objects[1:]))}


def run_sequence(frames, intended, method=BASELINE, follower=None):
    """frames: per frame [(object name, detection)]. Compares the selector alone with the
    follower, and reports how track IDs relate to the scripted objects."""
    selector = selector_for(method)
    follower = follower or TargetFollower(selector)
    per_frame, tracked, objects_of_track, tracks_of_object = [], [], {}, {}
    for frame in frames:
        detections = [d for _, d in frame]
        name_of = {id(d): name for name, d in frame}
        alone = selector(detections, (W, H)) if detections else None
        followed = follower.update(detections, (W, H))
        per_frame.append(None if alone is None else name_of[id(alone)])
        tracked.append(None if followed.detection is None else name_of[id(followed.detection)])
        for track_id, detection in followed.visible:
            name = name_of[id(detection)]
            objects_of_track.setdefault(track_id, set()).add(name)
            tracks_of_object.setdefault(name, set()).add(track_id)
    return {"frames": len(frames), "per_frame": _reading_counts(per_frame, intended),
            "tracked": _reading_counts(tracked, intended),
            "tracks": len(objects_of_track),
            "mixed_tracks": sum(len(names) > 1 for names in objects_of_track.values()),
            "tracks_per_object": {name: len(ids) for name, ids in sorted(tracks_of_object.items())}}


def synthetic_results(method=BASELINE):
    rows = []
    for name, description, count, frame_of, intended_of in SEQUENCES:
        result = run_sequence([frame_of(i) for i in range(count)], [intended_of(i) for i in range(count)], method)
        rows.append({"sequence": name, "description": description, **result})
    return rows


SWEEP_SPEEDS = range(5, 201, 5)        # pixels per frame for each bottle (box width 220)
SWEEP_OFFSETS = (0, 40, 100, 200)      # vertical offset of the second bottle, pixels


def crossing_sweep(speeds=SWEEP_SPEEDS, offsets=SWEEP_OFFSETS):
    """Two equal bottles passing each other at many speeds, offsets and frame timings:
    how often a track ID ends up on both of them. One scripted crossing can pass by
    luck of timing; this shows how often it doesn't."""
    rows = []
    for offset in offsets:
        runs = mixed = 0
        for speed in speeds:
            for phase in range(0, 2 * speed, max(1, speed // 5)):
                frames = [[seen("a", 0.8, 300 + speed * i), seen("b", 0.7, 1400 + phase - speed * i, y=280 + offset)]
                          for i in range(1100 // speed + 6)]
                result = run_sequence(frames, ["a"] * len(frames))
                runs += 1
                mixed += result["mixed_tracks"] > 0
        rows.append({"vertical_offset_px": offset, "runs": runs, "runs_with_a_mixed_track": mixed})
    return rows


def follow_frames(detections_per_frame, frame_size, method=BASELINE):
    """Descriptive comparison on real detections (no object identities known)."""
    selector = selector_for(method)
    follower = TargetFollower(selector)
    alone_boxes, changes, lengths = [], {}, {}
    frames = with_bottle = hidden = 0
    for detections in detections_per_frame:
        frames += 1
        chosen = selector(detections, frame_size) if detections else None
        followed = follower.update(detections, frame_size)
        with_bottle += bool(followed.visible)
        hidden += followed.status == "hidden"
        if followed.change:
            changes[followed.change] = changes.get(followed.change, 0) + 1
        for track_id, _ in followed.visible:
            lengths[track_id] = lengths.get(track_id, 0) + 1
        alone_boxes.append(None if chosen is None else tuple(chosen["box"]))
    # per-frame selection has no identity: count jumps to a box that doesn't overlap the previous choice
    previous, jumps = None, 0
    for box in alone_boxes:
        if box is None:
            continue
        if previous is not None and box_iou(previous, box) < IOU_THRESHOLD:
            jumps += 1
        previous = box
    ordered = sorted(lengths.values(), reverse=True)
    return {"frames": frames, "frames_with_a_bottle": with_bottle, "selection": method,
            "per_frame_choice_jumps": jumps, "target_changes": changes, "frames_target_hidden": hidden,
            "tracks": len(lengths), "track_lengths_longest_first": ordered[:10]}


def video_results(path, method=BASELINE):
    """Run YOLO on every frame of a video file, then follow_frames."""
    import cv2
    from vision.detector import ObjectDetector
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise SystemExit(f"Couldn't open video {path!r}")
    detector, size, found = ObjectDetector(), None, []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            size = (frame.shape[1], frame.shape[0])
            found.append(detector.get_detections(detector.detect(frame)))
    finally:
        capture.release()
    if not found:
        raise SystemExit(f"No frames read from {path!r}")
    return {"video": os.path.basename(path), "frame_size": list(size), **follow_frames(found, size, method)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection", default=BASELINE, choices=[BASELINE, *METHODS],
                        help="per-frame selector the follower uses (as VA_TARGET_SELECTION)")
    parser.add_argument("--video", help="a local video file to run YOLO and tracking on (descriptive)")
    parser.add_argument("--save", action="store_true", help="write research/results/tracking-<time>.json")
    args = parser.parse_args(argv)

    settings = {"iou_threshold": IOU_THRESHOLD, "ambiguity_margin": AMBIGUITY_MARGIN, "max_missed": MAX_MISSED,
                "switch_after": SWITCH_AFTER, "selection": args.selection}
    print(f"settings: {settings}")
    synthetic = synthetic_results(args.selection)
    print("\n1. SYNTHETIC SEQUENCES (behaviour only; objects and intent defined by each sequence)")
    print("   read = frames reading the intended / another object / nothing; chg = changes of the object read")
    print(f"   {'sequence':22}{'frames':>7}  {'per-frame read':>16}{'chg':>5}   {'tracked read':>16}{'chg':>5}"
          f"{'tracks':>8}{'mixed':>7}")
    for row in synthetic:
        a, b = row["per_frame"], row["tracked"]
        read = lambda c: f"{c['intended']}/{c['other']}/{c['nothing']}"
        print(f"   {row['sequence']:22}{row['frames']:>7}  {read(a):>16}{a['target_changes']:>5}   "
              f"{read(b):>16}{b['target_changes']:>5}{row['tracks']:>8}{row['mixed_tracks']:>7}")

    sweep = crossing_sweep()
    print("\n   crossing sweep (two bottles passing each other; confidence selection): runs where one ID covered both")
    for row in sweep:
        print(f"   vertical offset {row['vertical_offset_px']:>3} px: {row['runs_with_a_mixed_track']}/{row['runs']}")

    video = None
    if args.video:
        video = video_results(args.video, args.selection)
        print("\n2. VIDEO (real detections, unannotated: counts only, nobody has said what is right)")
        for key, value in video.items():
            print(f"   {key}: {value}")

    if args.save:
        from vision.products.evaluate import file_sha256, save_results
        data = {"settings": settings, "synthetic": synthetic, "crossing_sweep": sweep, "video_unannotated": video,
                "video_sha256": file_sha256(args.video) if args.video else None}
        print("saved:", save_results(data, prefix="tracking"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
