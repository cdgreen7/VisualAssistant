"""Phase 4: follow the same physical object from frame to frame (track ids).

Tracker.update(detections, frame) returns the detections, each copied with a
"track_id": the same number while it is plausibly the same object, a new number
otherwise. No new dependency and nothing downloaded (Ultralytics' own trackers need
the `lap` package, installed at run time; see docs/phase-04-object-tracking).

Association, every frame (greedy, highest box overlap first; deterministic):
  a detection continues a track when
    - it has the same class,
    - its box overlaps the track's last box or its predicted box by IoU >= MIN_IOU
      (the prediction moves the last box by the track's velocity, at most one box
      size, so a bottle carried across the view keeps its id; the last box still
      counts when a stalled frame makes the prediction overshoot), and
    - its colours are within APPEARANCE_RESET of the track's (Bhattacharyya distance
      of hue-saturation histograms, the test vision/best_frame.py uses), so a
      different-looking bottle put down in the same place gets a NEW id.
  Unmatched detections start new tracks; a track not seen for MAX_MISSING_S ends,
  and an object that comes back after that gets a new id.

How the rest of the system uses track ids (every use can only make "same bottle"
stricter, never accept something that was refused before):
  - vision/best_frame.py: the sharpest-crop history restarts when the track changes
    (it already did, given a track_id), as well as on a colour change;
  - vision/ocr_worker.py: a background reading belongs to its track: it is discarded
    when another track is selected, and kept while the same bottle moves;
  - vision/evidence_memory.py: label and barcode evidence pair only within one track,
    as well as the colour and time checks.
Residual risk: a look-alike object (similar colours, same class) swapped in place
within one frame keeps the id; colour is the only cue a box tracker has for that.
"""
import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

from vision.best_frame import APPEARANCE_RESET, appearance_distance, hs_histogram

MIN_IOU = 0.2
MAX_MISSING_S = 0.5
VELOCITY_SMOOTHING = 0.5     # new velocity = s * measured + (1 - s) * previous


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def crop_histogram(frame, box):
    """hs_histogram of the box's crop, or None if the box has nothing inside the frame."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return hs_histogram(frame[y1:y2, x1:x2])


@dataclass
class Track:
    id: int
    class_name: str
    box: tuple
    hist: object
    last_seen: float
    first_seen: float
    velocity: tuple = (0.0, 0.0)          # box centre, pixels per second
    hits: int = 1

    def predicted_box(self, now):
        """The last box moved by velocity * elapsed time, at most one box size each way
        (a long frame, e.g. during a foreground OCR read, must not throw the prediction off)."""
        dt = max(0.0, now - self.last_seen)
        x1, y1, x2, y2 = self.box
        w, h = x2 - x1, y2 - y1
        dx = max(-w, min(w, self.velocity[0] * dt))
        dy = max(-h, min(h, self.velocity[1] * dt))
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


class Tracker:
    def __init__(self, min_iou=MIN_IOU, appearance_reset=APPEARANCE_RESET, max_missing_s=MAX_MISSING_S,
                 clock=None):
        self.min_iou, self.appearance_reset, self.max_missing_s = min_iou, appearance_reset, max_missing_s
        self._clock = clock or time.monotonic
        self._ids = itertools.count(1)
        self.tracks = {}                     # id -> Track (alive only)
        self.ended = 0                       # tracks that have ended (for logging and tests)

    def _compatible(self, track, detection, hist, now):
        if track.class_name != detection["class_name"]:
            return None
        overlap = max(iou(track.box, detection["box"]), iou(track.predicted_box(now), detection["box"]))
        if overlap < self.min_iou:
            return None
        if (self.appearance_reset is not None and hist is not None and track.hist is not None
                and appearance_distance(track.hist, hist) > self.appearance_reset):
            return None
        return overlap

    def update(self, detections, frame=None):
        """Copies of detections with "track_id" added, in the same order."""
        now = self._clock()
        for tid in [t.id for t in self.tracks.values() if now - t.last_seen > self.max_missing_s]:
            del self.tracks[tid]
            self.ended += 1

        hists = [crop_histogram(frame, d["box"]) for d in detections]
        pairs = []
        for di, detection in enumerate(detections):
            for track in self.tracks.values():
                overlap = self._compatible(track, detection, hists[di], now)
                if overlap is not None:
                    pairs.append((-overlap, track.id, di))
        pairs.sort()                                        # highest overlap first; ties by id, then order

        assigned, used = {}, set()
        for _, tid, di in pairs:
            if di in assigned or tid in used:
                continue
            assigned[di], used = tid, used | {tid}

        out = []
        for di, detection in enumerate(detections):
            box = tuple(float(v) for v in detection["box"])
            if di in assigned:
                track = self.tracks[assigned[di]]
                dt = now - track.last_seen
                if dt > 0:
                    (cx0, cy0), (cx1, cy1) = _centre(track.box), _centre(box)
                    measured = ((cx1 - cx0) / dt, (cy1 - cy0) / dt)
                    s = VELOCITY_SMOOTHING
                    track.velocity = tuple(s * m + (1 - s) * v for m, v in zip(measured, track.velocity))
                track.box, track.last_seen, track.hits = box, now, track.hits + 1
                if hists[di] is not None:
                    track.hist = hists[di]
            else:
                track = Track(next(self._ids), detection["class_name"], box, hists[di], now, now)
                self.tracks[track.id] = track
            out.append(dict(detection, track_id=track.id))
        return out
