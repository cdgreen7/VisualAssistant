"""Say what is in view: automatic object announcements (VA_AUTO=on) and the 'o' key.

Automatic (ObjectAnnouncer.update, every frame): an object is announced ("Cup, left.") when
  - YOLO is fairly sure: confidence >= MIN_CONFIDENCE (0.6; the detector itself keeps >= 0.5),
  - it has been in view, as one track, for STEADY_S (1 s), so a flicker isn't announced,
  - it isn't tiny: box >= MIN_AREA (0.5%) of the frame,
  - its class isn't EXCLUDED: people and the furniture and fixtures that are simply the
    room (chairs, tables, a TV...), and the centre-of-frame stand-in, which isn't an object.
Each track is announced once. The same class isn't announced again within REPEAT_S (20 s),
so one cup that flickers in and out (new track ids) isn't repeated; announcements are at
least MIN_GAP_S (1.5 s) apart and one at a time, so they never pile up in the speech queue.

'o' (describe_all): every detection now, people included, left to right, at most MAX_LISTED:
"Cup, left. Person, center." The centre stand-in is never listed.

Object names come straight from YOLO (COCO classes). They describe what the object looks
like, never what product it is; products are only named by the label/barcode checks.
"""
import math

from vision.identification import CENTER_CLASS

MIN_CONFIDENCE = 0.6
STEADY_S = 1.0
MIN_AREA = 0.005
REPEAT_S = 20.0
MIN_GAP_S = 1.5
MAX_LISTED = 5
EXCLUDED = frozenset({
    "person", CENTER_CLASS,
    # the room itself: always there, so announcing them is noise
    "chair", "couch", "bed", "dining table", "toilet", "tv", "potted plant", "bench",
    "refrigerator", "oven", "sink", "microwave", "clock",
})


def spoken_class(name):
    return name[:1].upper() + name[1:]


class ObjectAnnouncer:
    def __init__(self, min_confidence=MIN_CONFIDENCE, steady_s=STEADY_S, min_area=MIN_AREA,
                 repeat_s=REPEAT_S, min_gap_s=MIN_GAP_S, excluded=EXCLUDED):
        self.min_confidence, self.steady_s, self.min_area = min_confidence, steady_s, min_area
        self.repeat_s, self.min_gap_s, self.excluded = repeat_s, min_gap_s, frozenset(excluded)
        self.first_seen = {}          # track id -> time first seen
        self.announced = set()        # track ids already announced
        self.class_last = {}          # class -> time last announced
        self.last_spoken = -math.inf

    def update(self, detections, frame_size, now):
        """The detection to announce now, or None."""
        width, height = frame_size
        present = set()
        candidates = []
        for d in detections:
            tid = d.get("track_id")
            if tid is None or d.get("synthetic") or d["class_name"] in self.excluded:
                continue
            present.add(tid)
            self.first_seen.setdefault(tid, now)
            x1, y1, x2, y2 = d["box"]
            area = (x2 - x1) * (y2 - y1) / float(width * height)
            if (tid not in self.announced and d["confidence"] >= self.min_confidence and area >= self.min_area
                    and now - self.first_seen[tid] >= self.steady_s
                    and now - self.class_last.get(d["class_name"], -math.inf) >= self.repeat_s):
                candidates.append((area, d))
        for tid in [t for t in self.first_seen if t not in present]:
            del self.first_seen[tid]          # left the view: must be steady again before announcing
        if not candidates or now - self.last_spoken < self.min_gap_s:
            return None
        detection = max(candidates, key=lambda c: c[0])[1]     # the biggest (nearest) first
        self.announced.add(detection["track_id"])
        self.class_last[detection["class_name"]] = self.last_spoken = now
        return detection


def describe_all(detections, position_of, max_listed=MAX_LISTED):
    """'Cup, left. Person, center.' for every real detection, left to right; None if none."""
    real = [d for d in detections if not d.get("synthetic")]
    real.sort(key=lambda d: (d["box"][0] + d["box"][2]) / 2)
    if not real:
        return None
    parts = [f"{spoken_class(d['class_name'])}, {position_of(d).lower()}." for d in real[:max_listed]]
    if len(real) > max_listed:
        parts.append(f"And {len(real) - max_listed} more.")
    return " ".join(parts)
