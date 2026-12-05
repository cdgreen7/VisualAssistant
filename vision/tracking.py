"""Following the same physical object from frame to frame (object tracking).

Target selection (identification.select_best_detection or vision/target_selection.py)
chooses a box in each frame independently, so with two similar bottles the choice can
flip between frames. This module links detections across frames and keeps the chosen
target until there is a persistent reason to change it.

IoUTracker: association by box overlap
  Each track remembers the box where its object was last seen. A detection can extend a
  track when their intersection over union (IoU) is at least iou_threshold. Pairs are
  assigned greedily, highest IoU first, one detection per track.
  * Ambiguity: if, when a pair is about to be assigned, another still-free pair sharing
    its track or its detection is within ambiguity_margin of its IoU, nobody can say
    which object is which. All tracks involved are ended and the detections involved
    start new tracks. A broken track is preferred to one that silently moves to another
    object.
  * Missed frames: a track not seen for more than max_missed consecutive frames ends.
    Until then it can be picked up again near where it was last seen.
  * Track IDs are never reused.

TargetFollower: keeping one target
  The first frame with a choice locks the selector's choice. After that the locked track
  stays the target while it is alive; in frames where it isn't detected there is no
  target (another object is never substituted). The target changes only when the locked
  track ends, or when the selector has preferred the same other track for switch_after
  consecutive frames.

Limits: only box geometry is used. There is no appearance model and no motion model, so
an object that moves too far between frames gets a new ID, and a different object that
appears where one just was (within max_missed frames) inherits its ID. A track ID is
therefore NOT proof that two frames show the same physical package.

Thresholds are experimental starting values, not fitted or validated. Tracking never
adds, edits or re-thresholds detections. Pure Python; no new dependency.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from vision.target_selection import METHODS, TARGET_CLASS, score_detection

IOU_THRESHOLD = 0.3          # minimum overlap for a detection to extend a track
AMBIGUITY_MARGIN = 0.1       # rival pairs closer than this in IoU are not decided
MAX_MISSED = 10              # consecutive frames a track survives without a detection
SWITCH_AFTER = 15            # consecutive frames another track must be preferred before switching

# status of a frame's target
TRACKING = "tracking"        # the target is detected in this frame
HIDDEN = "hidden"            # the target's track is alive but not detected in this frame
NO_TARGET = "none"           # nothing is locked

# why the target changed in this frame
ACQUIRED = "acquired"        # first target, or a new one after nothing was locked
LOST = "lost"                # the locked track ended (a new target may be acquired in the same frame)
SWITCHED = "switched"        # the selector preferred another track for switch_after frames


def box_iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: Tuple[int, int, int, int]     # where it was last seen, clipped to the frame
    detection: dict                    # the last detection (the input dict itself)
    hits: int = 1                      # frames it was detected in
    missed: int = 0                    # consecutive frames without a detection (0 = seen in this frame)

    @property
    def visible(self):
        return self.missed == 0


class IoUTracker:
    def __init__(self, iou_threshold=IOU_THRESHOLD, max_missed=MAX_MISSED, ambiguity_margin=AMBIGUITY_MARGIN,
                 class_name=TARGET_CLASS):
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in (0, 1], not {iou_threshold}")
        if not 0.0 <= ambiguity_margin <= 1.0:
            raise ValueError(f"ambiguity_margin must be in [0, 1], not {ambiguity_margin}")
        if not isinstance(max_missed, int) or max_missed < 0:
            raise ValueError(f"max_missed must be a non-negative integer, not {max_missed!r}")
        self.iou_threshold, self.max_missed = iou_threshold, max_missed
        self.ambiguity_margin, self.class_name = ambiguity_margin, class_name
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1
        self._frame_size = None

    def reset(self):
        """Forget every track. IDs keep counting, so old ones are never reused."""
        self.tracks = {}

    def _eligible(self, detections, width, height):
        """[(clipped box, detection)] for valid detections of the tracked class
        (the same validation as target selection)."""
        scored = (score_detection(d, i, width, height, METHODS["confidence_validated"], self.class_name)
                  for i, d in enumerate(detections or []))
        return [(c.clipped_box, c.detection) for c in scored if c.eligible]

    def _associate(self, found):
        """({track id: detection index}, track ids to end because they were ambiguous)."""
        pairs = []
        for track_id, track in self.tracks.items():
            for index, (box, _) in enumerate(found):
                overlap = box_iou(track.box, box)
                if overlap >= self.iou_threshold:
                    pairs.append((overlap, track_id, index))
        pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
        matched, ambiguous, used = {}, set(), set()
        for overlap, track_id, index in pairs:
            if track_id in matched or track_id in ambiguous or index in used:
                continue
            rivals = [(t, i) for other, t, i in pairs
                      if (t == track_id) != (i == index)                    # shares exactly one end
                      and t not in matched and t not in ambiguous and i not in used
                      and overlap - other < self.ambiguity_margin]
            if rivals:
                for t, i in rivals + [(track_id, index)]:
                    ambiguous.add(t)
                    used.add(i)                                             # not matched: starts a new track
            else:
                matched[track_id] = index
                used.add(index)
        return matched, ambiguous

    def update(self, detections, frame_size):
        """Advance one frame. Returns the tracks detected in this frame, ordered by ID.

        detections: ObjectDetector.get_detections() output; frame_size: (width, height).
        A different frame size resets the tracker (old boxes no longer compare)."""
        width, height = (int(v) for v in frame_size)
        if self._frame_size not in (None, (width, height)):
            self.reset()
        self._frame_size = (width, height)
        found = self._eligible(detections, width, height)
        matched, ambiguous = self._associate(found)

        survivors = {}
        for track_id, track in self.tracks.items():
            if track_id in ambiguous:
                continue
            if track_id in matched:
                box, detection = found[matched[track_id]]
                track.box, track.detection, track.missed = box, detection, 0
                track.hits += 1
            else:
                track.missed += 1
                if track.missed > self.max_missed:
                    continue
            survivors[track_id] = track
        claimed = set(matched.values())
        for index, (box, detection) in enumerate(found):
            if index not in claimed:
                survivors[self._next_id] = Track(self._next_id, box, detection)
                self._next_id += 1
        self.tracks = survivors
        return [t for _, t in sorted(survivors.items()) if t.visible]


@dataclass(frozen=True)
class Followed:
    """The target after one frame."""
    status: str                        # TRACKING, HIDDEN or NO_TARGET
    track_id: Optional[int]
    detection: Optional[dict]          # the target's detection in this frame (only when TRACKING)
    preferred_id: Optional[int]        # the track the selector chose in this frame on its own
    change: Optional[str]              # ACQUIRED, LOST, SWITCHED or None
    visible: List[Tuple[int, dict]]    # (track id, detection) for every track detected in this frame


class TargetFollower:
    """Keeps the selector's target stable across frames. Call update() once per frame."""

    def __init__(self, selector, tracker=None, switch_after=SWITCH_AFTER):
        """selector: (detections, (width, height)) -> one of those detections, or None."""
        if not isinstance(switch_after, int) or switch_after < 1:
            raise ValueError(f"switch_after must be a positive integer, not {switch_after!r}")
        self.selector = selector
        self.tracker = tracker if tracker is not None else IoUTracker()
        self.switch_after = switch_after
        self.target_id = None
        self._challenger, self._streak = None, 0

    def update(self, detections, frame_size):
        tracks = self.tracker.update(detections, frame_size)
        visible = [(t.track_id, t.detection) for t in tracks]
        chosen = self.selector([d for _, d in visible], frame_size) if visible else None
        preferred = next((i for i, d in visible if d is chosen), None)

        change = None
        if self.target_id is not None and self.target_id not in self.tracker.tracks:
            self.target_id, change = None, LOST
        if self.target_id is None:
            if preferred is not None:
                self.target_id = preferred
                change = change or ACQUIRED
            self._challenger, self._streak = None, 0
        elif preferred is None or preferred == self.target_id:
            self._challenger, self._streak = None, 0
        else:
            self._streak = self._streak + 1 if preferred == self._challenger else 1
            self._challenger = preferred
            if self._streak >= self.switch_after:
                self.target_id, change = preferred, SWITCHED
                self._challenger, self._streak = None, 0

        detection = next((d for i, d in visible if i == self.target_id), None)
        if self.target_id is None:
            status = NO_TARGET
        else:
            status = HIDDEN if detection is None else TRACKING
        return Followed(status, self.target_id, detection, preferred, change, visible)


def describe(followed):
    """One readable line about the frame's target."""
    if followed.status == NO_TARGET:
        return "tracking: no target"
    line = f"tracking: target is track #{followed.track_id}"
    if followed.status == HIDDEN:
        line += " (not detected in this frame)"
    if followed.preferred_id not in (None, followed.track_id):
        line += f"; this frame's selection alone would read track #{followed.preferred_id}"
    return line
