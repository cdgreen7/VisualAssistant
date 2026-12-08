"""Short-term memory of the last label reading and barcode scan of the selected bottle.

A label's front and its barcode are rarely visible at the same time: the user reads the
front ('i'), turns the bottle and scans the barcode ('b'), or the other way round. Phase 7
(vision/products/reconcile.py) combines the two, so each is kept briefly and paired with
the other only while it is still plausibly the same physical package.

Evidence is forgotten when any of these happens (each can only make pairing rarer):
  - it is older than MAX_AGE_S;
  - the selected target is a different track (Phase 4, vision/tracker.py), when both
    the evidence and the target have a track id;
  - the selected target is missing from view for longer than LOST_S (observe() is
    called every frame), e.g. the bottle was put down and another picked up;
  - the selected target's colours differ from the crop the evidence came from by more
    than APPEARANCE_RESET (Bhattacharyya distance of hue-saturation histograms, the
    same test vision/best_frame.py uses);
  - a newer reading of the same kind replaces it.
Phase 6 also keeps the raw label readings of the selected bottle (remember_reading /
readings_for, at most MAX_READINGS) so vision/products/aggregate.py can pool them. Raw
readings are kept only with a track id: without tracking nothing is pooled.

Residual risk, as in best_frame: a look-alike package swapped in place without the
target ever leaving the view is not detected. Turning one bottle to its barcode side
can also change its colours enough to forget the evidence; that only loses a pairing.
"""
import time
from dataclasses import dataclass
from typing import Any, Optional

from vision.best_frame import APPEARANCE_RESET, appearance_distance

MAX_AGE_S = 30.0
LOST_S = 0.5
MAX_READINGS = 4


@dataclass
class Remembered:
    value: Any
    look: Any          # hs_histogram of the target crop the evidence came from
    time: float
    track_id: Optional[int] = None


class EvidenceMemory:
    def __init__(self, max_age_s=MAX_AGE_S, lost_s=LOST_S, appearance_reset=APPEARANCE_RESET, clock=None):
        self.max_age_s, self.lost_s, self.appearance_reset = max_age_s, lost_s, appearance_reset
        self._clock = clock or time.monotonic
        self.label: Optional[Remembered] = None
        self.barcode: Optional[Remembered] = None
        self.readings = []          # raw label readings of one track, oldest first (Phase 6)
        self._missing_since = None

    def __bool__(self):
        return self.label is not None or self.barcode is not None or bool(self.readings)

    def clear(self):
        self.label = self.barcode = None
        self.readings = []

    def remember_reading(self, ocr_results, result, look, track_id):
        """Keep one raw label reading for pooling; only with a track id. Readings of another
        track, or that no longer match, are dropped first."""
        if look is None or track_id is None:
            return
        self.readings = [r for r in self.readings if self._fresh(r, look, track_id) and r.track_id == track_id]
        self.readings.append(Remembered((ocr_results, result), look, self._clock(), track_id))
        del self.readings[:-MAX_READINGS]

    def readings_for(self, look, track_id):
        """Raw readings [(ocr_results, match_result), ...] of this track, oldest first."""
        if track_id is None:
            return []
        return [r.value for r in self.readings if r.track_id == track_id and self._fresh(r, look, track_id)]

    def remember_label(self, ocr_results, result, look, track_id=None):
        if look is not None:
            self.label = Remembered((ocr_results, result), look, self._clock(), track_id)

    def remember_barcode(self, lookups, look, track_id=None):
        if look is not None and any(l.observation.get("decoded") for l in lookups):
            self.barcode = Remembered(list(lookups), look, self._clock(), track_id)

    def _fresh(self, item, look, track_id=None):
        if item is None or look is None or self._clock() - item.time > self.max_age_s:
            return False
        if item.track_id is not None and track_id is not None and item.track_id != track_id:
            return False
        return appearance_distance(item.look, look) <= self.appearance_reset

    def label_for(self, look, track_id=None):
        """(ocr_results, match_result) of a recent label reading of a package that looks like `look`
        (and, with tracking, is the same track)."""
        return self.label.value if self._fresh(self.label, look, track_id) else None

    def barcode_for(self, look, track_id=None):
        """Barcode lookups of a recent scan of a package that looks like `look` (and is the same track)."""
        return self.barcode.value if self._fresh(self.barcode, look, track_id) else None

    def observe(self, look, track_id=None):
        """Every frame: look is the selected target's histogram, or None if there is no target;
        track_id is its track (None without tracking)."""
        now = self._clock()
        if look is None:
            self._missing_since = self._missing_since if self._missing_since is not None else now
            if now - self._missing_since > self.lost_s:
                self.clear()
            return
        self._missing_since = None
        for kind in ("label", "barcode"):
            if getattr(self, kind) is not None and not self._fresh(getattr(self, kind), look, track_id):
                setattr(self, kind, None)
        self.readings = [r for r in self.readings if self._fresh(r, look, track_id)]
