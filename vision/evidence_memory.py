"""Short-term memory of the last label reading and barcode scan of the selected bottle.

A label's front and its barcode are rarely visible at the same time: the user reads the
front ('i'), turns the bottle and scans the barcode ('b'), or the other way round. Phase 7
(vision/products/reconcile.py) combines the two, so each is kept briefly and paired with
the other only while it is still plausibly the same physical package.

How "the same package" is decided depends on whether the evidence has a track id
(Phase 4, vision/tracker.py):

  With track ids (the default): evidence belongs to its track. It is forgotten when the
  selected target is another track, or when it is older than MAX_AGE_S. Colours are NOT
  compared with the crop the evidence came from: turning a bottle from its barcode side
  to its front changes its colours completely, and that is exactly what the user is asked
  to do. The tracker follows the bottle frame by frame instead (its colour test compares
  consecutive frames, so a gradual turn keeps the id and a sudden swap doesn't), and it
  ends the track when the bottle is out of view for longer than its MAX_MISSING_S.

  Without track ids (VA_TRACKING=off): the earlier rules. Evidence is forgotten when the
  target's colours differ from the evidence crop by more than APPEARANCE_RESET, when no
  target is in view for longer than LOST_S, or when it is older than MAX_AGE_S.

A newer reading of the same kind always replaces an older one. Each time evidence is
forgotten, the reason is added to `forgotten` (main.py prints it), so a test session shows
why a label and a barcode were not combined.

Phase 6 also keeps the raw label readings of the selected bottle (remember_reading /
readings_for, at most MAX_READINGS) so vision/products/aggregate.py can pool them. Raw
readings are kept only with a track id: without tracking nothing is pooled.

Residual risk, as in best_frame: a look-alike package swapped in place without the
tracker noticing (or, without tracking, without the target ever leaving the view) is not
detected. Changed 2026-12-07 after a real test: the colour comparison forgot the barcode
whenever the bottle was turned to its label.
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
        self.forgotten = []         # (kind, reason) since the caller last emptied it
        self._missing_since = None

    def __bool__(self):
        return self.label is not None or self.barcode is not None or bool(self.readings)

    def clear(self, reason=None):
        if reason:
            for kind in ("label", "barcode"):
                if getattr(self, kind) is not None:
                    self.forgotten.append((kind, reason))
        self.label = self.barcode = None
        self.readings = []

    def _stale(self, item, look, track_id=None):
        """Why item can't be used for a target that looks like `look` (track `track_id`), or None."""
        if item is None or look is None:
            return "no target"
        if self._clock() - item.time > self.max_age_s:
            return f"older than {self.max_age_s:.0f} s"
        if item.track_id is not None and track_id is not None:
            return None if item.track_id == track_id else "a different object is selected (new track)"
        if appearance_distance(item.look, look) > self.appearance_reset:
            return "the selected object's colours changed"
        return None

    def _fresh(self, item, look, track_id=None):
        return self._stale(item, look, track_id) is None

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

    def label_for(self, look, track_id=None):
        """(ocr_results, match_result) of a recent label reading of this package."""
        return self.label.value if self._fresh(self.label, look, track_id) else None

    def barcode_for(self, look, track_id=None):
        """Barcode lookups of a recent scan of this package."""
        return self.barcode.value if self._fresh(self.barcode, look, track_id) else None

    def observe(self, look, track_id=None):
        """Every frame: look is the selected target's histogram, or None if there is no target;
        track_id is its track (None without tracking)."""
        now = self._clock()
        if look is None:
            tracked = [i for i in (self.label, self.barcode, *self.readings) if i is not None]
            if tracked and all(i.track_id is not None for i in tracked):
                return                  # the tracker decides when the bottle is gone (track ends)
            self._missing_since = self._missing_since if self._missing_since is not None else now
            if now - self._missing_since > self.lost_s:
                self.clear(f"nothing selected for more than {self.lost_s} s")
            return
        self._missing_since = None
        for kind in ("label", "barcode"):
            reason = self._stale(getattr(self, kind), look, track_id) if getattr(self, kind) is not None else None
            if reason:
                self.forgotten.append((kind, reason))
                setattr(self, kind, None)
        self.readings = [r for r in self.readings if self._fresh(r, look, track_id)]
