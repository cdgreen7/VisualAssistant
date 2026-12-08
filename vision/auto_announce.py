"""Phase 8 (part): automatic announcements, "speak only when useful" (VA_AUTO=on).

Without a key press, the assistant reads the bottle the user is holding up and speaks
once per bottle. The keys ('i', 'b') keep working exactly as before and always speak.

AutoAnnouncer.update(target, frame_size, look, now, busy) is called every frame with the
selected detection (it needs a track id: Phase 4) and returns what to try now:

  read_barcode  decode a barcode in the target's crop (cheap: a few ms). At most every
                BARCODE_EVERY_S while the target is steady and not yet named.
  read_label    read the label ('i' without the key). When the target has been steady for
                STEADY_S and nothing is being read. A bottle is read again only after it has
                visibly changed (turned: colour distance >= CHANGE_MIN since the last read),
                at most every RETRY_S and MAX_ATTEMPTS times per track. Repeated readings of
                one track are pooled (Phase 6) and combined with its barcode (Phase 7).

"Steady": the same track in consecutive frames, its box centre moving less than STEADY_MOVE
of the box diagonal per frame, and the box covering at least MIN_AREA of the frame (closer
than arm's length; also Phase 5's "size" check for automatic reads).

What is spoken (allow_speech, per track):
  - a phrase naming a product (speech.names_product): once; then the track is "named"
    and nothing more is tried automatically for it;
  - any other phrase (not confirmed, disagree, show the label...): each distinct phrase
    once per track;
  - never automatically: "Reading.", "Nothing to read in view.", "No barcode found...", failures.

The centre-of-frame stand-in (identification.make_center_region, "synthetic") is never read
automatically: it is always "steady" and could be a poster on the wall.
The position ("..., left.") is ignored when comparing phrases, so moving the bottle doesn't
repeat it. A manual key press pauses automatic reads for MANUAL_HOLD_S.
"""
import math
from dataclasses import dataclass, field

from vision.tracker import appearance_distance

STEADY_S = 0.6
STEADY_MOVE = 0.05
MIN_AREA = 0.02
BARCODE_EVERY_S = 0.5          # a crop scan took ~30 ms on a noisy 1080p frame (dev machine)
RETRY_S = 2.5
MAX_ATTEMPTS = 4
CHANGE_MIN = 0.12
MANUAL_HOLD_S = 2.0
FORGET_S = 10.0


@dataclass
class Decision:
    read_label: bool = False
    read_barcode: bool = False
    track_id: object = None


@dataclass
class TrackState:
    last_box: tuple
    last_seen: float
    steady_since: float
    attempts: int = 0
    last_attempt: float = -math.inf
    last_attempt_look: object = None
    last_barcode: float = -math.inf
    named: bool = False
    spoken: set = field(default_factory=set)
    barcodes: set = field(default_factory=set)


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _diag(box):
    return math.hypot(box[2] - box[0], box[3] - box[1]) or 1.0


def strip_position(text):
    """'Ibuprofen 200 milligrams, left.' -> 'Ibuprofen 200 milligrams'."""
    text = text.rstrip(". ")
    for position in (", left", ", center", ", right"):
        if text.lower().endswith(position):
            return text[: -len(position)]
    return text


class AutoAnnouncer:
    def __init__(self, names_product, never_auto=()):
        self.names_product = names_product          # text -> True if it names a product
        self.never_auto = tuple(never_auto)         # phrase prefixes never spoken automatically
        self.tracks = {}
        self.hold_until = -math.inf

    def manual(self, now):
        """A key was pressed: no automatic reads for MANUAL_HOLD_S."""
        self.hold_until = now + MANUAL_HOLD_S

    def update(self, target, frame_size, look, now, busy=False):
        for tid in [t for t, s in self.tracks.items() if now - s.last_seen > FORGET_S]:
            del self.tracks[tid]
        if target is None or target.get("track_id") is None:
            return Decision()
        tid, box = target["track_id"], tuple(float(v) for v in target["box"])
        state = self.tracks.get(tid)
        if state is None:
            state = self.tracks[tid] = TrackState(box, now, now)
        else:
            (x0, y0), (x1, y1) = _centre(state.last_box), _centre(box)
            if math.hypot(x1 - x0, y1 - y0) > STEADY_MOVE * _diag(box):
                state.steady_since = now
            state.last_box, state.last_seen = box, now
        width, height = frame_size
        area = (box[2] - box[0]) * (box[3] - box[1]) / float(width * height)
        steady_for = now - state.steady_since
        if state.named or now < self.hold_until or area < MIN_AREA:
            return Decision(track_id=tid)
        decision = Decision(track_id=tid)
        decision.read_barcode = steady_for >= STEADY_S / 2 and now - state.last_barcode >= BARCODE_EVERY_S
        if not busy and steady_for >= STEADY_S and state.attempts < MAX_ATTEMPTS:
            if state.attempts == 0:
                decision.read_label = True
            elif now - state.last_attempt >= RETRY_S and (
                    look is None or state.last_attempt_look is None
                    or appearance_distance(state.last_attempt_look, look) >= CHANGE_MIN):
                decision.read_label = True
        return decision

    def is_named(self, track_id):
        state = self.tracks.get(track_id)
        return state is not None and state.named

    def label_read(self, track_id, now, look):
        state = self.tracks.get(track_id)
        if state is not None:
            state.attempts += 1
            state.last_attempt, state.last_attempt_look = now, look

    def barcode_read(self, track_id, now):
        state = self.tracks.get(track_id)
        if state is not None:
            state.last_barcode = now

    def new_barcode(self, track_id, values):
        """True (and remembered) if this track hasn't had these decoded values before."""
        state = self.tracks.get(track_id)
        key = frozenset(values)
        if state is None or not key or key in state.barcodes:
            return False
        state.barcodes.add(key)
        return True

    def allow_speech(self, track_id, text):
        """Should an automatically triggered phrase be spoken? Marks the track named."""
        if not text or text.startswith(self.never_auto):
            return False
        state = self.tracks.get(track_id)
        if state is None:
            return False
        key = strip_position(text)
        if key in state.spoken:
            return False
        state.spoken.add(key)
        if self.names_product(text):
            state.named = True
        return True
