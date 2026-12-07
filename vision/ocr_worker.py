"""Background OCR so the camera loop keeps running while a label is read (experimental).

main.py's "i" key used to run EasyOCR + ProductMatcher on the camera thread, which
freezes the video for the whole read (seconds). OcrWorker moves that work to ONE
background thread (a producer-consumer queue with a single consumer):

  producer   the camera loop: submit(target, payload) when "i" is pressed
  consumer   one daemon thread running job(payload) -> result (OCR + match)
  outbox     results come back through poll(), called by the camera loop each frame

Rules (each one has a test in tests/test_ocr_worker.py):

  * Bounded, latest-wins. At most one request waits and at most one runs. A new
    request for a different target replaces the waiting one (the replaced request
    is reported as SUPERSEDED, never run). The waiting slot is a single variable,
    so the backlog can never grow.
  * Duplicate suppression. A request for the same target as the waiting or
    running request is ignored (DUPLICATE): pressing "i" again while a label is
    being read does not queue a second read.
  * Token-based staleness. Every request carries a RequestToken =
    (request_id, target identity, frame timestamp). Target identity is the
    tracker's track_id when there is one, else the box and frame number. A result
    is delivered only if, when it is collected, its token is still the latest
    request AND it still matches the current target (observe()); otherwise it is
    discarded with a reason (SUPERSEDED, TARGET_CHANGED, TARGET_HIDDEN, EXPIRED)
    that the caller can announce. EasyOCR cannot be interrupted, so a running
    read is cancelled by discarding its result, not by stopping it.
  * Same target: equal track_ids if both have one; otherwise box IoU >= iou_match.
    Without a tracker a different bottle put down in the same place looks like
    the same target; that is why caching is off unless a track_id is present.
  * Cache (optional, cache_s > 0): the last delivered result per track_id is
    reused for cache_s seconds instead of reading again. Box-only targets are
    never cached (see above).
  * Clean shutdown: close() stops the thread and joins it; results still
    running are dropped.

job(payload) runs on the worker thread only. The camera thread must not use the
same recognizer/matcher while a job may be running (main.py keeps "i" on the
worker when async mode is on).
"""
import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Tuple

DEFAULT_IOU_MATCH = 0.3     # boxes overlapping this much are "the same bottle" (no tracker)
DEFAULT_MAX_AGE_S = 20.0    # a result for a frame older than this is not delivered
DEFAULT_HIDDEN_GRACE_S = 1.0  # target may vanish from detections this long (YOLO flicker)
MAX_OUTBOX = 8              # completed/discarded notices waiting for poll(); oldest dropped


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


@dataclass(frozen=True)
class Target:
    """What the user asked to read. box=(x1, y1, x2, y2) in frame pixels."""
    box: Tuple[float, float, float, float]
    frame_id: int = 0
    track_id: Optional[int] = None

    @property
    def identity(self):
        return ("track", self.track_id) if self.track_id is not None else ("box", tuple(self.box), self.frame_id)

    @classmethod
    def from_detection(cls, detection, frame_id=0):
        return cls(tuple(detection["box"]), frame_id, detection.get("track_id"))


def same_target(a, b, iou_match=DEFAULT_IOU_MATCH):
    if a is None or b is None:
        return False
    if a.track_id is not None and b.track_id is not None:
        return a.track_id == b.track_id
    return iou(a.box, b.box) >= iou_match


@dataclass(frozen=True)
class RequestToken:
    request_id: int
    target: Target
    frame_time: float      # clock() when the frame was captured

    @property
    def identity(self):
        return (self.request_id, self.target.identity, self.frame_time)


class Submit(str, Enum):
    ACCEPTED = "ACCEPTED"        # queued (may have replaced a waiting request)
    DUPLICATE = "DUPLICATE"      # same target already waiting/running: ignored
    CACHED = "CACHED"            # a cached result was delivered instead (see poll())
    CLOSED = "CLOSED"            # worker is shut down


class Outcome(str, Enum):
    DELIVERED = "DELIVERED"
    SUPERSEDED = "SUPERSEDED"          # a newer request replaced it
    TARGET_CHANGED = "TARGET_CHANGED"  # the current target is a different object
    TARGET_HIDDEN = "TARGET_HIDDEN"    # no target in view any more
    EXPIRED = "EXPIRED"                # older than max_age_s
    FAILED = "FAILED"                  # job raised


@dataclass
class Delivery:
    outcome: Outcome
    token: RequestToken
    result: Any = None
    error: Optional[BaseException] = None
    cached: bool = False
    submitted_at: float = 0.0
    started_at: Optional[float] = None    # worker picked it up (queue wait = started - submitted)
    finished_at: Optional[float] = None
    collected_at: Optional[float] = None  # poll() returned it

    @property
    def delivered(self):
        return self.outcome == Outcome.DELIVERED

    @property
    def queue_wait_s(self):
        return None if self.started_at is None else self.started_at - self.submitted_at

    @property
    def run_s(self):
        return None if self.started_at is None or self.finished_at is None else self.finished_at - self.started_at


@dataclass
class _Request:
    token: RequestToken
    payload: Any
    submitted_at: float
    started_at: Optional[float] = None


class OcrWorker:
    """One background thread, at most one waiting and one running request.

    job: function(payload) -> result, run on the worker thread.
    warm_up: optional function() run first on the worker thread (e.g. a dummy OCR
    read so the first real read is not slower); its time is in warm_up_s.
    """

    def __init__(self, job, warm_up=None, clock=time.monotonic, iou_match=DEFAULT_IOU_MATCH,
                 max_age_s=DEFAULT_MAX_AGE_S, hidden_grace_s=DEFAULT_HIDDEN_GRACE_S, cache_s=0.0,
                 name="ocr-worker"):
        self._job, self._warm_up, self._clock = job, warm_up, clock
        self.iou_match, self.max_age_s, self.hidden_grace_s, self.cache_s = iou_match, max_age_s, hidden_grace_s, cache_s
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._ids = itertools.count(1)
        self._waiting = None            # the one request not yet started (the bounded "queue")
        self._running = None            # the request the worker is running now
        self._latest_id = 0             # newest request id; older results are superseded
        self._done = deque()            # (request, result, error, finished_at) awaiting poll()
        self._notices = deque()         # Delivery objects decided without running (superseded, cached)
        self._cache = {}                # track_id -> (result, time)
        self._current = None            # last observed target
        self._current_seen_at = None
        self._closed = False
        self.max_backlog = 0            # largest number of waiting requests ever held (must stay <= 1)
        self.warm_up_s = None
        self.warm_up_error = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # ----- camera-thread API -------------------------------------------------
    def observe(self, target, now=None):
        """The target currently selected in the camera view (or None). Call every frame."""
        now = self._clock() if now is None else now
        with self._lock:
            if target is not None:
                self._current, self._current_seen_at = target, now

    def submit(self, target, payload, frame_time=None):
        """Request a read of target. Returns (Submit, RequestToken or None)."""
        now = self._clock()
        frame_time = now if frame_time is None else frame_time
        with self._lock:
            if self._closed:
                return Submit.CLOSED, None
            self._current, self._current_seen_at = target, now   # the user just chose this target
            for pending in (self._waiting, self._running):
                if pending is not None and same_target(pending.token.target, target, self.iou_match):
                    return Submit.DUPLICATE, pending.token
            token = RequestToken(next(self._ids), target, frame_time)
            self._latest_id = token.request_id
            cached = self._cache.get(target.track_id) if (self.cache_s > 0 and target.track_id is not None) else None
            if cached is not None and now - cached[1] <= self.cache_s:
                self._notices.append(Delivery(Outcome.DELIVERED, token, cached[0], cached=True,
                                              submitted_at=now, finished_at=now))
                self._trim()
                return Submit.CACHED, token
            if self._waiting is not None:   # latest wins: the older waiting request never runs
                old = self._waiting
                self._notices.append(Delivery(Outcome.SUPERSEDED, old.token, submitted_at=old.submitted_at))
                self._trim()
            self._waiting = _Request(token, payload, now)
            self.max_backlog = max(self.max_backlog, 1)
            self._wake.notify()
            return Submit.ACCEPTED, token

    def pending(self):
        """True while a request is waiting or running (for a 'Reading...' overlay)."""
        with self._lock:
            busy = self._waiting is not None or self._running is not None
        return busy and self._thread.is_alive()

    def backlog(self):
        with self._lock:
            return int(self._waiting is not None)

    def poll(self, now=None):
        """Finished requests, each DELIVERED or discarded with the reason. Call every frame."""
        now = self._clock() if now is None else now
        out = []
        with self._lock:
            while self._notices:
                delivery = self._notices.popleft()
                delivery.collected_at = now
                out.append(delivery)
            while self._done:
                request, result, error, finished_at = self._done.popleft()
                delivery = Delivery(self._decide(request.token, error, now), request.token, result, error,
                                    submitted_at=request.submitted_at, started_at=request.started_at,
                                    finished_at=finished_at, collected_at=now)
                if delivery.delivered and self.cache_s > 0 and request.token.target.track_id is not None:
                    self._cache[request.token.target.track_id] = (result, finished_at)
                out.append(delivery)
        return out

    def close(self, timeout=5.0):
        """Stop the worker and join it. Returns True if the thread ended within timeout."""
        with self._lock:
            self._closed = True
            self._waiting = None
            self._wake.notify_all()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def closing(self):
        return self._closed

    @property
    def alive(self):
        return self._thread.is_alive()

    # ----- internals ---------------------------------------------------------
    def _decide(self, token, error, now):
        # caller holds the lock
        if token.request_id != self._latest_id:
            return Outcome.SUPERSEDED
        if error is not None:
            return Outcome.FAILED
        if now - token.frame_time > self.max_age_s:
            return Outcome.EXPIRED
        if self._current is None or now - self._current_seen_at > self.hidden_grace_s:
            return Outcome.TARGET_HIDDEN
        if not same_target(token.target, self._current, self.iou_match):
            return Outcome.TARGET_CHANGED
        return Outcome.DELIVERED

    def _trim(self):
        while len(self._notices) > MAX_OUTBOX:
            self._notices.popleft()

    def _run(self):
        if self._warm_up is not None:
            start = self._clock()
            try:
                self._warm_up()
            except Exception as error:   # warm-up is optional; the first real read will just be slower
                self.warm_up_error = error
            self.warm_up_s = self._clock() - start
        while True:
            with self._lock:
                while self._waiting is None and not self._closed:
                    self._wake.wait()
                if self._closed:
                    return
                request, self._waiting = self._waiting, None
                request.started_at = self._clock()
                self._running = request
            result = error = None
            try:
                result = self._job(request.payload)
            except BaseException as caught:   # reported as FAILED; the worker keeps running.
                # BaseException too (QA 2026-12-05): a SystemExit or similar from
                # the job used to end the thread with _running still set, so
                # pending() stayed True and "Reading..." never cleared.
                error = caught
            finally:
                with self._lock:
                    self._running = None
                    if not self._closed:
                        self._done.append((request, result, error, self._clock()))
                        while len(self._done) > MAX_OUTBOX:
                            self._done.popleft()
            if self._closed:
                return
