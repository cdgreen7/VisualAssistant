"""Loop instrumentation for main.py (VA_PROFILE=on) and the experimental on/off flags.

Two CSV files per run, under VA_PROFILE_DIR (default research/results/realtime/):

  <stamp>_<label>_frames.csv   one row per camera-loop iteration:
      frame, t_s, loop_ms, read_ms, yolo_ms, fps_instant, fps_rolling, ocr_pending, rss_mb, cpu_s, key
  <stamp>_<label>_events.csv   one row per event (press, result, speech, discarded...):
      t_s, event, request_id, value_ms, detail

loop_ms is the whole iteration (camera read, YOLO, drawing, imshow/waitKey and any
work done for a key press), so a synchronous OCR "freeze" is one very long row.
fps_rolling is frames / time over the last ROLLING_FRAMES iterations.
rss_mb: resident memory (psutil if installed, else the peak from resource.getrusage).
cpu_s: process CPU time (all threads), so cpu_s growth / t_s growth = cores in use.
"""
import csv
import os
import sys
import time
from collections import deque

ROLLING_FRAMES = 30
DEFAULT_DIR = os.path.join("research", "results", "realtime")
FRAME_FIELDS = ["frame", "t_s", "loop_ms", "read_ms", "yolo_ms", "fps_instant", "fps_rolling", "ocr_pending",
                "rss_mb", "cpu_s", "key"]
EVENT_FIELDS = ["t_s", "event", "request_id", "value_ms", "detail"]


def env_choice(name, choices=("off", "on"), default="off", environ=None):
    """The value of an environment flag, checked against choices (ValueError otherwise)."""
    value = (os.environ if environ is None else environ).get(name, default).strip().lower() or default
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}")
    return value


def env_on(name, environ=None):
    return env_choice(name, environ=environ) == "on"


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10   # bytes on macOS, KiB on Linux


class LoopProfiler:
    def __init__(self, directory=None, label="run", clock=time.perf_counter, cpu=time.process_time, memory=rss_mb):
        self.clock, self.cpu, self.memory = clock, cpu, memory
        directory = directory or DEFAULT_DIR
        os.makedirs(directory, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = os.path.join(directory, f"{stamp}_{label}")
        self.frames_path, self.events_path = base + "_frames.csv", base + "_events.csv"
        self._frames_file = open(self.frames_path, "w", newline="")
        self._events_file = open(self.events_path, "w", newline="")
        self._frames = csv.DictWriter(self._frames_file, FRAME_FIELDS)
        self._events = csv.DictWriter(self._events_file, EVENT_FIELDS)
        self._frames.writeheader()
        self._events.writeheader()
        self.start = clock()
        self._recent = deque(maxlen=ROLLING_FRAMES + 1)
        self._last_end = None
        self.count = 0
        self.loop_ms = []

    def now(self):
        return self.clock() - self.start

    def frame(self, loop_start, read_ms, yolo_ms, ocr_pending=False, key=-1):
        """Call at the end of each loop iteration; loop_start is clock() at its top."""
        end = self.clock()
        loop_ms = (end - loop_start) * 1000
        instant = 1 / (end - self._last_end) if self._last_end is not None and end > self._last_end else 0.0
        self._last_end = end
        self._recent.append(end)
        rolling = (len(self._recent) - 1) / (self._recent[-1] - self._recent[0]) \
            if len(self._recent) > 1 and self._recent[-1] > self._recent[0] else 0.0
        self.count += 1
        self.loop_ms.append(loop_ms)
        self._frames.writerow({
            "frame": self.count, "t_s": f"{end - self.start:.4f}", "loop_ms": f"{loop_ms:.2f}",
            "read_ms": f"{read_ms:.2f}", "yolo_ms": f"{yolo_ms:.2f}", "fps_instant": f"{instant:.2f}",
            "fps_rolling": f"{rolling:.2f}", "ocr_pending": int(bool(ocr_pending)),
            "rss_mb": f"{self.memory():.1f}", "cpu_s": f"{self.cpu():.3f}", "key": key})
        return rolling

    def event(self, name, request_id="", value_s=None, detail=""):
        self._events.writerow({"t_s": f"{self.now():.4f}", "event": name, "request_id": request_id,
                               "value_ms": "" if value_s is None else f"{value_s * 1000:.1f}", "detail": detail})
        self._events_file.flush()

    def summary(self):
        if not self.loop_ms:
            return "profile: no frames"
        ordered = sorted(self.loop_ms)
        p = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
        elapsed = self._recent[-1] - self.start if self._recent else 0
        return (f"profile: {self.count} frames in {elapsed:.1f} s ({self.count / max(elapsed, 1e-9):.1f} FPS), "
                f"loop p50 {p(0.5):.1f} ms, p95 {p(0.95):.1f} ms, max {ordered[-1]:.0f} ms; "
                f"rss {self.memory():.0f} MB, cpu {self.cpu():.1f} s\n  {self.frames_path}\n  {self.events_path}")

    def close(self):
        for f in (self._frames_file, self._events_file):
            if not f.closed:
                f.close()
