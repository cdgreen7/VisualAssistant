"""Record real test sessions of main.py for the proposal's evaluation (VA_RECORD=on).

Each 'i' or 'b' press becomes one record: the clean crop that was read, the OCR text,
the label result, the barcode lookups, the label + barcode combination, what was
spoken and the timings. research/session_report.py turns sessions into the proposal's
metrics (barcode decode rate, lookup hit rate, identity gain, speech latency).

One folder per run, under VA_RECORD_DIR (default research/results/sessions/, which is
gitignored: the crops are private photographs):

  <stamp>/presses.jsonl   one JSON object per finished press (see Press.to_dict)
  <stamp>/speech.jsonl    one JSON object per phrase actually spoken: press, text,
                          start_s / end_s (seconds since the session started)
  <stamp>/labels.csv      one row per press for the person testing to fill in:
                          the expected product and the conditions. Pre-filled from
                          VA_RECORD_TAGS, e.g.
                            VA_RECORD_TAGS="product_ndc=63981-604 upc=096619355402 angle=0 glare=none distance_cm=30"
                          Edit it after the session to correct anything (e.g. mark a
                          press where the wrong bottle was in view as excluded=yes).
  <stamp>/crops/<press>_<kind>.jpg   the crops that were read

Truth comes only from labels.csv, written by the person testing, never from the
system's own output. Times are time.perf_counter() differences, so they are only
compared within a session.
"""
import csv
import json
import os
import threading
import time
from dataclasses import dataclass, field

import cv2

DEFAULT_DIR = os.path.join("research", "results", "sessions")
LABEL_FIELDS = ["press", "key", "spoken", "product_ndc", "upc", "angle", "glare", "distance_cm", "motion",
                "lighting", "excluded", "notes"]
TAG_FIELDS = LABEL_FIELDS[3:-1]


def parse_tags(text):
    """'product_ndc=63981-604 angle=0' -> {'product_ndc': '63981-604', 'angle': '0'} (unknown keys rejected)."""
    tags = {}
    for item in (text or "").split():
        key, sep, value = item.partition("=")
        if not sep or key not in TAG_FIELDS:
            raise ValueError(f"VA_RECORD_TAGS: {item!r} is not one of {', '.join(f'{k}=...' for k in TAG_FIELDS)}")
        tags[key] = value
    return tags


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "value") and value.__class__.__module__ != "builtins":   # Enums
        return value.value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def summarize_detection(detection, position=None):
    if detection is None:
        return None
    return {"class": detection["class_name"], "confidence": round(float(detection["confidence"]), 4),
            "box": [int(v) for v in detection["box"]], "position": position,
            "track_id": detection.get("track_id")}


def summarize_label(ocr_results, result):
    """What the label reading said, including the product NDCs it would name if VERIFIED."""
    summary = {"ocr": [{"text": r.get("text"), "confidence": round(float(r.get("confidence", 0)), 4)}
                       for r in ocr_results or []]}
    if result is None:
        return summary
    summary.update(status=result.status.value, level=result.level.value, reason=result.reason,
                   candidates=len(result.candidates))
    if result.candidates:
        top = result.candidates[0]
        summary["top_ingredients"] = [list(i) for i in top.ingredients]
        if result.status.value == "VERIFIED":
            summary["named_product_ndcs"] = sorted({r["product_ndc"] for r in top.records})
    return summary


def summarize_lookups(lookups, foods=None):
    foods = foods or {}
    return [{"type": l.observation.get("type"), "value": l.observation.get("value"),
             "decoded": bool(l.observation.get("decoded")), "status": l.status.value, "reason": l.reason,
             "record_ndc": l.record["product_ndc"] if l.record else None,
             "brand": l.record["brand_name"] if l.record else None,
             "package_ndc": l.package["package_ndc"] if l.package else None,
             "food": foods.get(i)} for i, l in enumerate(lookups or [])]


def summarize_combined(rec):
    if rec is None:
        return None
    return {"outcome": rec.outcome.value, "reason": rec.reason,
            "record_ndc": rec.record["product_ndc"] if rec.record else None,
            "brand": rec.record["brand_name"] if rec.record else None,
            "package_ndc": rec.package["package_ndc"] if rec.package else None}


@dataclass
class Press:
    """One key press being recorded. Methods are safe to call in any order."""
    recorder: "SessionRecorder"
    id: int
    key: str
    t_press: float
    fields: dict = field(default_factory=dict)
    times: dict = field(default_factory=dict)
    finished: bool = False

    def set(self, **fields):
        self.fields.update(fields)

    def mark(self, name, t=None):
        """Seconds from the key press to now (or t) under times[name]; only the first mark counts."""
        self.times.setdefault(name, round((time.perf_counter() if t is None else t) - self.t_press, 4))

    def crop(self, kind, image):
        if image is not None and getattr(image, "size", 0):
            name = f"{self.id:04d}_{kind}.jpg"
            cv2.imwrite(os.path.join(self.recorder.crops_dir, name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.fields.setdefault("crops", {})[kind] = os.path.join("crops", name)

    def spoken(self, text):
        self.fields.setdefault("spoken", []).append(text)
        self.mark("say_call")

    def finish(self, outcome="done"):
        self.recorder._finish(self, outcome)

    def to_dict(self):
        return _jsonable({"press": self.id, "key": self.key, "t_press_s": round(self.t_press - self.recorder.t0, 4),
                          **self.fields, "times_s": self.times})


class NullPress:
    """Stands in for Press when recording is off: every method does nothing."""
    id = None

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


NULL_PRESS = NullPress()


class SessionRecorder:
    def __init__(self, directory=None, tags=None, clock=time.perf_counter):
        self.clock, self.t0 = clock, clock()
        self.tags = dict(tags or {})
        base = directory or DEFAULT_DIR
        self.dir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S"))
        suffix = 1
        while os.path.exists(self.dir):
            suffix += 1
            self.dir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S") + f"-{suffix}")
        self.crops_dir = os.path.join(self.dir, "crops")
        os.makedirs(self.crops_dir)
        self._lock = threading.Lock()
        self._next_id = 1
        self._open = {}
        with open(os.path.join(self.dir, "labels.csv"), "w", newline="") as f:
            csv.writer(f).writerow(LABEL_FIELDS)
        with open(os.path.join(self.dir, "session.json"), "w") as f:
            json.dump({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "tags": self.tags}, f, indent=1)

    @classmethod
    def from_env(cls, environ=None):
        """A recorder if VA_RECORD=on, else None. Bad VA_RECORD / VA_RECORD_TAGS values raise ValueError."""
        from vision.profiler import env_on
        env = os.environ if environ is None else environ
        tags = parse_tags(env.get("VA_RECORD_TAGS", ""))
        if not env_on("VA_RECORD", environ=env):
            return None
        return cls(env.get("VA_RECORD_DIR") or None, tags)

    def begin(self, key, t_press=None):
        with self._lock:
            press = Press(self, self._next_id, key, self.clock() if t_press is None else t_press)
            self._next_id += 1
            self._open[press.id] = press
        return press

    def _finish(self, press, outcome):
        with self._lock:
            if press.finished:
                return
            press.finished = True
            press.fields["outcome"] = outcome
            self._open.pop(press.id, None)
            with open(os.path.join(self.dir, "presses.jsonl"), "a") as f:
                f.write(json.dumps(press.to_dict()) + "\n")
            row = {"press": press.id, "key": press.key, "spoken": " | ".join(press.fields.get("spoken", [])),
                   **self.tags}
            with open(os.path.join(self.dir, "labels.csv"), "a", newline="") as f:
                csv.DictWriter(f, LABEL_FIELDS).writerow(row)

    def speech(self, press_id, text, start, end):
        """Called from the speaker's thread when a phrase was actually spoken."""
        with self._lock:
            with open(os.path.join(self.dir, "speech.jsonl"), "a") as f:
                f.write(json.dumps({"press": press_id, "text": text, "start_s": round(start - self.t0, 4),
                                    "end_s": round(end - self.t0, 4)}) + "\n")

    def close(self):
        """Write any press still waiting (e.g. a background reading cut off by 'q')."""
        for press in list(self._open.values()):
            press.finish("unfinished")
        return self.dir
