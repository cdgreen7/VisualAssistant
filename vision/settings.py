"""Every setting of main.py in one place, for the settings window (launcher.py).

main.py reads its settings from environment variables when it starts (VA_AUTO=on python
main.py). SETTINGS lists each one with its default, its allowed values and a plain description;
the window shows them, and Runner starts main.py with the chosen values as its environment.
Nothing here changes how main.py reads settings: running main.py directly works as before.

Dependencies (enabled): some settings only do anything when another is on, e.g. hands-free
mode needs tracking. The window greys those out; to_env() still passes every value, and main.py
applies its own rules (it says "VA_AUTO=on needs tracking" and turns it off).

Saved choices: a JSON file (SETTINGS_FILE, gitignored), only values that differ from the default.
"""
import json
import os
import queue
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Optional, Tuple

ON_OFF = ("on", "off")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_FILE = os.path.join(ROOT, "va_settings.json")


@dataclass(frozen=True)
class Setting:
    env: str
    label: str
    group: str
    default: str
    choices: Optional[Tuple[str, ...]] = ON_OFF     # None: free text
    help: str = ""
    requires: Tuple[Tuple[str, str], ...] = ()      # ((env, value), ...) that must hold for it to matter


SETTINGS = (
    # Basics
    Setting("VA_CAMERA_INDEX", "Camera number", "Basics", "0", None,
            "0 is usually the built-in camera; try 1 or 2 if the wrong one (or an iPhone) opens."),
    Setting("VA_SPEECH", "Speak results", "Basics", "on", ON_OFF,
            "Say results aloud (macOS 'say'; pyttsx3 elsewhere). Off: results are only printed."),
    # Hands-free
    Setting("VA_AUTO", "Hands-free: read what is held up", "Hands-free", "off", ON_OFF,
            "Reads the item held still in front of the camera without a key press and names it once.",
            requires=(("VA_TRACKING", "on"),)),
    Setting("VA_AUTO_OBJECTS", "Hands-free: announce objects", "Hands-free", "on", ON_OFF,
            "Also says objects that come into view (\"Cup, left.\"), never people or furniture.",
            requires=(("VA_AUTO", "on"), ("VA_TRACKING", "on"))),
    Setting("VA_ASYNC_OCR", "Keep the video running while reading", "Hands-free", "off", ON_OFF,
            "Reads labels in the background (recommended with hands-free mode)."),
    # What is read
    Setting("VA_READ_TEXT", "Read printed text of non-medicine labels", "What is read", "on", ON_OFF,
            "\"Printed text: ...\" for labels that aren't medicine. Never for text that looks like a medicine label."),
    Setting("VA_CENTER_FALLBACK", "Read the centre when nothing is detected", "What is read", "on", ON_OFF,
            "If no bottle, cup, book, phone... is detected, 'i' and 'b' read the middle of the frame."),
    Setting("VA_QUALITY", "Say why a view can't be read", "What is read", "on", ON_OFF,
            "\"Too dark\", \"Move it closer\", \"No print visible\"; hands-free mode skips such views."),
    Setting("VA_TARGET_SELECTION", "Which object to read", "What is read", "confidence",
            ("confidence", "confidence_validated", "weighted", "center", "area"),
            "confidence: the one YOLO is surest of (default). weighted/center/area: experimental (Phase 3)."),
    # Accuracy and safety
    Setting("VA_TRACKING", "Follow objects between frames", "Accuracy and safety", "on", ON_OFF,
            "Needed for hands-free mode and for combining readings; tells bottles apart."),
    Setting("VA_MULTI_FRAME", "Combine repeated readings of one item", "Accuracy and safety", "on", ON_OFF,
            "Press 'i' again after turning the label: readings of the same item count together.",
            requires=(("VA_TRACKING", "on"),)),
    Setting("VA_STRENGTH_GUARD", "Strength check on medicine names", "Accuracy and safety", "contradiction",
            ("contradiction", "strict", "off"),
            "contradiction (default) blocks a name when an amount contradicts it; strict also needs each "
            "amount next to its ingredient."),
    Setting("VA_BEST_FRAME", "Read the sharpest recent view", "Accuracy and safety", "off", ON_OFF,
            "Picks the sharpest of the last 8 views of the item before reading (experimental)."),
    Setting("VA_OCR_WARMUP", "Warm up the text reader at start", "Accuracy and safety", "off", ON_OFF,
            "One practice read at start-up so the first real one isn't slower."),
    # Testing and evaluation
    Setting("VA_RECORD", "Record this session for the evaluation", "Testing and evaluation", "off", ON_OFF,
            "Saves each reading to research/results/sessions/ with a labels.csv to fill in."),
    Setting("VA_RECORD_TAGS", "Recording tags", "Testing and evaluation", "", None,
            "e.g. product_ndc=63981-604 upc=096619355402 angle=0 glare=none distance_cm=30",
            requires=(("VA_RECORD", "on"),)),
    Setting("VA_PROFILE", "Measure speed (FPS, timings)", "Testing and evaluation", "off", ON_OFF,
            "Writes per-frame timings to research/results/realtime/."),
)
BY_ENV = {s.env: s for s in SETTINGS}
GROUPS = tuple(dict.fromkeys(s.group for s in SETTINGS))


def defaults():
    return {s.env: s.default for s in SETTINGS}


def validate(values):
    """{env: problem} for values the setting doesn't accept (empty dict if all are fine)."""
    problems = {}
    for env, value in values.items():
        setting = BY_ENV.get(env)
        if setting is None:
            problems[env] = "unknown setting"
        elif setting.choices is not None and value not in setting.choices:
            problems[env] = f"must be one of {', '.join(setting.choices)}"
        elif env == "VA_CAMERA_INDEX" and not str(value).strip().isdigit():
            problems[env] = "must be a whole number"
        elif env == "VA_RECORD_TAGS" and value.strip():
            try:
                from vision.session_recorder import parse_tags
                parse_tags(value)
            except ValueError as error:
                problems[env] = str(error)
    return problems


def enabled(env, values):
    """True if the setting matters with these values (its requirements hold)."""
    return all(values.get(other, BY_ENV[other].default) == need for other, need in BY_ENV[env].requires)


def load(path=SETTINGS_FILE):
    """Defaults, overridden by a saved file's valid values (unknown or invalid ones are ignored)."""
    values = defaults()
    if os.path.exists(path):
        try:
            with open(path) as f:
                saved = json.load(f)
        except (OSError, ValueError):
            saved = {}
        good = {k: str(v) for k, v in saved.items() if k in BY_ENV}
        bad = validate(good)
        values.update({k: v for k, v in good.items() if k not in bad})
    return values


def save(values, path=SETTINGS_FILE):
    """Write only what differs from the defaults; raises ValueError for invalid values."""
    problems = validate(values)
    if problems:
        raise ValueError("; ".join(f"{k}: {v}" for k, v in problems.items()))
    changed = {k: v for k, v in values.items() if v != BY_ENV[k].default}
    with open(path, "w") as f:
        json.dump(changed, f, indent=1, sort_keys=True)
    return changed


def to_env(values, base=None):
    """The environment main.py runs with: base (default os.environ) plus every setting's value.
    Empty free-text values are left out (main.py's own default applies)."""
    env = dict(os.environ if base is None else base)
    for setting in SETTINGS:
        value = str(values.get(setting.env, setting.default))
        if value == "" and setting.choices is None:
            env.pop(setting.env, None)
        else:
            env[setting.env] = value
    return env


def command_line(values):
    """The same run as a shell command, for the README or a terminal (only non-defaults)."""
    changed = [f"{k}={json.dumps(v) if ' ' in v else v}" for k, v in values.items() if v != BY_ENV[k].default]
    return " ".join(changed + ["python", "main.py"])


@dataclass
class Runner:
    """Starts and stops main.py with chosen settings; collects its output lines in a queue."""
    command: Tuple[str, ...] = (sys.executable, "-u", "main.py")
    cwd: str = ROOT
    process: Optional[subprocess.Popen] = None
    lines: "queue.Queue[str]" = field(default_factory=queue.Queue)

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def start(self, values):
        problems = validate(values)
        if problems:
            raise ValueError("; ".join(f"{k}: {v}" for k, v in problems.items()))
        if self.running:
            raise RuntimeError("already running")
        self.process = subprocess.Popen(list(self.command), cwd=self.cwd, env=to_env(values),
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._read, args=(self.process,), daemon=True).start()
        return self.process

    def _read(self, process):
        for line in process.stdout:
            self.lines.put(line.rstrip("\n"))
        process.wait()
        self.lines.put(f"[main.py ended with code {process.returncode}]")

    def stop(self, timeout=10):
        """Like Ctrl+C (so main.py releases the camera and finishes speaking), then terminate."""
        if not self.running:
            return None
        if os.name == "posix":
            self.process.send_signal(signal.SIGINT)
        else:
            self.process.terminate()
        try:
            return self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            return self.process.wait(5)

    def drain(self):
        """Output lines received since the last call."""
        out = []
        while True:
            try:
                out.append(self.lines.get_nowait())
            except queue.Empty:
                return out
