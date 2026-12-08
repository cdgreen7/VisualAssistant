# Settings window

Status: implemented on `feature/settings-gui` (on top of `feature/objects-and-text`), not yet
committed. Tested with a fake `main.py` and in a virtual display; not yet used with a real camera.

## What it is

`python launcher.py` opens a window with every `VA_` setting `main.py` reads, grouped as
Basics, Hands-free, What is read, Accuracy and safety, and Testing and evaluation. Each is a
checkbox (on/off), a drop-down (a fixed list) or a text box, with one line saying what it does.

- **Start** runs `main.py` with those settings; its output appears in the window.
  **Stop** sends Ctrl-C, so `main.py` closes normally and releases the camera (killed after
  10 s if it doesn't). Closing the window stops it too. Keys: Ctrl/Cmd+Enter starts, Escape stops.
- Settings are read when `main.py` starts: change them, then Stop and Start again.
- **Save as default** writes the settings that differ from the defaults to `va_settings.json`
  (git-ignored); the window opens with them next time. **Reset to defaults** puts everything back
  (it doesn't touch the saved file until you save).
- A setting that can't take effect is greyed out: hands-free needs tracking on, announcing
  objects needs hands-free on, combining readings needs tracking, recording tags need recording on.
- "Same settings from a terminal" shows the equivalent command, e.g.
  `VA_AUTO=on VA_ASYNC_OCR=on python main.py`, so a run can be repeated without the window.

`main.py` is unchanged: the window only starts it with environment variables, exactly as typing
them in a terminal does. Setting a variable in the terminal you launch the window from is
overridden by the window's value.

## Why a launcher and not settings inside main.py

`main.py` reads its settings once at start-up, and several (tracking, background OCR, recording)
build objects then. Changing them mid-run would mean rewriting how each part starts, which is
other people's code (constraint: add, don't rewrite). A launcher adds the feature without
touching any of it. tkinter is part of Python, so nothing is added to `requirements.txt`, and it
is a desktop window, not a web interface (constraint 2).

## Files

- `vision/settings.py`: the list of settings (name, label, group, default, allowed values, help,
  which other setting it needs), checking values, loading and saving `va_settings.json`, the
  environment and command line, and `Runner`, which starts and stops `main.py`.
- `launcher.py`: the window. It only shows what `vision/settings.py` describes, so a new setting
  is added there once.
- `tests/test_settings.py`: every `VA_` setting the code reads is in the list with the code's
  default (found by scanning `main.py` and `vision/`); checking, dependencies, save/load (only
  changes saved; bad or unknown values ignored), environment and command line; starting a fake
  `main.py` with the settings and stopping it with Ctrl-C; and the window itself (greying out,
  saving, start/stop, reset), skipped when tkinter or a display isn't available.

`VA_RECORD_DIR` and `VA_PROFILE_DIR` (output folders) are left out of the window; set them in a
terminal if needed.

## Setup

tkinter comes with the python.org installers. Homebrew's Python needs it separately:

```bash
brew install python-tk@3.15      # match your Python version (python3 --version)
python -c "import tkinter"       # no error = ready
```

## Testing done

- Full suite on the Mac: 592 passed, 2 skipped (the window test needs tkinter, which the venv
  lacks).
- Window test and runner tests with tkinter in a virtual display (Linux, Python 3.12): pass.
- Driven by a script with a fake `main.py`: greying out when tracking is turned off, starting with
  hands-free + recording + tags (the fake printed the received settings), Stop ending it with
  "stopped cleanly" and exit code 0, a bad camera number refused on save, saved file containing only
  the changed values. Screenshots checked: the settings list scrolls when the window is short.

Not yet done: a run with the real camera and speech from the window, and a check on Windows (Stop
there ends the process without Ctrl-C, so the camera is released by the operating system).
