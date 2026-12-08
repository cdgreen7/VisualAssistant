# Visual Assistant

A visual assistant for blind and low-vision users. 

## Hardware

- Laptop or USB webcam

## Pipeline

camera → YOLO object detection → spatial position → OCR / barcode → audio feedback

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py # or python3 main.py
```

Press `q` to quit.

Or choose the settings in a window and start from there:

```bash
python launcher.py
```

Tick what you want (hands-free, speech, which camera…), press Start; Stop and Start again after
changing a setting. "Save as default" keeps your choices. Homebrew Python needs
`brew install python-tk@3.15` first ([docs/settings-gui](docs/settings-gui/README.md)).

Keys: `i` identifies the item in view (a bottle, cup, box seen as a book, phone…, or the centre of
the frame if nothing is detected; OCR + FDA match). `b` reads the barcode on
that same bottle (falling back to the whole frame if no bottle is detected or it has
no barcode) and looks it up in the FDA catalog.

If the front label and the barcode of the same bottle are read within 30 seconds
(either order: `i` then turn the bottle and `b`, or the reverse), the two are combined:
"Label and barcode match: …" names the product only when both point at it, and
"Label and barcode disagree" names nothing. `i` also checks the bottle for a barcode itself.

Results are also spoken aloud. A product is named only when it is confirmed;
otherwise you hear "not confirmed". `VA_SPEECH=0 python main.py` turns speech off.
macOS uses the built-in `say`; on Windows and Linux install `pyttsx3` (`pip install pyttsx3`).

Labels that aren't medicine are read aloud ("Printed text: …"), never text that looks like a
medicine label (`VA_READ_TEXT=off` turns this off).

To also name food and grocery barcodes, build the offline Open Food Facts lookup once
(downloads ~0.9 GB, takes a few minutes): `python -m vision.products.build_food_cache`
(see [docs/food-database](docs/food-database/README.md)). Add `--source beauty` and
`--source products` for cosmetics and other products.

Hands-free: `VA_AUTO=on VA_ASYNC_OCR=on python main.py` reads the item you hold still in front
of the camera without a key press and names it once, and announces objects that come into view
("Cup, left."; never people or furniture). Press `o` any time to hear everything in view (see [docs/auto-announce](docs/auto-announce/README.md)).

If `i` says "not confirmed", turn the label and press `i` again: readings of the same bottle
are pooled (`VA_MULTI_FRAME=off` turns that off).

When nothing is named, the hint says why if the camera can tell: "Too dark", "Move the bottle
closer" or "No print visible" (`VA_QUALITY=off` turns these checks off).

Each detected object shows a track number (`#1 RIGHT`): the same number while it is the
same object. `VA_TRACKING=off` turns tracking off.

The final evaluation report, from whatever has been recorded: `python -m research.final_report`
(see [docs/phase-08-final-evaluation](docs/phase-08-final-evaluation/README.md)).

To record a test session for the evaluation: `VA_RECORD=on python main.py`, then
`python -m research.session_report research/results/sessions`
(see [docs/session-recording](docs/session-recording/README.md)).

## Camera selection and permissions

`main.py` uses camera 0 unless `VA_CAMERA_INDEX` names another one. It prints the
camera it uses ("Using camera 0.").

```bash
VA_CAMERA_INDEX=1 python main.py           # macOS / Linux
$env:VA_CAMERA_INDEX=1; python main.py     # Windows PowerShell
```

A Mac can list several cameras: the built-in camera, iPhones through Continuity
Camera, and virtual cameras. Index 0 is not always the built-in one, so if the wrong
camera (or a phone) opens, try 1 or 2. `system_profiler SPCameraDataType` lists the
cameras macOS sees, though not in OpenCV's order.

If the camera doesn't start, `main.py` says why instead of closing silently:

- **"Couldn't open camera N"** usually means the app running Python has no camera
  permission. On macOS, open System Settings > Privacy & Security > Camera, turn on
  the app you run `main.py` from (Terminal, iTerm or VS Code), then quit and reopen
  that app. If it isn't listed, or access was refused earlier, run
  `tccutil reset Camera com.apple.Terminal` (use your app's bundle ID) and start
  `main.py` again to get the permission prompt. It can also mean the index doesn't
  exist: try another `VA_CAMERA_INDEX`.
- **"Camera N opened but delivered no frame"**: the camera is in use by another
  app (video calls), asleep, or a Continuity Camera iPhone that is locked or out of
  range. Close the other app, or choose another index.
- **"The camera stopped delivering frames"** while running: the camera was
  disconnected or taken by another app. Brief dropouts (under about a second) are
  retried automatically.

## Development documentation

Phase-by-phase notes (roadmap, changes, tests, findings and limitations) are in [docs/README.md](docs/README.md).
