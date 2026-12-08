# Visual Assistant

Visual Assistant helps blind and low-vision users identify what they are holding. A webcam watches the item, the program finds it, reads its label and barcode, and says what it is out loud: "Ibuprofen 200 milligrams, center." A medicine is named only when the evidence checks out; otherwise it says "not confirmed". Everything runs offline on a laptop, with no language model.

Class project for CSCE A485 / A685 (Computer & Machine Vision) by Caden Greenhalgh and Riday Jana.

## Features

- **Object detection:** finds bottles, cups, boxes, books, phones and other label-carrying objects, and says where they are (left, center, right).
- **Label reading:** reads the label of the item in view and matches it against the FDA's over-the-counter drug catalog.
- **Barcode reading:** decodes UPC/EAN barcodes and looks them up in the FDA catalog, then in Open Food Facts for food (and optionally Open Beauty Facts and Open Products Facts).
- **Safety first:** a label and a barcode of the same item are combined, and a product is named only when the label verifies, the barcode resolves, or both agree. If they disagree, nothing is named.
- **Object tracking:** follows the same item between frames, so readings can be combined while you turn a bottle, and two different bottles are never mixed up.
- **Spoken feedback:** results are spoken aloud, only when useful, with a hint when something can't be read ("Too dark", "Move it closer", "No print visible").
- **Hands-free mode:** hold an item still and it is named once; objects that come into view are announced ("Cup, left."), never people or furniture.
- **Printed text:** non-medicine labels are read aloud ("Printed text: …"); text that looks like a medicine label never is.
- **Settings window:** turn features on and off and start or stop the assistant without the terminal.
- **Evaluation tools:** record test sessions, review photos with two independent reviewers, and build a report for every metric in our proposal.

## How it works

1. **OpenCV** reads frames from the webcam.
2. **YOLO** (COCO-pretrained nano model) detects objects and their position; our **tracker** gives each object a stable id across frames.
3. The selected object is cropped and checked for size, darkness and visible print.
4. **EasyOCR** reads the label text and **zxing-cpp** reads the barcode from the same crop.
5. The text is matched against the **openFDA NDC catalog**; the barcode is looked up in the FDA catalog, then **Open Food Facts**.
6. Readings of the same tracked item are combined, and the result or a hint is spoken with offline **text-to-speech**.

## Tech stack

| Part | Technologies |
|---|---|
| Vision | Python, OpenCV, Ultralytics YOLO, EasyOCR, zxing-cpp |
| Product data | openFDA NDC catalog (JSON), Open Food Facts (SQLite), both stored locally |
| Speech | macOS `say`; `pyttsx3` on Windows and Linux |
| Settings window | tkinter |
| Tests | pytest |

## Hardware

| Part | Used for |
|---|---|
| Laptop (macOS, Windows or Linux) | Running the assistant; no GPU needed |
| Built-in or USB webcam | Seeing the item |
| Speakers or headphones | Spoken results |

## Controls

| Key | Does |
|---|---|
| `i` | Identify the item in view (reads its label) |
| `b` | Read the barcode of the same item |
| `o` | List everything in view |
| `q` | Quit |

If `i` says "not confirmed", turn the label and press `i` again: readings of the same item are combined. Reading the label and the barcode within 30 seconds, in either order, combines the two.

## Repo layout

- **`main.py`** – the assistant: camera loop, keys, speech.
- **`launcher.py`** – the settings window.
- **`vision/`** – detection, tracking, OCR, barcodes, frame quality, speech and hands-free mode.
- **`vision/products/`** – medicine matching, barcode lookup and the product databases.
- **`research/`** – evaluation tools: photo review, session reports and the final report.
- **`tests/`** – automated tests.
- **`docs/`** – development notes for each phase. Start at [docs/README.md](docs/README.md).

## Getting started

### Install dependencies

1. **Python 3** (tested on 3.12 and 3.15)
2. A virtual environment with the requirements:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Speech** on Windows or Linux (macOS uses the built-in `say`):
   ```bash
   pip install pyttsx3
   ```
4. **tkinter** for the settings window, if you use Homebrew's Python:
   ```bash
   brew install python-tk@3.15      # match your Python version
   ```

### Build the product databases (once)

```bash
python -m vision.products.build_cache            # FDA over-the-counter drug catalog
python -m vision.products.build_food_cache       # Open Food Facts (~0.9 GB download, a few minutes)
```

Add `--source beauty` or `--source products` to `build_food_cache` for cosmetics and other products. Details in [docs/food-database](docs/food-database/README.md).

### Run the assistant

```bash
python launcher.py       # settings window: tick what you want, then Start
python main.py           # or straight from the terminal with the defaults
```

Settings can also be given as environment variables, for example hands-free mode:

```bash
VA_AUTO=on VA_ASYNC_OCR=on python main.py
```

The settings window shows the matching command for whatever you have ticked. All settings are listed in [docs/settings-gui](docs/settings-gui/README.md).

### Choose the camera

The assistant uses camera 0 and prints which one it opened. If the wrong camera opens (on a Mac, often an iPhone through Continuity Camera), set another one in the window or with `VA_CAMERA_INDEX=1 python main.py`.

If it says **"Couldn't open camera"**, the app you run Python from needs camera permission: on macOS, System Settings → Privacy & Security → Camera, turn on Terminal (or VS Code), then reopen it. **"Opened but delivered no frame"** means another app is using the camera.

### Run the tests

```bash
pytest
```

### Run the evaluation

```bash
VA_RECORD=on python main.py                  # record a test session, then fill in its labels.csv
python -m research.final_report              # build the report for every proposal metric
```

The test plan is in [docs/session-recording](docs/session-recording/README.md) and the report in [docs/phase-08-final-evaluation](docs/phase-08-final-evaluation/README.md).
