"""Phase 5 (the rest): is this crop worth reading, and if not, what should the user do?

assess(crop) -> Quality with `problems` (most important first) and the measurements.
Three checks, each measured on synthetic label crops before choosing its threshold:

  too_small  shorter side < MIN_SIDE_PX (60 px): the print can't be read at that size.
             "Move the bottle closer."
  too_dark   mean grey level < DARK_MEAN (50 of 255). A label at a quarter of normal
             brightness measured 54. "Too dark. Turn on a light."
  no_print   local contrast < PRINT_CONTRAST (18): the 99th percentile of |grey - local
             mean| (31 px box, at analysis scale). Measured: every crop with print, even
             one small line, a dark label or a heavily blurred one, >= 25; a blank side,
             evenly lit or shaded, 10.5 (camera noise sigma 6). Usually the back of the
             bottle or a washed-out image. "No print visible. Turn the label toward the camera."

Deliberately NOT checked (see docs/phase-05-frame-quality):
  blur   The Laplacian variance (best_frame's sharpness) is dominated by camera noise: a
         blank white crop scored 324, a label blurred with sigma 5 scored 325-329, a sharp
         one 1423-4980 depending on scale. No fixed threshold separates "too blurry";
         best_frame's relative choice (the sharpest of the last crops) stays the tool.
  glare  The share of clipped (>= 250) pixels was 0.44 for a white label in bright light
         without glare and 0.29 for a label with a glare spot: it can't tell them apart.

How main.py uses it (never blocks a key press):
  'i'   always reads. If the result names no product and the crop had a problem, the hint
        names the problem instead of the generic "turn the label".
  auto  a crop with a problem isn't read (no OCR second spent, no attempt used); the hint
        is spoken once per bottle (vision/auto_announce.py).
VA_QUALITY=off turns the checks off.
"""
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from vision.best_frame import analysis_scale, to_gray

MIN_SIDE_PX = 60
DARK_MEAN = 50.0
PRINT_CONTRAST = 18.0
CONTRAST_BOX = 31

HINTS = {
    "too_small": "Move the bottle closer",
    "too_dark": "Too dark. Turn on a light",
    "no_print": "No print visible. Turn the label toward the camera",
}


@dataclass
class Quality:
    problems: List[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self):
        return not self.problems

    @property
    def hint(self):
        return HINTS[self.problems[0]] if self.problems else None


def local_contrast(gray):
    g = gray.astype(np.float32)
    return float(np.percentile(np.abs(g - cv2.blur(g, (CONTRAST_BOX, CONTRAST_BOX))), 99))


def assess(crop):
    """Quality of a clean BGR (or grey) crop; an empty crop is too small."""
    if crop is None or getattr(crop, "size", 0) == 0:
        return Quality(["too_small"], {})
    h, w = crop.shape[:2]
    gray = to_gray(analysis_scale(crop))
    metrics = {"width": int(w), "height": int(h), "mean": round(float(gray.mean()), 1),
               "contrast": round(local_contrast(gray), 1)}
    problems = []
    if min(h, w) < MIN_SIDE_PX:
        problems.append("too_small")
    if metrics["mean"] < DARK_MEAN:
        problems.append("too_dark")
    if metrics["contrast"] < PRINT_CONTRAST:
        problems.append("no_print")
    return Quality(problems, metrics)
