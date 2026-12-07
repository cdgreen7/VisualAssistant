"""Sharpest recent crop of the target, and a colour check for "same bottle?" (EXPERIMENTAL).

Used by main.py when VA_BEST_FRAME=on (sharpest of the last crops) and VA_ASYNC_OCR=on
(colour check before a background result is shown). Pure numpy + OpenCV.

Extracted from the Phase 5 frame-quality study (vision/quality.py and
research/ocr_quality_study.py on the exp/frame-quality-ocr branch); only the parts the
application uses are here.

Sharpness: variance of the 4-neighbour Laplacian, Var(L), on a grey copy downscaled
(INTER_AREA) so the long side is at most ANALYSIS_LONG_SIDE. Blur removes high
frequencies, so Var(L) falls.

Colour: Bhattacharyya distance between hue-saturation histograms,
d = sqrt(1 - sum_i sqrt(p_i q_i)) for normalised histograms (0 identical, 1 disjoint).
"""
import time

import cv2
import numpy as np

ANALYSIS_LONG_SIDE = 640


def to_gray(image):
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = image[:, :, :3]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def analysis_scale(image, long_side=ANALYSIS_LONG_SIDE):
    """Downscale (INTER_AREA) so the long side is <= long_side; never upscale."""
    h, w = image.shape[:2]
    factor = long_side / max(h, w)
    if factor >= 1:
        return image
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def laplacian_variance(gray):
    """Variance of the 4-neighbour Laplacian (OpenCV ksize=1)."""
    return float(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F, ksize=1).var())


def select_best(items, key):
    """Index of the item with the largest key(item); ties -> earliest; None if empty."""
    best, best_value = None, None
    for i, item in enumerate(items):
        value = key(item)
        if best_value is None or value > best_value:
            best, best_value = i, value
    return best


# The study (research/ocr_quality_study.py, synthetic blur sequences on DailyMed
# label artwork, n=20 sequences) measured mean CER 0.69 -> 0.40 when reading the
# sharpest of the last 8 crops by Laplacian variance instead of a single frame.
# Those sequences were degraded mostly by blur, which is exactly what this score
# measures, so the real-camera benefit is unproven.
#
# Same-position replacement: in the same study, picking the sharpest crop of a
# window in which one product was swapped for another gave 2 false VERIFIED in
# 20 windows; restarting the window when consecutive crops differ in colour
# (Bhattacharyya distance of H-S histograms > 0.5, fixed a priori) gave 0. A
# track id or box overlap alone does not prove the same physical bottle, so the
# history restarts on any of: no target, a different track id, a box overlap
# below SAME_BOX_IOU (without track ids), a colour change above
# APPEARANCE_RESET, or a crop older than MAX_AGE_S. Every one of these resets
# can only shrink the window towards "read the newest crop" (today's behaviour).
# Residual risk: a look-alike bottle (similar colours) swapped in place within
# the window without the detection dropping out is not detected.
BEST_FRAME_WINDOW = 8
SAME_BOX_IOU = 0.5
APPEARANCE_RESET = 0.5
MAX_AGE_S = 1.0
SHARPNESS_LONG_SIDE = None   # None = ANALYSIS_LONG_SIDE (the setting the study measured)


def _box_iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def hs_histogram(image, bins=(30, 32)):
    """Normalized hue-saturation histogram of a BGR image (downscaled to 160 px)."""
    h, w = image.shape[:2]
    factor = 160 / max(h, w)
    # INTER_LINEAR, not INTER_AREA: ~0.1 ms instead of ~2.7 ms per 700 px crop, and
    # a histogram only needs a colour sample (re-validated in the candidate ablation).
    small = cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))),
                       interpolation=cv2.INTER_LINEAR) if factor < 1 else image
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(small[:, :, :3], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def appearance_distance(hist_a, hist_b):
    """Bhattacharyya distance between two histograms: 0 identical, 1 disjoint."""
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))


class CropHistory:
    """The last `window` clean crops of one target; best() is the sharpest.

    See the comment above for when the history restarts. clock: seconds
    (time.monotonic by default), injectable for tests.
    """

    def __init__(self, window=BEST_FRAME_WINDOW, same_box_iou=SAME_BOX_IOU,
                 appearance_reset=APPEARANCE_RESET, max_age_s=MAX_AGE_S, clock=None,
                 sharpness_long_side=SHARPNESS_LONG_SIDE):
        self.window, self.same_box_iou = window, same_box_iou
        self.appearance_reset, self.max_age_s = appearance_reset, max_age_s
        self._clock = clock or time.monotonic
        self.sharpness_long_side = sharpness_long_side or ANALYSIS_LONG_SIDE
        self._crops = []          # (sharpness, time, crop)
        self._last = None         # (track_id, box, histogram) of the latest crop
        self.resets = {}          # reason -> count (for logging and tests)

    def reset(self, reason="no target"):
        if self._crops:
            self.resets[reason] = self.resets.get(reason, 0) + 1
        self._crops, self._last = [], None

    def _change_reason(self, detection, hist):
        if self._last is None:
            return None
        track_id, box, last_hist = self._last
        if track_id is not None or detection.get("track_id") is not None:
            if track_id != detection.get("track_id"):
                return "track changed"
        elif _box_iou(box, detection["box"]) < self.same_box_iou:
            return "box moved"
        if self.appearance_reset is not None and appearance_distance(last_hist, hist) > self.appearance_reset:
            return "appearance changed"
        return None

    def add(self, detection, crop):
        if detection is None or crop is None or crop.size == 0:
            self.reset("no target")
            return
        hist = hs_histogram(crop)
        reason = self._change_reason(detection, hist)
        if reason is not None:
            self.reset(reason)
        self._last = (detection.get("track_id"), tuple(detection["box"]), hist)
        sharpness = laplacian_variance(to_gray(analysis_scale(crop, self.sharpness_long_side)))
        self._crops.append((sharpness, self._clock(), crop.copy()))
        del self._crops[:-self.window]

    def __len__(self):
        return len(self._crops)

    def best(self):
        """Sharpest stored crop no older than max_age_s (ties -> earliest), or None."""
        now = self._clock()
        fresh = [c for c in self._crops if self.max_age_s is None or now - c[1] <= self.max_age_s]
        index = select_best(fresh, key=lambda item: item[0])
        return None if index is None else fresh[index][2]
