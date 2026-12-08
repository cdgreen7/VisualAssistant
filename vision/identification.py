"""User-triggered product identification on a YOLO detection.

YOLO detection -> crop of the clean frame -> TextRecognizer -> ProductMatcher.

The helpers here take the recognizer and matcher as arguments, so the
expensive objects are created once by the caller (see main.py).
"""
from vision.products.matcher import MIN_CONFIDENCE, VERIFY_CONFIDENCE, Status
from vision.products.verification_guard import apply_guard

# What can be read: YOLO (COCO) classes of things a printed label or barcode is commonly on,
# held up to the camera. COCO has no "box"/"package" class, so cartons and food packages are often
# seen as a book, a phone or a remote, or not at all; main.py then reads the centre of the frame
# (CENTER_CLASS, see make_center_region). Before 2026-12-07 only "bottle" was read.
TARGET_CLASS = "bottle"                 # kept for callers and studies that mean bottles only
CENTER_CLASS = "center region"
TARGET_CLASSES = ("bottle", "cup", "wine glass", "bowl", "vase", "book", "cell phone", "remote", CENTER_CLASS)
MAX_CANDIDATES_SHOWN = 3

# The centre fallback: this share of the frame's width and height, centred. Roughly where
# something held up to a webcam at arm's length appears. Not measured.
CENTER_WIDTH, CENTER_HEIGHT = 0.35, 0.6


def class_set(class_name):
    """A class name, or several, as a set."""
    return {class_name} if isinstance(class_name, str) else set(class_name)


def select_best_detection(detections, class_name=TARGET_CLASSES):
    """Highest-confidence detection of class_name (one name or several), or None."""
    classes = class_set(class_name)
    matches = [d for d in detections if d["class_name"] in classes]
    return max(matches, key=lambda d: d["confidence"], default=None)


def make_center_region(frame_width, frame_height):
    """A stand-in detection for the middle of the frame, used when nothing readable is detected.
    confidence 0.0 (it was not detected) and "synthetic": True, so it is never preferred over a
    real detection and automatic announcements ignore it."""
    w, h = frame_width * CENTER_WIDTH, frame_height * CENTER_HEIGHT
    x1, y1 = (frame_width - w) / 2, (frame_height - h) / 2
    return {"class_id": -1, "class_name": CENTER_CLASS, "confidence": 0.0,
            "box": (int(x1), int(y1), int(x1 + w), int(y1 + h)), "synthetic": True}


def with_center_region(detections, frame_width, frame_height, classes=TARGET_CLASSES):
    """detections, plus the centre stand-in if none of them can be read."""
    readable = class_set(classes) - {CENTER_CLASS}
    if any(d["class_name"] in readable for d in detections):
        return list(detections)
    return list(detections) + [make_center_region(frame_width, frame_height)]


def clamp_box(box, width, height):
    """Clip (x1, y1, x2, y2) to the image; None if nothing is left."""
    x1, y1, x2, y2 = (int(v) for v in box)
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_box(frame, box):
    """Crop of frame inside box (clamped), or None if the box is empty."""
    height, width = frame.shape[:2]
    clamped = clamp_box(box, width, height)
    if clamped is None:
        return None
    x1, y1, x2, y2 = clamped
    return frame[y1:y2, x1:x2]


def identify_detection(frame, detections, recognizer, matcher, class_name=TARGET_CLASSES, selector=None,
                       association_guard=None):
    """Run OCR + matching on the best detection of class_name.

    frame must be the clean camera frame (no boxes or FPS text drawn on it).
    selector: optional function (detections, (width, height)) -> detection or
    None that chooses the target (see vision/target_selection.py). Without it,
    the highest-confidence detection is used, as before.
    association_guard: mode for vision/products/verification_guard.py
    ("contradiction", "strict", "off", or True/False). None reads the
    VA_STRENGTH_GUARD environment variable (default "contradiction"). The guard can
    only turn a VERIFIED result into UNCERTAIN.
    Returns (detection, ocr_results, match_result), or None if there is no
    such detection or its box is empty.
    """
    if selector is None:
        detection = select_best_detection(detections, class_name)
    else:
        detection = selector(detections, (frame.shape[1], frame.shape[0]))
    if detection is None:
        return None
    crop = crop_box(frame, detection["box"])
    if crop is None:
        return None
    ocr_results = recognizer.read(crop)
    return detection, ocr_results, match_ocr(ocr_results, matcher, association_guard)


def match_ocr(ocr_results, matcher, association_guard=None):
    """matcher.match() followed by the strength guard. Every caller that turns
    OCR results into a spoken or displayed result must use this, not
    matcher.match() directly, so the guard cannot be bypassed."""
    result = matcher.match(ocr_results)
    result, _ = apply_guard(ocr_results, result, mode=association_guard,
                            min_confidence=getattr(matcher, "min_confidence", MIN_CONFIDENCE),
                            verify_confidence=getattr(matcher, "verify_confidence", VERIFY_CONFIDENCE))
    return result


def format_identification(detection, ocr_results, result, position=None):
    lines = ["--- PRODUCT IDENTIFICATION ---", ""]
    where = f" {position}" if position else ""
    lines.append(f"{detection['class_name']} {detection['confidence']:.2f}{where} box={detection['box']}")
    lines += ["", "OCR:"]
    if ocr_results:
        width = max(len(r["text"]) for r in ocr_results) + 2
        lines += [f"{r['text']:<{width}}{r['confidence']:.2f}" for r in ocr_results]
    else:
        lines.append("(no text read)")

    lines += ["", "Result:"]
    if result.status == Status.NO_MATCH:
        lines += ["NO_MATCH", "No supported product identity found."]
    elif result.status == Status.VERIFIED:
        lines.append(f"VERIFIED / {result.level.value}")
        candidate = result.candidates[0]
        lines.append(" + ".join(f"{n} {s}" for n, s in candidate.ingredients))
        lines.append("Brands: " + ", ".join(candidate.brand_names[:3]))
        if result.package:
            lines.append(f"Package: NDC {result.package['package_ndc']} - {result.package['description']}")
    else:
        lines += ["UNCERTAIN", result.reason]
        for candidate in result.candidates[:MAX_CANDIDATES_SHOWN]:
            missing = candidate.missing_ingredients + candidate.base_only_ingredients
            note = f" (not observed: {', '.join(missing)})" if missing else ""
            if candidate.brand_hint_records:
                note += f" [{candidate.brand_hint_records} records match the observed brand hint]"
            lines.append("  - " + " + ".join(f"{n} {s}" for n, s in candidate.ingredients) + note)
        if len(result.candidates) > MAX_CANDIDATES_SHOWN:
            lines.append(f"  ... {len(result.candidates) - MAX_CANDIDATES_SHOWN} more")
    return "\n".join(lines)
