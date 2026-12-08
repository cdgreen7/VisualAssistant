"""User-triggered barcode scan of one clean camera frame.

frame -> decode_barcodes -> lookup_barcode (FDA catalog) -> printable text.

scan_detection (the 'b' key) reads the barcode from the selected product's crop
rather than the whole frame:

    detections -> target (same choice as 'i') -> crop with margin -> enlarge if small
               -> decode_barcodes -> lookup_barcode

  - Margin: YOLO boxes are tight and a barcode often sits at the package's edge,
    so the crop is widened by CROP_MARGIN of the box size on each side.
  - Enlarging: zxing-cpp needs about 2 pixels per bar. A crop whose longer side is
    under MIN_CROP_SIDE is enlarged (bicubic, at most MAX_UPSCALE times), which lets
    smaller or more distant barcodes decode. Box coordinates are mapped back to frame pixels.
  - Fallback: when no target is detected (COCO has no "box" class, so a medicine
    carton is often not a "bottle") or the crop holds no decodable barcode, the
    whole frame is read, as before. ScanResult.source says which was used.

The catalog is passed in, so it is loaded once by the caller (see main.py).
A decoded barcode is never reported as VERIFIED; the statuses are the
lookup's own: RESOLVED, CANDIDATE, AMBIGUOUS, CONFLICT, UNRESOLVED.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import cv2

from vision.barcode import decode_barcodes
from vision.identification import TARGET_CLASSES, clamp_box, select_best_detection
from vision.products.barcode_lookup import LookupStatus, conflicting, lookup_barcode
from vision.products.food_catalog import database_name, describe_food

NO_BARCODE = "No barcode detected. Move closer, improve lighting, or rotate the package."
MAX_RECORDS = 5
CROP_MARGIN = 0.15     # fraction of the box width/height added on each side
MIN_CROP_SIDE = 1000   # crops whose longer side is smaller are enlarged...
MAX_UPSCALE = 4.0      # ...by at most this factor

SOURCE_CROP = "crop"
SOURCE_FRAME_NO_TARGET = "frame_no_target"
SOURCE_FRAME_NOT_IN_CROP = "frame_not_in_crop"
SOURCE_TEXT = {
    SOURCE_CROP: "selected {name} ({position})",
    SOURCE_FRAME_NO_TARGET: "whole frame (no {name} detected)",
    SOURCE_FRAME_NOT_IN_CROP: "whole frame (no barcode in the selected {name})",
}


@dataclass
class ScanResult:
    lookups: List = field(default_factory=list)
    source: str = SOURCE_FRAME_NO_TARGET
    detection: Optional[dict] = None
    crop_box: Optional[tuple] = None     # (x1, y1, x2, y2) in frame pixels, margin included


def describe_record(record):
    ingredients = " + ".join(f"{i['name']} {i['strength']}" for i in record["active_ingredients"])
    return f"{record['brand_name']} ({record['labeler_name']}) - {ingredients} [product NDC {record['product_ndc']}]"


def format_lookup(lookup):
    observation = lookup.observation
    if not observation["decoded"]:
        return "\n".join(["Barcode found but not decoded", f"Type: {observation['type']}",
                          f"Reason: {observation['reason']}", "", "Status: UNRESOLVED"])

    lines = ["Barcode detected", f"Type: {observation['type']}", f"Value: {observation['value']}", "", "FDA lookup:"]
    if lookup.record:
        lines.append(describe_record(lookup.record))
        if lookup.package:
            lines.append(f"Package: NDC {lookup.package['package_ndc']} - {lookup.package['description']}")
    elif lookup.label_records or lookup.ndc_matches:
        if lookup.label_records:
            lines.append("Listed on FDA labels:")
            lines += ["  - " + describe_record(r) for r in lookup.label_records[:MAX_RECORDS]]
            if len(lookup.label_records) > MAX_RECORDS:
                lines.append(f"  ... {len(lookup.label_records) - MAX_RECORDS} more")
        if lookup.ndc_matches:
            lines.append("NDC read from the UPC digits:")
            lines += [f"  - {describe_record(r)}, package {p['package_ndc']}" for r, p in lookup.ndc_matches[:MAX_RECORDS]]
    else:
        lines.append("No reliable product mapping found.")
    lines += [lookup.reason, "", f"Status: {lookup.status.value}"]
    return "\n".join(lines)


def scan_frame(frame, catalog):
    """One BarcodeLookup per barcode in frame (empty list if there are none).

    frame must be the clean camera frame (no boxes or FPS text drawn on it).
    """
    return [lookup_barcode(observation, catalog) for observation in decode_barcodes(frame)]


def expand_box(box, width, height, margin=CROP_MARGIN):
    """box widened by margin * its size on each side, clamped to the frame; None if empty."""
    x1, y1, x2, y2 = (float(v) for v in box)
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return clamp_box((x1 - dx, y1 - dy, x2 + dx, y2 + dy), width, height)


def upscale_factor(crop, min_side=MIN_CROP_SIDE, max_factor=MAX_UPSCALE):
    """How much to enlarge crop so its longer side reaches min_side (1.0 = unchanged)."""
    longest = max(crop.shape[:2])
    return 1.0 if longest >= min_side else min(max_factor, min_side / longest)


def decode_crop(frame, box):
    """Barcode observations inside box (frame pixels), with boxes in frame pixels."""
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    factor = upscale_factor(crop)
    if factor > 1.0:
        crop = cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    observations = decode_barcodes(crop)
    for observation in observations:
        bx1, by1, bx2, by2 = observation["box"]
        observation["box"] = (x1 + int(bx1 / factor), y1 + int(by1 / factor),
                              x1 + int(round(bx2 / factor)), y1 + int(round(by2 / factor)))
    return observations


def scan_detection(frame, detections, catalog, selector=None, class_name=TARGET_CLASSES, fallback=True):
    """ScanResult for the selected product's crop, falling back to the whole frame.

    The target is chosen as identification does ('i'): selector(detections, (W, H)) if
    given, else the highest-confidence detection of class_name. frame must be the clean
    camera frame; it is not modified. fallback=False skips the whole-frame read (the
    lookups are then empty unless the crop held a barcode).
    """
    height, width = frame.shape[:2]
    if selector is None:
        detection = select_best_detection(detections, class_name)
    else:
        detection = selector(detections, (width, height))
    box = expand_box(detection["box"], width, height) if detection is not None else None
    if box is None:
        return ScanResult(scan_frame(frame, catalog) if fallback else [], SOURCE_FRAME_NO_TARGET)

    observations = decode_crop(frame, box)
    if any(o["decoded"] for o in observations):
        return ScanResult([lookup_barcode(o, catalog) for o in observations], SOURCE_CROP, detection, box)
    return ScanResult(scan_frame(frame, catalog) if fallback else [], SOURCE_FRAME_NOT_IN_CROP, detection, box)


def describe_source(result, position=None, class_name="object"):
    name = result.detection["class_name"] if result.detection else class_name
    return "Read from: " + SOURCE_TEXT[result.source].format(name=name, position=position or "?")


FOOD_TYPES = ("UPC_A", "EAN_13")


def food_matches(lookups, food_catalog):
    """{index in lookups: Open Food Facts product} for decoded UPC/EAN barcodes the FDA data
    doesn't know (UNRESOLVED). Empty without a food catalog. FDA results always come first."""
    if food_catalog is None:
        return {}
    found = {}
    for index, lookup in enumerate(lookups):
        observation = lookup.observation
        if (observation.get("decoded") and observation.get("type") in FOOD_TYPES
                and lookup.status == LookupStatus.UNRESOLVED):
            food = food_catalog.lookup(observation["value"])
            if food:
                found[index] = food
    return found


def format_food(food):
    return "\n".join(["", f"{database_name(food)} (Open Food Facts family, crowd-sourced; not an FDA listing):",
                      describe_food(food)])


def format_scan(lookups, source_line=None, foods=None):
    if not lookups:
        return NO_BARCODE if source_line is None else f"{NO_BARCODE}\n{source_line}"
    foods = foods or {}
    blocks = [format_lookup(lookup) + (format_food(foods[i]) if i in foods else "") for i, lookup in enumerate(lookups)]
    lines = ["--- BARCODE SCAN ---", ""] + ([source_line, ""] if source_line else []) + ["\n\n".join(blocks)]
    if conflicting(lookups):
        lines += ["", "The barcodes in this frame name different FDA records: CONFLICT"]
    return "\n".join(lines)
