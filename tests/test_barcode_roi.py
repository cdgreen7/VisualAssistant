"""The 'b' key reads the selected product's crop, then falls back to the whole frame."""
import json
import os
import unittest
import warnings

import cv2
import numpy as np
import zxingcpp

from vision.barcode_scan import (SOURCE_CROP, SOURCE_FRAME_NO_TARGET, SOURCE_FRAME_NOT_IN_CROP,
                                 describe_source, expand_box, format_scan, scan_detection,
                                 scan_frame, upscale_factor)
from vision.products.barcode_lookup import LookupStatus
from vision.products.catalog import ProductCatalog

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "openfda_ndc_sample.json")
F = zxingcpp.BarcodeFormat
W, H = 1920, 1080
ADVIL, UNKNOWN = "305730150200", "012345678905"


def symbol(text, width):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        code = np.array(zxingcpp.write_barcode(F.UPCA, text, 300, 120, quiet_zone=20))
    return cv2.resize(code, (width, int(width * 0.4)), interpolation=cv2.INTER_AREA)


def place(frame, code, x, y):
    frame[y:y + code.shape[0], x:x + code.shape[1]] = code[:, :, None]


def bottle(box, confidence=0.8, name="bottle"):
    return {"class_id": 39, "class_name": name, "confidence": confidence, "box": box}


class BarcodeRoiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(FIXTURE) as f:
            cls.catalog = ProductCatalog.from_openfda_results(json.load(f)["results"])

    def frame(self):
        return np.full((H, W, 3), 180, np.uint8)

    def values(self, result):
        return [l.observation["value"] for l in result.lookups]

    def test_reads_the_selected_bottle_not_the_other_barcode(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 300), 860, 500)       # inside the confident bottle
        place(frame, symbol(UNKNOWN, 300), 1500, 500)    # another object's barcode
        result = scan_detection(frame, [bottle((850, 300, 1180, 800), 0.9), bottle((1490, 300, 1820, 800), 0.6)],
                                self.catalog)
        self.assertEqual(result.source, SOURCE_CROP)
        self.assertEqual(self.values(result), [ADVIL])
        self.assertEqual(result.lookups[0].status, LookupStatus.RESOLVED)
        self.assertEqual(len(scan_frame(frame, self.catalog)), 2)  # the whole frame would report both

    def test_small_barcode_decodes_only_after_enlarging(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 120), 900, 500)
        self.assertEqual(scan_frame(frame, self.catalog), [])   # too small for the whole-frame read
        result = scan_detection(frame, [bottle((880, 460, 1040, 560))], self.catalog)
        self.assertEqual((result.source, self.values(result)), (SOURCE_CROP, [ADVIL]))

    def test_margin_catches_a_barcode_at_the_box_edge(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 300), 860, 500)       # extends past the box's right edge
        result = scan_detection(frame, [bottle((850, 300, 1100, 800))], self.catalog)
        self.assertEqual((result.source, self.values(result)), (SOURCE_CROP, [ADVIL]))

    def test_box_is_reported_in_frame_pixels(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 300), 860, 500)
        x1, y1, x2, y2 = scan_detection(frame, [bottle((850, 300, 1180, 800))], self.catalog).lookups[0].observation["box"]
        self.assertTrue(850 <= x1 < x2 <= 1180 and 490 <= y1 < y2 <= 640, (x1, y1, x2, y2))

    def test_no_target_falls_back_to_whole_frame(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 300), 200, 200)
        result = scan_detection(frame, [bottle((0, 0, 400, 1080), name="person")], self.catalog)
        self.assertEqual((result.source, self.values(result), result.detection), (SOURCE_FRAME_NO_TARGET, [ADVIL], None))

    def test_empty_crop_falls_back_to_whole_frame(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 300), 100, 100)        # a carton YOLO didn't detect
        result = scan_detection(frame, [bottle((1400, 300, 1700, 800))], self.catalog)
        self.assertEqual((result.source, self.values(result)), (SOURCE_FRAME_NOT_IN_CROP, [ADVIL]))
        self.assertIsNotNone(result.detection)

    def test_nothing_anywhere(self):
        result = scan_detection(self.frame(), [bottle((850, 300, 1180, 800))], self.catalog)
        self.assertEqual(result.lookups, [])
        text = format_scan(result.lookups, describe_source(result, "CENTER"))
        self.assertIn("No barcode detected", text)
        self.assertIn("whole frame (no barcode in the selected bottle)", text)

    def test_selector_chooses_the_target(self):
        frame = self.frame()
        place(frame, symbol(UNKNOWN, 300), 1500, 500)
        boxes = [bottle((850, 300, 1180, 800), 0.9), bottle((1490, 300, 1820, 800), 0.6)]
        result = scan_detection(frame, boxes, self.catalog, selector=lambda d, size: d[1])
        self.assertEqual((result.source, self.values(result), result.detection), (SOURCE_CROP, [UNKNOWN], boxes[1]))

    def test_frame_is_not_modified(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 120), 900, 500)
        before = frame.copy()
        scan_detection(frame, [bottle((880, 460, 1040, 560))], self.catalog)
        self.assertTrue(np.array_equal(frame, before))

    def test_output_names_the_source_and_never_says_verified(self):
        frame = self.frame()
        place(frame, symbol(ADVIL, 300), 860, 500)
        result = scan_detection(frame, [bottle((850, 300, 1180, 800))], self.catalog)
        text = format_scan(result.lookups, describe_source(result, "CENTER"))
        self.assertIn("Read from: selected bottle (CENTER)", text)
        self.assertIn("Status: RESOLVED", text)
        self.assertNotIn("VERIFIED", text)

    def test_expand_box_and_upscale_factor(self):
        self.assertEqual(expand_box((100, 100, 200, 300), W, H), (85, 70, 215, 330))
        self.assertEqual(expand_box((0, 0, 100, 100), W, H), (0, 0, 115, 115))      # clamped
        self.assertIsNone(expand_box((5000, 5000, 6000, 6000), W, H))                # off the frame
        self.assertEqual(upscale_factor(np.zeros((100, 2000))), 1.0)
        self.assertEqual(upscale_factor(np.zeros((100, 500))), 2.0)
        self.assertEqual(upscale_factor(np.zeros((10, 50))), 4.0)                    # capped


if __name__ == "__main__":
    unittest.main()
