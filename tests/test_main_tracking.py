"""Phase 4 in the real main.py: track ids on detections and what they change."""
import json
import os
import tempfile
import unittest
from unittest import mock

import tests.test_main_integration as base
import vision.barcode_scan
from tests.test_main_integration import FakeCamera, Run, camera_frame
from tests.test_main_realtime import ScriptedCamera, open_gate_at, realtime_fakes
from tests.test_main_reconcile import ADVIL_UPC, decoder

STEP = 70     # pixels per frame the water bottle moves left


class MovingBottleCamera(FakeCamera):
    """The water bottle (selected: highest confidence) moves left STEP px per frame from frame 2."""
    def __init__(self, n, on_read=None):
        super().__init__((True,) * n)
        self.on_read = on_read

    def box(self, attempt):
        x1, y1, x2, y2 = base.WATER_BOX
        shift = STEP * max(0, attempt - 1)
        return (x1 - shift, y1, x2 - shift, y2)

    def read(self):
        attempt = self.attempts + 1
        if self.on_read:
            self.on_read(attempt)
        ok, frame = super().read()
        if ok:
            x1, y1, x2, y2 = base.WATER_BOX
            frame[y1:y2, x1:x2] = 30                          # background where it was
            bx1, by1, bx2, by2 = self.box(attempt)
            frame[by1:by2, bx1:bx2] = (200, 120, 40)
            base.DETECTIONS[0] = dict(base.DETECTIONS[0], box=self.box(attempt))
        return ok, frame


class TrackingMainTests(unittest.TestCase):
    def setUp(self):
        self.original = [dict(d) for d in base.DETECTIONS]
        self.addCleanup(lambda: base.DETECTIONS.__setitem__(slice(None), self.original))

    def test_track_ids_are_drawn_and_off_turns_them_off(self):
        with realtime_fakes() as texts:
            Run({}, keys=("x", "q")).go()
        self.assertIn("#1 RIGHT", texts)
        self.assertIn("#2 CENTER", texts)
        with realtime_fakes() as texts:
            Run({"VA_TRACKING": "off"}, keys=("x", "q")).go()
        self.assertFalse(any(t.startswith("#") for t in texts))
        self.assertIn("RIGHT", texts)

    def test_a_bad_value_stops_before_the_camera_opens(self):
        run = Run({"VA_TRACKING": "yes"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)

    def test_a_bottle_moved_during_a_background_reading_keeps_its_reading(self):
        keys = ("i", "x", "x", "x", "x", "x", "q")
        with realtime_fakes():
            run = Run({"VA_ASYNC_OCR": "on"}, camera=MovingBottleCamera(7, open_gate_at(6)), keys=keys).go()
        text = run.output.getvalue()
        self.assertIn("--- PRODUCT IDENTIFICATION ---", text)          # same track: delivered
        self.assertNotIn("TARGET_CHANGED", text)
        base.DETECTIONS[:] = [dict(d) for d in self.original]
        with realtime_fakes():
            run = Run({"VA_ASYNC_OCR": "on", "VA_TRACKING": "off"}, camera=MovingBottleCamera(7, open_gate_at(6)),
                      keys=keys).go()
        self.assertIn("Discarded reading (request 1): TARGET_CHANGED", run.output.getvalue())   # boxes alone: lost

    def test_label_and_barcode_pair_within_one_track(self):
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(ADVIL_UPC, None)):
            run = Run({}, keys=("b", "i", "q")).go()
        self.assertEqual(run.speaker.said[-1], "Label and barcode match: Advil, ibuprofen 200 milligrams, right.")

    def test_recording_includes_the_track_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            Run({"VA_RECORD": "on", "VA_RECORD_DIR": tmp}, keys=("i", "q")).go()
            [session] = os.listdir(tmp)
            [row] = [json.loads(l) for l in open(os.path.join(tmp, session, "presses.jsonl"))]
        self.assertEqual(row["target"]["track_id"], 1)


if __name__ == "__main__":
    unittest.main()
