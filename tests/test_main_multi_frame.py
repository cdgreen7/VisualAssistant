"""Phase 6 in the real main.py: 'i' pressed again on the same bottle pools the readings."""
import json
import os
import tempfile
import unittest
from unittest import mock

import vision.barcode_scan
from research import session_report
from tests.test_main_integration import Run
from tests.test_main_reconcile import decoder

NAMED = "Ibuprofen 200 milligrams, right."
NOT_CONFIRMED = "Product not confirmed. Show the barcode, or turn the label toward the camera, right."
SPLIT = [["Motrin IB"], ["Ibuprofen 200 mg"]]       # each alone UNCERTAIN; together VERIFIED


class MultiFrameMainTests(unittest.TestCase):
    def go(self, env, script, keys=("i", "i", "q")):
        run = Run(env, keys=keys)
        run.ocr_script = script
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(None)):
            return run.go()

    def test_two_presses_on_the_same_bottle_name_it(self):
        run = self.go({}, SPLIT)
        self.assertEqual(run.speaker.said[1:], [NOT_CONFIRMED, NAMED])
        self.assertIn("--- 2 READINGS OF THIS BOTTLE ---", run.output.getvalue())

    def test_off_reads_each_press_on_its_own(self):
        run = self.go({"VA_MULTI_FRAME": "off"}, SPLIT)
        self.assertEqual(run.speaker.said[1:], [NOT_CONFIRMED, NOT_CONFIRMED])
        self.assertNotIn("READINGS OF THIS BOTTLE", run.output.getvalue())

    def test_no_pooling_without_tracking(self):
        run = self.go({"VA_TRACKING": "off"}, SPLIT)
        self.assertEqual(run.speaker.said[1:], [NOT_CONFIRMED, NOT_CONFIRMED])

    def test_a_contradicting_earlier_reading_blocks_the_name(self):
        run = self.go({}, [["Ibuprofen 400 mg"], ["Motrin IB", "Ibuprofen 200 mg"]])
        self.assertEqual(run.speaker.said[-1], NOT_CONFIRMED)
        self.assertIn("an earlier reading of this bottle disagrees", run.output.getvalue())
        alone = self.go({"VA_MULTI_FRAME": "off"}, [["Ibuprofen 400 mg"], ["Motrin IB", "Ibuprofen 200 mg"]])
        self.assertEqual(alone.speaker.said[-1], NAMED)                # the second reading alone would name it

    def test_bad_value_stops_before_the_camera_opens(self):
        run = Run({"VA_MULTI_FRAME": "maybe"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)

    def test_recorded_and_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"VA_RECORD": "on", "VA_RECORD_DIR": tmp, "VA_RECORD_TAGS": "product_ndc=53209-2001"}
            self.go(env, SPLIT)
            [session] = os.listdir(tmp)
            rows = [json.loads(l) for l in open(os.path.join(tmp, session, "presses.jsonl"))]
            r = session_report.report([tmp])
        self.assertIsNone(rows[0]["pooled"])
        self.assertEqual((rows[1]["pooled"]["readings"], rows[1]["pooled"]["status"]), (2, "VERIFIED"))
        self.assertEqual(rows[1]["label"]["status"], "UNCERTAIN")      # the single reading is kept too
        signals = r["identity"]["i"]["signals"]
        self.assertEqual((signals["label alone"]["correct"], signals["label pooled"]["correct"],
                          signals["app"]["correct"]), (0, 1, 1))


if __name__ == "__main__":
    unittest.main()
