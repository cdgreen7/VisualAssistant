"""VA_AUTO=on in the real main.py: the held-up bottle is read and named without a key, once."""
import json
import os
import tempfile
import unittest
from unittest import mock

import vision.auto_announce
import vision.barcode_scan
from tests.test_main_integration import Run
from tests.test_main_realtime import ScriptedCamera, open_gate_at, realtime_fakes
from tests.test_main_reconcile import ADVIL_UPC, decoder
from tests.test_main_turn_bottle import TurningBottleCamera
from vision import speech

NAMED = "Ibuprofen 200 milligrams, right."
HINT = "Product not confirmed. Show the barcode, or turn the label toward the camera, right."
BARCODE = "Barcode: Advil, ibuprofen 200 milligrams, right."
IDLE = ("x",) * 8 + ("q",)


class AutoMainTests(unittest.TestCase):
    def setUp(self):
        # test frames take milliseconds: no waiting for "still for 0.6 s" or "2.5 s between reads"
        for name, value in (("STEADY_S", 0.0), ("RETRY_S", 0.0)):
            patcher = mock.patch.object(vision.auto_announce, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def go(self, env, script=None, decode=None, keys=IDLE, camera=None):
        run = Run(dict({"VA_AUTO": "on"}, **env), keys=keys, camera=camera)
        run.ocr_script = script
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decode or decoder(None)):
            return run.go()

    def test_a_bottle_held_up_is_named_once_without_a_key(self):
        run = self.go({}, [["Motrin IB", "Ibuprofen 200 mg"]])
        self.assertEqual(run.speaker.said, [speech.READY, NAMED])
        self.assertEqual(len(run.ocr_inputs), 1)                    # named: not read again
        self.assertIn("Automatic announcements on", run.output.getvalue())

    def test_not_confirmed_then_turned_then_named(self):
        run = self.go({}, [["Motrin IB"], ["Ibuprofen 200 mg"]], camera=TurningBottleCamera(len(IDLE) + 1))
        self.assertEqual(run.speaker.said, [speech.READY, HINT, NAMED])   # hint once, then the pooled name

    def test_an_unchanged_bottle_is_not_read_over_and_over(self):
        run = self.go({}, [["Motrin IB"]])
        self.assertEqual(len(run.ocr_inputs), 1)
        self.assertEqual(run.speaker.said, [speech.READY, HINT])

    def test_a_barcode_is_named_by_itself_and_the_label_is_then_skipped(self):
        run = self.go({}, [["Motrin IB"]], decode=decoder(ADVIL_UPC))
        self.assertEqual(run.speaker.said, [speech.READY, BARCODE])
        self.assertEqual(run.ocr_inputs, [])

    def test_off_by_default(self):
        run = Run({}, keys=IDLE)
        run.go()
        self.assertEqual((run.ocr_inputs, run.speaker.said), ([], [speech.READY]))

    def test_a_key_press_still_speaks_and_pauses_auto(self):
        with mock.patch.object(vision.auto_announce, "MANUAL_HOLD_S", 100.0):
            run = self.go({}, [["Motrin IB"]], keys=("i",) + IDLE)
        self.assertEqual(run.speaker.said, [speech.READY, HINT])
        self.assertEqual(len(run.ocr_inputs), 1)

    def test_background_reading_says_nothing_until_the_result(self):
        with realtime_fakes():
            run = self.go({"VA_ASYNC_OCR": "on"}, [["Motrin IB", "Ibuprofen 200 mg"]],
                          camera=ScriptedCamera(len(IDLE) + 1, open_gate_at(3)))
        self.assertEqual(run.speaker.said, [speech.READY, NAMED])   # no "Reading."
        self.assertIn("(auto: not spoken: Reading.)", run.output.getvalue())

    def test_needs_tracking(self):
        run = self.go({"VA_TRACKING": "off"}, [["Motrin IB", "Ibuprofen 200 mg"]])
        self.assertIn("VA_AUTO=on needs tracking", run.output.getvalue())
        self.assertEqual(run.ocr_inputs, [])

    def test_bad_value_stops_before_the_camera_opens(self):
        run = Run({"VA_AUTO": "yes"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)

    def test_automatic_reads_are_recorded_as_such(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.go({"VA_RECORD": "on", "VA_RECORD_DIR": tmp}, [["Motrin IB", "Ibuprofen 200 mg"]])
            [session] = os.listdir(tmp)
            rows = [json.loads(l) for l in open(os.path.join(tmp, session, "presses.jsonl"))]
        self.assertEqual([(r["key"], r["trigger"], r["spoken"]) for r in rows], [("i", "auto", [NAMED])])


if __name__ == "__main__":
    unittest.main()
