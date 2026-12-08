"""Reading any label-carrying object, and the centre of the frame when nothing is detected."""
import unittest
from unittest import mock

import numpy as np

import tests.test_main_integration as base
import vision.auto_announce
import vision.barcode_scan
from tests.test_main_integration import Run, camera_frame
from tests.test_main_reconcile import ADVIL_UPC, decoder
from vision import speech
from vision.identification import (CENTER_CLASS, TARGET_CLASSES, make_center_region, select_best_detection,
                                   with_center_region)
from vision.tracker import Tracker

W, H = base.W, base.H


def det(name, confidence=0.8, box=(100, 100, 300, 500)):
    return {"class_id": 0, "class_name": name, "confidence": confidence, "box": box}


class SelectionTests(unittest.TestCase):
    def test_label_carrying_classes_are_read_and_others_are_not(self):
        for name in ("bottle", "cup", "book", "cell phone", "remote", "vase", "bowl", "wine glass"):
            self.assertIn(name, TARGET_CLASSES)
            self.assertEqual(select_best_detection([det("person", 0.99), det(name, 0.5)])["class_name"], name)
        for name in ("person", "chair", "dining table", "laptop", "tv"):
            self.assertIsNone(select_best_detection([det(name)]))

    def test_highest_confidence_among_readable_and_a_single_class_still_works(self):
        chosen = select_best_detection([det("bottle", 0.6), det("book", 0.9), det("person", 0.99)])
        self.assertEqual(chosen["class_name"], "book")
        self.assertEqual(select_best_detection([det("bottle", 0.6), det("book", 0.9)], "bottle")["class_name"], "bottle")

    def test_centre_region_only_when_nothing_readable(self):
        region = make_center_region(W, H)
        self.assertEqual((region["class_name"], region["confidence"], region["synthetic"]), (CENTER_CLASS, 0.0, True))
        x1, y1, x2, y2 = region["box"]
        self.assertEqual(((x1 + x2) // 2, (y1 + y2) // 2), (W // 2, H // 2))
        self.assertEqual(with_center_region([det("person")], W, H)[-1]["class_name"], CENTER_CLASS)
        self.assertEqual(with_center_region([], W, H), [region])
        self.assertEqual(len(with_center_region([det("cup"), det("person")], W, H)), 2)   # a cup: no stand-in

    def test_the_centre_region_is_tracked_by_what_is_in_it(self):
        tracker, frame = Tracker(clock=iter(np.arange(0, 10, 0.05)).__next__), camera_frame()
        region = make_center_region(W, H)
        ids = [tracker.update([region], frame)[0]["track_id"] for _ in range(3)]
        x1, y1, x2, y2 = region["box"]
        swapped = frame.copy()
        swapped[y1:y2, x1:x2] = (20, 20, 220)          # a different item held up in the same place
        ids.append(tracker.update([region], swapped)[0]["track_id"])
        self.assertEqual(ids, [1, 1, 1, 2])


NOTHING = [det("person", 0.9, (0, 0, 400, 1080))]
BOOK = [det("book", 0.7, base.MEDICINE_BOX), det("person", 0.9, (0, 0, 400, 1080))]


class MainTests(unittest.TestCase):
    def go(self, detections, keys=("i", "q"), env=None, script=(("Motrin IB", "Ibuprofen 200 mg"),), decode=None):
        run = Run(env or {}, keys=keys)
        run.ocr_script = [list(s) for s in script]
        with mock.patch.object(base, "DETECTIONS", detections), \
                mock.patch.object(vision.barcode_scan, "decode_barcodes", decode or decoder(None)):
            return run.go()

    def test_a_book_is_read(self):
        run = self.go(BOOK)
        x1, y1, x2, y2 = base.MEDICINE_BOX
        self.assertTrue(np.array_equal(run.ocr_inputs[0], camera_frame()[y1:y2, x1:x2]))
        self.assertIn("book 0.70 CENTER", run.output.getvalue())
        self.assertEqual(run.speaker.said[-1], "Ibuprofen 200 milligrams, center.")

    def test_nothing_detected_reads_the_centre_of_the_frame(self):
        run = self.go(NOTHING)
        x1, y1, x2, y2 = make_center_region(W, H)["box"]
        self.assertTrue(np.array_equal(run.ocr_inputs[0], camera_frame()[y1:y2, x1:x2]))
        self.assertIn("center region 0.00 CENTER", run.output.getvalue())
        self.assertEqual(run.speaker.said[-1], "Ibuprofen 200 milligrams, center.")

    def test_off_says_nothing_to_read(self):
        run = self.go(NOTHING, env={"VA_CENTER_FALLBACK": "off"})
        self.assertEqual(run.ocr_inputs, [])
        self.assertEqual(run.speaker.said[-1], speech.NO_BOTTLE)
        self.assertIn("Nothing to read in view.", run.output.getvalue())

    def test_b_reads_a_barcode_held_in_the_centre(self):
        run = self.go(NOTHING, keys=("b", "q"), decode=decoder(ADVIL_UPC))
        self.assertIn("Read from: selected center region (CENTER)", run.output.getvalue())
        self.assertEqual(run.speaker.said[-1], "Barcode: Advil, ibuprofen 200 milligrams, center.")

    def test_readings_of_the_centre_are_pooled_like_any_object(self):
        run = self.go(NOTHING, keys=("i", "i", "q"), script=(("Motrin IB",), ("Ibuprofen 200 mg",)))
        self.assertEqual(run.speaker.said[-1], "Ibuprofen 200 milligrams, center.")
        self.assertIn("--- 2 READINGS OF THIS OBJECT ---", run.output.getvalue())

    def test_auto_reads_a_book_but_never_the_centre(self):
        with mock.patch.object(vision.auto_announce, "STEADY_S", 0.0):
            book = self.go(BOOK, keys=("x",) * 5 + ("q",), env={"VA_AUTO": "on"})
            centre = self.go(NOTHING, keys=("x",) * 5 + ("q",), env={"VA_AUTO": "on"})
        self.assertEqual(book.speaker.said[-1], "Ibuprofen 200 milligrams, center.")
        self.assertEqual((centre.ocr_inputs, centre.speaker.said), ([], [speech.READY]))

    def test_the_centre_region_is_drawn(self):
        from tests.test_main_realtime import realtime_fakes
        with realtime_fakes() as texts, mock.patch.object(base, "DETECTIONS", NOTHING):
            Run({}, keys=("x", "q")).go()
        self.assertIn("nothing detected: reading the centre", texts)

    def test_bad_value_stops_before_the_camera_opens(self):
        run = Run({"VA_CENTER_FALLBACK": "maybe"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)


if __name__ == "__main__":
    unittest.main()
