"""Reported 2026-12-07: 'b' on the barcode said "Show the front label"; turning the bottle and
pressing 'i' then said "Show the barcode" again. Turning a bottle changes its colours
(barcode side vs front), and the label/barcode memory forgot the barcode."""
import unittest
from unittest import mock

import numpy as np

import tests.test_main_integration as base
import vision.barcode_scan
from tests.test_main_integration import FakeCamera, Run
from tests.test_main_reconcile import decoder

KIRKLAND_LIKE = "305730150200"      # sample catalog: RESOLVED to Advil
FRONT = (40, 60, 200)               # the front label's colours (BGR)
BACK = (235, 235, 235)              # the barcode side: mostly white


class TurningBottleCamera(FakeCamera):
    """The water bottle (selected) shows its barcode side at first, then is turned to its front
    over `turn` frames, starting at frame `start`."""
    def __init__(self, n, start=2, turn=6):
        super().__init__((True,) * n)
        self.start, self.turn = start, turn

    def read(self):
        attempt = self.attempts + 1
        ok, frame = super().read()
        if ok:
            t = min(1.0, max(0.0, (attempt - self.start) / self.turn))
            colour = np.array(BACK) * (1 - t) + np.array(FRONT) * t
            x1, y1, x2, y2 = base.WATER_BOX
            noise = np.random.default_rng(attempt).integers(-25, 25, (y2 - y1, x2 - x1, 3))
            frame[y1:y2, x1:x2] = np.clip(colour + noise, 0, 255)
        return ok, frame


class TurnTheBottleTests(unittest.TestCase):
    def run_main(self, keys, env=None, decode=None):
        run = Run(env or {}, keys=keys, camera=TurningBottleCamera(len(keys) + 1))
        run.ocr_script = [["Ibuprofen 200 mg"]]               # front: UNCERTAIN alone (PM products compete)
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decode or decoder(KIRKLAND_LIKE, None)):
            return run.go()

    def test_barcode_then_turn_to_the_label(self):
        keys = ("b",) + ("x",) * 8 + ("i", "q")
        run = self.run_main(keys)
        self.assertEqual(run.speaker.said[-1], "Label and barcode match: Advil, ibuprofen 200 milligrams, right.")

    def test_a_label_that_is_not_clear_yet_asks_for_the_label_not_the_barcode(self):
        # barcode CANDIDATE-like case: the label alone can't confirm the record -> say what's missing
        run = Run({}, keys=("b", "x", "x", "i", "q"))
        run.ocr_script = [["Advil"]]                      # brand only: not enough to combine
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(KIRKLAND_LIKE, None)):
            run.go()
        self.assertEqual(run.speaker.said[-1],
                         "Barcode remembered, but the label is not clear yet. Turn the label toward the camera, right.")
        self.assertIn("INSUFFICIENT", run.output.getvalue())

    def test_label_then_barcode_after_turning(self):
        keys = ("i",) + ("x",) * 8 + ("b", "q")
        run = self.run_main(keys, decode=decoder(None, KIRKLAND_LIKE))
        self.assertEqual(run.speaker.said[-1], "Label and barcode match: Advil, ibuprofen 200 milligrams, right.")


if __name__ == "__main__":
    unittest.main()
