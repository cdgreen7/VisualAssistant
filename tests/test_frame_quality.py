"""Phase 5: too small, too dark, no print visible. Hints, never a blocked key press."""
import json
import os
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import tests.test_main_integration as base
import vision.auto_announce
import vision.barcode_scan
from tests.test_main_integration import FakeCamera, Run
from tests.test_main_reconcile import decoder
from vision import speech
from vision.frame_quality import assess

RNG = np.random.default_rng(0)


def noisy(image, sigma=6):
    return np.clip(image.astype(int) + RNG.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


def label(w=300, h=600, lines=7, scale=1.0, bg=(230, 230, 230)):
    image = np.full((h, w, 3), bg, np.uint8)
    for i, text in enumerate(["KIRKLAND", "SIGNATURE", "IBUPROFEN", "TABLETS USP", "200 mg", "Pain", "Fever"][:lines]):
        cv2.putText(image, text, (15, 60 + 70 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 120), 2)
    return noisy(image)


class AssessTests(unittest.TestCase):
    def test_labels_with_print_are_fine(self):
        for crop in (label(), label(lines=2), label(lines=1, scale=0.6), cv2.GaussianBlur(label(), (0, 0), 5),
                     cv2.resize(label(), None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)):
            self.assertEqual(assess(crop).problems, [], assess(crop).metrics)

    def test_blank_sides_have_no_print(self):
        shaded = np.tile(np.linspace(150, 240, 300).astype(np.uint8)[None, :, None], (600, 1, 3))
        for crop in (noisy(np.full((600, 300, 3), 230, np.uint8)), noisy(cv2.GaussianBlur(shaded, (0, 0), 3))):
            quality = assess(crop)
            self.assertEqual(quality.problems, ["no_print"], quality.metrics)
            self.assertEqual(quality.hint, "No print visible. Turn the label toward the camera")

    def test_too_dark(self):
        quality = assess((label() * 0.15).astype(np.uint8))
        self.assertEqual(quality.problems[0], "too_dark")
        self.assertEqual(quality.hint, "Too dark. Turn on a light")

    def test_too_small_comes_first(self):
        quality = assess(cv2.resize(label(), (40, 80)))
        self.assertEqual(quality.problems[0], "too_small")
        self.assertEqual(assess(None).problems, ["too_small"])
        self.assertEqual(assess(np.zeros((0, 0, 3), np.uint8)).problems, ["too_small"])

    def test_grey_input_and_metrics(self):
        quality = assess(cv2.cvtColor(label(), cv2.COLOR_BGR2GRAY))
        self.assertTrue(quality.ok)
        self.assertEqual(set(quality.metrics), {"width", "height", "mean", "contrast"})


class PhraseTests(unittest.TestCase):
    def test_phrases(self):
        dark = assess((label() * 0.15).astype(np.uint8))
        self.assertEqual(speech.quality_phrase(dark, "LEFT"), "Product not confirmed. Too dark. Turn on a light, left.")
        self.assertEqual(speech.quality_phrase(dark, None, after_read=False), "Too dark. Turn on a light.")
        self.assertIsNone(speech.quality_phrase(assess(label())))
        self.assertIsNone(speech.quality_phrase(None))
        for problem_crop in (dark, assess(noisy(np.full((600, 300, 3), 230, np.uint8))), assess(None)):
            self.assertFalse(speech.names_product(speech.quality_phrase(problem_crop, after_read=False)))


class BlankSideCamera(FakeCamera):
    """The water bottle (selected) shows a blank side until frame `until`, then its printed front."""
    def __init__(self, n, until=99, darken=None):
        super().__init__((True,) * n)
        self.until, self.darken = until, darken

    def read(self):
        attempt = self.attempts + 1
        ok, frame = super().read()
        if ok and attempt < self.until:
            x1, y1, x2, y2 = base.WATER_BOX
            frame[y1:y2, x1:x2] = (200, 120, 40)
        if ok and self.darken:
            frame[:] = (frame * self.darken).astype(np.uint8)
        return ok, frame


NO_PRINT = "Product not confirmed. No print visible. Turn the label toward the camera, right."


class MainTests(unittest.TestCase):
    def go(self, env, keys, camera, script):
        run = Run(env, keys=keys, camera=camera)
        run.ocr_script = script
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(None)):
            return run.go()

    def test_i_on_a_blank_side_still_reads_and_says_why(self):
        run = self.go({}, ("i", "q"), BlankSideCamera(3), [["Motrin IB"]])
        self.assertEqual(len(run.ocr_inputs), 1)                       # never blocks the key
        self.assertEqual(run.speaker.said[-1], NO_PRINT)

    def test_off_gives_the_generic_hint(self):
        run = self.go({"VA_QUALITY": "off"}, ("i", "q"), BlankSideCamera(3), [["Motrin IB"]])
        self.assertEqual(run.speaker.said[-1],
                         "Product not confirmed. Show the barcode, or turn the label toward the camera, right.")

    def test_too_dark(self):
        run = self.go({}, ("i", "q"), BlankSideCamera(3, until=0, darken=0.12), [["Motrin IB"]])
        self.assertEqual(run.speaker.said[-1], "Product not confirmed. Too dark. Turn on a light, right.")

    def test_a_name_is_never_replaced_by_a_hint(self):
        run = self.go({}, ("i", "q"), BlankSideCamera(3, until=0, darken=0.12), [["Motrin IB", "Ibuprofen 200 mg"]])
        self.assertEqual(run.speaker.said[-1], "Ibuprofen 200 milligrams, right.")

    def test_auto_waits_for_print_without_reading(self):
        with mock.patch.object(vision.auto_announce, "STEADY_S", 0.0), \
                mock.patch.object(vision.auto_announce, "RETRY_S", 0.0):
            run = self.go({"VA_AUTO": "on"}, ("x",) * 8 + ("q",), BlankSideCamera(10, until=5),
                          [["Motrin IB", "Ibuprofen 200 mg"]])
        self.assertEqual(run.speaker.said, [speech.READY, "No print visible. Turn the label toward the camera, right.",
                                            "Ibuprofen 200 milligrams, right."])
        self.assertEqual(len(run.ocr_inputs), 1)                       # read only once print appeared

    def test_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.go({"VA_RECORD": "on", "VA_RECORD_DIR": tmp}, ("i", "q"), BlankSideCamera(3), [["Motrin IB"]])
            [session] = os.listdir(tmp)
            [row] = [json.loads(l) for l in open(os.path.join(tmp, session, "presses.jsonl"))]
        self.assertEqual(row["quality"]["problems"], ["no_print"])
        self.assertLess(row["quality"]["contrast"], 18)

    def test_bad_value_stops_before_the_camera_opens(self):
        run = Run({"VA_QUALITY": "sometimes"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)


if __name__ == "__main__":
    unittest.main()
