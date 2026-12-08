"""Automatic announcements: when to read, and speaking only when useful."""
import unittest

import numpy as np

from vision import speech
from vision.auto_announce import (CHANGE_MIN, MAX_ATTEMPTS, AutoAnnouncer, strip_position)
from vision.tracker import colour_histogram

FRAME = (1920, 1080)
BOX = (800, 300, 1100, 900)          # 300 x 600: 8.7% of the frame


def target(box=BOX, track_id=1):
    return {"class_name": "bottle", "confidence": 0.8, "box": box, "track_id": track_id}


def look(bgr, seed=0):
    noise = np.random.default_rng(seed).integers(-20, 20, (120, 60, 3))
    return colour_histogram(np.clip(np.array(bgr) + noise, 0, 255).astype(np.uint8))


WHITE, FRONT = look((235, 235, 235)), look((40, 60, 200))


class Steps:
    def __init__(self):
        self.auto = AutoAnnouncer(speech.names_product, speech.NEVER_AUTO_PREFIXES)
        self.now = 0.0

    def run(self, seconds, step=0.05, t=None, colours=WHITE, busy=False, mark_reads=False):
        decisions = []
        for _ in range(int(round(seconds / step))):
            self.now += step
            decision = self.auto.update(target() if t is None else t, FRAME, colours, self.now, busy)
            if mark_reads and decision.read_label:
                self.auto.label_read(decision.track_id, self.now, colours)
            decisions.append(decision)
        return decisions


class WhenToReadTests(unittest.TestCase):
    def setUp(self):
        self.s = Steps()

    def test_a_steady_bottle_is_read_once_it_has_been_still(self):
        decisions = self.s.run(0.5)
        self.assertFalse(any(d.read_label for d in decisions))       # not still long enough yet
        self.assertTrue(any(d.read_barcode for d in decisions))      # barcode is tried earlier (cheap)
        self.assertTrue(self.s.run(0.2)[-1].read_label)

    def test_a_moving_bottle_is_not_read(self):
        decisions = []
        for i in range(40):
            self.s.now += 0.05
            box = (800 + 40 * i, 300, 1100 + 40 * i, 900)
            decisions.append(self.s.auto.update(target(box), FRAME, WHITE, self.s.now))
        self.assertFalse(any(d.read_label or d.read_barcode for d in decisions))

    def test_too_small_or_untracked_or_nothing(self):
        small = target((800, 300, 860, 400))
        self.assertFalse(any(d.read_label or d.read_barcode for d in self.s.run(2, t=small)))
        self.assertFalse(any(d.read_label for d in self.s.run(2, t=dict(target(), track_id=None))))
        self.assertFalse(self.s.auto.update(None, FRAME, None, 1.0).read_label)

    def test_not_while_a_reading_is_running(self):
        self.assertFalse(any(d.read_label for d in self.s.run(2, busy=True)))

    def test_read_again_only_after_the_bottle_changed(self):
        self.s.run(0.7)
        self.s.auto.label_read(1, self.s.now, WHITE)
        self.assertFalse(any(d.read_label for d in self.s.run(5)))               # unchanged: never again
        self.assertTrue(any(d.read_label for d in self.s.run(0.2, colours=FRONT)))   # turned: read again

    def test_at_most_max_attempts(self):
        reads, colours = 0, [WHITE, FRONT]
        for i in range(20):                                   # turned back and forth every 3 s for a minute
            reads += sum(d.read_label for d in self.s.run(3, colours=colours[i % 2], mark_reads=True))
        self.assertEqual(reads, MAX_ATTEMPTS)

    def test_nothing_more_once_named(self):
        self.s.run(0.7)
        self.assertTrue(self.s.auto.allow_speech(1, "Ibuprofen 200 milligrams, center."))
        self.assertTrue(self.s.auto.is_named(1))
        self.assertFalse(any(d.read_label or d.read_barcode for d in self.s.run(5, colours=FRONT)))

    def test_a_key_press_pauses_automatic_reads(self):
        self.s.auto.manual(self.s.now)
        self.assertFalse(any(d.read_label for d in self.s.run(1.9)))
        self.assertTrue(any(d.read_label for d in self.s.run(0.3)))

    def test_new_barcode_values_only_once(self):
        self.s.run(0.1)
        self.assertTrue(self.s.auto.new_barcode(1, ["305730150200"]))
        self.assertFalse(self.s.auto.new_barcode(1, ["305730150200"]))
        self.assertFalse(self.s.auto.new_barcode(1, []))
        self.assertTrue(self.s.auto.new_barcode(1, ["012345678905"]))

    def test_each_bottle_is_its_own_track(self):
        self.s.run(0.7)
        self.s.auto.allow_speech(1, "Ibuprofen 200 milligrams, center.")
        self.assertTrue(any(d.read_label for d in self.s.run(0.7, t=target(track_id=2))))

    def test_change_threshold_separates_turned_from_still(self):
        from vision.tracker import appearance_distance
        self.assertLess(appearance_distance(WHITE, look((235, 235, 235), seed=1)), CHANGE_MIN)
        self.assertGreater(appearance_distance(WHITE, FRONT), CHANGE_MIN)


class WhatIsSpokenTests(unittest.TestCase):
    def setUp(self):
        self.s = Steps()
        self.s.run(0.1)

    def test_a_name_once_even_when_the_bottle_moves(self):
        self.assertTrue(self.s.auto.allow_speech(1, "Ibuprofen 200 milligrams, center."))
        self.assertFalse(self.s.auto.allow_speech(1, "Ibuprofen 200 milligrams, left."))

    def test_each_hint_once(self):
        hint = "Product not confirmed. Show the barcode, or turn the label toward the camera, center."
        self.assertTrue(self.s.auto.allow_speech(1, hint))
        self.assertFalse(self.s.auto.allow_speech(1, hint))
        self.assertFalse(self.s.auto.is_named(1))
        self.assertTrue(self.s.auto.allow_speech(1, "Label and barcode disagree. Product not confirmed."))

    def test_never_automatically(self):
        for text in (speech.READING, speech.NO_BOTTLE, speech.NO_BARCODE, speech.DISCARDED,
                     speech.IDENTIFY_FAILED, speech.SCAN_FAILED, ""):
            self.assertFalse(self.s.auto.allow_speech(1, text), text)

    def test_unknown_track(self):
        self.assertFalse(self.s.auto.allow_speech(99, "Ibuprofen 200 milligrams."))

    def test_strip_position(self):
        self.assertEqual(strip_position("Barcode: Advil, ibuprofen 200 milligrams, right."),
                         "Barcode: Advil, ibuprofen 200 milligrams")
        self.assertEqual(strip_position("Barcodes disagree. Product not confirmed."),
                         "Barcodes disagree. Product not confirmed")

    def test_names_product(self):
        named = ["Ibuprofen 200 milligrams, right.", "Barcode: Advil, ibuprofen 200 milligrams.",
                 "Label and barcode match: Advil, ibuprofen 200 milligrams.", "Food database: Cheerios."]
        not_named = ["Product not confirmed. Show the barcode, or turn the label toward the camera.",
                     "Barcode found, product not confirmed. Show the front label.", "Barcode not in the medicine list.",
                     "Label and barcode disagree. Product not confirmed.", speech.LABEL_NOT_CLEAR,
                     speech.LABEL_REMEMBERED, "No medicine label read, left.", speech.READY]
        self.assertTrue(all(speech.names_product(t) for t in named))
        self.assertFalse(any(speech.names_product(t) for t in not_named))


if __name__ == "__main__":
    unittest.main()
