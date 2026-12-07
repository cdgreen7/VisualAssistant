"""Label and barcode evidence is paired only while it is plausibly the same package."""
import unittest

import numpy as np

from vision.best_frame import hs_histogram
from vision.evidence_memory import EvidenceMemory
from vision.products.barcode_lookup import BarcodeLookup, LookupStatus


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def look(bgr, shift=0):
    """A textured (not flat) crop around a colour, so a small shift stays similar."""
    noise = np.random.default_rng(7).integers(-40, 40, (60, 40, 3))
    return hs_histogram(np.clip(np.array(bgr) + noise + shift, 0, 255).astype(np.uint8))


RED, ALSO_RED, BLUE = look((30, 30, 200)), look((30, 30, 200), shift=4), look((200, 60, 20))
DECODED = BarcodeLookup(LookupStatus.CANDIDATE, "x", {"decoded": True})
UNDECODED = BarcodeLookup(LookupStatus.UNRESOLVED, "x", {"decoded": False})


class EvidenceMemoryTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.memory = EvidenceMemory(clock=self.clock)

    def test_pairs_evidence_of_a_package_that_looks_the_same(self):
        self.memory.remember_barcode([DECODED], RED)
        self.memory.remember_label(["ocr"], "result", RED)
        self.assertEqual(self.memory.barcode_for(ALSO_RED), [DECODED])
        self.assertEqual(self.memory.label_for(ALSO_RED), (["ocr"], "result"))

    def test_a_different_looking_package_gets_nothing(self):
        self.memory.remember_barcode([DECODED], RED)
        self.assertIsNone(self.memory.barcode_for(BLUE))

    def test_evidence_expires(self):
        self.memory.remember_barcode([DECODED], RED)
        self.clock.now += 31
        self.assertIsNone(self.memory.barcode_for(RED))

    def test_forgotten_when_the_bottle_leaves_the_view(self):
        self.memory.remember_label(["ocr"], "result", RED)
        self.memory.observe(None)
        self.clock.now += 0.3
        self.memory.observe(None)
        self.assertIsNotNone(self.memory.label_for(RED))     # a brief dropout is tolerated
        self.clock.now += 0.3
        self.memory.observe(None)
        self.assertIsNone(self.memory.label_for(RED))
        self.assertFalse(self.memory)

    def test_a_dropout_ends_when_the_bottle_is_back(self):
        self.memory.remember_label(["ocr"], "result", RED)
        self.memory.observe(None)
        self.clock.now += 0.4
        self.memory.observe(RED)
        self.clock.now += 0.4
        self.memory.observe(None)
        self.assertIsNotNone(self.memory.label_for(RED))

    def test_forgotten_when_the_selected_bottle_changes(self):
        self.memory.remember_barcode([DECODED], RED)
        self.memory.observe(BLUE)
        self.assertIsNone(self.memory.barcode)
        self.memory.observe(RED)                              # coming back does not restore it
        self.assertIsNone(self.memory.barcode_for(RED))

    def test_nothing_is_kept_without_a_look_or_a_decoded_barcode(self):
        self.memory.remember_barcode([DECODED], None)
        self.memory.remember_label(["ocr"], "result", None)
        self.memory.remember_barcode([UNDECODED], RED)
        self.assertFalse(self.memory)

    def test_newer_evidence_replaces_older(self):
        self.memory.remember_label(["old"], "old", RED)
        self.memory.remember_label(["new"], "new", RED)
        self.assertEqual(self.memory.label_for(RED), (["new"], "new"))

    def test_a_different_track_gets_nothing_even_if_it_looks_the_same(self):
        self.memory.remember_barcode([DECODED], RED, track_id=1)
        self.assertEqual(self.memory.barcode_for(ALSO_RED, track_id=1), [DECODED])
        self.assertIsNone(self.memory.barcode_for(ALSO_RED, track_id=2))
        self.assertEqual(self.memory.barcode_for(ALSO_RED), [DECODED])      # no track id: colour and time only

    def test_observing_another_track_forgets(self):
        self.memory.remember_label(["ocr"], "result", RED, track_id=1)
        self.memory.observe(ALSO_RED, track_id=1)
        self.assertIsNotNone(self.memory.label)
        self.memory.observe(ALSO_RED, track_id=2)
        self.assertIsNone(self.memory.label)


if __name__ == "__main__":
    unittest.main()
