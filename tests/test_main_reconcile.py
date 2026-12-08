"""Phase 7 in the real main.py: label ('i') and barcode ('b') evidence of one bottle combined.

Same fakes as test_main_integration (no camera, YOLO, EasyOCR or window). The fake OCR
reads "Advil / Ibuprofen 200 mg", which alone stays UNCERTAIN (Advil PM competes). The
barcode decoder is replaced so a chosen value is "printed" on whatever crop is read.
"""
import os
import unittest
from unittest import mock

import tests.test_main_integration as base
import vision.barcode_scan
import vision.evidence_memory
from tests.test_main_integration import Run
from tests.test_main_realtime import ScriptedCamera, open_gate_at, realtime_fakes

ADVIL_UPC = "305730150200"        # RESOLVED to Advil in the sample catalog
LIDOCAINE_EAN = "0845717010566"   # a different product
MATCH = "Label and barcode match: Advil, ibuprofen 200 milligrams, right."
LABEL_ONLY = "Product not confirmed. Show the barcode, or turn the label toward the camera, right."


def decoder(*values):
    """decode_barcodes stand-in: the n-th call returns values[n] (None = no barcode); the last repeats."""
    calls = []

    def decode(image):
        value = values[min(len(calls), len(values) - 1)]
        calls.append(image.shape)
        if value is None:
            return []
        kind = "EAN_13" if len(value) == 13 else "UPC_A"
        return [{"type": kind, "value": value, "decoded": True, "box": (5, 5, 50, 30)}]
    decode.calls = calls
    return decode


class Phase7MainTests(unittest.TestCase):
    def run_main(self, decode, keys, camera=None):
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decode):
            return Run({}, keys=keys, camera=camera).go()

    def test_barcode_then_label_is_confirmed(self):
        run = self.run_main(decoder(ADVIL_UPC, None), ("b", "i", "q"))
        said = run.speaker.said
        self.assertEqual(said[1], "Barcode: Advil, ibuprofen 200 milligrams, right.")   # 'b' alone (RESOLVED)
        self.assertEqual(said[2], MATCH)                                                 # 'i' combined with it
        text = run.output.getvalue()
        self.assertIn("--- LABEL + BARCODE ---", text)
        self.assertIn("CONFIRMED", text)

    def test_label_then_barcode_is_confirmed(self):
        run = self.run_main(decoder(None, ADVIL_UPC), ("i", "b", "q"))   # no barcode visible on 'i'
        self.assertEqual(run.speaker.said[1:], [LABEL_ONLY, MATCH])

    def test_i_checks_the_bottle_for_a_barcode_by_itself(self):
        decode = decoder(ADVIL_UPC)
        run = self.run_main(decode, ("i", "q"))
        self.assertEqual(run.speaker.said[1:], [MATCH])
        self.assertEqual(len(decode.calls), 1)                 # the crop only: no whole-frame read on 'i'
        self.assertNotEqual(decode.calls[0][:2], (base.H, base.W))

    def test_label_and_barcode_of_different_products_disagree(self):
        run = self.run_main(decoder(LIDOCAINE_EAN), ("i", "q"))
        self.assertEqual(run.speaker.said[1:], ["Label and barcode disagree. Product not confirmed."])
        self.assertIn("DISAGREE", run.output.getvalue())

    def test_no_barcode_keeps_the_label_result(self):
        run = self.run_main(decoder(None), ("i", "q"))
        self.assertEqual(run.speaker.said[1:], [LABEL_ONLY])
        self.assertNotIn("--- LABEL + BARCODE ---", run.output.getvalue())

    def test_a_whole_frame_barcode_is_never_combined(self):
        original = list(base.DETECTIONS)

        def on_read(attempt):   # no bottle on the 'b' frame: the barcode comes from the whole frame
            base.DETECTIONS[:] = [d for d in original if d["class_name"] != "bottle"] if attempt == 2 else original
        try:
            with mock.patch.dict(os.environ, {"VA_CENTER_FALLBACK": "off"}):   # no centre stand-in: whole frame
                run = self.run_main(decoder(None, ADVIL_UPC), ("i", "b", "q"), camera=ScriptedCamera(4, on_read))
        finally:
            base.DETECTIONS[:] = original
        self.assertEqual(run.speaker.said[1:], [LABEL_ONLY, "Barcode: Advil, ibuprofen 200 milligrams."])
        self.assertNotIn("--- LABEL + BARCODE ---", run.output.getvalue())

    def test_evidence_is_forgotten_when_the_bottle_comes_back_as_a_new_track(self):
        import vision.tracker
        original = list(base.DETECTIONS)
        real = vision.tracker.Tracker

        def on_read(attempt):   # frames 2-3: no bottle in view; the tracker ends the track at once
            base.DETECTIONS[:] = [] if attempt in (2, 3) else original
        try:
            with mock.patch.object(vision.tracker, "Tracker", lambda: real(max_missing_s=0.0)):
                run = self.run_main(decoder(ADVIL_UPC, None), ("b", "x", "x", "x", "i", "q"),
                                    camera=ScriptedCamera(7, on_read))
        finally:
            base.DETECTIONS[:] = original
        self.assertEqual(run.speaker.said[-1], LABEL_ONLY)      # not combined with the earlier barcode
        self.assertIn("Forgot the earlier barcode reading: a different object is selected (new track).",
                      run.output.getvalue())

    def test_without_tracking_evidence_is_forgotten_when_the_bottle_leaves(self):
        original = list(base.DETECTIONS)
        real = vision.evidence_memory.EvidenceMemory

        def on_read(attempt):   # frames 2-3: no bottle in view
            base.DETECTIONS[:] = [] if attempt in (2, 3) else original
        try:
            with mock.patch.object(vision.evidence_memory, "EvidenceMemory", lambda: real(lost_s=0.0)), \
                    mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(ADVIL_UPC, None)):
                run = Run({"VA_TRACKING": "off", "VA_CENTER_FALLBACK": "off"}, keys=("b", "x", "x", "x", "i", "q"),
                          camera=ScriptedCamera(7, on_read)).go()
        finally:
            base.DETECTIONS[:] = original
        self.assertEqual(run.speaker.said[-1], LABEL_ONLY)
        self.assertIn("Forgot the earlier barcode reading: nothing selected", run.output.getvalue())

    def test_background_reading_is_combined_when_it_arrives(self):
        with realtime_fakes(), mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(ADVIL_UPC)):
            camera = ScriptedCamera(6, open_gate_at(4))
            run = Run({"VA_ASYNC_OCR": "on"}, camera=camera, keys=("i", "x", "x", "x", "x", "q")).go()
        self.assertEqual(run.speaker.said[1:], ["Reading.", MATCH])

    def test_a_barcode_on_the_centre_region_is_not_combined_with_a_bottle_label(self):
        original = list(base.DETECTIONS)

        def on_read(attempt):   # no bottle on the 'b' frame: the centre region is read, another track
            base.DETECTIONS[:] = [d for d in original if d["class_name"] != "bottle"] if attempt == 2 else original
        try:
            run = self.run_main(decoder(None, ADVIL_UPC), ("i", "b", "q"), camera=ScriptedCamera(4, on_read))
        finally:
            base.DETECTIONS[:] = original
        self.assertEqual(run.speaker.said[1:], [LABEL_ONLY, "Barcode: Advil, ibuprofen 200 milligrams, center."])
        self.assertIn("Read from: selected center region (CENTER)", run.output.getvalue())
        self.assertNotIn("--- LABEL + BARCODE ---", run.output.getvalue())


if __name__ == "__main__":
    unittest.main()
