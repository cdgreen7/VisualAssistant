"""main.py with the strength guard, sharpest-frame reading and background OCR together.

Same fakes as test_main_integration / test_main_realtime (no camera, YOLO, EasyOCR or
window). Checks the integration points:
  * every path from OCR text to a result goes through match_ocr (the guard);
  * VA_STRENGTH_GUARD is validated before the camera opens;
  * a background result is discarded when a different-looking bottle is now in the box;
  * the keys 'i', 'b' and 'q' still work with every option on.
"""
import unittest
from unittest import mock

import vision.identification
from tests.test_main_integration import WATER_BOX, FakeCamera, Run
from tests.test_main_realtime import ScriptedCamera, open_gate_at, realtime_fakes


class CountingGuard:
    def __init__(self):
        self.calls, self.real = 0, vision.identification.match_ocr

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.real(*args, **kwargs)


class GuardIsNeverBypassedTests(unittest.TestCase):
    def run_with(self, env, **kwargs):
        guard = CountingGuard()
        with mock.patch.object(vision.identification, "match_ocr", guard):
            run = Run(env, **kwargs).go()
        return run, guard

    def test_sync_default(self):
        run, guard = self.run_with({})
        self.assertEqual((len(run.ocr_inputs), guard.calls), (1, 1))

    def test_sync_with_best_frame(self):
        run, guard = self.run_with({"VA_BEST_FRAME": "on"}, camera=FakeCamera((True,) * 5),
                                   keys=("x", "x", "i", "q"))
        self.assertEqual((len(run.ocr_inputs), guard.calls), (1, 1))

    def test_async(self):
        with realtime_fakes():
            camera = ScriptedCamera(8, open_gate_at(4))
            run, guard = self.run_with({"VA_ASYNC_OCR": "on"}, camera=camera,
                                       keys=("i", "x", "x", "x", "x", "x", "x", "q"))
        self.assertEqual((len(run.ocr_inputs), guard.calls), (1, 1))


class GuardFlagTests(unittest.TestCase):
    def test_bad_guard_value_stops_before_the_camera_opens(self):
        run = Run({"VA_STRENGTH_GUARD": "contradicton"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)

    def test_each_guard_value_is_accepted(self):
        for value in ("contradiction", "strict", "off", "STRICT"):
            with self.subTest(value=value):
                self.assertEqual(len(Run({"VA_STRENGTH_GUARD": value}).go().ocr_inputs), 1)


class SwappedInPlaceCamera(ScriptedCamera):
    """From frame `at` on, the right-hand bottle region shows a different (red) bottle."""
    def __init__(self, n, on_read, at):
        super().__init__(n, on_read)
        self.at = at

    def read(self):
        ok, frame = super().read()
        if ok and self.attempts >= self.at:
            x1, y1, x2, y2 = WATER_BOX
            frame[y1:y2, x1:x2] = (30, 30, 220)
        return ok, frame


class SwappedInPlaceTests(unittest.TestCase):
    def test_background_result_for_a_bottle_swapped_in_place_is_discarded(self):
        # same box (so the same "target" by overlap), different bottle: never show the old reading.
        # VA_TRACKING=off: this checks the colour test at delivery, which stays as the backstop;
        # with tracking the swap is caught earlier (test_with_tracking_the_swap_is_a_new_track).
        with realtime_fakes():
            camera = SwappedInPlaceCamera(8, open_gate_at(7), at=5)
            run = Run({"VA_ASYNC_OCR": "on", "VA_TRACKING": "off"}, camera=camera,
                      keys=("i", "x", "x", "x", "x", "x", "x", "q")).go()
        text = run.output.getvalue()
        self.assertEqual(len(run.ocr_inputs), 1)
        self.assertIn("looks different from the one read", text)
        self.assertNotIn("PRODUCT IDENTIFICATION", text)

    def test_with_tracking_the_swap_is_a_new_track(self):
        # Phase 4: the swapped bottle gets a new track id, so the reader drops the reading as
        # soon as the swap is seen, before it finishes.
        with realtime_fakes():
            camera = SwappedInPlaceCamera(8, open_gate_at(7), at=5)
            run = Run({"VA_ASYNC_OCR": "on"}, camera=camera, keys=("i", "x", "x", "x", "x", "x", "x", "q")).go()
        text = run.output.getvalue()
        self.assertIn("Discarded reading (request 1): TARGET_CHANGED", text)
        self.assertNotIn("PRODUCT IDENTIFICATION", text)

    def test_unchanged_bottle_is_still_delivered(self):
        with realtime_fakes():
            camera = SwappedInPlaceCamera(8, open_gate_at(7), at=99)
            run = Run({"VA_ASYNC_OCR": "on"}, camera=camera, keys=("i", "x", "x", "x", "x", "x", "x", "q")).go()
        self.assertIn("PRODUCT IDENTIFICATION", run.output.getvalue())


class KeysWithEveryOptionOnTests(unittest.TestCase):
    def test_i_b_q_with_all_options(self):
        env = {"VA_ASYNC_OCR": "on", "VA_BEST_FRAME": "on", "VA_STRENGTH_GUARD": "strict"}
        with realtime_fakes():
            camera = ScriptedCamera(8, open_gate_at(5))
            run = Run(env, camera=camera, keys=("x", "i", "x", "x", "x", "b", "x", "q")).go()
        text = run.output.getvalue()
        self.assertEqual(len(run.ocr_inputs), 1)                 # 'i' read once, in the background
        self.assertIn("PRODUCT IDENTIFICATION", text)
        self.assertIn("No barcode", text)                        # 'b' still scans (fixture has none)
        self.assertEqual(run.frames_shown, 8)                    # 'q' ended the loop after frame 8


if __name__ == "__main__":
    unittest.main()
