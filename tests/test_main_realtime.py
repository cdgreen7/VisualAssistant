"""main.py with the experimental real-time flags (VA_ASYNC_OCR, VA_PROFILE).

Same fakes as test_main_integration (no camera, YOLO, EasyOCR or window). The OCR job
can be held open with an Event to check that the camera loop keeps running while a
label is read."""
import contextlib
import csv
import glob
import os
import tempfile
import threading
import unittest
from unittest import mock

import cv2
import numpy as np

import tests.test_main_integration as base
import vision.ocr_worker
import vision.speech
from tests.test_main_integration import MEDICINE_BOX, WATER_BOX, FakeCamera, Run, region

WAIT = 5.0


class ScriptedCamera(FakeCamera):
    """n good frames; on_read(attempt) runs before each read (attempt counts from 1)."""
    def __init__(self, n, on_read=None):
        super().__init__((True,) * n)
        self.on_read = on_read

    def read(self):
        if self.on_read:
            self.on_read(self.attempts + 1)
        return super().read()


class GatedWorker(vision.ocr_worker.OcrWorker):
    """The real OcrWorker, but each job waits for `gate` first (a slow OCR read)."""
    instances = []

    def __init__(self, job, **kwargs):
        self.gate, self.jobs = threading.Event(), 0

        def gated(payload):
            self.jobs += 1
            if not self.gate.wait(WAIT):
                raise TimeoutError("test never opened the gate")
            return job(payload)
        super().__init__(gated, **kwargs)
        GatedWorker.instances.append(self)

    def wait_idle(self):
        for _ in range(500):
            if not self.pending():
                return
            threading.Event().wait(0.01)
        raise AssertionError("worker still busy")


@contextlib.contextmanager
def realtime_fakes():
    GatedWorker.instances, texts = [], []
    real_put_text = cv2.putText

    def put_text(image, text, *args, **kwargs):
        texts.append(text)
        return real_put_text(image, text, *args, **kwargs)
    with mock.patch.object(vision.ocr_worker, "OcrWorker", GatedWorker), \
            mock.patch.object(cv2, "putText", put_text):
        yield texts


def worker():
    return GatedWorker.instances[0]


def open_gate_at(frame, then_wait_idle=True):
    """on_read callback: open the OCR gate before `frame`, then wait for the result."""
    def on_read(attempt):
        if attempt == frame and GatedWorker.instances:
            worker().gate.set()
            if then_wait_idle:
                worker().wait_idle()
    return on_read


class DefaultsUnchangedTests(unittest.TestCase):
    def test_flags_off_create_no_thread_or_profile(self):
        with realtime_fakes() as texts, tempfile.TemporaryDirectory() as tmp:
            run = Run({"VA_PROFILE_DIR": tmp}).go()
            self.assertEqual(os.listdir(tmp), [])
        self.assertEqual(GatedWorker.instances, [])
        self.assertNotIn("Reading...", texts)
        self.assertTrue(np.array_equal(run.ocr_inputs[0], region(WATER_BOX)))

    def test_bad_flag_value_stops_before_the_camera_opens(self):
        run = Run({"VA_ASYNC_OCR": "yes"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)


class AsyncOcrTests(unittest.TestCase):
    def test_video_keeps_running_while_the_label_is_read(self):
        with realtime_fakes() as texts:
            camera = ScriptedCamera(8, open_gate_at(6))
            run = Run({"VA_ASYNC_OCR": "on"}, camera=camera, keys=("i", "x", "x", "x", "x", "x", "x", "q")).go()
        w = worker()
        self.assertEqual(run.frames_shown, 8)                     # no frame lost to the read
        self.assertEqual(texts.count("Reading..."), 4)            # frames 2-5 drawn while the read was pending
        self.assertTrue(any(t.startswith("FPS: ") for t in texts))   # Caden's FPS overlay is still there
        self.assertEqual(len(run.ocr_inputs), 1)
        self.assertTrue(np.array_equal(run.ocr_inputs[0], region(WATER_BOX)))   # clean pixels, exact crop
        text = run.output.getvalue()
        self.assertIn("Reading the bottle at (1490, 280, 1710, 800) (request 1)...", text)
        self.assertIn("bottle 0.75 RIGHT box=(1490, 280, 1710, 800)", text)
        self.assertFalse(w.alive)                                 # joined on "q"
        self.assertEqual(w.max_backlog, 1)

    def test_duplicate_presses_while_reading_are_ignored(self):
        with realtime_fakes():
            camera = ScriptedCamera(6, open_gate_at(5))
            run = Run({"VA_ASYNC_OCR": "on"}, camera=camera, keys=("i", "i", "i", "x", "x", "q")).go()
        self.assertEqual(worker().jobs, 1)
        self.assertEqual(len(run.ocr_inputs), 1)
        self.assertEqual(run.output.getvalue().count("Still reading this bottle (request 1)."), 2)

    def test_result_for_a_bottle_that_left_the_view_is_discarded(self):
        original = list(base.DETECTIONS)

        def on_read(attempt):
            if attempt == 3:                                       # the right-hand bottle is taken away
                base.DETECTIONS[:] = [d for d in original if d["box"] != WATER_BOX]
            open_gate_at(5)(attempt)
        try:
            with realtime_fakes():
                camera = ScriptedCamera(7, on_read)
                run = Run({"VA_ASYNC_OCR": "on"}, camera=camera,
                          keys=("i", "x", "x", "x", "x", "x", "q")).go()
        finally:
            base.DETECTIONS[:] = original
        text = run.output.getvalue()
        self.assertIn("Discarded reading (request 1): TARGET_CHANGED", text)   # the centre bottle is selected now
        self.assertNotIn("--- PRODUCT IDENTIFICATION ---", text)               # the stale answer is never shown

    def test_switching_bottles_drops_the_first_result(self):
        original = list(base.DETECTIONS)

        def on_read(attempt):
            if attempt == 2:                  # the medicine bottle goes; weighted now picks the water bottle
                base.DETECTIONS[:] = [d for d in original if d["box"] != MEDICINE_BOX]
            open_gate_at(5)(attempt)
        try:
            with realtime_fakes():
                camera = ScriptedCamera(7, on_read)
                run = Run({"VA_ASYNC_OCR": "on", "VA_TARGET_SELECTION": "weighted"}, camera=camera,
                          keys=("i", "x", "i", "x", "x", "x", "q")).go()
        finally:
            base.DETECTIONS[:] = original
        text = run.output.getvalue()
        self.assertIn("Reading the bottle at (850, 280, 1070, 800) (request 1)...", text)
        self.assertIn("Reading the bottle at (1490, 280, 1710, 800) (request 2)...", text)
        self.assertIn("Discarded reading (request 1): SUPERSEDED", text)
        self.assertEqual(text.count("--- PRODUCT IDENTIFICATION ---"), 1)
        self.assertIn("bottle 0.75 RIGHT box=(1490, 280, 1710, 800)", text)   # only the bottle now in view
        self.assertEqual(worker().jobs, 2)


class BackgroundSpeechTests(unittest.TestCase):
    """VA_ASYNC_OCR=on: "Reading." on the press, the result when it arrives."""
    def test_press_then_result_are_spoken(self):
        with realtime_fakes():
            camera = ScriptedCamera(6, open_gate_at(4))
            run = Run({"VA_ASYNC_OCR": "on"}, camera=camera, keys=("i", "x", "x", "x", "x", "q")).go()
        self.assertEqual(run.speaker.said, [vision.speech.READY, vision.speech.READING,
                                            "Product not confirmed. Show the barcode, or turn the label toward the camera, right."])

    def test_a_superseded_reading_is_not_announced_as_discarded(self):
        original = list(base.DETECTIONS)

        def on_read(attempt):
            if attempt == 2:
                base.DETECTIONS[:] = [d for d in original if d["box"] != MEDICINE_BOX]
            open_gate_at(5)(attempt)
        try:
            with realtime_fakes():
                camera = ScriptedCamera(7, on_read)
                run = Run({"VA_ASYNC_OCR": "on", "VA_TARGET_SELECTION": "weighted"}, camera=camera,
                          keys=("i", "x", "i", "x", "x", "x", "q")).go()
        finally:
            base.DETECTIONS[:] = original
        self.assertNotIn(vision.speech.DISCARDED, run.speaker.said)
        self.assertEqual(run.speaker.said.count(vision.speech.READING), 2)
        self.assertEqual(run.speaker.said[-1], "Product not confirmed. Show the barcode, or turn the label toward the camera, right.")

    def test_a_bottle_that_left_the_view_is_announced(self):
        original = list(base.DETECTIONS)

        def on_read(attempt):
            if attempt == 3:
                base.DETECTIONS[:] = [d for d in original if d["box"] != WATER_BOX]
            open_gate_at(5)(attempt)
        try:
            with realtime_fakes():
                camera = ScriptedCamera(7, on_read)
                run = Run({"VA_ASYNC_OCR": "on"}, camera=camera, keys=("i", "x", "x", "x", "x", "x", "q")).go()
        finally:
            base.DETECTIONS[:] = original
        self.assertEqual(run.speaker.said[-1], vision.speech.DISCARDED)


class ProfileTests(unittest.TestCase):
    def rows(self, tmp, kind):
        [path] = glob.glob(os.path.join(tmp, f"*_{kind}.csv"))
        with open(path) as f:
            return list(csv.DictReader(f))

    def test_sync_profile_records_frames_and_press_latency(self):
        with realtime_fakes(), tempfile.TemporaryDirectory() as tmp:
            run = Run({"VA_PROFILE": "on", "VA_PROFILE_DIR": tmp}, keys=("x", "i", "q")).go()
            frames, events = self.rows(tmp, "frames"), self.rows(tmp, "events")
        self.assertEqual(len(frames), 2)                          # the "q" frame ends the loop before its row
        self.assertEqual([r["key"] for r in frames], ["120", str(ord("i"))])
        self.assertTrue(all(float(r["rss_mb"]) > 0 for r in frames))
        names = [e["event"] for e in events]
        self.assertEqual(names, ["press", "press_to_result"])
        self.assertIn("profile: 2 frames", run.output.getvalue())

    def test_async_profile_records_queue_wait_and_run_time(self):
        with realtime_fakes(), tempfile.TemporaryDirectory() as tmp:
            camera = ScriptedCamera(5, open_gate_at(3))
            Run({"VA_PROFILE": "on", "VA_PROFILE_DIR": tmp, "VA_ASYNC_OCR": "on"},
                camera=camera, keys=("i", "x", "x", "x", "q")).go()
            frames, events = self.rows(tmp, "frames"), self.rows(tmp, "events")
        self.assertEqual([r["ocr_pending"] for r in frames], ["1", "1", "0", "0"])
        names = [e["event"] for e in events]
        self.assertEqual(names, ["submit", "ocr_queue_wait", "ocr_run", "press_to_result"])
        self.assertEqual(events[3]["detail"], "DELIVERED")


if __name__ == "__main__":
    unittest.main()
