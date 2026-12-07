"""LoopProfiler and the on/off flags (vision/profiler.py)."""
import csv
import tempfile
import unittest

from vision.profiler import FRAME_FIELDS, LoopProfiler, env_choice, env_on


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FlagTests(unittest.TestCase):
    def test_flags_default_off_and_reject_typos(self):
        self.assertFalse(env_on("VA_X", environ={}))
        self.assertTrue(env_on("VA_X", environ={"VA_X": " ON "}))
        self.assertFalse(env_on("VA_X", environ={"VA_X": ""}))
        with self.assertRaises(ValueError):
            env_choice("VA_X", environ={"VA_X": "1"})


class LoopProfilerTests(unittest.TestCase):
    def test_rows_rolling_fps_and_events(self):
        clock = Clock()
        with tempfile.TemporaryDirectory() as tmp:
            profiler = LoopProfiler(tmp, "t", clock=clock, cpu=lambda: 1.5, memory=lambda: 100.0)
            for i in range(10):                       # 10 frames, 50 ms each = 20 FPS
                start = clock.t
                clock.t += 0.05
                profiler.frame(start, 1.0, 30.0, ocr_pending=i > 7, key=-1)
            clock.t += 2.0                            # one 2 s freeze
            profiler.frame(clock.t - 2.0, 1.0, 30.0)
            profiler.event("press_to_result", 3, 1.234, "DELIVERED")
            summary = profiler.summary()
            profiler.close()
            with open(profiler.frames_path) as f:
                rows = list(csv.DictReader(f))
            with open(profiler.events_path) as f:
                events = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), FRAME_FIELDS)
        self.assertEqual(len(rows), 11)
        self.assertEqual(rows[9]["fps_rolling"], "20.00")
        self.assertEqual(rows[9]["fps_instant"], "20.00")
        self.assertEqual(rows[10]["loop_ms"], "2000.00")
        self.assertEqual([r["ocr_pending"] for r in rows[7:10]], ["0", "1", "1"])
        self.assertEqual(events[0]["value_ms"], "1234.0")
        self.assertIn("11 frames", summary)
        self.assertIn("max 2000 ms", summary)


if __name__ == "__main__":
    unittest.main()
