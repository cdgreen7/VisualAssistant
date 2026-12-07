"""VA_RECORD=on: what is written per press, and the timed speaker."""
import csv
import json
import os
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from vision import speech
from vision.audio.speaker import Speaker
from vision.session_recorder import NULL_PRESS, SessionRecorder, parse_tags


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def recorder(self, **tags):
        return SessionRecorder(self.tmp.name, tags)

    def test_tags(self):
        self.assertEqual(parse_tags("product_ndc=63981-604 upc=096619355402 angle=45"),
                         {"product_ndc": "63981-604", "upc": "096619355402", "angle": "45"})
        self.assertEqual(parse_tags(""), {})
        for bad in ("colour=red", "angle"):
            with self.assertRaises(ValueError):
                parse_tags(bad)

    def test_from_env(self):
        self.assertIsNone(SessionRecorder.from_env({}))
        self.assertIsNone(SessionRecorder.from_env({"VA_RECORD": "off"}))
        with self.assertRaises(ValueError):
            SessionRecorder.from_env({"VA_RECORD": "yes"})
        with self.assertRaises(ValueError):                       # checked even when recording is off
            SessionRecorder.from_env({"VA_RECORD_TAGS": "colour=red"})
        rec = SessionRecorder.from_env({"VA_RECORD": "on", "VA_RECORD_DIR": self.tmp.name,
                                        "VA_RECORD_TAGS": "glare=high"})
        self.assertTrue(rec.dir.startswith(self.tmp.name))
        self.assertEqual(rec.tags, {"glare": "high"})

    def test_a_press_is_written_with_its_tags(self):
        rec = self.recorder(product_ndc="63981-604", angle="0")
        press = rec.begin("i")
        press.set(label={"status": "UNCERTAIN"})
        press.crop("label", np.full((20, 10, 3), 128, np.uint8))
        press.mark("result")
        press.spoken("Product not confirmed.")
        press.finish()
        [row] = read(os.path.join(rec.dir, "presses.jsonl"))
        self.assertEqual((row["press"], row["key"], row["label"], row["outcome"]), (1, "i", {"status": "UNCERTAIN"}, "done"))
        self.assertEqual(row["spoken"], ["Product not confirmed."])
        self.assertEqual(set(row["times_s"]), {"result", "say_call"})
        self.assertTrue(os.path.exists(os.path.join(rec.dir, row["crops"]["label"])))
        with open(os.path.join(rec.dir, "labels.csv"), newline="") as f:
            [label] = list(csv.DictReader(f))
        self.assertEqual((label["press"], label["key"], label["product_ndc"], label["angle"], label["upc"]),
                         ("1", "i", "63981-604", "0", ""))
        self.assertEqual(label["spoken"], "Product not confirmed.")

    def test_finish_is_written_once_and_close_writes_unfinished(self):
        rec = self.recorder()
        done, waiting = rec.begin("b"), rec.begin("i")
        done.finish()
        done.finish()
        rec.close()
        rows = read(os.path.join(rec.dir, "presses.jsonl"))
        self.assertEqual([(r["press"], r["outcome"]) for r in rows], [(1, "done"), (2, "unfinished")])

    def test_speech_events(self):
        rec = self.recorder()
        rec.speech(3, "Reading.", rec.t0 + 1.0, rec.t0 + 1.5)
        self.assertEqual(read(os.path.join(rec.dir, "speech.jsonl")),
                         [{"press": 3, "text": "Reading.", "start_s": 1.0, "end_s": 1.5}])

    def test_two_sessions_in_the_same_second_get_different_folders(self):
        self.assertNotEqual(self.recorder().dir, self.recorder().dir)

    def test_null_press_does_nothing(self):
        NULL_PRESS.set(a=1)
        NULL_PRESS.crop("x", None)
        NULL_PRESS.spoken("x")
        NULL_PRESS.finish()
        self.assertIsNone(NULL_PRESS.id)


class TimedSpeakerTests(unittest.TestCase):
    def test_reports_each_spoken_phrase_with_its_tag(self):
        spoken, done = [], threading.Event()

        def on_spoken(tag, text, start, end):
            spoken.append((tag, text, end >= start))
            if len(spoken) == 2:
                done.set()
        with mock.patch.object(Speaker, "_make_engine", lambda self: (lambda text: None)):
            speaker = speech.timed_speaker_class()(on_spoken=on_spoken)
            speaker.say("Reading.", tag=4)
            speaker.say("Ibuprofen 200 milligrams.")
            self.assertTrue(done.wait(2))
            speaker.stop()
        self.assertEqual(spoken, [(4, "Reading.", True), (None, "Ibuprofen 200 milligrams.", True)])

    def test_a_failing_callback_does_not_stop_speech(self):
        said, done = [], threading.Event()

        def engine(text):
            said.append(text)
            if len(said) == 2:
                done.set()

        def broken(*args):
            raise RuntimeError("disk full")
        with mock.patch.object(Speaker, "_make_engine", lambda self: engine):
            speaker = speech.timed_speaker_class()(on_spoken=broken)
            speaker.say("one")
            speaker.say("two")
            self.assertTrue(done.wait(2))
            speaker.stop()
        self.assertEqual(said, ["one", "two"])


if __name__ == "__main__":
    unittest.main()
