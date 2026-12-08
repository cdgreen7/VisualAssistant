"""research/final_report.py: every proposal metric, with data where it exists and 'not measured' otherwise."""
import csv
import glob
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import vision.barcode_scan
from research import final_report
from tests.test_evaluate import (MEDICINE_BOX, PHOTO, WATER_BOX, FakeDetector, FakeRecognizer, detection,
                                 reviewed)
from tests.test_main_integration import FIXTURE, Run
from tests.test_main_reconcile import ADVIL_UPC, decoder
from vision.products import evaluate
from vision.products.catalog import ProductCatalog
from vision.products.matcher import ProductMatcher

ADVIL_NDC = "0573-0150"


def results_dir(test):
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    return tmp.name


def report(results, *extra):
    with mock.patch("sys.stdout") as out:
        final_report.main(["--results", results, *extra])
    return "".join(call.args[0] for call in out.write.call_args_list if call.args)


def saved_report(results):
    [path] = glob.glob(os.path.join(results, "final-report-*.md"))
    with open(path) as f:
        return f.read()


def row_for(text, metric):
    return next(line for line in text.splitlines() if line.startswith(f"| {metric}"))


class NoDataTests(unittest.TestCase):
    def test_every_metric_says_not_measured_and_how(self):
        results = results_dir(self)
        text = report(results)
        self.assertIn("**0 of 11 proposal metrics have data.**", text)
        self.assertIn("annotate and reconcile the photos", row_for(text, "Detection accuracy"))
        self.assertIn("VA_RECORD=on", row_for(text, "Barcode decode rate"))
        self.assertIn("--init-task-sheet", row_for(text, "Blindfolded"))
        self.assertEqual(saved_report(results).strip(), text.split("Saved ")[0].strip())

    def test_no_save_writes_nothing(self):
        results = results_dir(self)
        report(results, "--no-save")
        self.assertEqual(os.listdir(results), [])


class WithDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.results = cls.tmp.name
        # 1. a recorded session: 'b' on an Advil barcode, then 'i' (UNCERTAIN alone, CONFIRMED combined)
        env = {"VA_RECORD": "on", "VA_RECORD_DIR": os.path.join(cls.results, "sessions"),
               "VA_RECORD_TAGS": f"product_ndc={ADVIL_NDC} upc={ADVIL_UPC} angle=30 glare=none",
               "VA_PROFILE": "on", "VA_PROFILE_DIR": os.path.join(cls.results, "realtime")}
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(ADVIL_UPC, None)):
            Run(env, keys=("b", "i", "x", "q")).go()
        # 2. a saved photo evaluation at the REVIEWED tier (the evaluator's own test fixtures)
        with open(FIXTURE) as f:
            matcher = ProductMatcher(ProductCatalog.from_openfda_results(json.load(f)["results"]))
        image = np.full((100, 100, 3), 200, np.uint8)
        rows, record = evaluate.evaluate_label(reviewed(PHOTO), image, FakeRecognizer(width=100), matcher,
                                               FakeDetector([detection(WATER_BOX, 0.75), detection(MEDICINE_BOX, 0.7)]),
                                               ("full", "truth_crop", "yolo_crop"))
        with open(os.path.join(cls.results, "evaluation-20261207-120000.json"), "w") as f:
            json.dump({"rows": rows, "images": [record]}, f, default=str)
        # 3. two blindfolded trials
        with mock.patch("sys.stdout"):
            final_report.main(["--results", cls.results, "--init-task-sheet"])
        with open(os.path.join(cls.results, "task_test.csv"), "a", newline="") as f:
            csv.writer(f).writerows([[1, "A", "ibuprofen", 4, "y", 42, "n", ""], [2, "A", "ibuprofen", 4, "n", "", "y", ""]])
        cls.text = report(cls.results)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_counts_what_has_data(self):
        self.assertIn("**10 of 11 proposal metrics have data.**", self.text)   # all but speech latency (see below)
        self.assertIn("1 in", self.text.split("## Sources")[1].split("##")[0])

    def test_photo_metrics_come_from_the_reviewed_tier(self):
        self.assertIn("REVIEWED photos (primary)", row_for(self.text, "Detection accuracy"))
        self.assertIn("2/2 bottles (100%), 1/1 products", row_for(self.text, "Detection accuracy"))
        self.assertIn("Best available tier: REVIEWED photos (primary).", self.text)

    def test_session_metrics(self):
        self.assertIn("1/1 (100%)", row_for(self.text, "Barcode decode rate"))
        self.assertIn("angle: 30 1/1", row_for(self.text, "Barcode decode rate"))
        self.assertIn("descriptive only", row_for(self.text, "Barcode decode rate"))   # 1 product < 5
        self.assertIn("1/1 distinct barcodes (FDA 1, food 0)", row_for(self.text, "Lookup hit rate"))
        self.assertIn("label alone 0/1, label pooled 0/1, app 1/1; gain +100 points",
                      row_for(self.text, "Identity gain"))
        self.assertIn("0 wrong of 2 labelled presses", row_for(self.text, "Wrong product names"))
        self.assertIn("angle: 30 1/1", row_for(self.text, "Robustness"))

    def test_speed_from_the_profiled_run(self):
        self.assertIn("FPS, loop median", row_for(self.text, "Speed"))
        self.assertIn("1 VA_PROFILE run(s)", row_for(self.text, "Speed"))

    def test_task_sheet(self):
        self.assertIn("found 1/2 trials (1 people, 1 items); wrong item first 1; time median 42.0 s",
                      row_for(self.text, "Blindfolded"))

    def test_speech_latency_needs_spoken_phrases(self):
        # the test speaker never really speaks, so there are no speech timings: said so, not invented
        self.assertIn("not measured: no phrase was spoken", row_for(self.text, "Speech latency"))

    def test_the_task_sheet_is_never_overwritten(self):
        with self.assertRaises(FileExistsError), mock.patch("sys.stdout"):
            final_report.main(["--results", self.results, "--init-task-sheet"])


if __name__ == "__main__":
    unittest.main()
