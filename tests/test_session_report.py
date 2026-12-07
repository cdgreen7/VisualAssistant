"""research/session_report.py: recorded sessions -> the proposal's metrics."""
import csv
import json
import os
import tempfile
import unittest
from unittest import mock

import vision.barcode_scan
from research import session_report
from tests.test_main_integration import Run
from tests.test_main_realtime import open_gate_at, realtime_fakes, ScriptedCamera
from tests.test_main_reconcile import ADVIL_UPC, MATCH, decoder

ADVIL_NDC = "0573-0150"


def write_session(directory, presses, labels, speech=()):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "presses.jsonl"), "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in presses)
    with open(os.path.join(directory, "speech.jsonl"), "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in speech)
    fields = ["press", "key", "spoken", "product_ndc", "upc", "angle", "glare", "distance_cm", "motion",
              "lighting", "excluded", "notes"]
    with open(os.path.join(directory, "labels.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(labels)


def press(pid, key, t=0.0, **fields):
    return {"press": pid, "key": key, "t_press_s": t, "times_s": {"result": 0.5}, **fields}


def barcode(value, status, ndc=None):
    return {"type": "UPC_A", "value": value, "decoded": value is not None, "status": status, "record_ndc": ndc}


class ReportMathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        verified_wrong = {"status": "VERIFIED", "named_product_ndcs": ["53209-2001"]}
        presses = [
            press(1, "b", barcode=[barcode(ADVIL_UPC, "RESOLVED", ADVIL_NDC)], barcode_source="crop"),
            press(2, "b", barcode=[barcode("012345678905", "UNRESOLVED")], barcode_source="crop"),
            press(3, "b", barcode=[], barcode_source="frame_no_target"),
            press(4, "i", t=10.0, label={"status": "UNCERTAIN"},
                  combined={"outcome": "CONFIRMED", "record_ndc": ADVIL_NDC}, spoken=["x"]),
            press(5, "i", label=verified_wrong, combined=None),
            press(6, "i", label={"status": "UNCERTAIN"}),
            press(7, "i", label={"status": "UNCERTAIN"}),             # excluded below
        ]
        tags = {"product_ndc": ADVIL_NDC, "upc": ADVIL_UPC}
        labels = [dict(press=1, key="b", angle="0", **tags), dict(press=2, key="b", angle="45", **tags),
                  dict(press=3, key="b", angle="45", **tags), dict(press=4, key="i", **tags),
                  dict(press=5, key="i", **tags), dict(press=6, key="i", **tags),
                  dict(press=7, key="i", excluded="yes", **tags)]
        write_session(os.path.join(self.tmp.name, "s1"), presses, labels,
                      [{"press": 4, "text": "x", "start_s": 10.8, "end_s": 11.5}])
        self.r = session_report.report([self.tmp.name])

    def test_barcode_decode(self):
        d = self.r["barcode_decode"]
        self.assertEqual({k: d["overall"][k] for k in ("n", "expected", "other_value", "nothing")},
                         {"n": 3, "expected": 1, "other_value": 1, "nothing": 1})
        self.assertEqual(d["by_condition"]["angle"]["0"]["expected"], 1)
        self.assertEqual(d["by_condition"]["angle"]["45"]["n"], 2)

    def test_lookup_hits(self):
        h = self.r["lookup_hits"]
        self.assertEqual((h["scans"], h["scans_found"], h["distinct"], h["distinct_found"]), (2, 1, 2, 1))
        self.assertEqual(h["unresolved_values"], ["0012345678905"])

    def test_identity_counts_wrong_names_and_gain(self):
        i = self.r["identity"]["i"]
        self.assertEqual(self.r["presses"], 6)                                   # press 7 excluded
        label, app = i["signals"]["label alone"], i["signals"]["app"]
        self.assertEqual((label["correct"], label["wrong"], label["not_named"]), (0, 1, 2))
        self.assertEqual((app["correct"], app["wrong"], app["not_named"]), (1, 1, 1))
        self.assertAlmostEqual(i["gain"], 1 / 3, places=3)
        self.assertIsNone(app["products_ci95"])                                  # 1 product < 5
        b = self.r["identity"]["b"]["signals"]["app"]
        self.assertEqual((b["correct"], b["not_named"]), (1, 2))

    def test_latency(self):
        lat = self.r["latency"]["i (foreground)"]
        self.assertEqual(lat["press_to_speech_start"]["n"], 1)
        self.assertAlmostEqual(lat["press_to_speech_start"]["median_s"], 0.8)
        self.assertEqual(lat["press_to_result"]["n"], 3)

    def test_printed_report_and_json(self):
        text = session_report.format_report(self.r)
        for expected in ("1. BARCODE DECODE", "2. LOOKUP HIT RATE", "3. IDENTITY", "4. SPEECH LATENCY",
                         "WRONG", "identity gain over label alone: +33 percentage points"):
            self.assertIn(expected, text)
        path = os.path.join(self.tmp.name, "r.json")
        with mock.patch("sys.stdout"):
            session_report.main([self.tmp.name, "--json", path])
        with open(path) as f:
            self.assertEqual(json.load(f)["presses"], 6)

    def test_no_sessions_is_an_error(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            session_report.main([os.path.join(self.tmp.name, "missing")])


class RecordedMainTests(unittest.TestCase):
    """main.py with VA_RECORD=on, end to end into the report."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = {"VA_RECORD": "on", "VA_RECORD_DIR": self.tmp.name,
                    "VA_RECORD_TAGS": f"product_ndc={ADVIL_NDC} upc={ADVIL_UPC} angle=0"}

    def session(self):
        [name] = os.listdir(self.tmp.name)
        return os.path.join(self.tmp.name, name)

    def test_b_then_i_is_recorded_and_reported(self):
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(ADVIL_UPC, None)):
            run = Run(self.env, keys=("b", "i", "q")).go()
        self.assertIn("Recording this session to", run.output.getvalue())
        self.assertIn("python -m research.session_report", run.output.getvalue())
        rows = [json.loads(l) for l in open(os.path.join(self.session(), "presses.jsonl"))]
        self.assertEqual([r["key"] for r in rows], ["b", "i"])
        b, i = rows
        self.assertEqual(b["barcode"][0]["status"], "RESOLVED")
        self.assertEqual(b["barcode_source"], "crop")
        self.assertTrue(os.path.exists(os.path.join(self.session(), b["crops"]["barcode"])))
        self.assertEqual(i["label"]["status"], "UNCERTAIN")
        self.assertEqual(i["combined"]["outcome"], "CONFIRMED")
        self.assertEqual(i["spoken"], [MATCH])
        self.assertTrue(os.path.exists(os.path.join(self.session(), i["crops"]["label"])))
        self.assertEqual(i["target"]["position"], "RIGHT")
        r = session_report.report([self.tmp.name])
        self.assertEqual(r["barcode_decode"]["overall"]["expected"], 1)
        self.assertEqual(r["identity"]["i"]["signals"]["app"]["correct"], 1)
        self.assertEqual(r["identity"]["i"]["signals"]["label alone"]["not_named"], 1)

    def test_recording_off_writes_nothing(self):
        Run({"VA_RECORD_DIR": self.tmp.name}, keys=("b", "i", "q")).go()
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_a_background_reading_is_recorded_when_it_arrives(self):
        with realtime_fakes(), mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(None)):
            camera = ScriptedCamera(6, open_gate_at(4))
            Run(dict(self.env, VA_ASYNC_OCR="on"), camera=camera, keys=("i", "x", "x", "x", "x", "q")).go()
        [row] = [json.loads(l) for l in open(os.path.join(self.session(), "presses.jsonl"))]
        self.assertEqual((row["mode"], row["delivery"], row["outcome"]), ("background", "DELIVERED", "DELIVERED"))
        self.assertEqual(row["spoken"][0], "Reading.")
        self.assertIn("submitted", row["times_s"])
        self.assertEqual(row["label"]["status"], "UNCERTAIN")

    def test_bad_tags_stop_before_the_camera_opens(self):
        run = Run({"VA_RECORD_TAGS": "colour=red"})
        with self.assertRaises(ValueError):
            run.go()
        self.assertFalse(run.camera_opened)


if __name__ == "__main__":
    unittest.main()
