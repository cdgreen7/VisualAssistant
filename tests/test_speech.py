"""What is spoken after 'i' and 'b'; a product is named only when VERIFIED or RESOLVED."""
import json
import os
import unittest
from unittest import mock

from vision import speech
from vision.products.barcode_lookup import BarcodeLookup, LookupStatus
from vision.products.catalog import ProductCatalog
from vision.products.matcher import FormulationCandidate, Level, MatchResult, Status

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "openfda_ndc_sample.json")
DETECTION = {"class_name": "bottle", "confidence": 0.8, "box": (0, 0, 10, 10)}
IBUPROFEN = (("IBUPROFEN", "200 mg/1"),)
ADVIL_PM = (("DIPHENHYDRAMINE CITRATE", "38 mg/1"), ("IBUPROFEN", "200 mg/1"))
NAMES = ("ibuprofen", "advil", "diphenhydramine", "motrin")


def candidate(ingredients):
    return FormulationCandidate(ingredients, [], [], [], [], {})


def identified(status, *candidates):
    level = Level.FORMULATION if status == Status.VERIFIED else Level.NONE
    return DETECTION, [], MatchResult(status, level, [candidate(c) for c in candidates], [], [], 0.9, "test")


def names_a_product(text):
    return any(n in text.lower() for n in NAMES)


def lookup(status, value="305730150200", record=None, decoded=True):
    observation = {"type": "UPC_A", "value": value if decoded else None, "decoded": decoded, "box": (0, 0, 1, 1)}
    return BarcodeLookup(status, "test", observation, record=record)


class StrengthTests(unittest.TestCase):
    def test_units_are_spelled_out(self):
        cases = {"200 mg/1": "200 milligrams", "160 mg/5mL": "160 milligrams per 5 milliliters",
                 "10 mg/mL": "10 milligrams per milliliter", "1 g/1": "1 gram", "1 %": "1 percent",
                 "12.5 mg/1": "12.5 milligrams", "0.5 mcg/1": "0.5 micrograms", "": ""}
        for strength, spoken in cases.items():
            self.assertEqual(speech.spoken_strength(strength), spoken, strength)

    def test_ingredient_names(self):
        self.assertEqual(speech.spoken_ingredients([("DIPHENHYDRAMINE HCl", "25 mg/1")]),
                         "Diphenhydramine hydrochloride 25 milligrams")
        self.assertEqual(speech.spoken_ingredients(ADVIL_PM),
                         "Diphenhydramine citrate 38 milligrams and ibuprofen 200 milligrams")


class IdentificationPhraseTests(unittest.TestCase):
    def test_verified_names_ingredients_and_position(self):
        self.assertEqual(speech.identification_phrase(identified(Status.VERIFIED, IBUPROFEN), "CENTER"),
                         "Ibuprofen 200 milligrams, center.")
        self.assertEqual(speech.identification_phrase(identified(Status.VERIFIED, IBUPROFEN)), "Ibuprofen 200 milligrams.")

    def test_uncertain_never_names_a_candidate(self):
        text = speech.identification_phrase(identified(Status.UNCERTAIN, IBUPROFEN, ADVIL_PM), "LEFT")
        self.assertEqual(text, "Product not confirmed. Show the barcode, or turn the label toward the camera, left.")
        self.assertFalse(names_a_product(text))

    def test_no_match_and_no_bottle(self):
        self.assertEqual(speech.identification_phrase(identified(Status.NO_MATCH), "RIGHT"), "No text read, right.")
        det, _, result = identified(Status.NO_MATCH)
        read = [{"text": "TOTAL CARE", "confidence": 0.9}]
        self.assertEqual(speech.identification_phrase((det, read, result), "RIGHT"), "No medicine label read, right.")
        self.assertFalse(speech.names_product("No text read, right."))
        self.assertEqual(speech.identification_phrase(None), speech.NO_BOTTLE)

    def test_discarded_background_readings(self):
        self.assertIsNone(speech.discarded_phrase("SUPERSEDED"))          # a newer reading is running
        self.assertEqual(speech.discarded_phrase("FAILED"), speech.IDENTIFY_FAILED)
        for outcome in ("TARGET_CHANGED", "TARGET_HIDDEN", "EXPIRED"):
            self.assertEqual(speech.discarded_phrase(outcome), speech.DISCARDED)


class BarcodePhraseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(FIXTURE) as f:
            cls.catalog = ProductCatalog.from_openfda_results(json.load(f)["results"])
        cls.advil = next(r for r in cls.catalog.records if r["brand_name"] == "ADVIL")

    def test_resolved_names_brand_and_ingredients(self):
        self.assertEqual(speech.barcode_phrase([lookup(LookupStatus.RESOLVED, record=self.advil)], "CENTER"),
                         "Barcode: Advil, ibuprofen 200 milligrams, center.")

    def test_unconfirmed_statuses_never_name_a_product(self):
        expected = {LookupStatus.CANDIDATE: "Barcode found, product not confirmed. Show the front label, center.",
                    LookupStatus.AMBIGUOUS: "Barcode found, product not confirmed, center.",
                    LookupStatus.CONFLICT: "Barcode found, product not confirmed, center."}
        for status, phrase in expected.items():
            text = speech.barcode_phrase([lookup(status, record=self.advil)], "CENTER")
            self.assertEqual(text, phrase, status)
            self.assertFalse(names_a_product(text))

    def test_unresolved_and_none(self):
        self.assertEqual(speech.barcode_phrase([lookup(LookupStatus.UNRESOLVED)]), "Barcode not in the medicine list.")
        self.assertEqual(speech.barcode_phrase([]), speech.NO_BARCODE)
        self.assertEqual(speech.barcode_phrase([lookup(LookupStatus.UNRESOLVED, decoded=False)]), speech.NO_BARCODE)

    def test_conflicting_barcodes_are_not_confirmed(self):
        lookups = [lookup(LookupStatus.RESOLVED, record=self.advil), lookup(LookupStatus.RESOLVED, "1", record=self.advil)]
        with mock.patch.object(speech, "conflicting", lambda l: True):
            text = speech.barcode_phrase(lookups, "CENTER")
        self.assertEqual(text, "Barcodes disagree. Product not confirmed.")
        self.assertFalse(names_a_product(text))

    def test_never_says_verified(self):
        for status in LookupStatus:
            self.assertNotIn("verified", speech.barcode_phrase([lookup(status, record=self.advil)]).lower())


class CombinedPhraseTests(unittest.TestCase):
    def test_confirmed_names_the_barcode_record(self):
        from tests.catalog_with_store_brand import catalog
        from vision.products.reconcile import Outcome, Reconciliation
        record = next(r for r in catalog().records if r["product_ndc"] == "63981-604")
        rec = Reconciliation(Outcome.CONFIRMED, "test", record, None, (("IBUPROFEN", "200 mg/1"),))
        self.assertEqual(speech.combined_phrase(rec, "CENTER"),
                         "Label and barcode match: Kirkland Signature Ibuprofen, ibuprofen 200 milligrams, center.")

    def test_disagreement_names_nothing_and_insufficient_defers(self):
        from vision.products.reconcile import Outcome, Reconciliation
        text = speech.combined_phrase(Reconciliation(Outcome.DISAGREE, "test"), "CENTER")
        self.assertEqual(text, "Label and barcode disagree. Product not confirmed.")
        self.assertFalse(names_a_product(text))
        self.assertIsNone(speech.combined_phrase(Reconciliation(Outcome.INSUFFICIENT, "test")))
        self.assertIsNone(speech.combined_phrase(None))


class SpeakerSetupTests(unittest.TestCase):
    def test_va_speech_turns_speech_off(self):
        for value in ("0", "false", "OFF", "no"):
            self.assertEqual(speech.make_speaker({"VA_SPEECH": value}), (None, "speech off (VA_SPEECH=0)"))
        self.assertTrue(speech.speech_enabled({}))

    def test_missing_engine_is_reported_not_started(self):
        with mock.patch.object(speech, "speech_available", lambda: (False, "no engine")):
            self.assertEqual(speech.make_speaker({}), (None, "no engine"))

    def test_macos_needs_say(self):
        with mock.patch.object(speech.platform, "system", lambda: "Darwin"), \
             mock.patch.object(speech.shutil, "which", lambda name: None):
            self.assertEqual(speech.speech_available(), (False, "macOS `say` command not found"))

    def test_shutdown_of_none_is_a_no_op(self):
        speech.shutdown(None)


if __name__ == "__main__":
    unittest.main()
