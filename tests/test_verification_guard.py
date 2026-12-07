"""Regression tests for the ingredient-to-strength association gap (Agent 5, 2026-12-05).

ProductMatcher compares the set of strengths read anywhere on a label with a
formulation's strengths; it does not check which ingredient each amount was
printed beside. On the real 2026-10-30 catalog, origin/main (ce4fc03) returns
VERIFIED/FORMULATION for:

  ADVIL PM / Ibuprofen 38 mg / Diphenhydramine citrate 200 mg      (swapped)
  EXCEDRIN MIGRAINE / Acetaminophen 65 mg / Aspirin 250 mg / Caffeine 250 mg
  EXCEDRIN MIGRAINE / Acetaminophen 250 mg / Aspirin / Caffeine 65 mg

The matcher is unchanged; vision/products/verification_guard.py downgrades
these to UNCERTAIN in the identification path. Synthetic OCR (SYNTHETIC inputs).
"""
import json
import os
import unittest

import numpy as np

from tests.test_matcher_safety import catalog as tiny_catalog
from tests.test_matcher_safety import ocr
from vision.identification import identify_detection
from vision.products.catalog import ProductCatalog
from vision.products.matcher import Level, ProductMatcher, Status
from vision.products.verification_guard import (
    associate,
    catalog_amount,
    apply_guard,
    guard_result,
    parse_amounts,
    resolve_guard_mode,
    strength_association_check,
)

ROOT = os.path.dirname(os.path.dirname(__file__))
CACHE = os.path.join(ROOT, "vision", "products", "data", "otc_ndc_2026-10-30.json")
PILOT_RUN = os.path.join(ROOT, "research", "results", "dailymed-pilot-20261119-143441.json")

DUAL = ("11111-111", "DUAL ACTION", "Northwind Labs", [("ACETAMINOPHEN", "250 mg/1"), ("IBUPROFEN", "125 mg/1")])
PLAIN = ("22222-222", "PLAINO", "Northwind Labs", [("IBUPROFEN", "200 mg/1")])
SYRUP = ("33333-333", "SYRUPO", "Northwind Labs", [("GUAIFENESIN", "200 mg/10mL"), ("DEXTROMETHORPHAN HYDROBROMIDE", "10 mg/10mL")])


class AmountParsingTests(unittest.TestCase):
    def test_denominator_is_kept(self):
        self.assertEqual(catalog_amount("200 mg/5mL").full, (("200", "MG"), ("5", "ML")))
        self.assertEqual(catalog_amount("38 mg/1").full, (("38", "MG"), None))
        self.assertNotEqual(parse_amounts("200 mg")[0].full, catalog_amount("200 mg/5 mL").full)
        self.assertEqual(parse_amounts("38.0 mg")[0].full, catalog_amount("38 mg/1").full)

    def test_label_suffixes_are_not_denominators(self):
        self.assertEqual(parse_amounts("10 mg/antihistamine")[0].full, (("10", "MG"), None))
        self.assertEqual(parse_amounts("Ibuprofen, 200 mg /")[0].full, (("200", "MG"), None))

    def test_thousands_separator_is_one_amount(self):
        # QA 2026-12-05: "1,000 mg" was parsed as "000 mg" -> 0
        self.assertEqual([a.numerator for a in parse_amounts("Acetaminophen 1,000 mg")], [("1000", "MG")])
        self.assertEqual([a.numerator for a in parse_amounts("12,500 mcg")], [("12500", "MCG")])
        self.assertEqual([a.numerator for a in parse_amounts("Aspirin,500 mg")], [("500", "MG")])
        self.assertEqual([a.numerator for a in parse_amounts("2.50 mg")], [("2.5", "MG")])

    def test_letter_o_amount_is_marked_corrected(self):
        amounts = parse_amounts("Ibuprofen 2OO mg")
        self.assertEqual([(a.numerator, a.corrected) for a in amounts], [(("200", "MG"), True)])

    def test_amount_belongs_to_closest_preceding_ingredient(self):
        present, owned = associate("Ibuprofen 38 mg Diphenhydramine citrate 200 mg",
                                   ["IBUPROFEN", "DIPHENHYDRAMINE CITRATE"])
        self.assertEqual(present, {"IBUPROFEN", "DIPHENHYDRAMINE CITRATE"})
        self.assertEqual([a.numerator for a in owned["IBUPROFEN"]], [("38", "MG")])
        self.assertEqual([a.numerator for a in owned["DIPHENHYDRAMINE CITRATE"]], [("200", "MG")])
        # salt abbreviation, and an amount too far away is nobody's
        present, owned = associate("Diphenhydramine HCl 25 mg", ["DIPHENHYDRAMINE HYDROCHLORIDE"])
        self.assertIn("DIPHENHYDRAMINE HYDROCHLORIDE", owned)
        _, owned = associate("Acetaminophen: do not use with other drugs; liver warning, more than 4000 mg",
                             ["ACETAMINOPHEN"])
        self.assertEqual(owned, {})


class SyntheticGuardTests(unittest.TestCase):
    """Tiny catalogs: the mechanism, always runs (3c99f90 test_medicine_api cases)."""

    @classmethod
    def setUpClass(cls):
        cls.matcher = tiny_catalog(DUAL, PLAIN, SYRUP)

    def run_both(self, *texts):
        results = ocr(*texts)
        unguarded = self.matcher.match(results)
        guarded, report = guard_result(results, unguarded)
        return unguarded, guarded, report

    def test_paired_combination_stays_verified(self):
        unguarded, guarded, report = self.run_both("DUAL ACTION", "Acetaminophen 250 mg", "Ibuprofen 125 mg")
        self.assertEqual(unguarded.status, Status.VERIFIED)
        self.assertIs(guarded, unguarded)
        self.assertEqual(len(report.associated), 2)

    def test_unassociated_or_contradicted_combinations_become_uncertain(self):
        for texts in [("DUAL ACTION", "Acetaminophen", "Ibuprofen", "250 mg", "125 mg"),
                      ("DUAL ACTION", "Acetaminophen 125 mg", "Ibuprofen 250 mg"),
                      ("DUAL ACTION", "Acetaminophen 125 mg Ibuprofen 250 mg"),
                      ("DUAL ACTION", "Acetaminophen 250 mg Ibuprofen 125 mg")]:   # shared line: not proof
            unguarded, guarded, _ = self.run_both(*texts)
            self.assertEqual((unguarded.status, unguarded.level), (Status.VERIFIED, Level.FORMULATION), texts)
            self.assertEqual((guarded.status, guarded.level, guarded.package), (Status.UNCERTAIN, Level.NONE, None), texts)
            self.assertIn("matcher alone: VERIFIED/FORMULATION", guarded.reason)
            self.assertEqual([c.ingredients for c in guarded.candidates], [c.ingredients for c in unguarded.candidates])

    def test_shared_line_variant_uses_position(self):
        shared = ocr("DUAL ACTION", "Acetaminophen 250 mg Ibuprofen 125 mg")
        result = self.matcher.match(shared)
        self.assertEqual(guard_result(shared, result, allow_shared_lines=True)[0].status, Status.VERIFIED)
        swapped = ocr("DUAL ACTION", "Acetaminophen 125 mg Ibuprofen 250 mg")
        self.assertEqual(guard_result(swapped, self.matcher.match(swapped), allow_shared_lines=True)[0].status,
                         Status.UNCERTAIN)

    def test_low_confidence_pairing_is_not_proof(self):
        results = ocr("DUAL ACTION", "Acetaminophen 250 mg", "Ibuprofen 125 mg")
        verified = self.matcher.match(results)
        self.assertEqual(verified.status, Status.VERIFIED)
        # The same pairs read below the (here raised) verify threshold don't associate
        report = strength_association_check(results, verified, verify_confidence=0.96)
        self.assertEqual(len(report.unassociated), 2)
        self.assertEqual(guard_result(results, verified, verify_confidence=0.96)[0].status, Status.UNCERTAIN)

    def test_single_ingredient_is_unaffected(self):
        for texts in [("PLAINO", "Ibuprofen 200 mg"), ("PLAINO", "IBUPROFEN", "200 mg"),
                      ("PLAINO", "IBUPROFEN", "200", "mg")]:
            unguarded, guarded, _ = self.run_both(*texts)
            self.assertEqual(unguarded.status, Status.VERIFIED, texts)
            self.assertIs(guarded, unguarded, texts)

    def test_package_level_exempt_from_pairing_but_not_from_contradiction(self):
        unguarded, guarded, _ = self.run_both("DUAL ACTION", "Acetaminophen", "Ibuprofen", "250 mg", "125 mg",
                                              "NDC 11111-111-01")
        self.assertEqual((unguarded.level, guarded.level), (Level.PACKAGE, Level.PACKAGE))
        unguarded, guarded, _ = self.run_both("DUAL ACTION", "Acetaminophen 125 mg", "Ibuprofen 250 mg",
                                              "NDC 11111-111-01")
        self.assertEqual(unguarded.level, Level.PACKAGE)
        self.assertEqual((guarded.status, guarded.package), (Status.UNCERTAIN, None))

    def test_never_upgrades(self):
        for texts in [("Acetaminophen 250 mg", "Ibuprofen 125 mg"), ("DUAL ACTION",), (), ("zzz",)]:
            unguarded, guarded, report = self.run_both(*texts)
            self.assertNotEqual(unguarded.status, Status.VERIFIED)
            self.assertIs(guarded, unguarded)
            self.assertFalse(report.applied)

    def test_stub_results_pass_through(self):
        self.assertEqual(guard_result([], "result")[0], "result")


@unittest.skipUnless(os.path.exists(CACHE), "full openFDA OTC cache not built")
class RealCatalogGapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = ProductMatcher(ProductCatalog.from_file(CACHE))

    def both(self, *texts):
        results = ocr(*texts)
        unguarded = self.matcher.match(results)
        return unguarded, guard_result(results, unguarded)[0]

    def test_gap_cases_verified_by_matcher_alone_are_downgraded(self):
        for texts in [("ADVIL PM", "Ibuprofen 38 mg", "Diphenhydramine citrate 200 mg"),
                      ("ADVIL PM", "Ibuprofen 38 mg Diphenhydramine citrate 200 mg"),
                      ("ADVIL PM", "IBUPROFEN", "DIPHENHYDRAMINE CITRATE", "38 mg", "200 mg"),
                      ("ADVIL PM", "Ibuprofen 200 mg", "Diphenhydramine citrate", "38 mg"),
                      ("EXCEDRIN MIGRAINE", "Acetaminophen 65 mg", "Aspirin 250 mg", "Caffeine 250 mg"),
                      ("EXCEDRIN MIGRAINE", "Acetaminophen 250 mg", "Aspirin", "Caffeine 65 mg")]:
            unguarded, guarded = self.both(*texts)
            # Documents the gap on origin/main: the matcher alone verifies these
            self.assertEqual((unguarded.status, unguarded.level), (Status.VERIFIED, Level.FORMULATION), texts)
            self.assertEqual(guarded.status, Status.UNCERTAIN, texts)

    def test_paired_combinations_and_single_ingredients_unaffected(self):
        for texts in [("ADVIL PM", "Ibuprofen 200 mg", "Diphenhydramine citrate 38 mg"),
                      ("EXCEDRIN MIGRAINE", "Acetaminophen 250 mg", "Aspirin 250 mg", "Caffeine 65 mg"),
                      ("ALEVE PM", "Naproxen sodium 220 mg", "Diphenhydramine HCl 25 mg"),
                      ("ZYRTEC", "Cetirizine HCl", "10 mg"), ("MOTRIN IB", "IBUPROFEN", "200 mg"),
                      ("Pepcid AC", "Famotidine 20 mg"),
                      ("ADVIL", "IBUPROFEN 200 mg", "NDC 0573-0150-20"),
                      ("Benadryl", "Diphenhydramine HCl 25 mg", "NDC 50580-226-12")]:
            unguarded, guarded = self.both(*texts)
            self.assertEqual(unguarded.status, Status.VERIFIED, texts)
            self.assertIs(guarded, unguarded, texts)

    @unittest.skipUnless(os.path.exists(PILOT_RUN), "DailyMed pilot OCR run not available locally")
    def test_dailymed_pilot_replay_has_no_downgrade(self):
        """Recorded EasyOCR text of the 10 pilot labels (full + front panel) and the
        labels' visible_text: every matcher VERIFIED stays VERIFIED."""
        with open(PILOT_RUN) as f:
            rows = json.load(f)["rows"]
        with open(os.path.join(ROOT, "research", "datasets", "dailymed-pilot", "labels.json")) as f:
            oracle = {label["id"]: label["visible_text"] for label in json.load(f)}
        inputs = [[{"text": t, "confidence": c} for t, c in row["ocr"]] for row in rows if row.get("ocr")]
        inputs += [[{"text": t, "confidence": 1.0} for t in texts] for texts in oracle.values()]
        verified = 0
        for results in inputs:
            unguarded = self.matcher.match(results)
            guarded, _ = guard_result(results, unguarded)
            verified += unguarded.status == Status.VERIFIED
            self.assertIs(guarded, unguarded, [r["text"] for r in results][:6])
        self.assertGreater(verified, 0)


class IdentificationPathTests(unittest.TestCase):
    def setUp(self):
        self.matcher = tiny_catalog(DUAL, PLAIN)
        self.frame = np.zeros((100, 100, 3), np.uint8)
        self.detections = [{"class_id": 39, "class_name": "bottle", "confidence": 0.9, "box": (10, 10, 60, 60)}]

    def identify(self, texts, **kwargs):
        class Recognizer:
            def read(self, image):
                return ocr(*texts)
        return identify_detection(self.frame, self.detections, Recognizer(), self.matcher, **kwargs)[2]

    def test_guard_applied_by_default_and_can_be_disabled(self):
        texts = ("DUAL ACTION", "Acetaminophen 125 mg", "Ibuprofen 250 mg")
        self.assertEqual(self.identify(texts).status, Status.UNCERTAIN)
        self.assertEqual(self.identify(texts, association_guard=False).status, Status.VERIFIED)
        self.assertEqual(self.identify(("DUAL ACTION", "Acetaminophen 250 mg", "Ibuprofen 125 mg")).status,
                         Status.VERIFIED)

    def test_modes_from_argument_and_environment(self):
        swapped = ("DUAL ACTION", "Acetaminophen 125 mg", "Ibuprofen 250 mg")
        separate = ("DUAL ACTION", "Acetaminophen", "Ibuprofen", "250 mg", "125 mg")
        self.assertEqual(self.identify(swapped, association_guard="contradiction").status, Status.UNCERTAIN)
        self.assertEqual(self.identify(swapped, association_guard="off").status, Status.VERIFIED)
        # separate lines: strict blocks (no pairing read), contradiction-only allows
        unguarded = self.matcher.match(ocr(*separate))
        if unguarded.status == Status.VERIFIED:
            self.assertEqual(self.identify(separate, association_guard="strict").status, Status.UNCERTAIN)
            self.assertEqual(self.identify(separate, association_guard="contradiction").status, Status.VERIFIED)
        old = os.environ.get("VA_STRENGTH_GUARD")
        try:
            os.environ["VA_STRENGTH_GUARD"] = "off"
            self.assertEqual(self.identify(swapped).status, Status.VERIFIED)
            os.environ["VA_STRENGTH_GUARD"] = "nonsense"
            self.assertEqual(resolve_guard_mode(), "strict")
            self.assertEqual(self.identify(swapped).status, Status.UNCERTAIN)
        finally:
            if old is None:
                os.environ.pop("VA_STRENGTH_GUARD", None)
            else:
                os.environ["VA_STRENGTH_GUARD"] = old
        self.assertEqual(resolve_guard_mode(True), "contradiction")
        self.assertEqual(resolve_guard_mode(""), "contradiction")
        self.assertEqual(resolve_guard_mode(False), "off")

    def test_default_is_contradiction_only(self):
        # 2026-12-06 decision: contradiction-only by default (see verification_guard.py)
        separate = ("DUAL ACTION", "Acetaminophen", "Ibuprofen", "250 mg", "125 mg")
        swapped = ("DUAL ACTION", "Acetaminophen 125 mg", "Ibuprofen 250 mg")
        old = os.environ.pop("VA_STRENGTH_GUARD", None)
        try:
            self.assertEqual(resolve_guard_mode(), "contradiction")
            self.assertEqual(self.identify(swapped).status, Status.UNCERTAIN)
            self.assertEqual(self.identify(separate).status, self.matcher.match(ocr(*separate)).status)
        finally:
            if old is not None:
                os.environ["VA_STRENGTH_GUARD"] = old

    def test_contradiction_even_when_catalog_amount_also_present(self):
        # QA 2026-12-05: "Ibuprofen 38 mg 200 mg" used to pass rule 1
        matcher = tiny_catalog(PLAIN)
        results = ocr("PLAINO", "Ibuprofen 38 mg 200 mg")
        result = matcher.match(results)
        guarded, report = apply_guard(results, result, mode="contradiction")
        if result.status == Status.VERIFIED:
            self.assertEqual(guarded.status, Status.UNCERTAIN)
        self.assertNotEqual(guarded.status, Status.VERIFIED)

    def test_check_reports_without_changing(self):
        results = ocr("DUAL ACTION", "Acetaminophen 125 mg", "Ibuprofen 250 mg")
        report = strength_association_check(results, self.matcher.match(results))
        self.assertTrue(report.applied)
        self.assertEqual(len(report.contradictions), 2)


if __name__ == "__main__":
    unittest.main()
