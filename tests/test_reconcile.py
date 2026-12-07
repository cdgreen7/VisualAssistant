"""Phase 7: label text + barcode. Names a product only when both point at it."""
import os
import unittest

from tests.catalog_with_store_brand import KIRKLAND_UPC, catalog
from vision.identification import match_ocr
from vision.products.barcode_lookup import BarcodeLookup, LookupStatus, lookup_barcode
from vision.products.matcher import ProductMatcher, Status
from vision.products.reconcile import Outcome, format_reconciliation, reconcile

ADVIL_UPC = "305730150200"          # RESOLVED: on Advil's label and carries package NDC 0573-0150-20
LIDOCAINE_UPC = "0845717010566"     # a different product altogether
UNKNOWN_UPC = "012345678905"


def ocr(*texts, confidence=0.9):
    return [{"text": t, "confidence": confidence} for t in texts]


class ReconcileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog()
        cls.matcher = ProductMatcher(cls.catalog)

    def lookup(self, value, kind="UPC_A"):
        return lookup_barcode({"type": kind, "value": value, "decoded": True, "box": (0, 0, 1, 1)}, self.catalog)

    def record(self, brand):
        return next(r for r in self.catalog.records if r["brand_name"] == brand)

    def single(self, brand, status=LookupStatus.CANDIDATE):
        record = self.record(brand)
        return BarcodeLookup(status, "test", {"type": "UPC_A", "value": "1", "decoded": True, "box": (0, 0, 1, 1)},
                             label_records=[record], record=record)

    def combine(self, texts, *lookups):
        results = ocr(*texts)
        label = match_ocr(results, self.matcher)
        return label, reconcile(label, results, list(lookups))

    # --- the case that motivated Phase 7 -------------------------------------------
    def test_store_brand_barcode_plus_label_is_confirmed(self):
        barcode = self.lookup(KIRKLAND_UPC)
        self.assertEqual(barcode.status, LookupStatus.CANDIDATE)            # barcode alone: not confirmed
        label, rec = self.combine(["KIRKLAND", "SIGNATURE", "IBUPROFEN TABLETS USP, 200 mg"], barcode)
        self.assertEqual(label.status, Status.UNCERTAIN)                    # label alone: not confirmed
        self.assertEqual(rec.outcome, Outcome.CONFIRMED)
        self.assertEqual(rec.record["product_ndc"], "63981-604")
        self.assertEqual(rec.ingredients, (("IBUPROFEN", "200 mg/1"),))
        self.assertIsNone(rec.package)                                      # Costco's UPC carries no NDC
        self.assertIn("Package size not established", format_reconciliation(rec))

    def test_ingredient_and_strength_on_separate_lines_are_enough_for_one_ingredient(self):
        self.assertEqual(self.combine(["Ibuprofen", "200 mg"], self.lookup(KIRKLAND_UPC))[1].outcome, Outcome.CONFIRMED)

    def test_resolved_barcode_keeps_its_package(self):
        label, rec = self.combine(["Ibuprofen 200 mg"], self.lookup(ADVIL_UPC))
        self.assertEqual(rec.outcome, Outcome.CONFIRMED)
        self.assertEqual(rec.record["brand_name"], "ADVIL")
        self.assertEqual(rec.package["package_ndc"], "0573-0150-20")

    # --- never confirmed ---------------------------------------------------------------
    def test_combination_product_is_not_confirmed_by_a_label_missing_an_ingredient(self):
        label, rec = self.combine(["Ibuprofen 200 mg"], self.single("ADVIL PM"))
        self.assertEqual(rec.outcome, Outcome.INSUFFICIENT)
        self.assertIn("DIPHENHYDRAMINE", rec.reason)
        self.assertIsNone(rec.record)

    def test_combination_product_needs_each_amount_next_to_its_ingredient(self):
        texts = ["Ibuprofen", "Diphenhydramine citrate", "200 mg", "38 mg"]   # amounts on their own lines
        self.assertEqual(self.combine(texts, self.single("ADVIL PM"))[1].outcome, Outcome.INSUFFICIENT)
        paired = ["Ibuprofen 200 mg", "Diphenhydramine citrate 38 mg"]
        self.assertEqual(self.combine(paired, self.single("ADVIL PM"))[1].outcome, Outcome.CONFIRMED)

    def test_swapped_amounts_are_not_confirmed(self):
        rec = self.combine(["Ibuprofen 38 mg", "Diphenhydramine citrate 200 mg"], self.single("ADVIL PM"))[1]
        self.assertNotEqual(rec.outcome, Outcome.CONFIRMED)

    def test_a_contradicting_amount_is_not_confirmed(self):
        rec = self.combine(["Ibuprofen 400 mg", "200 mg"], self.lookup(KIRKLAND_UPC))[1]
        self.assertEqual(rec.outcome, Outcome.INSUFFICIENT)

    def test_a_strength_read_only_through_an_ocr_correction_is_not_enough(self):
        rec = self.combine(["Ibuprofen 2oomg"], self.lookup(KIRKLAND_UPC))[1]
        self.assertEqual(rec.outcome, Outcome.INSUFFICIENT)
        self.assertIn("OCR correction", rec.reason)

    def test_a_different_brand_on_the_label_disagrees(self):
        label, rec = self.combine(["Motrin IB", "Ibuprofen 200 mg"], self.lookup(ADVIL_UPC))
        self.assertEqual(rec.outcome, Outcome.DISAGREE)
        self.assertIsNone(rec.record)

    def test_a_different_product_disagrees_even_if_the_barcode_alone_resolved(self):
        rec = self.combine(["Famotidine 20 mg"], self.lookup(ADVIL_UPC))[1]
        self.assertEqual(rec.outcome, Outcome.DISAGREE)

    def test_a_verified_label_agrees_or_disagrees(self):
        texts = ["Motrin IB", "Ibuprofen 200 mg"]
        label, rec = self.combine(texts, self.single("Motrin IB"))
        self.assertEqual(label.status, Status.VERIFIED)
        self.assertEqual(rec.outcome, Outcome.CONFIRMED)
        label, rec = self.combine(texts, self.lookup(ADVIL_UPC))   # the barcode alone is RESOLVED
        self.assertEqual(label.status, Status.VERIFIED)
        self.assertEqual(rec.outcome, Outcome.DISAGREE)            # neither is named

    def test_two_barcodes_naming_different_records_disagree(self):
        rec = self.combine(["Ibuprofen 200 mg"], self.lookup(ADVIL_UPC), self.lookup(LIDOCAINE_UPC, "EAN_13"))[1]
        self.assertEqual(rec.outcome, Outcome.DISAGREE)

    def test_insufficient_inputs(self):
        self.assertEqual(self.combine(["Ibuprofen 200 mg"], self.lookup(UNKNOWN_UPC))[1].outcome, Outcome.INSUFFICIENT)
        self.assertEqual(self.combine(["hello"], self.lookup(KIRKLAND_UPC))[1].outcome, Outcome.INSUFFICIENT)
        self.assertEqual(reconcile(None, [], [self.lookup(KIRKLAND_UPC)]).outcome, Outcome.INSUFFICIENT)
        self.assertEqual(self.combine(["Ibuprofen 200 mg"])[1].outcome, Outcome.INSUFFICIENT)
        undecoded = BarcodeLookup(LookupStatus.UNRESOLVED, "x", {"type": "UPC_A", "value": None, "decoded": False})
        self.assertEqual(self.combine(["Ibuprofen 200 mg"], undecoded)[1].outcome, Outcome.INSUFFICIENT)

    def test_inputs_are_not_modified(self):
        results = ocr("Ibuprofen 200 mg")
        label = match_ocr(results, self.matcher)
        barcode = self.lookup(KIRKLAND_UPC)
        before = (label.status, label.level, len(label.candidates), barcode.status, barcode.record["product_id"])
        reconcile(label, results, [barcode])
        self.assertEqual(before, (label.status, label.level, len(label.candidates), barcode.status,
                                  barcode.record["product_id"]))

    def test_output_never_says_verified(self):
        for texts, lookup in ((["Ibuprofen 200 mg"], self.lookup(KIRKLAND_UPC)),
                              (["Famotidine 20 mg"], self.lookup(ADVIL_UPC)),
                              (["Ibuprofen 200 mg"], self.single("ADVIL PM"))):
            self.assertNotIn("VERIFIED", format_reconciliation(self.combine(texts, lookup)[1]))



CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "vision", "products", "data", "otc_ndc_2026-10-30.json")


@unittest.skipUnless(os.path.exists(CACHE), "full openFDA OTC cache not built")
class RealCatalogTests(unittest.TestCase):
    """The Kirkland ibuprofen case on the real 2026-10-30 openFDA export."""
    @classmethod
    def setUpClass(cls):
        from vision.products.catalog import ProductCatalog
        cls.catalog = ProductCatalog.from_file(CACHE)
        cls.matcher = ProductMatcher(cls.catalog)

    def test_kirkland_ibuprofen(self):
        barcode = lookup_barcode({"type": "UPC_A", "value": KIRKLAND_UPC, "decoded": True, "box": (0, 0, 1, 1)},
                                 self.catalog)
        self.assertEqual(barcode.status, LookupStatus.CANDIDATE)
        self.assertEqual(barcode.record["product_ndc"], "63981-604")
        for texts in (["KIRKLAND", "SIGNATURE", "IBUPROFEN TABLETS USP, 200 mg"], ["Ibuprofen", "200 mg"]):
            results = ocr(*texts)
            label = match_ocr(results, self.matcher)
            self.assertEqual(label.status, Status.UNCERTAIN, texts)
            rec = reconcile(label, results, [barcode])
            self.assertEqual(rec.outcome, Outcome.CONFIRMED, (texts, rec.reason))
            self.assertEqual(rec.record["product_ndc"], "63981-604")

    def test_kirkland_barcode_never_confirms_a_pm_label(self):
        barcode = lookup_barcode({"type": "UPC_A", "value": KIRKLAND_UPC, "decoded": True, "box": (0, 0, 1, 1)},
                                 self.catalog)
        results = ocr("Advil PM", "Ibuprofen 200 mg", "Diphenhydramine citrate 38 mg")
        self.assertNotEqual(reconcile(match_ocr(results, self.matcher), results, [barcode]).outcome, Outcome.CONFIRMED)


if __name__ == "__main__":
    unittest.main()
