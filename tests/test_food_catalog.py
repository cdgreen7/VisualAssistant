"""Open Food Facts: building the offline lookup, looking up, and how 'b' uses it."""
import gzip
import json
import os
import tempfile
import unittest
from unittest import mock

import vision.barcode_scan
from research import session_report
from tests.test_main_integration import Run
from tests.test_main_reconcile import ADVIL_UPC, decoder
from vision import speech
from vision.barcode_scan import food_matches, format_scan
from vision.products import build_food_cache
from vision.products.barcode_lookup import BarcodeLookup, LookupStatus
from vision.products.food_catalog import FoodCatalog, describe_food, food_key


def with_check_digit(digits):
    """Append the GS1 check digit to 11 (UPC-A) or 12 (EAN-13) digits."""
    total = sum(int(d) * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(digits)))
    return digits + str((10 - total % 10) % 10)


CHEERIOS = with_check_digit("01600027526")          # UPC-A, 12 digits
NUTELLA = with_check_digit("300950000003")          # EAN-13, 13 digits
GENERIC_ONLY = with_check_digit("07339000000")
NO_NAME = with_check_digit("04100000000")
IN_STORE = with_check_digit("200000000001")          # restricted circulation (prefix 20)
CANADA_ONLY = with_check_digit("06200000000")
COLUMNS = ["code", "url", "product_name", "generic_name", "quantity", "brands", "countries_tags", "ingredients_text"]


def export_rows():
    return [
        [CHEERIOS, "u", "Honey Nut Cheerios", "", "10.8 oz", "General Mills,Cheerios", "en:united-states", "oats"],
        [NUTELLA, "u", "Nutella", "", "400 g", "Ferrero", "en:united-states,en:france", "x" * 200000],
        [GENERIC_ONLY, "u", "", "Sparkling water", "12 fl oz", "", "en:united-states", ""],
        [NO_NAME, "u", "", "", "1 lb", "Brand", "en:united-states", ""],
        [IN_STORE, "u", "Deli ham", "", "", "Store", "en:united-states", ""],
        ["12345", "u", "Short code", "", "", "", "en:united-states", ""],
        [CHEERIOS[:-1] + str((int(CHEERIOS[-1]) + 1) % 10), "u", "Bad check digit", "", "", "", "", ""],
        [CANADA_ONLY, "u", 'Maple "syrup"', "", "", "Acme", "en:canada", ""],
    ]


def write_export(directory, rows=None, columns=COLUMNS):
    path = os.path.join(directory, "products.csv.gz")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for row in rows if rows is not None else export_rows():
            f.write("\t".join(row) + "\n")
    return path


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.export = write_export(self.tmp.name)

    def build(self, *extra):
        out = os.path.join(self.tmp.name, "data")
        with mock.patch("sys.stdout"):
            build_food_cache.main(["--file", self.export, "--out-dir", out, *extra])
        catalog = FoodCatalog.find(out)
        self.addCleanup(catalog.close)
        return catalog

    def test_keeps_named_products_with_real_barcodes(self):
        catalog = self.build()
        self.assertEqual(len(catalog), 4)            # Cheerios, Nutella, sparkling water, maple syrup
        self.assertEqual(catalog.lookup(CHEERIOS),
                         {"code": CHEERIOS, "name": "Honey Nut Cheerios", "brands": "General Mills,Cheerios",
                          "quantity": "10.8 oz", "database": "food"})
        self.assertEqual(catalog.lookup("0" + CHEERIOS)["name"], "Honey Nut Cheerios")   # EAN-13 form of a UPC-A
        self.assertEqual(catalog.lookup(NUTELLA)["name"], "Nutella")
        self.assertEqual(catalog.lookup(GENERIC_ONLY)["name"], "Sparkling water")       # generic_name fallback
        self.assertEqual(catalog.lookup(CANADA_ONLY)["name"], 'Maple "syrup"')          # quotes kept as text
        for value in (NO_NAME, IN_STORE, "12345", "not a barcode"):
            self.assertIsNone(catalog.lookup(value), value)
        self.assertEqual(catalog.meta["countries"], "all")
        self.assertIn("Open Database License", catalog.meta["attribution"])

    def test_country_filter(self):
        catalog = self.build("--country", "en:canada")
        self.assertEqual(len(catalog), 1)
        self.assertIsNone(catalog.lookup(CHEERIOS))

    def test_not_an_export_is_rejected(self):
        self.export = write_export(self.tmp.name, rows=[], columns=["barcode", "name"])
        with self.assertRaises(ValueError):
            self.build()

    def test_find_opens_the_newest_file_and_none_without_one(self):
        self.assertIsNone(FoodCatalog.find(os.path.join(self.tmp.name, "empty")))
        out = os.path.join(self.tmp.name, "data")
        os.makedirs(out)
        with build_food_cache.open_export(self.export) as lines:
            build_food_cache.build(lines, os.path.join(out, "off_products_2026-01-01.sqlite"))
        with build_food_cache.open_export(self.export) as lines:
            build_food_cache.build(lines, os.path.join(out, "off_products_2026-12-01.sqlite"), {"en:canada"})
        catalog = FoodCatalog.find(out)
        self.addCleanup(catalog.close)
        self.assertTrue(catalog.path.endswith("2026-12-01.sqlite"))

    def test_food_key(self):
        self.assertEqual(food_key(CHEERIOS), "0" + CHEERIOS)
        self.assertIsNone(food_key(IN_STORE))
        self.assertIsNone(food_key("0" + with_check_digit("21234567890")))   # UPC number system 2: weighed items


def lookup(value, status=LookupStatus.UNRESOLVED, kind="UPC_A", record=None):
    return BarcodeLookup(status, "test", {"type": kind, "value": value, "decoded": True, "box": (0, 0, 1, 1)},
                         record=record)


class FakeFood:
    def __init__(self, products):
        self.products, self.path, self.closed = products, "off_products_test.sqlite", False

    def __len__(self):
        return len(self.products)

    def lookup(self, value):
        return self.products.get(food_key(value))

    def close(self):
        self.closed = True


CHEERIOS_FOOD = {"code": CHEERIOS, "name": "Honey Nut Cheerios", "brands": "General Mills,Cheerios",
                 "quantity": "10.8 oz"}
FOODS = FakeFood({food_key(CHEERIOS): CHEERIOS_FOOD,
                  food_key(ADVIL_UPC): {"code": ADVIL_UPC, "name": "Crowd-sourced Advil", "brands": "X",
                                        "quantity": ""}})


class UseTests(unittest.TestCase):
    def test_only_barcodes_the_fda_does_not_know(self):
        lookups = [lookup(CHEERIOS), lookup(ADVIL_UPC, LookupStatus.RESOLVED), lookup("LOT-1", kind="CODE_128")]
        self.assertEqual(food_matches(lookups, FOODS), {0: CHEERIOS_FOOD})
        self.assertEqual(food_matches(lookups, None), {})

    def test_scan_output_says_where_the_name_came_from(self):
        text = format_scan([lookup(CHEERIOS)], foods={0: CHEERIOS_FOOD})
        self.assertIn("Food database (Open Food Facts family, crowd-sourced; not an FDA listing):", text)
        self.assertIn("Honey Nut Cheerios - General Mills,Cheerios - 10.8 oz", text)
        self.assertEqual(describe_food({"name": "A", "brands": None, "quantity": ""}), "A")

    def test_spoken(self):
        self.assertEqual(speech.barcode_phrase([lookup(CHEERIOS)], "CENTER", {0: CHEERIOS_FOOD}),
                         "Food database: Honey Nut Cheerios, by General Mills, center.")
        same_brand = {"name": "Cheerios Original", "brands": "Cheerios"}
        self.assertEqual(speech.food_phrase(same_brand), "Cheerios Original")
        self.assertEqual(speech.barcode_phrase([lookup(CHEERIOS)], None, {}), "Barcode not in the medicine or product lists.")
        self.assertEqual(speech.barcode_phrase([lookup(CHEERIOS)], None, None), "Barcode not in the medicine list.")

    def test_the_fda_always_wins(self):
        lookups = [lookup(CHEERIOS), lookup("1", LookupStatus.CANDIDATE)]
        text = speech.barcode_phrase(lookups, None, {0: CHEERIOS_FOOD})
        self.assertNotIn("Cheerios", text)            # a medicine barcode in view: never named from food data

    def test_two_different_foods_are_not_named(self):
        other = {"name": "Nutella", "brands": "Ferrero"}
        text = speech.barcode_phrase([lookup(CHEERIOS), lookup(NUTELLA, kind="EAN_13")], None,
                                     {0: CHEERIOS_FOOD, 1: other})
        self.assertEqual(text, "Barcode found, product not confirmed.")


class MainTests(unittest.TestCase):
    def run_main(self, value, food):
        run = Run({}, keys=("b", "q"))
        run.food = food
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(value)):
            return run.go()

    def test_b_names_a_food_product(self):
        food = FakeFood(FOODS.products)
        run = self.run_main(CHEERIOS, food)
        self.assertEqual(run.speaker.said[-1], "Food database: Honey Nut Cheerios, by General Mills, right.")
        text = run.output.getvalue()
        self.assertIn("Product databases: 2 products (off_products_test.sqlite).", text)
        self.assertIn("Honey Nut Cheerios - General Mills,Cheerios - 10.8 oz", text)
        self.assertTrue(food.closed)

    def test_an_fda_barcode_is_never_named_from_the_food_database(self):
        run = self.run_main(ADVIL_UPC, FakeFood(FOODS.products))
        self.assertEqual(run.speaker.said[-1], "Barcode: Advil, ibuprofen 200 milligrams, right.")
        self.assertNotIn("Crowd-sourced", run.output.getvalue())

    def test_without_the_food_database_nothing_changes(self):
        run = self.run_main(CHEERIOS, None)
        self.assertEqual(run.speaker.said[-1], "Barcode not in the medicine list, right.")
        self.assertNotIn("Food database", run.output.getvalue())


class ReportTests(unittest.TestCase):
    def test_lookup_hits_count_both_databases(self):
        from tests.test_session_report import press, write_session
        with tempfile.TemporaryDirectory() as tmp:
            food = {"type": "UPC_A", "value": CHEERIOS, "decoded": True, "status": "UNRESOLVED", "food": CHEERIOS_FOOD}
            fda = {"type": "UPC_A", "value": ADVIL_UPC, "decoded": True, "status": "RESOLVED", "record_ndc": "0573-0150"}
            neither = {"type": "UPC_A", "value": NO_NAME, "decoded": True, "status": "UNRESOLVED", "food": None}
            write_session(os.path.join(tmp, "s"), [press(1, "b", barcode=[food]), press(2, "b", barcode=[fda]),
                                                  press(3, "b", barcode=[neither])],
                          [dict(press=1, key="b"), dict(press=2, key="b"), dict(press=3, key="b")])
            r = session_report.report([tmp])
        h = r["lookup_hits"]
        self.assertEqual((h["scans"], h["scans_found"], h["scans_fda"], h["scans_food"]), (3, 2, 1, 1))
        self.assertEqual(h["unresolved_values"], ["0" + NO_NAME])
        self.assertIn("food database 1", session_report.format_report(r))


if __name__ == "__main__":
    unittest.main()
