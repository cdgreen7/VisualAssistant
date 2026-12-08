"""Saying what's in view ('o', automatic), reading non-medicine text, beauty/product databases."""
import os
import tempfile
import unittest
from unittest import mock

import tests.test_main_integration as base
import vision.auto_announce
import vision.barcode_scan
import vision.object_announce
from tests.test_food_catalog import CHEERIOS, NUTELLA, write_export
from tests.test_main_integration import Run
from tests.test_main_reconcile import decoder
from vision import speech
from vision.identification import make_center_region
from vision.object_announce import ObjectAnnouncer, describe_all
from vision.products import build_food_cache
from vision.products.barcode_lookup import BarcodeLookup, LookupStatus
from vision.products.food_catalog import FoodCatalog
from vision.text_reading import looks_like_medicine, printed_text

FRAME = (1920, 1080)


def det(name, track, box=(800, 300, 1100, 900), confidence=0.8):
    return {"class_name": name, "confidence": confidence, "box": box, "track_id": track}


class ObjectAnnouncerTests(unittest.TestCase):
    def setUp(self):
        self.a = ObjectAnnouncer()
        self.now = 0.0

    def run_for(self, seconds, detections, step=0.1):
        said = []
        for _ in range(int(round(seconds / step))):
            self.now += step
            d = self.a.update(detections, FRAME, self.now)
            if d:
                said.append((d["class_name"], d["track_id"]))
        return said

    def test_a_steady_confident_object_is_announced_once(self):
        self.assertEqual(self.run_for(0.8, [det("cup", 1)]), [])                 # not yet a second
        self.assertEqual(self.run_for(5, [det("cup", 1)]), [("cup", 1)])         # then once

    def test_people_the_room_and_the_centre_stand_in_are_never_announced(self):
        region = dict(make_center_region(*FRAME), track_id=9)
        quiet = [det("person", 1), det("chair", 2), det("dining table", 3), det("tv", 4), region]
        self.assertEqual(self.run_for(5, quiet), [])

    def test_unsure_tiny_or_untracked_objects_are_not_announced(self):
        self.assertEqual(self.run_for(3, [det("cup", 1, confidence=0.55)]), [])
        self.assertEqual(self.run_for(3, [det("cup", 2, box=(10, 10, 40, 40))]), [])
        self.assertEqual(self.run_for(3, [det("cup", None)]), [])

    def test_the_same_kind_is_not_repeated_soon_even_as_a_new_track(self):
        self.assertEqual(self.run_for(2, [det("cup", 1)]), [("cup", 1)])
        self.assertEqual(self.run_for(5, [det("cup", 2)]), [])                   # flicker -> new id
        self.assertEqual(self.run_for(20, [det("cup", 3)]), [("cup", 3)])        # after REPEAT_S

    def test_one_at_a_time_biggest_first(self):
        small, big = det("book", 1, box=(100, 100, 300, 300)), det("cup", 2, box=(800, 200, 1200, 900))
        said = self.run_for(4, [small, big])
        self.assertEqual(said, [("cup", 2), ("book", 1)])

    def test_leaving_the_view_means_steady_again(self):
        self.run_for(0.8, [det("cup", 1)])
        self.run_for(0.3, [])
        self.assertEqual(self.run_for(0.8, [det("cup", 1)]), [])
        self.assertEqual(self.run_for(0.5, [det("cup", 1)]), [("cup", 1)])

    def test_describe_all(self):
        position = lambda d: "LEFT" if d["box"][0] < 600 else "CENTER" if d["box"][0] < 1300 else "RIGHT"
        dets = [det("cup", 1, box=(1400, 0, 1500, 100)), det("person", 2, box=(0, 0, 400, 1000)),
                dict(make_center_region(*FRAME), track_id=3)]
        self.assertEqual(describe_all(dets, position), "Person, left. Cup, right.")
        many = [det("cup", i, box=(100 * i, 0, 100 * i + 50, 50)) for i in range(7)]
        self.assertTrue(describe_all(many, position).endswith("And 2 more."))
        self.assertIsNone(describe_all([], position))


class TextReadingTests(unittest.TestCase):
    def test_printed_text(self):
        ocr = [{"text": "Honey  Nut", "confidence": 0.9}, {"text": "x", "confidence": 0.9},
               {"text": "Cheerios", "confidence": 0.8}, {"text": "blurry", "confidence": 0.2}]
        self.assertEqual(printed_text(ocr), "Honey Nut Cheerios")
        self.assertEqual(len(printed_text([{"text": "word " * 30, "confidence": 0.9}]).split()), 14)
        self.assertIsNone(printed_text([]))

    def test_medicine_looking_text_is_recognised(self):
        for text in ("Ibuprofen 200 mg", "Drug Facts", "100 Tablets", "Take 5 mL", "NDC 0573-0150",
                     "Active ingredient", "Ibuprofin 20O mg", "20O mg", "2% milk"):   # 2% milk: a safe false alarm
            self.assertTrue(looks_like_medicine(text), text)
        for text in ("Honey Nut Cheerios whole grain oats", "Kleenex tissues 120 sheets", "Diet Coke", "5 grams"):
            self.assertFalse(looks_like_medicine(text), text)

    def test_misspelled_ingredient_names(self):
        import json
        from tests.test_main_integration import FIXTURE
        from vision.products.catalog import ProductCatalog
        from vision.text_reading import ingredient_words
        with open(FIXTURE) as f:
            words = ingredient_words(ProductCatalog.from_openfda_results(json.load(f)["results"]).records,
                                     min_records=1)     # the small sample has each ingredient on 1-2 records
        self.assertIn("ibuprofen", words)
        for text in ("Ibuprofin", "IBUPR0FEN pain", "Famotadine", "diphenhydramin"):
            self.assertTrue(looks_like_medicine(text, words), text)
        for text in ("Honey Nut Cheerios", "Whole grain oats", "Kleenex tissues", "Nutella hazelnut spread"):
            self.assertFalse(looks_like_medicine(text, words), text)


CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "vision", "products", "data", "otc_ndc_2026-10-30.json")


@unittest.skipUnless(os.path.exists(CACHE), "full openFDA OTC cache not built")
class RealCatalogTextTests(unittest.TestCase):
    """The measurement behind MIN_RECORDS and INGREDIENT_SIMILARITY, kept as a check."""
    @classmethod
    def setUpClass(cls):
        from vision.products.catalog import ProductCatalog
        from vision.text_reading import ingredient_words
        cls.words = ingredient_words(ProductCatalog.from_file(CACHE).records)

    def test_groceries_are_read_and_misspelled_medicines_are_not(self):
        groceries = ["Nutella hazelnut spread with cocoa", "Kleenex soft facial tissues", "Honey Nut Cheerios",
                     "Crest cavity protection toothpaste", "Pringles original potato crisps",
                     "Campbells chicken noodle soup", "Starbucks french roast coffee", "Tide original laundry detergent"]
        medicines = ["Ibuprofin", "Acetaminofen", "Loratidine", "Diphenhydramin", "Famotadine", "Naproxin sodium",
                     "Cetirizin", "Guaifenesen", "Dextromethorphen", "Pseudoephedrin", "Loperamid"]
        self.assertEqual([g for g in groceries if looks_like_medicine(g, self.words)], [])
        self.assertEqual([m for m in medicines if not looks_like_medicine(m, self.words)], [])


NOT_CONFIRMED = "Product not confirmed. Show the barcode, or turn the label toward the camera, right."


class MainTests(unittest.TestCase):
    def go(self, env, keys, script):
        run = Run(env, keys=keys)
        run.ocr_script = script
        with mock.patch.object(vision.barcode_scan, "decode_barcodes", decoder(None)):
            return run.go()

    def test_a_non_medicine_label_is_read_aloud(self):
        run = self.go({}, ("i", "q"), [["Honey Nut Cheerios", "Whole grain oats"]])
        self.assertEqual(run.speaker.said[-1], "Printed text: Honey Nut Cheerios Whole grain oats.")

    def test_medicine_looking_text_is_never_read_out(self):
        run = self.go({}, ("i", "q"), [["Ibuprofin", "Pain relief"]])           # OCR error: matcher finds nothing
        self.assertNotIn("Ibuprofin", run.speaker.said[-1])
        self.assertTrue(run.speaker.said[-1].startswith("No medicine label read") or
                        run.speaker.said[-1].startswith("Product not confirmed"), run.speaker.said[-1])

    def test_off(self):
        run = self.go({"VA_READ_TEXT": "off"}, ("i", "q"), [["Honey Nut Cheerios"]])
        self.assertFalse(run.speaker.said[-1].startswith("Printed text"))

    def test_o_lists_what_is_in_view(self):
        run = self.go({}, ("o", "q"), None)
        self.assertEqual(run.speaker.said[-1], "Person, left. Bottle, center. Bottle, right.")
        self.assertEqual(run.ocr_inputs, [])

    def test_o_with_nothing_in_view(self):
        with mock.patch.object(base, "DETECTIONS", []):
            run = self.go({}, ("o", "q"), None)
        self.assertEqual(run.speaker.said[-1], speech.NOTHING_DETECTED)

    def test_auto_announces_objects_once_and_skips_people(self):
        real = vision.object_announce.ObjectAnnouncer
        with mock.patch.object(vision.object_announce, "ObjectAnnouncer", lambda: real(steady_s=0, min_gap_s=0)), \
                mock.patch.object(vision.auto_announce, "STEADY_S", 0.0):
            run = self.go({"VA_AUTO": "on"}, ("x",) * 8 + ("q",), [["Motrin IB", "Ibuprofen 200 mg"]])
        objects = [s for s in run.speaker.said if s.startswith("Bottle") or s.startswith("Person")]
        self.assertEqual(objects, ["Bottle, right."])                 # one bottle (same kind not repeated), no person
        self.assertIn("Ibuprofen 200 milligrams, right.", run.speaker.said)

    def test_auto_objects_off(self):
        real = vision.object_announce.ObjectAnnouncer
        with mock.patch.object(vision.object_announce, "ObjectAnnouncer", lambda: real(steady_s=0, min_gap_s=0)):
            run = self.go({"VA_AUTO": "on", "VA_AUTO_OBJECTS": "off"}, ("x",) * 4 + ("q",), [["hello"]])
        self.assertFalse(any(s.startswith("Bottle") for s in run.speaker.said))

    def test_bad_values_stop_before_the_camera_opens(self):
        for env in ({"VA_READ_TEXT": "maybe"}, {"VA_AUTO_OBJECTS": "maybe"}):
            run = Run(env)
            with self.assertRaises(ValueError):
                run.go()
            self.assertFalse(run.camera_opened)


class ProductDatabaseTests(unittest.TestCase):
    def test_food_then_beauty_then_products(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = write_export(tmp)
            out = os.path.join(tmp, "data")
            with mock.patch("sys.stdout"):
                build_food_cache.main(["--file", export, "--out-dir", out])                      # food
                build_food_cache.main(["--file", export, "--out-dir", out, "--source", "beauty"])
            names = sorted(os.listdir(out))
            self.assertTrue(names[0].startswith("obf_products_") and names[1].startswith("off_products_"), names)
            dbs = FoodCatalog.find_all(out)
            self.addCleanup(dbs.close)
            self.assertEqual([c.kind for c in dbs.catalogs], ["food", "beauty"])
            self.assertEqual(dbs.lookup(CHEERIOS)["database"], "food")                  # food answers first
            self.assertIn("Beauty database", [c.meta["attribution"] and "Beauty database" for c in dbs.catalogs])
            self.assertIn("Open Beauty Facts", dbs.catalogs[1].meta["attribution"])
            self.assertIn("food: off_products_", dbs.path)
            self.assertIsNone(FoodCatalog.find_all(os.path.join(tmp, "empty")))

    def test_spoken_name_says_which_database(self):
        lookup = BarcodeLookup(LookupStatus.UNRESOLVED, "x", {"type": "UPC_A", "value": NUTELLA, "decoded": True})
        shampoo = {"name": "Daily Shampoo", "brands": "Acme", "database": "beauty"}
        self.assertEqual(speech.barcode_phrase([lookup], "CENTER", {0: shampoo}),
                         "Beauty database: Daily Shampoo, by Acme, center.")
        self.assertEqual(speech.barcode_phrase([lookup], None, {0: dict(shampoo, database="products")}),
                         "Product database: Daily Shampoo, by Acme.")


if __name__ == "__main__":
    unittest.main()
