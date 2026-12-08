"""Phase 6: pooling label readings of one bottle. Never names what one reading contradicts."""
import unittest

from tests.catalog_with_store_brand import catalog
from vision.identification import match_ocr
from vision.products.aggregate import aggregate, format_aggregate, pool_ocr
from vision.products.matcher import ProductMatcher, Status


class AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = ProductMatcher(catalog())

    def reading(self, *texts, confidence=0.9):
        ocr = [{"text": t, "confidence": confidence} for t in texts]
        return ocr, match_ocr(ocr, self.matcher)

    def pool(self, *readings):
        return aggregate([self.reading(*r) for r in readings], self.matcher)

    def test_one_reading_is_returned_unchanged(self):
        ocr, result = self.reading("Ibuprofen 200 mg")
        agg = aggregate([(ocr, result)], self.matcher)
        self.assertIs(agg.result, result)
        self.assertEqual(agg.readings, 1)

    def test_brand_in_one_frame_and_strength_in_the_next(self):
        self.assertEqual(self.reading("Motrin IB")[1].status, Status.UNCERTAIN)
        self.assertEqual(self.reading("Ibuprofen 200 mg")[1].status, Status.UNCERTAIN)
        agg = self.pool(["Motrin IB"], ["Ibuprofen 200 mg"])
        self.assertEqual(agg.result.status, Status.VERIFIED)
        self.assertEqual(agg.result.candidates[0].ingredients, (("IBUPROFEN", "200 mg/1"),))
        self.assertEqual(agg.readings, 2)
        self.assertIn("2 READINGS OF THIS BOTTLE", format_aggregate(agg))

    def test_a_combination_product_split_across_frames(self):
        agg = self.pool(["Advil PM", "Ibuprofen 200 mg"], ["Diphenhydramine citrate 38 mg"])
        self.assertEqual(agg.result.status, Status.VERIFIED)

    def test_amounts_must_be_next_to_their_ingredients_when_pooling(self):
        # the matcher alone accepts this text (amounts on their own lines); pooled readings must not
        self.assertEqual(self.reading("Advil PM", "Ibuprofen", "Diphenhydramine citrate", "200 mg", "38 mg")[1].status,
                         Status.VERIFIED)
        agg = self.pool(["Advil PM", "Ibuprofen", "Diphenhydramine citrate"], ["200 mg", "38 mg"])
        self.assertNotEqual(agg.result.status, Status.VERIFIED)
        self.assertIn("association not read", agg.result.reason)

    def test_an_earlier_contradiction_downgrades_a_verified_reading(self):
        agg = self.pool(["Ibuprofen 400 mg"], ["Motrin IB", "Ibuprofen 200 mg"])
        self.assertEqual(agg.result.status, Status.UNCERTAIN)
        self.assertIn("an earlier reading of this bottle disagrees", agg.result.reason)

    def test_a_later_contradiction_is_not_named_either(self):
        self.assertEqual(self.pool(["Motrin IB", "Ibuprofen 200 mg"], ["Ibuprofen 400 mg"]).result.status,
                         Status.UNCERTAIN)

    def test_a_reading_of_another_product_downgrades(self):
        agg = self.pool(["Famotidine 20 mg"], ["Motrin IB", "Ibuprofen 200 mg"])
        self.assertEqual(agg.result.status, Status.UNCERTAIN)

    def test_a_reading_with_nothing_on_it_is_neutral(self):
        self.assertEqual(self.pool(["hello"], ["Motrin IB", "Ibuprofen 200 mg"]).result.status, Status.VERIFIED)

    def test_the_same_reading_twice_counts_once(self):
        self.assertEqual(pool_ocr([[{"text": "Ibuprofen  200 mg", "confidence": 0.5}],
                                   [{"text": "ibuprofen 200 mg", "confidence": 0.8}, {"text": "", "confidence": 1}]]),
                         [{"text": "ibuprofen 200 mg", "confidence": 0.8}])
        self.assertEqual(self.pool(["Ibuprofen 200 mg"], ["Ibuprofen 200 mg"]).result.status, Status.UNCERTAIN)

    def test_only_the_last_readings_are_used(self):
        agg = self.pool(["Ibuprofen 400 mg"], ["hello"], ["hello"], ["Motrin IB"], ["Ibuprofen 200 mg"])
        self.assertEqual(agg.readings, 4)                      # the 400 mg reading is older than the last 4
        self.assertEqual(agg.result.status, Status.VERIFIED)

    def test_inputs_are_not_modified(self):
        first, second = self.reading("Motrin IB"), self.reading("Ibuprofen 200 mg")
        before = (first[1].status, second[1].status, list(first[0]), list(second[0]))
        aggregate([first, second], self.matcher)
        self.assertEqual(before, (first[1].status, second[1].status, list(first[0]), list(second[0])))


if __name__ == "__main__":
    unittest.main()
