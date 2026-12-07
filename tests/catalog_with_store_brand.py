"""The openFDA sample catalog plus a Kirkland-style store-brand ibuprofen.

The record is a copy of the sample's Motrin IB entry with Costco's labeler, product
NDC 63981-604 and UPC 0096619355402, as in the 2026-10-30 openFDA export. Costco's UPC
carries no NDC, so its barcode lookup is CANDIDATE (one FDA label lists it, no package).
"""
import copy
import json
import os

from vision.products.catalog import ProductCatalog

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "openfda_ndc_sample.json")
KIRKLAND_UPC = "096619355402"


def raw_results():
    with open(FIXTURE) as f:
        raw = json.load(f)["results"]
    motrin = next(r for r in raw if r["brand_name"] == "Motrin IB")
    kirkland = copy.deepcopy(motrin)
    kirkland.update(product_ndc="63981-604", labeler_name="Costco Wholesale Company",
                    brand_name="kirkland signature ibuprofen", brand_name_base="kirkland signature ibuprofen",
                    product_id="63981-604_test-kirkland-ibuprofen")
    kirkland["packaging"] = [{"package_ndc": "63981-604-90", "description": "1 BOTTLE in 1 CARTON (63981-604-90)"
                              "  / 500 TABLET in 1 BOTTLE", "marketing_start_date": "20200101", "sample": False}]
    kirkland["openfda"] = dict(kirkland["openfda"], manufacturer_name=["Costco Wholesale Company"],
                               upc=["0" + KIRKLAND_UPC], spl_set_id=["test-kirkland-set"])
    return raw + [kirkland]


def catalog():
    return ProductCatalog.from_openfda_results(raw_results())
