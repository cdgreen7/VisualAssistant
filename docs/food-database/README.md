# Open Food Facts: naming food and grocery barcodes

Branch `feature/open-food-facts` (commit `93ec2d5`), merged with pull request #12 (2026-12-07). Outside the numbered phases (2026-12-07). Covers the proposal's "Product lookup: openFDA
(medicine), Open Food Facts (food)" and "Lookup hit rate: % of codes found in openFDA / OFF"
(Caden).

Since [objects-and-text](../objects-and-text/README.md), the same build also makes Open Beauty
Facts (`--source beauty`) and Open Products Facts (`--source products`) lookups.

## 1. Objective

`b` only knew the FDA's over-the-counter drug data, so any food barcode was "Barcode not in
the medicine list". Open Food Facts is an open, crowd-sourced database of about 3–4 million
food products with their barcodes.

## 2. Method

**Offline, like the FDA data.** `main.py` must run without a network (constraint 6), so the
nightly Open Food Facts export (tab-separated, ~0.9 GB gzipped, ~9 GB unpacked) is turned
once into a small SQLite lookup:

```bash
python -m vision.products.build_food_cache                                    # download + build, a few minutes
python -m vision.products.build_food_cache --file en.openfoodfacts.org.products.csv.gz   # already downloaded
python -m vision.products.build_food_cache --country en:united-states,en:canada          # smaller file
```

It writes `vision/products/data/off_products_<build date>.sqlite` (gitignored), with only what
the app says: barcode, product name (else generic name), brands, quantity. `main.py` opens the
**newest** `off_products_*.sqlite` it finds, so rebuilding needs no code change. SQLite comes
with Python: no new dependency, nothing loaded into memory at start-up, one indexed query per scan.

**Which barcodes are kept:**
- UPC-A or EAN-13 with a valid check digit, stored as 13 digits, so a UPC-A and its EAN-13 form match.
- Products with a name.
- Not GS1 prefixes 20–29 (UPC number system 2): in-store codes, weighed items and Open Food
  Facts' own numbers for products without a barcode. These mean different things in
  different shops.

**When it is used:** only for a decoded UPC/EAN that the FDA data doesn't know (lookup status
UNRESOLVED).

- An FDA result always wins; a barcode the FDA knows in any way (RESOLVED, CANDIDATE,
  AMBIGUOUS, CONFLICT) is never named from food data.
- It never takes part in medicine identification: no matcher, no label + barcode
  combination, nothing VERIFIED or CONFIRMED.
- Two barcodes naming different food products: not named.

**What is said and printed:**

| Situation | Spoken |
|---|---|
| Food found | "Food database: Honey Nut Cheerios, by General Mills, center." (brand left out if the name contains it) |
| In neither database (food database built) | "Barcode not in the medicine or food lists." |
| Food database not built | unchanged: "Barcode not in the medicine list." |

The printed scan adds: `Food database (Open Food Facts, crowd-sourced; not an FDA listing):`
followed by `name - brands - quantity`. At start-up `main.py` prints how many products the food
database has.

**Session recording and report:** each barcode's record carries the food product found. The
report's lookup hit rate now counts both databases: found in the FDA data, else in Open Food
Facts, else neither.

## 3. Files

| File | Change |
|---|---|
| `vision/products/food_catalog.py` | new: `FoodCatalog` (find newest, lookup), `food_key`, `describe_food` |
| `vision/products/build_food_cache.py` | new: streaming build from the export (by column position; ~2 s per 200,000 rows measured on a synthetic 198-column export) |
| `vision/barcode_scan.py` | `food_matches`, `format_food`; `format_scan(..., foods)` |
| `vision/speech.py` | `food_phrase`; `barcode_phrase(..., foods)` |
| `vision/session_recorder.py` | `summarize_lookups(..., foods)` |
| `research/session_report.py` | lookup hit rate split by database |
| `main.py` | opens the food database if built; `b` uses it; closes it on exit |
| `tests/test_food_catalog.py` | new, 14 tests |
| `tests/test_main_integration.py` | `Run` never opens a food database built on the machine; a test can give one (`run.food`) |

## 4. Tests

- Build from a small gzipped export: named products kept; UPC-A found by its EAN-13 form;
  generic-name fallback; quotes kept as text; a 200,000-character field doesn't break parsing;
  no name, in-store prefix, short code and wrong check digit skipped; country filter; a file
  that isn't an export is rejected; the newest file is opened.
- Only FDA-UNRESOLVED UPC/EAN barcodes are looked up; an FDA barcode in view means no food name
  is spoken; two different foods aren't named; the printed scan names the source.
- Real `main.py`: `b` on a food barcode says "Food database: …"; an FDA barcode that's also in
  the food data is still named from the FDA; without the food database nothing changes.
- Report: lookup hits split into FDA / food database / neither.

## 5. Limitations

- **Built once from the real export (2026-12-07):** 3,784,476 products, all countries, a 290 MB
  file; lookups take about 1 ms. Spot checks returned the right products for Cheerios, Oreo,
  Nutella and Diet Coke barcodes. The build time wasn't recorded.
- **Crowd-sourced names.** Open Food Facts entries are written by volunteers and can be wrong or
  outdated. That's why the phrase says "Food database", and why it never names medicines.
- **Name only.** Ingredients, allergens and nutrition are in the export but not kept or spoken.
  Allergen warnings would need far more care than a name.
- **Size.** All countries: an estimated few hundred MB. `--country` makes it much smaller.
- **Licence.** Open Food Facts data is under the Open Database License. The attribution is
  stored in the file's `meta` table; keep the file out of Git.
