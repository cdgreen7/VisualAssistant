# Saying what's in view, reading printed text, more product databases

Branch `feature/objects-and-text`, on top of `feature/final-evaluation` (2026-12-07). Not yet committed.

## 1. Objective

Things that aren't medicine were only partly covered: food barcodes were named, but objects in view
were only drawn on screen, the text on a non-medicine label was never read out ("No medicine label
read"), and non-food barcodes (shampoo, detergent) weren't found. And everything apart from medicine
reading needed a key.

## 2. Method

### Objects, automatically (`VA_AUTO=on`) and on `o`

`vision/object_announce.py`, `ObjectAnnouncer`. With `VA_AUTO=on`, an object in view is announced
("Cup, left.") when:

| Rule | Value | Why |
|---|---|---|
| YOLO is fairly sure | confidence ≥ 0.6 (the detector keeps ≥ 0.5) | Fewer wrong names |
| It has been in view as one track | 1 s | A flicker isn't announced |
| Not tiny | box ≥ 0.5% of the frame | Far-away clutter |
| Not people or the room | `EXCLUDED`: person, chair, couch, bed, dining table, toilet, TV, potted plant, bench, refrigerator, oven, sink, microwave, clock; and the centre stand-in | The user asked to leave out people and backgrounds |
| Once per track; same kind not again within 20 s | — | One cup flickering in and out (new track ids) isn't repeated |
| One at a time, ≥ 1.5 s apart, only while nothing else is being spoken | — | Object names never push a product result out of the speech queue |

The biggest (nearest) qualifying object goes first. `VA_AUTO_OBJECTS=off` keeps automatic product
reading without object names. The **`o` key** lists everything in view, people included, left to
right, at most 5: "Person, left. Bottle, center. Bottle, right." Object names are YOLO's class
names: what a thing looks like, never which product it is.

### Printed text of non-medicine labels (`VA_READ_TEXT`, on by default)

`vision/text_reading.py`. When the matcher finds no medicine evidence at all (NO_MATCH) and nothing
was combined with a barcode, `i` (and automatic reading) says what is printed: "Printed text: Honey
Nut Cheerios Whole grain oats." It uses confident OCR text only, at most 14 words.

**Never for anything that looks like a medicine label**, because an unconfirmed medicine must not be
named, and OCR can misread "Ibuprofen 200 mg" so badly that the matcher finds nothing:
- an amount with a unit, including the letter O for a zero ("20O mg");
- medicine words (tablets, capsules, Drug Facts, active ingredient, NDC, …);
- a word close to a common active-ingredient word of the FDA catalog, read with 0/1/5 as o/l/s
  ("Ibuprofin", "IBUPR0FEN").

The ingredient vocabulary was chosen by measurement on the real catalog (17 grocery and household
phrases, 21 misspelled medicine names):

| Vocabulary | Groceries wrongly treated as medicine | Misspelled medicines caught |
|---|---|---|
| All ingredient words (3,225; many from homeopathic botanicals), similarity 0.8 | 8 / 17 ("nutella" ~ centella, "tissues" ~ tissue) | 20 / 21 |
| Non-homeopathic, on ≥ 5 records (382 words), similarity 0.85 (**used**) | 1 / 17 ("Diet Coke caffeine free": caffeine is an OTC drug) | 20 / 21 (missed "Melatonin", a supplement not in the OTC catalog) |

In automatic mode, printed text counts as "said what it is": the object isn't read again.

### Beauty and other-product barcodes

The Open Food Facts family shares one export format, so the food build now takes `--source`:

```bash
python -m vision.products.build_food_cache --source beauty      # Open Beauty Facts: cosmetics, toiletries
python -m vision.products.build_food_cache --source products    # Open Products Facts: everything else
```

They're written as `obf_products_<date>.sqlite` and `opf_products_<date>.sqlite` next to the food file.
`main.py` opens every database that has been built and looks a barcode up in order (FDA, then food,
then beauty, then products), still only for barcodes the FDA data doesn't know. Spoken: "Beauty
database: Daily Shampoo, by Acme." / "Product database: …"; "Barcode not in the medicine or product
lists." when none knows it. Each file's `meta` keeps its project's attribution (ODbL).

## 3. Files

| File | Change |
|---|---|
| `vision/object_announce.py` | new: `ObjectAnnouncer`, `describe_all` |
| `vision/text_reading.py` | new: `printed_text`, `looks_like_medicine`, `ingredient_words` |
| `vision/products/food_catalog.py` | `DATABASES`, `FoodCatalog.find(kind)`, `find_all`, `ProductDatabases`, `database_name`; lookups say which database answered |
| `vision/products/build_food_cache.py` | `--source food / beauty / products` |
| `vision/barcode_scan.py`, `vision/speech.py` | the database's name in output and speech; `text_phrase`, `NOTHING_DETECTED` |
| `main.py` | `o` key; automatic object announcements (`VA_AUTO_OBJECTS`); printed text (`VA_READ_TEXT`); all product databases |
| `tests/test_objects_and_text.py` | new, 21 tests (1 needs the real FDA cache) |
| `tests/test_food_catalog.py`, `tests/test_main_integration.py` | wording; `Run` patches `find_all` |

## 4. Tests

Full suite with the FDA cache: 583 passed, 1 skipped.

- **Objects:**
  - a steady, confident object is announced once, after 1 s;
  - people, the room and the centre stand-in never are;
  - unsure, tiny or untracked objects aren't;
  - the same kind isn't repeated as a new track within 20 s;
  - the biggest object goes first, one at a time;
  - leaving the view means it must be steady again;
  - `describe_all` lists left to right and caps the list.
- **Text:**
  - only confident text, at most 14 words;
  - medicine-like amounts, words and misspelled ingredients aren't read out ("2% milk" is a safe false alarm);
  - on the real catalog, 8 grocery phrases are read and 11 misspelled medicine names aren't.
- **Real `main.py`:**
  - a cereal label is read aloud;
  - "Ibuprofin" with no amount is not read out;
  - `VA_READ_TEXT=off` turns text reading off;
  - `o` lists "Person, left. Bottle, center. Bottle, right." and says "Nothing detected." with an empty view;
  - automatic mode announces "Bottle, right." once (not the second bottle, not the person) and still names the product;
  - `VA_AUTO_OBJECTS=off`;
  - bad values stop before the camera opens.
- **Databases:**
  - food and beauty built from one export;
  - food answers first;
  - each says which database answered;
  - none built gives no lookup.

## 5. Limitations

- **Not tried with a person.** 0.6, 1 s, 20 s and the excluded list are chosen, not tuned.
- **Object names are COCO's 80 classes.** A box is often "book"; anything else isn't named at all.
- **Text order is OCR's order**, usually top to bottom but not always.
- **Medicine-like check is a heuristic.** It errs towards not reading (a "2% milk" carton isn't
  read out); a medicine whose name OCR mangled beyond 85% similarity and printed without an amount
  or a medicine word could still be read out as text, though never named as a product.
- **Beauty and product databases not built here**: the development environment can't download them.
  Untried on the real exports.
