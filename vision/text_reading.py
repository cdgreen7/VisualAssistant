"""Read printed text aloud when a label is not a medicine (VA_READ_TEXT, on by default).

When the medicine matcher finds no product evidence at all (NO_MATCH) and the text was not
combined with a barcode, the user hears what is printed instead of only "No medicine label
read": "Printed text: Honey Nut Cheerios, whole grain oats."

Safety: unconfirmed medicines are never named, and reading raw text aloud could name one
("Ibuprofin 20O mg" that OCR misread so the matcher found nothing). So text that looks like
a medicine label is NOT read; the usual hint is said instead. Medicine-like means any of:
  - an amount with a unit (200 mg, 5 mL, 2%, 1000 IU), also with the letter O for a zero
    ("20O mg", OCR's usual mistake);
  - a word from MEDICINE_WORDS (tablets, capsules, Drug Facts, active ingredient, NDC, ...);
  - a word of 6+ letters close to a common active-ingredient word of the FDA catalog (difflib
    ratio >= INGREDIENT_SIMILARITY, after reading 0/1/5 as o/l/s), so "Ibuprofin" and
    "IBUPR0FEN" count as ibuprofen. main.py passes ingredient_words(catalog records).

Choosing the ingredient words (measured on the 2026-10-30 catalog with 17 grocery/household
phrases and 21 misspelled medicine names): all ingredient words (3,225, many from homeopathic
products' botanical lists) at similarity 0.8 flagged 8 of 17 groceries ("nutella" ~ centella,
"tissues" ~ tissue). Words from non-homeopathic records that appear on at least MIN_RECORDS (5)
records, at similarity 0.85: 1 of 17 groceries flagged ("Diet Coke caffeine free": caffeine is
an OTC drug) and 20 of 21 misspellings caught (missed: "Melatonin", a supplement that isn't in
the OTC catalog).

The text is OCR output: it can be wrong, and is spoken as "Printed text", never as a product
name. Only confident observations (>= MIN_CONFIDENCE) of at least 2 characters are kept, in
the order OCR gave them, and at most MAX_WORDS words are spoken.
"""
import difflib
import re

MIN_CONFIDENCE = 0.4
INGREDIENT_SIMILARITY = 0.85
MIN_RECORDS = 5
OCR_DIGITS = str.maketrans("015", "ols")      # digits OCR reads for letters, for the ingredient check only
MIN_INGREDIENT_WORD = 6
MAX_WORDS = 14
AMOUNT = re.compile(r"\d[\dOo]*(?:[.,][\dOo]+)?\s*(?:mg|mcg|µg|ug|g|ml|l|iu|%|units?)(?![a-z])", re.I)
MEDICINE_WORDS = re.compile(
    r"\b(?:tablets?|caplets?|capsules?|softgels?|gelcaps?|lozenges?|drug\s+facts|active\s+ingredients?|"
    r"ndc|dosage|dose|directions|warnings?|pain\s+reliever|fever\s+reducer|antihistamine|"
    r"antacid|nsaid|usp|ointment|syrup|suspension|chewable|rx)\b", re.I)


def printed_text(ocr_results, min_confidence=MIN_CONFIDENCE, max_words=MAX_WORDS):
    """The confident OCR text as one string (at most max_words words), or None."""
    texts = [" ".join(str(r.get("text", "")).split()) for r in ocr_results or []
             if float(r.get("confidence", 0)) >= min_confidence]
    words = " ".join(t for t in texts if len(t) >= 2).split()
    return " ".join(words[:max_words]) or None


def ingredient_words(records, min_records=MIN_RECORDS):
    """Lower-case words of 6+ letters in active-ingredient names, from non-homeopathic records
    ("[hp_" strengths), that appear on at least min_records records."""
    from collections import Counter
    counts = Counter()
    for record in records:
        ingredients = record.get("active_ingredients") or []
        if any("[hp_" in str(i.get("strength") or "") for i in ingredients):
            continue
        counts.update({w for i in ingredients for w in re.findall(r"[a-z]+", str(i.get("name", "")).lower())
                       if len(w) >= MIN_INGREDIENT_WORD})
    return frozenset(w for w, n in counts.items() if n >= min_records)


def looks_like_medicine(text, ingredients=frozenset()):
    if not text:
        return False
    if AMOUNT.search(text) or MEDICINE_WORDS.search(text):
        return True
    if ingredients:
        letters = text.lower().translate(OCR_DIGITS)          # IBUPR0FEN -> ibuprofen
        for word in re.findall(r"[a-z]+", letters):
            if len(word) >= MIN_INGREDIENT_WORD and (
                    word in ingredients
                    or difflib.get_close_matches(word, ingredients, n=1, cutoff=INGREDIENT_SIMILARITY)):
                return True
    return False
