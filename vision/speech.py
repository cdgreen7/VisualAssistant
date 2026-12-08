"""What the assistant says aloud after 'i' and 'b', and whether it can speak at all.

Safety rule: a product is named aloud only when the evidence meets the existing bar:
  - identification ('i'): ProductMatcher status VERIFIED (after the strength guard)
  - barcode ('b'):        lookup status RESOLVED (UPC on the FDA label and carrying
                          one of its package NDCs)
  - label + barcode:      reconcile() CONFIRMED (Phase 7). When label and barcode
                          DISAGREE nothing is named, even if one alone qualified.
Everything else (UNCERTAIN, CANDIDATE, AMBIGUOUS, CONFLICT, ...) is spoken as "not
confirmed" without any product name: a low-vision user can't see the printed
candidate list, and a spoken guess about a medicine is easy to mistake for an answer.

Phrases are short and end with the LEFT / CENTER / RIGHT position when known, e.g.
"Ibuprofen 200 milligrams, center". Units are spelled out so every TTS engine reads
them the same way. The printed output in main.py is unchanged and stays the detailed view.

Speech uses the existing threaded Speaker (vision/audio/speaker.py: macOS `say`,
otherwise pyttsx3). speech_available() checks the engine before the Speaker starts,
because an engine failure inside the Speaker's thread would otherwise be silent.
VA_SPEECH=0 turns speech off.
"""
import os
import platform
import re
import shutil
import time

from vision.products.barcode_lookup import LookupStatus, conflicting
from vision.products.matcher import Status
from vision.products.reconcile import Outcome

READY = "Visual assistant ready."
NO_BOTTLE = "Nothing to read in view."     # was "No bottle detected." before any object could be read
NO_BARCODE = "No barcode found. Move closer or turn the package."
UNAVAILABLE = "Product lookup unavailable."
READING = "Reading."
NO_TEXT = "No text read"         # "i" read nothing printed on the object
DISCARDED = "Reading discarded. Hold it still and try again."
IDENTIFY_FAILED = "Identification failed."
SCAN_FAILED = "Barcode scan failed."

UNITS = {"mcg": "microgram", "ug": "microgram", "mg": "milligram", "g": "gram",
         "ml": "milliliter", "l": "liter", "%": "percent", "iu": "international unit"}
SALTS = {"hcl": "hydrochloride", "hbr": "hydrobromide"}
OFF_VALUES = ("0", "false", "no", "off")


def speech_enabled(env=None):
    return (env if env is not None else os.environ).get("VA_SPEECH", "1").strip().lower() not in OFF_VALUES


def speech_available():
    """(True, None) if a TTS engine can be used here, else (False, reason)."""
    if platform.system() == "Darwin":
        return (True, None) if shutil.which("say") else (False, "macOS `say` command not found")
    try:
        import pyttsx3  # noqa: F401  (the Speaker's non-macOS engine)
    except Exception as error:
        return False, f"pyttsx3 is not available ({error.__class__.__name__}); install it with `pip install pyttsx3`"
    return True, None


def timed_speaker_class():
    """A Speaker subclass whose say(text, tag) reports when each phrase was actually spoken.

    vision/audio/speaker.py is not modified: the subclass queues (text, tag) pairs and
    wraps the engine the base class builds. on_spoken(tag, text, start, end) runs on the
    speaker's thread with time.perf_counter() values; a phrase dropped from a full queue
    (Speaker keeps at most 2 waiting) is never reported."""
    from vision.audio.speaker import Speaker

    class TimedSpeaker(Speaker):
        def __init__(self, on_spoken=None, **kwargs):
            self.on_spoken = on_spoken      # before Speaker.__init__ starts the thread
            super().__init__(**kwargs)

        def say(self, text, tag=None):
            super().say((text, tag))

        def _make_engine(self):
            speak = super()._make_engine()

            def timed(item):
                text, tag = item
                start = time.perf_counter()
                speak(text)
                if self.on_spoken is not None:
                    try:
                        self.on_spoken(tag, text, start, time.perf_counter())
                    except Exception:
                        pass   # recording must never stop speech
            return timed

    return TimedSpeaker


def make_speaker(env=None, on_spoken=None):
    """(TimedSpeaker, None), or (None, reason) if speech is off or no engine is available."""
    if not speech_enabled(env):
        return None, "speech off (VA_SPEECH=0)"
    ok, reason = speech_available()
    if not ok:
        return None, reason
    return timed_speaker_class()(on_spoken=on_spoken), None


def shutdown(speaker):
    """Let the last phrase finish, then stop the Speaker's thread (no-op for None)."""
    if speaker is not None and speaker._thread.is_alive():
        speaker.stop()


def _spoken_amount(part):
    """'200 mg' -> '200 milligrams', 'mL' -> 'milliliter', '1 g' -> '1 gram'."""
    match = re.fullmatch(r"\s*([\d.,]+)?\s*([a-zA-Z%]+)?\s*", part)
    if not match or not any(match.groups()):
        return part.strip().lower()
    number, unit = match.groups()
    word = UNITS.get((unit or "").lower(), (unit or "").lower())
    if word and number not in (None, "1") and word != "percent":
        word += "s"
    return " ".join(x for x in (number, word) if x)


def spoken_strength(strength):
    """'200 mg/1' -> '200 milligrams'; '160 mg/5mL' -> '160 milligrams per 5 milliliters'."""
    text = re.sub(r"\s*/\s*1(?![\d.])", "", str(strength or "").strip())   # FDA's "per 1 unit"
    if not text:
        return ""
    first, *rest = text.split("/")
    return " per ".join([_spoken_amount(first)] + [_spoken_amount(p) for p in rest])


def spoken_name(name):
    return " ".join(SALTS.get(w.lower(), w.lower()) for w in str(name or "").split())


def spoken_ingredients(ingredients):
    text = " and ".join(f"{spoken_name(n)} {spoken_strength(s)}".strip() for n, s in ingredients)
    return text[:1].upper() + text[1:]


def with_position(text, position):
    return f"{text}, {position.lower()}." if position else f"{text}."


def identification_phrase(identified, position=None):
    """Phrase for an 'i' result: (detection, ocr_results, match_result), or None."""
    if identified is None:
        return NO_BOTTLE
    result = identified[2]
    if result.status == Status.VERIFIED and result.candidates:
        return with_position(spoken_ingredients(result.candidates[0].ingredients), position)
    if result.status == Status.UNCERTAIN:
        return with_position("Product not confirmed. Show the barcode, or turn the label toward the camera", position)
    if not any(str(r.get("text", "") if isinstance(r, dict) else r).strip() for r in identified[1] or ()):
        return with_position(NO_TEXT, position)       # nothing printed was read (a phone, a plain side)
    return with_position("No medicine label read", position)


def discarded_phrase(outcome):
    """Phrase for a background reading that was not delivered (VA_ASYNC_OCR=on), or None.

    SUPERSEDED means the user pressed 'i' again and a newer reading is running, so
    nothing is said; that reading speaks for itself."""
    if outcome == "SUPERSEDED":
        return None
    if outcome == "FAILED":
        return IDENTIFY_FAILED
    return DISCARDED


def record_phrase(record):
    brand = str(record.get("brand_name") or "").strip()
    ingredients = spoken_ingredients((i["name"], i["strength"]) for i in record["active_ingredients"])
    return f"{brand.title()}, {ingredients[:1].lower() + ingredients[1:]}" if brand else ingredients


def food_phrase(food):
    """'Honey Nut Cheerios, by General Mills' (brand left out when the name already has it)."""
    name = food["name"]
    brand = (food.get("brands") or "").split(",")[0].strip()
    return f"{name}, by {brand}" if brand and brand.lower() not in name.lower() else name


def barcode_phrase(lookups, position=None, foods=None):
    """Phrase for a 'b' result: the BarcodeLookup list from scan_detection, and Open Food
    Facts products for barcodes the FDA data doesn't know ({index: product}, see
    barcode_scan.food_matches). An FDA record always wins over the food database."""
    decoded = [l for l in lookups if l.observation.get("decoded")]
    if not decoded:
        return NO_BARCODE
    if conflicting(lookups):
        return "Barcodes disagree. Product not confirmed."
    resolved = [l for l in decoded if l.status == LookupStatus.RESOLVED]
    if resolved:
        return with_position("Barcode: " + record_phrase(resolved[0].record), position)
    known_to_fda = [l for l in decoded if l.status != LookupStatus.UNRESOLVED]
    food_names = {food_phrase(f) for f in (foods or {}).values()}
    if not known_to_fda and len(food_names) == 1:
        from vision.products.food_catalog import database_name
        product = next(iter((foods or {}).values()))
        return with_position(f"{database_name(product)}: " + food_names.pop(), position)
    if len(decoded) == 1 and decoded[0].status == LookupStatus.UNRESOLVED:
        return with_position("Barcode not in the medicine or product lists" if foods is not None
                             else "Barcode not in the medicine list", position)
    if any(l.status == LookupStatus.CANDIDATE for l in decoded):   # one record: the label can confirm it
        return with_position("Barcode found, product not confirmed. Show the front label", position)
    return with_position("Barcode found, product not confirmed", position)


LABEL_NOT_CLEAR = "Barcode remembered, but the label is not clear yet. Turn the label toward the camera"
LABEL_REMEMBERED = "Barcode found. The label read earlier is not clear enough. Show the front label again"


def waiting_phrase(key, position=None):
    """Phrase when label and barcode of one bottle are both known but couldn't be combined
    (INSUFFICIENT): what to show next, instead of asking again for what was already read."""
    return with_position(LABEL_NOT_CLEAR if key == "i" else LABEL_REMEMBERED, position)


def combined_phrase(reconciliation, position=None):
    """Phrase for a label + barcode result (vision/products/reconcile.py), or None when the
    two could not be combined (INSUFFICIENT): the single result's own phrase is used then."""
    if reconciliation is None or reconciliation.outcome == Outcome.INSUFFICIENT:
        return None
    if reconciliation.outcome == Outcome.DISAGREE:
        return "Label and barcode disagree. Product not confirmed."
    return with_position("Label and barcode match: " + record_phrase(reconciliation.record), position)


# Phrases that name a product, for automatic announcements (vision/auto_announce.py).
# Everything this module says either starts with one of these, or is an ingredient phrase
# from identification_phrase for a VERIFIED label (which starts with an ingredient name).
NOT_NAMING_PREFIXES = (
    "Product not confirmed", "No medicine label read", NO_TEXT, "Nothing to read in view", "No barcode found",
    "Barcode found", "Barcode not in", "Barcodes disagree", "Label and barcode disagree",
    "Barcode remembered", "Reading", "Identification failed", "Barcode scan failed",
    "Product lookup unavailable", "Visual assistant ready",
    "Move it closer", "Too dark", "No print visible",          # frame-quality hints (Phase 5)
    "Nothing detected",
)
# Never spoken when the assistant acted on its own: they report its own activity or nothing found.
NEVER_AUTO_PREFIXES = (READING, NO_BOTTLE, NO_BARCODE, DISCARDED, IDENTIFY_FAILED, SCAN_FAILED, UNAVAILABLE,
                       "Nothing detected")


def names_product(text):
    """True if a phrase this module produced names a product (and isn't a hint or a status)."""
    return bool(text) and not text.startswith(NOT_NAMING_PREFIXES)


def quality_phrase(quality, position=None, after_read=True):
    """Frame-quality hint (vision/frame_quality.py): after a reading that named nothing,
    "Product not confirmed. Too dark. Turn on a light, right."; before reading (auto mode),
    "Too dark. Turn on a light, right." None if the crop had no problem."""
    if quality is None or not quality.problems:
        return None
    return with_position(("Product not confirmed. " if after_read else "") + quality.hint, position)


NOTHING_DETECTED = "Nothing detected."


def text_phrase(text):
    """Printed text of a label that is not a medicine (vision/text_reading.py)."""
    return f"Printed text: {text.rstrip('.')}."

