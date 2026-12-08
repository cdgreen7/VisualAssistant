import atexit
import os
import sys
import cv2
import time
from vision.camera import CameraError, camera_index, open_camera, read_frame
from vision.detector import ObjectDetector
from vision.spatial import get_horizontal_position
from vision.barcode_scan import SOURCE_CROP, describe_source, food_matches, format_scan, scan_detection
from vision.products.food_catalog import FoodCatalog
from vision.identification import (crop_box, identify_detection, format_identification, match_ocr,
                                   select_best_detection, with_center_region)
from vision.ocr import TextRecognizer
from vision.products.catalog import ProductCatalog
from vision.products.matcher import ProductMatcher
from vision.target_selection import BASELINE, describe, make_selector, select_target
from vision.best_frame import APPEARANCE_RESET, CropHistory, appearance_distance, hs_histogram
from vision.ocr_worker import OcrWorker, Submit, Target
from vision.profiler import LoopProfiler, env_choice, env_on
from vision.products.verification_guard import DEFAULT_GUARD_MODE, GUARD_MODES
from vision import speech
from vision.evidence_memory import EvidenceMemory
from vision.tracker import Tracker, colour_histogram
from vision.auto_announce import AutoAnnouncer
from vision.frame_quality import assess
from vision.object_announce import ObjectAnnouncer, describe_all, spoken_class
from vision.text_reading import ingredient_words, looks_like_medicine, printed_text
from vision.products.reconcile import format_reconciliation, reconcile
from vision.products.aggregate import aggregate, format_aggregate
from vision.session_recorder import (NULL_PRESS, SessionRecorder, summarize_combined, summarize_detection,
                                     summarize_label, summarize_lookups)

FDA_CACHE = "vision/products/data/otc_ndc_2026-10-30.json"

# Which bottle "i" reads. Default: the highest-confidence bottle, as before. Experimental, opt-in:
# VA_TARGET_SELECTION=weighted (or center, area, confidence_validated) python main.py  (docs/phase-03-target-selection)
TARGET_SELECTION = os.environ.get("VA_TARGET_SELECTION", BASELINE)
selector = None if TARGET_SELECTION == BASELINE else make_selector(TARGET_SELECTION)

# Experimental options, all off by default (an invalid value stops here, before the camera opens):
#   VA_ASYNC_OCR=on   "i" reads the label on a background thread; the video keeps running
#   VA_BEST_FRAME=on  "i" reads the sharpest of the target's last 8 clean crops (vision/best_frame.py)
#   VA_OCR_WARMUP=on  one OCR read at start-up so the first press is not slower
#   VA_PROFILE=on     per-frame and per-press timings to CSV (vision/profiler.py, VA_PROFILE_DIR)
# Ingredient-strength guard (vision/products/verification_guard.py), on by default:
#   VA_STRENGTH_GUARD=contradiction (default) | strict | off
ASYNC_OCR, BEST_FRAME, OCR_WARMUP, PROFILE = (
    env_on(name) for name in ("VA_ASYNC_OCR", "VA_BEST_FRAME", "VA_OCR_WARMUP", "VA_PROFILE"))
env_choice("VA_STRENGTH_GUARD", choices=GUARD_MODES, default=DEFAULT_GUARD_MODE)
# Phase 4 object tracking (vision/tracker.py), on by default: every detection gets a track_id,
# which best_frame, the background reader and the label/barcode memory use to tell bottles
# apart. VA_TRACKING=off restores the box-and-colour checks alone.
tracker = Tracker() if env_on("VA_TRACKING", environ={"VA_TRACKING": os.environ.get("VA_TRACKING", "on")}) else None
# Phase 6 (vision/products/aggregate.py), on by default: 'i' pools the label readings of the same
# tracked bottle (needs tracking). VA_MULTI_FRAME=off reads each press on its own.
MULTI_FRAME = env_on("VA_MULTI_FRAME", environ={"VA_MULTI_FRAME": os.environ.get("VA_MULTI_FRAME", "on")})
# Automatic announcements (vision/auto_announce.py), off by default: VA_AUTO=on reads the bottle
# held up steadily without a key press and speaks once per bottle. Needs tracking.
AUTO = env_on("VA_AUTO")
# Phase 5 frame quality (vision/frame_quality.py), on by default: too small / too dark / no print
# visible. Never blocks 'i'; gives a specific hint, and auto mode doesn't read such a crop.
QUALITY = env_on("VA_QUALITY", environ={"VA_QUALITY": os.environ.get("VA_QUALITY", "on")})
# Which objects can be read (vision/identification.py TARGET_CLASSES): bottles, cups, books, phones,
# remotes and similar. When none is detected, the centre of the frame is read instead
# (VA_CENTER_FALLBACK=off turns that off). Keys only: automatic mode ignores the centre.
CENTER_FALLBACK = env_on("VA_CENTER_FALLBACK",
                         environ={"VA_CENTER_FALLBACK": os.environ.get("VA_CENTER_FALLBACK", "on")})
auto = AutoAnnouncer(speech.names_product, speech.NEVER_AUTO_PREFIXES) if AUTO and tracker is not None else None
# With VA_AUTO=on, objects in view are also announced once ("Cup, left.", vision/object_announce.py);
# VA_AUTO_OBJECTS=off keeps only the product reading. The 'o' key lists everything in view.
AUTO_OBJECTS = env_on("VA_AUTO_OBJECTS", environ={"VA_AUTO_OBJECTS": os.environ.get("VA_AUTO_OBJECTS", "on")})
objects = ObjectAnnouncer() if auto is not None and AUTO_OBJECTS else None
# A label that isn't a medicine: read its printed text aloud (vision/text_reading.py), unless the
# text looks like a medicine label. VA_READ_TEXT=off turns it off.
READ_TEXT = env_on("VA_READ_TEXT", environ={"VA_READ_TEXT": os.environ.get("VA_READ_TEXT", "on")})
medicine_words = frozenset()    # ingredient words of the FDA catalog, filled once it is loaded
auto_track = None       # while handling an automatic read: its track id (say() then filters phrases)
request_auto = {}       # background request id -> track id of an automatic read
crop_history = CropHistory() if BEST_FRAME else None
# Session recording for evaluation (vision/session_recorder.py), off by default:
#   VA_RECORD=on  VA_RECORD_DIR=...  VA_RECORD_TAGS="product_ndc=63981-604 upc=096619355402 angle=0 ..."
recorder = SessionRecorder.from_env()
active = NULL_PRESS     # the key press being handled; everything recorded or spoken belongs to it
request_presses = {}    # background request id -> its press (VA_ASYNC_OCR=on)

# Camera number: VA_CAMERA_INDEX (default 0). See README, "Camera selection and permissions".
try:
    camera = open_camera()
except CameraError as error:
    sys.exit(f"Camera error: {error}")
atexit.register(camera.release)  # also released on errors and Ctrl+C
print(f"Using camera {camera_index()}.")
detector = ObjectDetector()

# Spoken results for 'i' and 'b' (VA_SPEECH=0 turns them off). See vision/speech.py.
speaker, speech_off_reason = speech.make_speaker(on_spoken=recorder.speech if recorder else None)
print("Speech on." if speaker else f"Speech off: {speech_off_reason}.")
if recorder:
    print(f"Recording this session to {recorder.dir}")


def say(text):
    if not text:
        return
    if auto_track is not None and not auto.allow_speech(auto_track, text):
        print(f"(auto: not spoken: {text})")
        return
    active.spoken(text)
    if speaker is not None:
        speaker.say(text, tag=active.id)


# Expensive objects are created once; OCR only runs when "i" is pressed
recognizer = matcher = catalog = None
if os.path.exists(FDA_CACHE):
    print("Loading OCR model and FDA catalog...")
    recognizer = TextRecognizer()
    catalog = ProductCatalog.from_file(FDA_CACHE)
    matcher = ProductMatcher(catalog)
    print("Ready. Press 'i' to identify the item in view, 'b' to scan a barcode, 'o' to list what's in view, "
          "'q' to quit.")
    if auto is not None:
        print("Automatic announcements on: hold an item still in front of the camera.")
        if not ASYNC_OCR:
            print("Tip: with VA_ASYNC_OCR=on the video keeps running while a label is read.")
    elif AUTO:
        print("VA_AUTO=on needs tracking (VA_TRACKING=on); automatic announcements are off.")
    say(speech.READY)
else:
    print(f"FDA cache not found ({FDA_CACHE}); identification and barcode lookup disabled. "
          "Build it with: python -m vision.products.build_cache")
    say(speech.UNAVAILABLE)

# Food and grocery barcodes the FDA data doesn't know: offline Open Food Facts lookup, if built
# (python -m vision.products.build_food_cache). See vision/products/food_catalog.py.
# Also cosmetics (Open Beauty Facts) and other products (Open Products Facts) when built (--source).
food_catalog = FoodCatalog.find_all() if catalog is not None else None
if catalog is not None and READ_TEXT:
    medicine_words = ingredient_words(catalog.records)
if food_catalog is not None:
    print(f"Product databases: {len(food_catalog):,} products ({food_catalog.path}).")

profiler = worker = None
# Phase 7: the last label reading and barcode scan of the selected bottle, combined
# when both are of the same package (vision/evidence_memory.py, vision/products/reconcile.py)
evidence = EvidenceMemory()
press_times = {}       # request id ("sync" without the worker) -> perf_counter() at the key press
submitted_looks = {}   # request id -> colour histogram of the crop that was read (VA_ASYNC_OCR only)
submitted_quality = {}  # request id -> frame quality of that crop (Phase 5)
if PROFILE:
    profiler = LoopProfiler(os.environ.get("VA_PROFILE_DIR"), label=f"async-{'on' if ASYNC_OCR else 'off'}")


def warm_up_ocr():
    """One read of a small synthetic label, so the first real read doesn't pay start-up costs."""
    import numpy as np
    image = np.full((120, 420, 3), 255, np.uint8)
    cv2.putText(image, "IBUPROFEN 200 mg", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    recognizer.read(image)


def read_label(job):
    """Worker-thread job (VA_ASYNC_OCR=on): OCR + match on a clean crop."""
    detection, crop = job
    ocr_results = recognizer.read(crop)
    return detection, ocr_results, match_ocr(ocr_results, matcher)   # matcher + strength guard


if matcher is not None and ASYNC_OCR:
    worker = OcrWorker(read_label, warm_up=warm_up_ocr if OCR_WARMUP else None)
elif matcher is not None and OCR_WARMUP:
    warm_up_start = time.perf_counter()
    warm_up_ocr()
    print(f"OCR warm-up: {time.perf_counter() - warm_up_start:.2f} s")
    if profiler:
        profiler.event("warm_up", value_s=time.perf_counter() - warm_up_start)


def choose_target(frame, detections):
    """The detection "i" would read now (the same rule as identify_detection)."""
    if selector is None:
        return select_best_detection(detections)
    return selector(detections, (frame.shape[1], frame.shape[0]))


def target_crop(frame, detection):
    """Clean crop to read: the sharpest recent crop of this target (VA_BEST_FRAME=on), else this frame's."""
    if crop_history is not None:
        best = crop_history.best()
        if best is not None:
            return best
    return crop_box(frame, detection["box"])


def look_of(frame, detection):
    """Colour histogram of the detection's clean crop, or None."""
    crop = crop_box(frame, detection["box"]) if detection is not None else None
    return hs_histogram(crop) if crop is not None else None


def scan_target_barcode(frame, detections):
    """On 'i': silently decode a barcode in the selected bottle's crop and remember it."""
    if catalog is None:
        return
    try:
        scan = scan_detection(frame, detections, catalog, selector=selector, fallback=False)
        if scan.source == SOURCE_CROP:
            evidence.remember_barcode(scan.lookups, look_of(frame, scan.detection), scan.detection.get("track_id"))
            x1, y1, x2, y2 = scan.crop_box
            active.crop("barcode", frame[y1:y2, x1:x2])
        active.set(barcode=summarize_lookups(scan.lookups), barcode_source=scan.source)
    except Exception as error:  # the label reading goes ahead without it
        print(f"Barcode check failed: {error}")


def crop_quality(crop):
    """Phase 5 check of the crop that is read (None with VA_QUALITY=off); recorded."""
    if not QUALITY:
        return None
    quality = assess(crop)
    active.set(quality={"problems": quality.problems, **quality.metrics})
    return quality


def readable_text(ocr_results):
    """Printed text to read aloud for a non-medicine label, or None (VA_READ_TEXT=off, no confident
    text, or text that looks like a medicine label: an unconfirmed medicine is never read out)."""
    if not READ_TEXT:
        return None
    text = printed_text(ocr_results)
    return text if text and not looks_like_medicine(text, medicine_words) else None


def describe_view(detections, frame):
    """'o': say every object in view, left to right (people included)."""
    text = describe_all(detections, lambda d: get_horizontal_position(d["box"], frame.shape[1]))
    print(f"In view: {text}" if text else "Nothing detected.")
    say(text or speech.NOTHING_DETECTED)


def announce_object(frame, detections, now):
    """VA_AUTO=on: name one object that has newly, steadily and confidently come into view."""
    if speaker is not None and getattr(speaker, "is_busy", lambda: False)():
        return                                         # never push a product result out of the queue
    detection = objects.update(detections, (frame.shape[1], frame.shape[0]), now)
    if detection is not None:
        position = get_horizontal_position(detection["box"], frame.shape[1])
        phrase = f"{spoken_class(detection['class_name'])}, {position.lower()}."
        print(f"Object: {phrase} ({detection['confidence']:.2f}, track {detection.get('track_id')})")
        say(phrase)


def announce_label(identified, look, position, quality=None):
    """Print and speak an 'i' result, combined with a recent barcode of the same bottle."""
    detection, ocr_results, result = identified
    track_id = detection.get("track_id")
    print(format_identification(*identified, position=position))
    active.mark("result")
    pooled = None
    if MULTI_FRAME and matcher is not None:          # Phase 6: this bottle's recent readings together
        evidence.remember_reading(ocr_results, result, look, track_id)
        readings = evidence.readings_for(look, track_id)
        if len(readings) > 1:
            pooled = aggregate(readings, matcher)
            print(format_aggregate(pooled))
            ocr_results, result = pooled.ocr_results, pooled.result
    evidence.remember_label(ocr_results, result, look, track_id)
    lookups = evidence.barcode_for(look, track_id)
    combined = reconcile(result, ocr_results, lookups) if lookups else None
    if combined is not None:
        print(format_reconciliation(combined))
    active.set(target=summarize_detection(detection, position), label=summarize_label(*identified[1:]),
               pooled=dict(summarize_label(ocr_results, result), readings=pooled.readings) if pooled else None,
               combined=summarize_combined(combined), combined_with_barcode=summarize_lookups(lookups or []))
    if combined is not None and combined.outcome.value == "INSUFFICIENT" and result.status.value != "VERIFIED":
        say(speech.waiting_phrase("i", position))      # the barcode is known: ask for the label, not the barcode
    elif combined is None and result.status.value == "NO_MATCH" and readable_text(ocr_results):
        text = readable_text(ocr_results)              # not a medicine: say what is printed
        active.set(text_read=text)
        say(speech.text_phrase(text))
    elif combined is None and result.status.value != "VERIFIED" and quality is not None and not quality.ok:
        say(speech.quality_phrase(quality, position))   # nothing named, and the crop says why
    else:
        say(speech.combined_phrase(combined, position)
            or speech.identification_phrase((detection, ocr_results, result), position))


def run_identification(frame, detections):
    """Print the selected bottle's details, OCR text and match result (on 'i')."""
    if matcher is None:
        print("Identification unavailable: FDA cache not loaded.")
        say(speech.UNAVAILABLE)
        return
    scan_target_barcode(frame, detections)
    look = quality = None
    try:
        if selector is not None:
            print(describe(select_target(detections, (frame.shape[1], frame.shape[0]), TARGET_SELECTION)))
        if crop_history is None:
            identified = identify_detection(frame, detections, recognizer, matcher, selector=selector)
            look = look_of(frame, identified[0]) if identified is not None else None
            if identified is not None:
                active.crop("label", crop_box(frame, identified[0]["box"]))
                quality = crop_quality(crop_box(frame, identified[0]["box"]))
        else:
            chosen = choose_target(frame, detections)
            crop = target_crop(frame, chosen) if chosen is not None else None
            if crop is None:
                identified = None
            else:
                active.crop("label", crop)
                quality = crop_quality(crop)
                ocr_results = recognizer.read(crop)
                identified = (chosen, ocr_results, match_ocr(ocr_results, matcher))
                look = hs_histogram(crop)
    except Exception as error:  # keep the camera loop running
        print(f"Identification failed: {error}")
        active.set(error=str(error))
        say(speech.IDENTIFY_FAILED)
        return
    if identified is None:
        print("Nothing to read in view.")
        active.set(target=None)
        say(speech.NO_BOTTLE)
    else:
        announce_label(identified, look, get_horizontal_position(identified[0]["box"], frame.shape[1]), quality)
    if profiler and "sync" in press_times:
        profiler.event("press_to_result", "sync", time.perf_counter() - press_times["sync"])


def request_identification(frame, detections, pressed):
    """VA_ASYNC_OCR=on 'i': choose the bottle and crop the clean frame now; the worker reads it."""
    if matcher is None:
        print("Identification unavailable: FDA cache not loaded.")
        say(speech.UNAVAILABLE)
        return
    if selector is not None:
        print(describe(select_target(detections, (frame.shape[1], frame.shape[0]), TARGET_SELECTION)))
    detection = choose_target(frame, detections)
    crop = target_crop(frame, detection) if detection is not None else None
    if crop is None:
        print("Nothing to read in view.")
        active.set(target=None)
        say(speech.NO_BOTTLE)
        return
    if not worker.alive:   # the OCR thread has stopped: read in the foreground, as without VA_ASYNC_OCR
        print("Background reader stopped; reading in the foreground.")
        press_times["sync"] = pressed
        run_identification(frame, detections)
        return
    scan_target_barcode(frame, detections)
    status, token = worker.submit(Target.from_detection(detection, frame_id), (detection, crop.copy()), frame_time)
    if status == Submit.DUPLICATE:
        print(f"Still reading this bottle (request {token.request_id}).")
        active.set(duplicate_of_request=token.request_id)
        return
    active.crop("label", crop)
    submitted_quality[token.request_id] = crop_quality(crop)
    active.set(request=token.request_id, mode="background")
    active.mark("submitted")
    request_presses[token.request_id] = active
    press_times[token.request_id] = pressed
    submitted_looks[token.request_id] = hs_histogram(crop)
    print(f"Reading the bottle at {detection['box']} (request {token.request_id})...")
    say(speech.READING)
    if profiler:
        profiler.event("submit", token.request_id, time.perf_counter() - pressed, status.value)


def looks_different(request, frame, current):
    """True if the target in view now differs in colour from the crop that was read.
    Box overlap does not prove the same physical bottle (a bottle swapped in place keeps
    it); this check can only discard a result, never accept one."""
    submitted = submitted_looks.get(request)
    if submitted is None or current is None:
        return False
    crop = crop_box(frame, current["box"])
    return crop is not None and appearance_distance(submitted, hs_histogram(crop)) > APPEARANCE_RESET


def collect_identifications(frame, detections):
    """Each frame (VA_ASYNC_OCR=on): tell the worker which bottle is selected now; report
    finished readings. An error here is printed, never raised, so the camera loop keeps running."""
    try:
        _collect_identifications(frame, detections)
    except Exception as error:
        print(f"Reading results failed: {error}")


def _collect_identifications(frame, detections):
    global active
    current = choose_target(frame, detections)
    if current is not None:
        worker.observe(Target.from_detection(current, frame_id))
    global auto_track
    for delivery in worker.poll():
        request = delivery.token.request_id
        auto_track = request_auto.pop(request, None)
        active = request_presses.pop(request, NULL_PRESS)
        active.set(delivery=delivery.outcome.value)
        if profiler:
            profiler.event("ocr_queue_wait", request, delivery.queue_wait_s)
            profiler.event("ocr_run", request, delivery.run_s)
            if request in press_times:
                profiler.event("press_to_result", request, time.perf_counter() - press_times[request],
                               delivery.outcome.value)
        if delivery.delivered and looks_different(request, frame, current):
            print(f"Discarded reading (request {request}): the bottle in view looks different from the one read.")
            say(speech.DISCARDED)
        elif delivery.delivered:
            identified = delivery.result
            announce_label(identified, submitted_looks.get(request),
                           get_horizontal_position(identified[0]["box"], frame.shape[1]),
                           submitted_quality.get(request))
        else:
            reason = f": {delivery.error}" if delivery.error else ""
            print(f"Discarded reading (request {request}): {delivery.outcome.value}{reason}")
            say(speech.discarded_phrase(delivery.outcome.value))
        press_times.pop(request, None)
        submitted_looks.pop(request, None)
        submitted_quality.pop(request, None)
        active.finish(delivery.outcome.value)
        active = NULL_PRESS
        auto_track = None


def run_barcode_scan(frame, detections, result=None):
    """Print the selected product's barcodes and their FDA lookup (on 'b').

    Reads the same target as 'i' (crop with margin, enlarged if small); falls back to
    the whole frame when no target is detected or the crop has no barcode."""
    if catalog is None:
        print("Barcode lookup unavailable: FDA cache not loaded.")
        say(speech.UNAVAILABLE)
        return
    try:
        if result is None:
            result = scan_detection(frame, detections, catalog, selector=selector)
        position = get_horizontal_position(result.detection["box"], frame.shape[1]) if result.detection else None
        foods = food_matches(result.lookups, food_catalog)
        print(format_scan(result.lookups, describe_source(result, position), foods))
        active.mark("result")
        if result.crop_box is not None and result.source == SOURCE_CROP:
            x1, y1, x2, y2 = result.crop_box
            active.crop("barcode", frame[y1:y2, x1:x2])
        else:
            active.crop("frame", frame)
        active.set(target=summarize_detection(result.detection, position),
                   barcode=summarize_lookups(result.lookups, foods), barcode_source=result.source)
        combined = None
        if result.source == SOURCE_CROP:   # only a barcode on the selected bottle is combined with its label
            look = look_of(frame, result.detection)
            track_id = result.detection.get("track_id")
            evidence.remember_barcode(result.lookups, look, track_id)
            label = evidence.label_for(look, track_id)
            if label is not None:
                combined = reconcile(label[1], label[0], result.lookups)
                print(format_reconciliation(combined))
                active.set(combined=summarize_combined(combined), combined_with_label=summarize_label(*label))
        else:
            position = None
        if (combined is not None and combined.outcome.value == "INSUFFICIENT"
                and not any(l.status.value == "RESOLVED" for l in result.lookups)):
            say(speech.waiting_phrase("b", position))  # the label is known: ask to show it again
        else:
            say(speech.combined_phrase(combined, position)
                or speech.barcode_phrase(result.lookups, position, foods if food_catalog is not None else None))
    except Exception as error:  # keep the camera loop running
        print(f"Barcode scan failed: {error}")
        active.set(error=str(error))
        say(speech.SCAN_FAILED)


def run_auto(frame, detections, now):
    """VA_AUTO=on, every frame without a key press: read the steady bottle by itself.
    Phrases go through auto.allow_speech (once per bottle; never 'Reading.' and the like)."""
    global active, auto_track
    if matcher is None:
        return
    target = choose_target(frame, detections)
    if target is not None and target.get("synthetic"):   # never read the centre stand-in automatically
        target = None
    crop = crop_box(frame, target["box"]) if target is not None else None
    look = colour_histogram(crop) if crop is not None else None
    busy = worker is not None and worker.pending()
    decision = auto.update(target, (frame.shape[1], frame.shape[0]), look, now, busy)
    if decision.read_barcode:
        auto.barcode_read(decision.track_id, now)
        scan = scan_detection(frame, detections, catalog, selector=selector, fallback=False)
        values = [l.observation["value"] for l in scan.lookups if l.observation.get("decoded")]
        if scan.source == SOURCE_CROP and auto.new_barcode(decision.track_id, values):
            active, auto_track = (recorder.begin("b") if recorder else NULL_PRESS), decision.track_id
            active.set(trigger="auto")
            try:
                run_barcode_scan(frame, detections, scan)
            finally:
                active.finish()
                active, auto_track = NULL_PRESS, None
    if decision.read_label and not auto.is_named(decision.track_id):   # the barcode may just have named it
        quality = assess(crop) if QUALITY else None
        if quality is not None and not quality.ok:      # Phase 5: don't spend a reading on it; say why, once
            auto_track = decision.track_id
            try:
                say(speech.quality_phrase(quality, get_horizontal_position(target["box"], frame.shape[1]),
                                          after_read=False))
            finally:
                auto_track = None
            return
        auto.label_read(decision.track_id, now, look)
        active, auto_track = (recorder.begin("i") if recorder else NULL_PRESS), decision.track_id
        active.set(trigger="auto")
        try:
            if worker is not None:
                before = set(request_presses)
                request_identification(frame, detections, time.perf_counter())
                for request in set(request_presses) - before:      # filter its result's speech too
                    request_auto[request] = decision.track_id
            else:
                run_identification(frame, detections)
        finally:
            if active.id not in {p.id for p in request_presses.values()}:
                active.finish()
            active, auto_track = NULL_PRESS, None


previous_time = time.time()
frame_id = 0

while True:
    loop_start = time.perf_counter()
    try:
        frame = read_frame(camera)  # retries briefly before giving up
    except CameraError as error:
        print(f"Camera error: {error}")
        break
    frame_id, frame_time, read_done = frame_id + 1, time.monotonic(), time.perf_counter()
    result = detector.detect(frame)
    detections = detector.get_detections(result)
    yolo_done = time.perf_counter()
    if CENTER_FALLBACK:            # nothing readable detected: the centre of the frame stands in for it
        detections = with_center_region(detections, frame.shape[1], frame.shape[0])
    if tracker is not None:        # add track ids (Phase 4)
        detections = tracker.update(detections, frame)
    frame_height, frame_width, channels = frame.shape
    if crop_history is not None:   # keep recent clean crops of the current target
        current = choose_target(frame, detections)
        crop_history.add(current, crop_box(frame, current["box"]) if current is not None else None)
    if evidence:                   # forget label/barcode evidence once the bottle changes or leaves
        target = choose_target(frame, detections)
        evidence.observe(look_of(frame, target), target.get("track_id") if target is not None else None)
        for kind, reason in evidence.forgotten:
            print(f"Forgot the earlier {kind} reading: {reason}.")
        evidence.forgotten.clear()
    
    # Draw on a copy so frame stays clean for OCR
    annotated_frame = result.plot() if detections else frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = (int(v) for v in detection["box"])
        if detection.get("synthetic"):   # YOLO doesn't draw it: show where the centre region is
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
            cv2.putText(annotated_frame, "nothing detected: reading the centre", (x1 + 5, y1 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        label = get_horizontal_position(detection["box"], frame_width)
        if detection.get("track_id") is not None:
            label = f"#{detection['track_id']} {label}"
        cv2.putText(
            annotated_frame,
            label,
            (x1 + 5, y2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    current_time = time.time()

    fps = 1/ max(current_time - previous_time, 1e-6) # prevent division by zero
    previous_time = current_time

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )
    if worker is not None:
        collect_identifications(frame, detections)
        if worker.pending():
            cv2.putText(annotated_frame, "Reading...", (50, 95), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Visual Assistant", annotated_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("i"):
        active = recorder.begin("i") if recorder else NULL_PRESS
        if worker is not None:
            request_identification(frame, detections, time.perf_counter())
        else:
            press_times["sync"] = time.perf_counter()
            if profiler:
                profiler.event("press", "sync")
            run_identification(frame, detections)
        if active.id not in {p.id for p in request_presses.values()}:   # a background reading finishes later
            active.finish()
        active = NULL_PRESS
    if key == ord("b"):
        active = recorder.begin("b") if recorder else NULL_PRESS
        run_barcode_scan(frame, detections)
        active.finish()
        active = NULL_PRESS
    if key == ord("o"):
        active = recorder.begin("o") if recorder else NULL_PRESS
        describe_view(detections, frame)
        active.finish()
        active = NULL_PRESS
    if auto is not None:
        if key in (ord("i"), ord("b"), ord("o")):
            auto.manual(frame_time)          # a key press pauses automatic reads briefly
        else:
            run_auto(frame, detections, frame_time)
            if objects is not None:
                announce_object(frame, detections, frame_time)
    if profiler:
        profiler.frame(loop_start, (read_done - loop_start) * 1000, (yolo_done - read_done) * 1000,
                       worker is not None and worker.pending(), key if key != 255 else -1)

camera.release()
cv2.destroyAllWindows()
if worker is not None:          # "q": stop the OCR thread cleanly (a running read is let finish)
    if worker.pending():
        print("Waiting for the current reading to finish...")
    worker.close(timeout=10)
if profiler is not None:
    print(profiler.summary())
    profiler.close()
speech.shutdown(speaker)  # let the last phrase finish
if food_catalog is not None:
    food_catalog.close()
if recorder:
    print(f"Session recorded in {recorder.close()}. Fill in labels.csv, then: "
          f"python -m research.session_report {recorder.dir}")
