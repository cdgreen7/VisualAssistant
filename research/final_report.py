"""Phase 8: the final evaluation report, every proposal metric from the data that exists.

    python -m research.final_report                     # look in research/results/ and write a report
    python -m research.final_report --init-task-sheet   # create the blindfolded-test sheet to fill in

Sources, all optional (found under research/results/ unless given):
  sessions     recorded main.py sessions (VA_RECORD=on, research/session_report.py)
  evaluation   the newest evaluation-*.json saved by `python -m vision.products.evaluate --save`
               (photos, review-gated: REVIEWED is primary, SINGLE_REVIEWED exploratory, UNREVIEWED
               descriptive only; tiers are never pooled, the best one available is reported)
  profiles     loop profiles from VA_PROFILE=on (*_frames.csv, *_events.csv)
  task sheet   task_test.csv: one row per blindfolded trial (--init-task-sheet writes its header)

Writes research/results/final-report-<time>.md (never overwritten; research/results/ is gitignored)
and prints it. Every proposal metric gets a row: a result with its sample size and evidence tier,
or "not measured" and why. Nothing is estimated or filled in. A wrong product name is the costly
error, so wrong-name counts are always shown next to correct ones.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import platform
import statistics

from research import session_report
from vision.products import evaluate
from vision.products.evaluate import MIN_PRODUCTS_FOR_INTERVAL

RESULTS = os.path.join("research", "results")
TASK_FIELDS = ["trial", "person", "target_item", "items_on_table", "found", "time_s", "wrong_item_first", "notes"]
NOT_MEASURED = "not measured"


# --- loading --------------------------------------------------------------------------

def newest(pattern):
    paths = sorted(glob.glob(pattern))
    return paths[-1] if paths else None


def load_evaluation(path):
    if not path:
        return None, None
    with open(path) as f:
        data = json.load(f)
    return path, evaluate.summarize(data.get("rows", []), data.get("images", []))


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_profiles(directory):
    """One summary per profiled run: FPS, loop and YOLO times, press-to-result."""
    runs = []
    for frames_path in sorted(glob.glob(os.path.join(directory, "*_frames.csv"))):
        with open(frames_path, newline="") as f:
            frames = list(csv.DictReader(f))
        events_path = frames_path[: -len("_frames.csv")] + "_events.csv"
        events = []
        if os.path.exists(events_path):
            with open(events_path, newline="") as f:
                events = list(csv.DictReader(f))
        loop = sorted(v for v in (_num(r.get("loop_ms")) for r in frames) if v is not None)
        yolo = sorted(v for v in (_num(r.get("yolo_ms")) for r in frames) if v is not None)
        t = [v for v in (_num(r.get("t_s")) for r in frames) if v is not None]
        press = sorted(_num(e.get("value_ms")) for e in events
                       if e.get("event") == "press_to_result" and _num(e.get("value_ms")) is not None)
        elapsed = (max(t) - min(t)) if len(t) > 1 else None
        runs.append({"run": os.path.basename(frames_path)[: -len("_frames.csv")], "frames": len(frames),
                     "fps": round((len(frames) - 1) / elapsed, 1) if elapsed else None,
                     "loop_ms": _pcts(loop), "yolo_ms": _pcts(yolo), "press_to_result_ms": _pcts(press)})
    return runs


def _pcts(values):
    if not values:
        return {"n": 0}
    p = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return {"n": len(values), "median": round(statistics.median(values), 1), "p95": round(p(0.95), 1),
            "max": round(values[-1], 1)}


def load_task_sheet(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("found") or "").strip()]
    yes = lambda v: (v or "").strip().lower() in ("y", "yes", "1", "true", "x")
    found = [r for r in rows if yes(r.get("found"))]
    times = sorted(t for t in (_num(r.get("time_s")) for r in found) if t is not None)
    return {"trials": len(rows), "found": len(found), "people": len({r.get("person") for r in rows}),
            "targets": len({r.get("target_item") for r in rows}),
            "wrong_item_first": sum(yes(r.get("wrong_item_first")) for r in rows),
            "time_s": _pcts(times)}


def init_task_sheet(path):
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(TASK_FIELDS)
    return path


# --- choosing what to report ------------------------------------------------------------

TIER_ORDER = (("REVIEWED", "primary"), ("SINGLE_REVIEWED", "exploratory"))


def best_photo_tier(summary):
    """(group, status, tier, section) of the best scored tier, photos before artwork; or None."""
    if not summary:
        return None
    for status, tier in TIER_ORDER:
        for group in ("photo",) + tuple(g for g in summary if g != "photo"):
            section = (summary.get(group) or {}).get(status)
            if section:
                return group, status, tier, section
    return None


def _rate(r, unit="images"):
    """'3/4 images (75%), 2/2 products' from an evaluate.rate() result, with the product interval.
    unit names what was counted (detection recall counts annotated bottles, not images)."""
    if not r or not r["images"][1]:
        return None
    (h, n), (ph, pn) = r["images"], r["products"]
    text = f"{h}/{n} {unit} ({100 * h / n:.0f}%), {ph}/{pn} products"
    if r.get("product_ci95"):
        text += f" (95% CI {r['product_ci95'][0]:.2f}-{r['product_ci95'][1]:.2f})"
    return text


def _tier_note(n_products, tier="exploratory"):
    if n_products < MIN_PRODUCTS_FOR_INTERVAL:
        return f"{tier}, {n_products} product(s): descriptive only (< {MIN_PRODUCTS_FOR_INTERVAL} products)"
    return tier


def proposal_rows(s, photos, profiles, task):
    """[(item, owner, result, evidence)] for every proposal metric."""
    rows = []
    best = best_photo_tier(photos)
    no_photos = (f"{NOT_MEASURED}: no REVIEWED or SINGLE_REVIEWED photo evaluation "
                 "(annotate and reconcile the photos, then `python -m vision.products.evaluate --save`)")
    if best:
        group, status, tier, section = best
        det = section.get("detection") or {}
        rows.append(("Detection accuracy (annotated bottles found)", "Riday",
                     _rate(det.get("bottle_recall"), "bottles") or f"{NOT_MEASURED}: no boxes",
                     f"{status} {group}s ({tier})"))
        ocr_key = next((k for k in section if k.startswith("truth_crop/")), None)
        ocr = (section.get(ocr_key) or {}).get("ocr") if ocr_key else None
        rows.append(("OCR accuracy (all strengths read)", "Riday",
                     _rate((ocr or {}).get("strengths_plain")) or f"{NOT_MEASURED}: no truth_crop OCR in the run",
                     f"{status} {group}s, {ocr_key or '-'}"))
        yolo_key = next((k for k in section if k.startswith("yolo_crop/")), None)
        med = ((section.get(yolo_key) or {}).get("medicine") or {}) if yolo_key else {}
        if med:
            rows.append(("Product identity from photos (VERIFIED correct / false)", "Riday",
                         f"precision {_rate(med.get('verification_precision_images')) or 'not scored (no VERIFIED result)'}; "
                         f"false VERIFIED {_rate(med.get('false_verified')) or '-'}", f"{status} {group}s, {yolo_key}"))
        else:
            rows.append(("Product identity from photos", "Riday", f"{NOT_MEASURED}: no yolo_crop medicine rows", status))
    else:
        for item in ("Detection accuracy", "OCR accuracy", "Product identity from photos"):
            rows.append((item, "Riday", no_photos, "-"))

    by_cond = (s or {}).get("identity_by_condition") or {}
    decode_cond = ((s or {}).get("barcode_decode") or {}).get("by_condition") or {}
    if by_cond:
        parts = [f"{c}: " + ", ".join(f"{k} {g['app correct']}/{g['n']}" for k, g in v.items())
                 for c, v in by_cond.items()]
        rows.append(("Robustness: label reading by angle / glare / distance / motion", "Riday",
                     "; ".join(parts), "recorded sessions, labels.csv (single review)"))
    else:
        rows.append(("Robustness: label reading by angle / glare / distance / motion", "Riday",
                     f"{NOT_MEASURED}: no 'i' presses with a product_ndc and a condition in labels.csv", "-"))
    fps = [r for r in profiles if r.get("fps")]
    if fps:
        rows.append(("Speed: FPS and loop time", "Riday", "; ".join(
            f"{r['run']}: {r['fps']} FPS, loop median {r['loop_ms'].get('median')} ms / p95 {r['loop_ms'].get('p95')} ms"
            for r in fps), f"{len(fps)} VA_PROFILE run(s)"))
    else:
        rows.append(("Speed: FPS and loop time", "Riday", f"{NOT_MEASURED}: no VA_PROFILE=on runs", "-"))

    if not s or not s.get("presses"):
        for item in ("Barcode decode rate by angle / glare / distance", "Lookup hit rate (openFDA / OFF)",
                     "Identity gain: OCR alone vs OCR + barcode", "Wrong product names (safety)",
                     "Speech latency (press to spoken result)"):
            rows.append((item, "Caden", f"{NOT_MEASURED}: no recorded sessions (VA_RECORD=on python main.py)", "-"))
    else:
        d = s["barcode_decode"]["overall"]
        rows.append(("Barcode decode rate by angle / glare / distance", "Caden",
                     (f"{d['expected']}/{d['n']} ({100 * d['rate']:.0f}%)"
                      + ("; " + "; ".join(f"{c}: " + ", ".join(f"{k} {g['expected']}/{g['n']}" for k, g in v.items())
                                          for c, v in decode_cond.items()) if decode_cond else ""))
                     if d["n"] else f"{NOT_MEASURED}: no 'b' presses with an expected upc",
                     _tier_note(d.get("products", 0)) if d["n"] else "-"))
        h = s["lookup_hits"]
        rows.append(("Lookup hit rate (openFDA / OFF)", "Caden",
                     f"{h['distinct_found']}/{h['distinct']} distinct barcodes (FDA {h['distinct_fda']}, food "
                     f"{h['distinct_food']}); {h['scans_found']}/{h['scans']} scans" if h["scans"]
                     else f"{NOT_MEASURED}: no decoded barcodes", "recorded sessions" if h["scans"] else "-"))
        ident = (s.get("identity") or {}).get("i")
        if ident:
            sig = ident["signals"]
            fmt = lambda name: f"{sig[name]['correct']}/{sig[name]['n']}" if name in sig else "-"
            rows.append(("Identity gain: OCR alone vs OCR + barcode", "Caden",
                         f"label alone {fmt('label alone')}, label pooled {fmt('label pooled')}, app {fmt('app')}; "
                         f"gain {100 * ident['gain']:+.0f} points" if ident.get("gain") is not None else "-",
                         _tier_note(sig["app"]["products"])))
        else:
            rows.append(("Identity gain: OCR alone vs OCR + barcode", "Caden",
                         f"{NOT_MEASURED}: no 'i' presses with a product_ndc in labels.csv", "-"))
        wrong = sum(b["signals"]["app"]["wrong"] for b in (s.get("identity") or {}).values())
        named_n = sum(b["signals"]["app"]["n"] for b in (s.get("identity") or {}).values())
        rows.append(("Wrong product names (safety)", "Caden",
                     f"{wrong} wrong of {named_n} labelled presses" if named_n else f"{NOT_MEASURED}: no labelled presses",
                     "recorded sessions" if named_n else "-"))
        lat = [(g, v["press_to_speech_start"]) for g, v in s["latency"].items() if v["press_to_speech_start"]["n"]]
        rows.append(("Speech latency (press to spoken result)", "Caden",
                     "; ".join(f"{g}: median {v['median_s']} s, p90 {v['p90_s']} s (n={v['n']})" for g, v in lat)
                     if lat else f"{NOT_MEASURED}: no phrase was spoken (speech off?)", "recorded sessions" if lat else "-"))
    if task and task["trials"]:
        t = task["time_s"]
        rows.append(("Blindfolded user finds a named item", "Caden",
                     f"found {task['found']}/{task['trials']} trials ({task['people']} people, {task['targets']} items); "
                     f"wrong item first {task['wrong_item_first']}; time median {t.get('median', '-')} s",
                     "task_test.csv (timed by hand)"))
    else:
        rows.append(("Blindfolded user finds a named item", "Caden",
                     f"{NOT_MEASURED}: no task_test.csv rows (python -m research.final_report --init-task-sheet)", "-"))
    return rows


# --- output ------------------------------------------------------------------------------

def environment():
    return {"created": datetime.datetime.now().isoformat(timespec="seconds"),
            "git_commit": evaluate._git("rev-parse", "--short", "HEAD"),
            "uncommitted_changes": bool(evaluate._git("status", "--porcelain", "--untracked-files=no")),
            "python": platform.python_version(), "platform": platform.platform()}


def markdown(env, sources, rows, s, photos, profiles, task):
    measured = sum(not r[2].startswith(NOT_MEASURED) for r in rows)
    out = ["# Visual Assistant: final evaluation report", "",
           f"Generated {env['created']} from commit `{env['git_commit']}`"
           + (" (with uncommitted changes)" if env["uncommitted_changes"] else "") + f", Python {env['python']}.", "",
           f"**{measured} of {len(rows)} proposal metrics have data.** Rates are per press or image; presses of one "
           f"product are not independent, so intervals are given only for products, and only with at least "
           f"{MIN_PRODUCTS_FOR_INTERVAL}. Truth in recorded sessions is what the person testing wrote in labels.csv "
           "(single review).", "", "## Sources", ""]
    out += [f"- {name}: {value}" for name, value in sources.items()]
    out += ["", "## Proposal metrics", "", "| Metric | Owner | Result | Evidence |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    out += ["", "## Recorded sessions", "", "```", session_report.format_report(s) if s and s.get("sessions")
            else "no recorded sessions", "```"]
    best = best_photo_tier(photos)
    out += ["", "## Photo evaluation (Phase 2)", ""]
    if best:
        group, status, tier, section = best
        out += [f"Best available tier: {status} {group}s ({tier}).", "", "```",
                json.dumps(section, indent=1, default=str)[:6000], "```"]
    else:
        out.append("No scored tier: every photo is UNREVIEWED, or no evaluation was saved.")
    out += ["", "## Speed (VA_PROFILE runs)", ""]
    out += [f"- {r['run']}: {r['frames']} frames, {r['fps']} FPS; loop {r['loop_ms']}; YOLO {r['yolo_ms']}; "
            f"press to result {r['press_to_result_ms']}" for r in profiles] or ["No profiled runs."]
    out += ["", "## Blindfolded task test", "", json.dumps(task) if task else "No task sheet."]
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=RESULTS, help="where sessions, evaluations and profiles are")
    parser.add_argument("--sessions", help="folder of recorded sessions (default <results>/sessions)")
    parser.add_argument("--evaluation", help="a saved evaluation JSON (default the newest <results>/evaluation-*.json)")
    parser.add_argument("--profiles", help="folder of VA_PROFILE CSVs (default <results>/realtime)")
    parser.add_argument("--task-sheet", help="blindfolded-test CSV (default <results>/task_test.csv)")
    parser.add_argument("--init-task-sheet", action="store_true", help="write an empty task sheet and stop")
    parser.add_argument("--out", help="folder for the report (default <results>)")
    parser.add_argument("--no-save", action="store_true", help="print only")
    args = parser.parse_args(argv)
    task_path = args.task_sheet or os.path.join(args.results, "task_test.csv")
    if args.init_task_sheet:
        print(f"Wrote {init_task_sheet(task_path)}: one row per trial; found and wrong_item_first are y/n.")
        return
    sessions_dir = args.sessions or os.path.join(args.results, "sessions")
    s = session_report.report([sessions_dir]) if session_report.session_dirs([sessions_dir]) else None
    eval_path, photos = load_evaluation(args.evaluation or newest(os.path.join(args.results, "evaluation-*.json")))
    profiles = load_profiles(args.profiles or os.path.join(args.results, "realtime"))
    task = load_task_sheet(task_path)
    sources = {"recorded sessions": f"{len(s['sessions'])} in {sessions_dir} ({s['presses']} presses)" if s else "none",
               "photo evaluation": eval_path or "none",
               "profiled runs": f"{len(profiles)}" if profiles else "none",
               "task sheet": task_path if task else "none"}
    env = environment()
    text = markdown(env, sources, proposal_rows(s, photos, profiles, task), s, photos, profiles, task)
    print(text)
    if not args.no_save:
        out = args.out or args.results
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f"final-report-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.md")
        if os.path.exists(path):
            raise FileExistsError(f"{path} already exists; reports are never overwritten")
        with open(path, "w") as f:
            f.write(text)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
