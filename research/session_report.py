"""Metrics from recorded main.py sessions (VA_RECORD=on): the proposal's evaluation.

    python -m research.session_report research/results/sessions/20261207-093000 [more sessions...]
    python -m research.session_report research/results/sessions          # every session in the folder
    python -m research.session_report ... --json report.json

Reads each session's presses.jsonl, speech.jsonl and labels.csv (see
vision/session_recorder.py). Truth is only what the person testing wrote in labels.csv:
product_ndc (the package's product NDC, e.g. 63981-604), upc (the digits under its
barcode) and the conditions. Rows marked excluded=yes are left out.

Metrics (proposal, Caden's part):
  1. Barcode decode, 'b' presses with a upc: decoded the expected value / decoded another
     value / nothing, overall and per angle, glare, distance_cm, motion, lighting.
  2. Lookup hit rate: of the decoded barcodes, how many the FDA data knows (any status but
     UNRESOLVED), per scan and per distinct barcode value.
  3. Identity, presses with a product_ndc: what each signal alone would name and what the app
     actually named (label + barcode combined when possible), as correct / WRONG / not named.
       label alone    VERIFIED label; correct if the expected product is in the named formulation
       barcode alone  a RESOLVED barcode lookup; correct if it is the expected product
       app            what was spoken: CONFIRMED combination, else the press's own result
     Identity gain = app correct rate - label-alone correct rate on the same 'i' presses.
     A wrong name is the costly error, so wrong counts are always shown.
  4. Speech latency: key press to the start of the first spoken phrase, and to the result.

Rates are per press. Presses of one physical product are not independent, so a Wilson 95%
interval is shown only for products (distinct product_ndc), and only with at least
MIN_PRODUCTS_FOR_INTERVAL of them (as in vision/products/evaluate.py). With fewer, the
numbers are descriptive.
"""
import argparse
import csv
import json
import os
import statistics
from collections import Counter, defaultdict

from vision.products.evaluate import MIN_PRODUCTS_FOR_INTERVAL, wilson
from vision.products.ndc import normalize_upc

CONDITIONS = ("angle", "glare", "distance_cm", "motion", "lighting")


# --- loading -----------------------------------------------------------------------------

def _jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def session_dirs(paths):
    found = []
    for path in paths:
        if os.path.exists(os.path.join(path, "presses.jsonl")) or os.path.exists(os.path.join(path, "labels.csv")):
            found.append(path)
        elif os.path.isdir(path):
            found += sorted(os.path.join(path, d) for d in os.listdir(path)
                            if os.path.exists(os.path.join(path, d, "labels.csv")))
    return found


def load_session(path):
    """Presses of one session, each with its labels.csv row under 'truth' and its spoken phrases."""
    presses = {p["press"]: p for p in _jsonl(os.path.join(path, "presses.jsonl"))}
    speech = defaultdict(list)
    for event in _jsonl(os.path.join(path, "speech.jsonl")):
        speech[event["press"]].append(event)
    labels = {}
    labels_path = os.path.join(path, "labels.csv")
    if os.path.exists(labels_path):
        with open(labels_path, newline="") as f:
            labels = {int(row["press"]): row for row in csv.DictReader(f) if row.get("press")}
    session = os.path.basename(os.path.normpath(path))
    out = []
    for pid, press in sorted(presses.items()):
        truth = {k: (v or "").strip() for k, v in labels.get(pid, {}).items()}
        if truth.get("excluded", "").lower() in ("yes", "y", "true", "1", "x"):
            continue
        out.append(dict(press, session=session, truth=truth, speech=sorted(speech.get(pid, []),
                                                                             key=lambda e: e["start_s"])))
    return out


# --- per-press judgements ----------------------------------------------------------------

def _ndc(text):
    return (text or "").strip()


def label_alone(press):
    """(named product NDCs or None) for the label reading of this press."""
    label = press.get("label") or {}
    return label.get("named_product_ndcs") if label.get("status") == "VERIFIED" else None


def label_pooled(press):
    """Named product NDCs of this press's label after pooling earlier readings of the same
    bottle (Phase 6), or of the reading alone when nothing was pooled."""
    pooled = press.get("pooled")
    if not pooled:
        return label_alone(press)
    return pooled.get("named_product_ndcs") if pooled.get("status") == "VERIFIED" else None


def barcode_alone(press):
    resolved = [l for l in press.get("barcode") or [] if l.get("status") == "RESOLVED" and l.get("record_ndc")]
    return sorted({l["record_ndc"] for l in resolved}) or None


def app_named(press):
    """Product NDCs the app named aloud for this press, or None."""
    combined = press.get("combined") or {}
    if combined.get("outcome") == "CONFIRMED":
        return [combined["record_ndc"]]
    if combined.get("outcome") == "DISAGREE":
        return None
    if press["key"] == "i":
        return label_pooled(press)
    named = {l["record_ndc"] for l in press.get("barcode") or [] if l.get("decoded") and l.get("record_ndc")}
    if len(named) > 1:            # barcodes naming different records: spoken as "disagree" (speech.barcode_phrase)
        return None
    return barcode_alone(press)


def judge(named, expected):
    if not named:
        return "not named"
    return "correct" if expected in named else "WRONG"


# --- metrics -----------------------------------------------------------------------------

def _rate(n, d):
    return round(n / d, 4) if d else None


def barcode_decode(presses):
    rows = []
    for p in presses:
        expected = normalize_upc(p["truth"].get("upc"))
        if p["key"] != "b" or not expected:
            continue
        values = [normalize_upc(l.get("value")) for l in p.get("barcode") or [] if l.get("decoded")]
        result = "expected" if expected in values else ("other value" if values else "nothing")
        rows.append((p, result))

    def summary(items):
        counts = Counter(r for _, r in items)
        return {"n": len(items), "expected": counts["expected"], "other_value": counts["other value"],
                "nothing": counts["nothing"], "rate": _rate(counts["expected"], len(items)),
                "products": len({p["truth"].get("product_ndc") or p["truth"].get("upc") for p, _ in items})}
    by_condition = {}
    for condition in CONDITIONS:
        groups = defaultdict(list)
        for p, r in rows:
            if p["truth"].get(condition):
                groups[p["truth"][condition]].append((p, r))
        if groups:
            by_condition[condition] = {k: summary(v) for k, v in sorted(groups.items())}
    sources = Counter(p.get("barcode_source") for p, _ in rows)
    return {"overall": summary(rows), "by_condition": by_condition, "sources": dict(sources)}


def _source(lookup):
    if lookup["status"] != "UNRESOLVED":
        return "fda"
    return "food" if lookup.get("food") else None


def lookup_hits(presses):
    """Decoded barcodes found in the FDA data (any status but UNRESOLVED) or, failing that,
    in the Open Food Facts lookup (proposal: "% of codes found in openFDA / OFF")."""
    scans, distinct = [], {}
    for p in presses:
        for l in p.get("barcode") or []:
            if l.get("decoded"):
                scans.append(l)
                distinct[normalize_upc(l.get("value")) or l.get("value")] = l
    count = lambda items, source: sum(_source(l) == source for l in items)
    found = lambda items: count(items, "fda") + count(items, "food")
    return {"scans": len(scans), "scans_found": found(scans), "scan_rate": _rate(found(scans), len(scans)),
            "scans_fda": count(scans, "fda"), "scans_food": count(scans, "food"),
            "distinct": len(distinct), "distinct_found": found(distinct.values()),
            "distinct_rate": _rate(found(distinct.values()), len(distinct)),
            "distinct_fda": count(distinct.values(), "fda"), "distinct_food": count(distinct.values(), "food"),
            "statuses": dict(Counter(l["status"] for l in scans)),
            "unresolved_values": sorted(v for v, l in distinct.items() if _source(l) is None)}


def identity(presses):
    rows = [p for p in presses if _ndc(p["truth"].get("product_ndc"))]
    out = {}
    for key in ("i", "b"):
        keyed = [p for p in rows if p["key"] == key]
        if not keyed:
            continue
        signals = {"label alone": label_alone, "label pooled": label_pooled, "barcode alone": barcode_alone,
                   "app": app_named}
        if key == "b":            # 'b' never reads the label
            signals.pop("label alone")
            signals.pop("label pooled")
        table = {}
        for name, fn in signals.items():
            verdicts = [judge(fn(p), _ndc(p["truth"]["product_ndc"])) for p in keyed]
            counts = Counter(verdicts)
            per_product = defaultdict(list)
            for p, v in zip(keyed, verdicts):
                per_product[_ndc(p["truth"]["product_ndc"])].append(v)
            products_correct = sum(any(v == "correct" for v in vs) and not any(v == "WRONG" for v in vs)
                                   for vs in per_product.values())
            table[name] = {"n": len(keyed), "correct": counts["correct"], "wrong": counts["WRONG"],
                           "not_named": counts["not named"], "correct_rate": _rate(counts["correct"], len(keyed)),
                           "products": len(per_product), "products_correct": products_correct,
                           "products_ci95": (wilson(products_correct, len(per_product))
                                             if len(per_product) >= MIN_PRODUCTS_FOR_INTERVAL else None)}
        base = "label alone" if key == "i" else "barcode alone"
        gain = None
        if table[base]["correct_rate"] is not None:
            gain = round(table["app"]["correct_rate"] - table[base]["correct_rate"], 4)
        out[key] = {"signals": table, "gain_vs": base, "gain": gain,
                    "combined_outcomes": dict(Counter((p.get("combined") or {}).get("outcome", "none")
                                                      for p in keyed))}
    return out


def identity_by_condition(presses):
    """Robustness of reading a label ('i' presses with a product_ndc), per condition value:
    how often the label alone and the app named the expected product, and how often wrongly."""
    rows = [p for p in presses if p["key"] == "i" and _ndc(p["truth"].get("product_ndc"))]
    out = {}
    for condition in CONDITIONS:
        groups = defaultdict(list)
        for p in rows:
            if p["truth"].get(condition):
                groups[p["truth"][condition]].append(p)
        if not groups:
            continue
        out[condition] = {}
        for value, items in sorted(groups.items()):
            expected = [_ndc(p["truth"]["product_ndc"]) for p in items]
            verdicts = {name: Counter(judge(fn(p), e) for p, e in zip(items, expected))
                        for name, fn in (("label alone", label_alone), ("app", app_named))}
            out[condition][value] = {"n": len(items), "products": len(set(expected)),
                                     **{f"{name} correct": c["correct"] for name, c in verdicts.items()},
                                     "app wrong": verdicts["app"]["WRONG"]}
    return out


def quality_problems(presses):
    """Phase 5 problems found on the crops 'i' read (vision/frame_quality.py), with counts."""
    counts = Counter()
    checked = 0
    for p in presses:
        quality = p.get("quality")
        if p["key"] == "i" and quality is not None:
            checked += 1
            counts.update(quality.get("problems") or ["none"])
    return {"checked": checked, "problems": dict(counts)}


def _stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0}
    p90 = values[min(len(values) - 1, int(round(0.9 * (len(values) - 1))))]
    return {"n": len(values), "median_s": round(statistics.median(values), 3), "p90_s": round(p90, 3),
            "max_s": round(values[-1], 3)}


def latency(presses):
    groups = defaultdict(lambda: {"to_result": [], "to_speech": [], "dropped": 0})
    for p in presses:
        mode = p.get("mode", "foreground") + (", auto" if p.get("trigger") == "auto" else "")
        group = groups[(p["key"], mode)]
        group["to_result"].append((p.get("times_s") or {}).get("result"))
        if p["speech"]:
            group["to_speech"].append(p["speech"][0]["start_s"] - p["t_press_s"])
        group["dropped"] += max(0, len(p.get("spoken") or []) - len(p["speech"]))
    return {f"{key} ({mode})": {"press_to_result": _stats(g["to_result"]),
                                "press_to_speech_start": _stats(g["to_speech"]),
                                "phrases_not_spoken": g["dropped"]}
            for (key, mode), g in sorted(groups.items())}


def report(paths):
    dirs = session_dirs(paths)
    presses = [p for d in dirs for p in load_session(d)]
    return {"sessions": [os.path.basename(os.path.normpath(d)) for d in dirs], "presses": len(presses),
            "labelled": sum(bool(_ndc(p["truth"].get("product_ndc")) or p["truth"].get("upc")) for p in presses),
            "barcode_decode": barcode_decode(presses), "lookup_hits": lookup_hits(presses),
            "identity": identity(presses), "identity_by_condition": identity_by_condition(presses),
            "quality": quality_problems(presses), "latency": latency(presses),
            "min_products_for_interval": MIN_PRODUCTS_FOR_INTERVAL}


# --- printing ----------------------------------------------------------------------------

def _pct(rate):
    return "-" if rate is None else f"{100 * rate:.0f}%"


def format_report(r):
    lines = [f"Sessions: {len(r['sessions'])}   presses: {r['presses']}   labelled: {r['labelled']}", ""]
    d = r["barcode_decode"]
    o = d["overall"]
    lines += ["1. BARCODE DECODE ('b' presses with an expected upc)",
              f"   decoded the expected barcode: {o['expected']}/{o['n']} ({_pct(o['rate'])}); "
              f"another value: {o['other_value']}; nothing: {o['nothing']}; products: {o['products']}",
              f"   read from: {d['sources']}"]
    for condition, groups in d["by_condition"].items():
        lines.append(f"   by {condition}: " + "; ".join(f"{k}: {g['expected']}/{g['n']} ({_pct(g['rate'])})"
                                                      for k, g in groups.items()))
    h = r["lookup_hits"]
    lines += ["", "2. LOOKUP HIT RATE (decoded barcodes found in the FDA data, else Open Food Facts)",
              f"   scans: {h['scans_found']}/{h['scans']} ({_pct(h['scan_rate'])}): FDA {h['scans_fda']}, "
              f"food database {h['scans_food']}",
              f"   distinct barcodes: {h['distinct_found']}/{h['distinct']} ({_pct(h['distinct_rate'])}): "
              f"FDA {h['distinct_fda']}, food database {h['distinct_food']}",
              f"   FDA statuses: {h['statuses']}"]
    if h["unresolved_values"]:
        lines.append(f"   in neither: {', '.join(h['unresolved_values'])}")
    lines += ["", "3. IDENTITY (presses with an expected product_ndc)"]
    if not r["identity"]:
        lines.append("   no labelled presses")
    for key, block in r["identity"].items():
        lines.append(f"   '{key}' presses:   {'signal':<14} {'correct':>9} {'WRONG':>6} {'not named':>10}   products correct")
        for name, s in block["signals"].items():
            ci = f" (95% CI {s['products_ci95'][0]:.2f}-{s['products_ci95'][1]:.2f})" if s["products_ci95"] else ""
            lines.append(f"   {'':12} {name:<14} {s['correct']:>4}/{s['n']:<4} {s['wrong']:>6} {s['not_named']:>10}"
                         f"   {s['products_correct']}/{s['products']}{ci}")
        if block["gain"] is not None:
            lines.append(f"   identity gain over {block['gain_vs']}: {100 * block['gain']:+.0f} percentage points; "
                         f"combined outcomes: {block['combined_outcomes']}")
    if r.get("identity_by_condition"):
        lines += ["", "3b. READING A LABEL BY CONDITION ('i' presses with an expected product_ndc)"]
        for condition, groups in r["identity_by_condition"].items():
            lines.append(f"   by {condition}: " + "; ".join(
                f"{k}: app {g['app correct']}/{g['n']}, label alone {g['label alone correct']}/{g['n']}"
                + (f", WRONG {g['app wrong']}" if g["app wrong"] else "") for k, g in groups.items()))
    q = r.get("quality") or {}
    if q.get("checked"):
        lines.append(f"   crop quality (Phase 5) on {q['checked']} readings: {q['problems']}")
    lines += ["", "4. SPEECH LATENCY (seconds)"]
    for group, s in r["latency"].items():
        res, sp = s["press_to_result"], s["press_to_speech_start"]
        fmt = lambda x: "-" if not x["n"] else f"median {x['median_s']}, p90 {x['p90_s']}, max {x['max_s']} (n={x['n']})"
        lines.append(f"   {group}: press to result: {fmt(res)}; press to speech: {fmt(sp)}"
                     + (f"; phrases not spoken: {s['phrases_not_spoken']}" if s["phrases_not_spoken"] else ""))
    lines += ["", f"Intervals only with at least {r['min_products_for_interval']} products. "
              "Truth is from labels.csv (entered by the person testing, single review)."]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="session folders, or a folder of sessions")
    parser.add_argument("--json", help="also write the report as JSON to this path")
    args = parser.parse_args(argv)
    r = report(args.paths)
    if not r["sessions"]:
        parser.error("no session folders found (each has a labels.csv)")
    print(format_report(r))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=1)


if __name__ == "__main__":
    main()
