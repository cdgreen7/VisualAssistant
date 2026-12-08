"""Phase 6: pool label readings from several frames of one tracked bottle.

One reading often shows only part of a label: the brand in one frame, "200 mg" in the
next after the bottle is turned. Each alone stays UNCERTAIN; together they can name
the product. main.py keeps the recent readings of the selected track
(vision/evidence_memory.py) and, on each 'i' result, calls

    aggregate(readings, matcher) -> Aggregate

with readings = [(ocr_results, match_result), ...] of that track, oldest first, the
current reading last. One reading: returned unchanged.

Several readings: their OCR results are pooled (identical texts counted once, at the
highest confidence) and matched again with identification.match_ocr (matcher +
strength guard). The pooled result is VERIFIED only if, in addition:
  1. for a combination product, each ingredient's amount was read next to it in one
     high-confidence line (the guard's strict rule, whatever VA_STRENGTH_GUARD says):
     pooling must not pair an amount from one frame with an ingredient from another;
  2. every reading that matched anything (not NO_MATCH) has the pooled formulation
     among its own candidates: no reading points at a different product.
If the pooled result isn't VERIFIED but the current reading alone was, the current
reading is downgraded to UNCERTAIN: an earlier reading of the same bottle disagrees,
and a disagreement must never become a named product. Otherwise the pooled result is
returned (usually fewer candidates than any single reading).

Readings are only ever pooled within one track (see evidence_memory); the matcher,
the guard and every MatchResult are left unchanged.
"""
import dataclasses
from dataclasses import dataclass
from typing import List

from vision.identification import match_ocr
from vision.products.matcher import Level, Status
from vision.products.verification_guard import strength_association_check

MAX_READINGS = 4


@dataclass
class Aggregate:
    ocr_results: List[dict]     # what the result was made from (pooled when readings > 1)
    result: object              # MatchResult
    readings: int               # how many readings were used
    reason: str                 # how the readings were combined


def _norm(text):
    return " ".join(str(text or "").split()).casefold()


def pool_ocr(ocr_lists):
    """OCR results of several readings as one list: identical texts once, highest confidence."""
    pooled, index = [], {}
    for ocr_results in ocr_lists:
        for r in ocr_results or []:
            key = _norm(r.get("text"))
            if not key:
                continue
            if key in index:
                if float(r.get("confidence", 0)) > float(pooled[index[key]].get("confidence", 0)):
                    pooled[index[key]] = dict(r)
            else:
                index[key] = len(pooled)
                pooled.append(dict(r))
    return pooled


def _formulation(candidate):
    return frozenset(candidate.ingredients)


def _downgrade(result, reason):
    return dataclasses.replace(result, status=Status.UNCERTAIN, level=Level.NONE, package=None, reason=reason)


def aggregate(readings, matcher, max_readings=MAX_READINGS):
    readings = list(readings)[-max_readings:]
    current_ocr, current = readings[-1]
    if len(readings) == 1:
        return Aggregate(current_ocr, current, 1, "one reading")

    pooled_ocr = pool_ocr([ocr for ocr, _ in readings])
    pooled = match_ocr(pooled_ocr, matcher)
    why_not = None
    if pooled.status == Status.VERIFIED:
        formulation = _formulation(pooled.candidates[0])
        report = strength_association_check(pooled_ocr, pooled, require_pairing=True)
        if not report.ok:
            why_not = "pooled readings: " + report.reason()
        else:
            for n, (_, result) in enumerate(readings, 1):
                if result.status != Status.NO_MATCH and result.candidates and \
                        formulation not in {_formulation(c) for c in result.candidates}:
                    why_not = f"reading {n} of {len(readings)} points at a different product"
                    break
        if why_not:
            pooled = _downgrade(pooled, why_not + f" (pooled: VERIFIED/{pooled.level.value})")
    n = len(readings)
    if pooled.status == Status.VERIFIED:
        return Aggregate(pooled_ocr, pooled, n, f"{n} readings of this object together")
    if current.status == Status.VERIFIED:
        reason = f"an earlier reading of this object disagrees ({why_not or pooled.reason})"
        return Aggregate(current_ocr, _downgrade(current, reason), n, reason)
    return Aggregate(pooled_ocr, pooled, n, f"{n} readings of this object together, still not enough")


def format_aggregate(agg):
    lines = [f"--- {agg.readings} READINGS OF THIS OBJECT ---", "", agg.reason,
             f"{agg.result.status.value}" + (f" / {agg.result.level.value}" if agg.result.status == Status.VERIFIED else ""),
             agg.result.reason]
    if agg.result.status == Status.VERIFIED and agg.result.candidates:
        lines.append(" + ".join(f"{n} {s}" for n, s in agg.result.candidates[0].ingredients))
    return "\n".join(lines)
