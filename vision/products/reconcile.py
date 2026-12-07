"""Phase 7: combine label text (OCR + matcher) and barcode evidence for one package.

Neither signal alone can name many products:
  - A store-brand barcode (e.g. Costco's 096619...) is listed on one FDA label but
    carries no NDC, so its lookup is CANDIDATE, never RESOLVED.
  - Label text such as "Ibuprofen 200 mg" stays UNCERTAIN: missing ingredients never
    remove a candidate, so combination products (ibuprofen + diphenhydramine) remain.
Together they can: the barcode names one FDA record, and the label text shows that
record's every active ingredient and strength.

reconcile(label_result, ocr_results, lookups) -> Reconciliation with outcome:

  CONFIRMED     the barcode points at exactly one FDA record R, and
                  - the label is VERIFIED and R belongs to its formulation, or
                  - the label is UNCERTAIN, R is in one of its candidates, and that
                    candidate passes every check below.
  DISAGREE      the two signals point at different products: the barcodes on the
                package name different records, or no label candidate contains any
                record the barcode points at. Never named, even if one side alone
                was VERIFIED or RESOLVED.
  INSUFFICIENT  not enough to combine: no barcode record, several barcode records
                (AMBIGUOUS), no label evidence (NO_MATCH), or the label does not show
                everything R contains. Each signal keeps its own result.

Checks for the UNCERTAIN path (the label alone would not be VERIFIED):
  1. every catalog ingredient of R's formulation was read (no missing ingredient,
     no base name read without the salt) and every catalog strength was read;
  2. the matcher reported no conflict (e.g. a strength that matches no record);
  3. no ingredient or strength evidence came only from an OCR correction ("2oomg");
  4. the strength guard on the would-be result: no contradiction (an ingredient
     printed beside another amount), and for a combination product each ingredient's
     amount read next to it in one high-confidence line (the "strict" rule), whatever
     VA_STRENGTH_GUARD says. The barcode settles which product it is; it can't show
     that the label agrees, so the label text must.

The barcode removes the ambiguity OCR can't: a plain "Ibuprofen 200 mg" label could be
a PM product whose second ingredient OCR missed, but a barcode naming a single-
ingredient record rules that out. The reverse also holds: a barcode naming Advil PM
never confirms a label that only shows ibuprofen (check 1).

The word "verified" is reserved for ProductMatcher. This module never changes a
MatchResult or a BarcodeLookup; it only reports how they relate.
"""
import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from vision.products.barcode_lookup import conflicting
from vision.products.matcher import Level, Status
from vision.products.verification_guard import strength_association_check


class Outcome(str, Enum):
    CONFIRMED = "CONFIRMED"
    DISAGREE = "DISAGREE"
    INSUFFICIENT = "INSUFFICIENT"


@dataclass
class Reconciliation:
    outcome: Outcome
    reason: str
    record: Optional[dict] = None       # the FDA record named (CONFIRMED only)
    package: Optional[dict] = None      # its package, when the barcode established one
    ingredients: tuple = ()             # (name, strength) of the record's formulation
    lookups: List = field(default_factory=list)


def barcode_records(lookups):
    """All FDA records the decoded barcodes point at, keyed by product_id."""
    records = {}
    for lookup in lookups:
        if not lookup.observation.get("decoded"):
            continue
        for record in ([lookup.record] if lookup.record else []) + list(lookup.label_records) \
                + [r for r, _ in lookup.ndc_matches]:
            records.setdefault(record["product_id"], record)
    return records


def _single_record_lookup(lookups):
    """(record, package) if the barcode lookups settled on exactly one record, else (None, None).

    BarcodeLookup.record is set only for RESOLVED and CANDIDATE, i.e. when the lookup
    itself chose one record (a RESOLVED UPC may be printed on several labels, but its
    package NDC picks one). AMBIGUOUS lookups have no record."""
    named = [l for l in lookups if l.observation.get("decoded") and l.record]
    ids = {l.record["product_id"] for l in named}
    if len(ids) != 1:
        return None, None
    with_package = [l for l in named if l.package]
    return named[0].record, (with_package[0].package if with_package else None)


def _containing(candidates, product_id):
    return [c for c in candidates if product_id in {r["product_id"] for r in c.records}]


def _label_fully_shows(candidate, label_result, ocr_results, level):
    """None if the label text shows everything candidate contains (checks 1-4), else why not."""
    if candidate.missing_ingredients or candidate.base_only_ingredients:
        return "label text does not show " + ", ".join(candidate.missing_ingredients + candidate.base_only_ingredients)
    if candidate.missing_strengths:
        return "label text does not show " + ", ".join(candidate.missing_strengths)
    if label_result.conflicts:
        return "label text conflicts with the catalog: " + "; ".join(c.reason for c in label_result.conflicts)
    corrected = [e for e in label_result.evidence if e.kind in ("ingredient", "strength") and e.corrected_from]
    uncorrected = {(e.kind, e.value) for e in label_result.evidence if not e.corrected_from}
    if any((e.kind, e.value) not in uncorrected for e in corrected):
        return "an ingredient or strength was read only through an OCR correction"
    would_be = dataclasses.replace(label_result, status=Status.VERIFIED, level=level, candidates=[candidate])
    report = strength_association_check(ocr_results, would_be, require_pairing=True)
    if not report.ok:
        return report.reason()
    return None


def reconcile(label_result, ocr_results, lookups):
    """Reconciliation of one package's label result and its barcode lookups."""
    lookups = list(lookups or [])
    records = barcode_records(lookups)
    if not records:
        return Reconciliation(Outcome.INSUFFICIENT, "no barcode names an FDA record", lookups=lookups)
    if conflicting(lookups):
        return Reconciliation(Outcome.DISAGREE, "the barcodes on this package name different FDA records",
                              lookups=lookups)
    if label_result is None or label_result.status == Status.NO_MATCH or not label_result.candidates:
        return Reconciliation(Outcome.INSUFFICIENT, "no label evidence to compare", lookups=lookups)

    if not any(_containing(label_result.candidates, pid) for pid in records):
        return Reconciliation(Outcome.DISAGREE, "the label text points at a different product than the barcode",
                              lookups=lookups)

    record, package = _single_record_lookup(lookups)
    if record is None:
        return Reconciliation(Outcome.INSUFFICIENT, f"the barcode matches {len(records)} FDA records",
                              lookups=lookups)
    ingredients = tuple((i["name"], i["strength"]) for i in record["active_ingredients"])

    if label_result.status == Status.VERIFIED:
        if not _containing(label_result.candidates[:1], record["product_id"]):
            return Reconciliation(Outcome.DISAGREE, "the label's formulation is not the barcode's product",
                                  lookups=lookups)
        return Reconciliation(Outcome.CONFIRMED, "label text and barcode name the same product",
                              record, package, ingredients, lookups)

    candidate = _containing(label_result.candidates, record["product_id"])[0]
    level = Level.PACKAGE if package else Level.FORMULATION
    missing = _label_fully_shows(candidate, label_result, ocr_results, level)
    if missing:
        return Reconciliation(Outcome.INSUFFICIENT, missing, lookups=lookups)
    return Reconciliation(Outcome.CONFIRMED,
                          "the barcode names one FDA record and the label shows all of its ingredients and strengths",
                          record, package, ingredients, lookups)


def format_reconciliation(rec):
    lines = ["--- LABEL + BARCODE ---", "", rec.outcome.value, rec.reason]
    if rec.record:
        r = rec.record
        lines.append(f"{r['brand_name']} ({r['labeler_name']}) - "
                     + " + ".join(f"{n} {s}" for n, s in rec.ingredients) + f" [product NDC {r['product_ndc']}]")
        if rec.package:
            lines.append(f"Package: NDC {rec.package['package_ndc']} - {rec.package['description']}")
        else:
            lines.append("Package size not established (the barcode carries no package NDC).")
    return "\n".join(lines)
