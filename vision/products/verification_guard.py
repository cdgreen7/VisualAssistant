"""Stricter post-check of ProductMatcher VERIFIED results. It can only downgrade.

ProductMatcher compares the *set* of strengths read anywhere on the label with
the catalog strengths of a formulation. It never asks which ingredient a
strength was printed next to. Measured on the 2026-10-30 openFDA OTC cache,
these OCR inputs are VERIFIED/FORMULATION by the matcher alone:

  "ADVIL PM", "Ibuprofen 38 mg", "Diphenhydramine citrate 200 mg"   (amounts swapped)
  "EXCEDRIN MIGRAINE", "Acetaminophen 65 mg", "Aspirin 250 mg", "Caffeine 250 mg"
  "EXCEDRIN MIGRAINE", "Acetaminophen 250 mg", "Aspirin", "Caffeine 65 mg"
      (aspirin's amount never read; the 250 mg beside acetaminophen counts for both)

The spoken result then announces ingredient amounts that contradict, or were
never read from, the label. Two rules, applied only to VERIFIED results:

  1. Contradiction (every level). If an observation pairs a candidate active
     ingredient with any amount other than the catalog amount for that
     ingredient, the result becomes UNCERTAIN.
  2. Association (combination products, FORMULATION level only). Each
     ingredient and its full catalog strength must be read together in one
     uncorrected OCR observation with confidence >= VERIFY_CONFIDENCE in which
     no other candidate ingredient is named. A PACKAGE result is exempt: the
     package NDC is independent evidence, and rule 1 still applies.

Rule 2 is adapted from the combination-product guard in web/medicine_result.py
explain() and paired_amounts()/amounts() in web/product_research.py (commit
3c99f90, later reverted). Only that pure logic is ported; nothing here depends
on the web code. Difference from 3c99f90: an amount belongs to the closest
preceding ingredient name in the same observation, within MAX_GAP characters
(3c99f90 accepted any amount anywhere in the line).

An amount keeps its denominator: "200 mg/5 mL" never satisfies "200 mg/1"
(rule 2). Rule 1 compares numerators only, so a missing or extra denominator
is never called a contradiction.

This module never upgrades a result, never changes candidates or evidence,
and does not modify ProductMatcher.
"""
import dataclasses
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import List, Optional, Tuple

from vision.products.matcher import (
    MIN_CONFIDENCE,
    SYNONYMS,
    VERIFY_CONFIDENCE,
    Level,
    MatchResult,
    Status,
    ingredient_key,
)

# An amount belongs to an ingredient name printed at most this many characters
# before it in the same observation ("Diphenhydramine citrate, 38 mg";
# "naproxen sodium tablets, 220 mg"). Prototype value, not calibrated.
MAX_GAP = 30

_UNIT = r"(MCG|MG|G|ML)"
# Same left boundary as ProductMatcher's STRENGTH_RE; the denominator is kept.
# "1,000 mg" is one amount (thousands separators); "Aspirin,500 mg" still parses.
AMOUNT_RE = re.compile(
    r"(?<![0-9.O])(?<!\d,)((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*" + _UNIT + r"\b"
    r"(?:\s*/\s*(?:(\d+(?:\.\d+)?)\s*(MCG|MG|G|ML)?|(MCG|MG|G|ML))\b)?")
# A number with letter O for zero ("2OO MG"); never used as support.
CONFUSED_AMOUNT_RE = re.compile(r"(?<![A-Z0-9.])(\d[0-9O]*(?:\.[0-9O]+)?)\s*" + _UNIT + r"\b")

_REVERSE_SYNONYMS = {}
for _short, _long in SYNONYMS.items():
    _REVERSE_SYNONYMS.setdefault(_long, []).append(_short)


def _number(text):
    try:
        return format(Decimal(str(text).replace(",", "")).normalize(), "f")
    except InvalidOperation:
        return text


@dataclass(frozen=True)
class Amount:
    numerator: Tuple[str, str]                    # ("200", "MG")
    denominator: Optional[Tuple[str, str]]        # ("5", "ML"); None for "/1" or none
    start: int
    corrected: bool = False

    @property
    def full(self):
        return self.numerator, self.denominator


def _amount(number, unit, den_number, den_unit, den_only_unit, start, corrected=False):
    denominator = None
    if den_only_unit:
        denominator = ("1", den_only_unit)
    elif den_number is not None:
        denominator = (_number(den_number), den_unit or "")
        if denominator == ("1", ""):
            denominator = None
    return Amount((_number(number), unit), denominator, start, corrected)


def parse_amounts(text):
    """Amounts in text, with positions; denominators kept."""
    upper = str(text or "").upper()
    found = [_amount(*m.groups(), m.start()) for m in AMOUNT_RE.finditer(upper)]
    for match in CONFUSED_AMOUNT_RE.finditer(upper):
        number, unit = match.groups()
        if "O" in number:
            found.append(Amount((_number(number.replace("O", "0")), unit), None, match.start(), True))
    return sorted(found, key=lambda a: a.start)


def catalog_amount(strength):
    """Catalog strength ("38 mg/1", "200 mg/5mL") as an Amount, or None."""
    amounts = [a for a in parse_amounts(strength) if not a.corrected]
    return amounts[0] if amounts else None


def _name_pattern(name):
    words = []
    for word in ingredient_key(name).split():
        options = [word] + _REVERSE_SYNONYMS.get(word, [])
        words.append("(?:" + "|".join(re.escape(o) for o in options) + ")")
    return re.compile(r"(?<![A-Z0-9])" + r"[^A-Z0-9]+".join(words) + r"(?![A-Z0-9])")


def associate(text, names, max_gap=MAX_GAP):
    """(names present in text, {name: [Amount]}) for one observation.

    An amount belongs to the closest ingredient name ending before it, if the
    gap is at most max_gap characters. Names contained in a longer matched
    name are ignored.
    """
    upper = str(text or "").upper()
    spans = []
    for name in names:
        spans += [(m.start(), m.end(), name) for m in _name_pattern(name).finditer(upper)]
    spans = [s for s in spans
             if not any(o is not s and o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0]) > (s[1] - s[0])
                        for o in spans)]
    spans.sort()
    owned = {}
    for amount in parse_amounts(upper):
        before = [s for s in spans if s[1] <= amount.start]
        if before and amount.start - before[-1][1] <= max_gap:
            owned.setdefault(before[-1][2], []).append(amount)
    return {s[2] for s in spans}, owned


@dataclass
class GuardReport:
    applied: bool                     # False when the result was not VERIFIED
    contradictions: List[str] = field(default_factory=list)
    unassociated: List[str] = field(default_factory=list)
    associated: List[str] = field(default_factory=list)

    @property
    def ok(self):
        return not (self.contradictions or self.unassociated)

    def reason(self):
        parts = []
        if self.contradictions:
            parts.append("label text pairs an ingredient with a different amount: " + "; ".join(self.contradictions))
        if self.unassociated:
            parts.append("ingredient-to-strength association not read for this combination: "
                         + ", ".join(self.unassociated))
        return "; ".join(parts)


def strength_association_check(ocr_results, result, min_confidence=MIN_CONFIDENCE,
                               verify_confidence=VERIFY_CONFIDENCE, require_pairing=True, max_gap=MAX_GAP,
                               allow_shared_lines=False):
    """GuardReport for a MatchResult and the OCR results it was made from.

    allow_shared_lines: also accept an amount positionally owned by the
    ingredient in an observation that names other candidate ingredients
    ("Acetaminophen 325 mg Dextromethorphan HBr 10 mg"). Off by default, as in
    3c99f90; measured as a variant in research/fusion_study.py.
    """
    if getattr(result, "status", None) != Status.VERIFIED or not result.candidates:
        return GuardReport(applied=False)
    ingredients = [(name, strength) for name, strength in result.candidates[0].ingredients]
    names = [name for name, _ in ingredients]
    rows = [(str(r.get("text", "")), float(r.get("confidence", 0.0))) for r in ocr_results or []]
    parsed = [(text, confidence, *associate(text, names, max_gap)) for text, confidence in rows
              if confidence >= min_confidence]

    report = GuardReport(applied=True)
    for name, strength in ingredients:
        expected = catalog_amount(strength)
        if expected is None:
            continue  # catalog lists no parseable strength; the matcher already blocks those
        for text, _, _, owned in parsed:
            # Any amount owned by the ingredient that differs from the catalog
            # amount is a contradiction, even if the catalog amount is also
            # present ("Ibuprofen 38 mg 200 mg"). Conservative: this can only
            # downgrade.
            amounts = owned.get(name, [])
            if any(a.numerator != expected.numerator for a in amounts):
                report.contradictions.append(f"{name} read as {text.strip()!r}, catalog {strength}")

        paired = any(confidence >= verify_confidence and (present == {name} or allow_shared_lines)
                     and any(not a.corrected and a.full == expected.full for a in owned.get(name, []))
                     for _, confidence, present, owned in parsed)
        if paired:
            report.associated.append(f"{name} {strength}")
        elif require_pairing and len(ingredients) > 1 and result.level == Level.FORMULATION:
            report.unassociated.append(f"{name} {strength}")
    return report


def guard_result(ocr_results, result, **options):
    """(MatchResult, GuardReport). The result is unchanged unless the check
    fails, in which case a VERIFIED result becomes UNCERTAIN/NONE."""
    report = strength_association_check(ocr_results, result, **options)
    if not report.applied or report.ok:
        return result, report
    reason = report.reason() + f" (matcher alone: VERIFIED/{result.level.value})"
    return dataclasses.replace(result, status=Status.UNCERTAIN, level=Level.NONE, package=None,
                               reason=reason), report


# Guard modes, chosen with the VA_STRENGTH_GUARD environment variable:
#   contradiction  rule 1 only (default)
#   strict         rules 1 and 2; also blocks a combination product whose amounts
#                  were not each read next to their ingredient
#   off            matcher result unchanged (behaviour before this module)
# Why contradiction is the default (2026-12-06 measurements, all SYNTHETIC or
# unreviewed): on perfect synthetic text of 400 combination formulations, both
# modes blocked all 284 swapped-strength VERIFIED results; strict also turned 432
# correct VERIFIED results (names and amounts on separate or shared lines) into
# UNCERTAIN, and blocked 3 results where one amount was never read. On 990 real
# EasyOCR outputs of DailyMed label artwork neither mode changed any result.
GUARD_MODES = ("contradiction", "strict", "off")
DEFAULT_GUARD_MODE = "contradiction"
FALLBACK_GUARD_MODE = "strict"   # an unrecognised value gets the most cautious mode


def resolve_guard_mode(value=None):
    """Guard mode from value or VA_STRENGTH_GUARD (None/unset -> default, True -> default,
    False -> off). An unrecognised value gets the most cautious mode; main.py rejects
    one at start-up before the camera opens."""
    if value is None:
        value = os.environ.get("VA_STRENGTH_GUARD", DEFAULT_GUARD_MODE)
    if value is True:
        value = DEFAULT_GUARD_MODE
    if value is False:
        value = "off"
    value = str(value).strip().lower() or DEFAULT_GUARD_MODE
    return value if value in GUARD_MODES else FALLBACK_GUARD_MODE


def apply_guard(ocr_results, result, mode=None, **options):
    """guard_result() under a mode; returns (MatchResult, GuardReport or None)."""
    mode = resolve_guard_mode(mode)
    if mode == "off":
        return result, None
    return guard_result(ocr_results, result, require_pairing=(mode == "strict"), **options)
