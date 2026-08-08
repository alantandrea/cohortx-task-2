"""Full literal-fidelity checker (deterministic). A triple's object must not
introduce a LITERAL that is absent from the source: numbers, dates, units,
percentages, comparators. Catches confabulation (trial_31 "9mm", trial_43 "18").

Returns a list of offending literals; empty list == clean.
"""
import re

_NUM = re.compile(r"\d+(?:\.\d+)?")
_UNIT = re.compile(r"\b(?:mg|kg|g|ml|dl|l|mmol|mol|mm|cm|mmhg|gy|weeks?|months?|years?|days?|hours?|mm3|cells|ng|mcg|iu)\b", re.I)
_PCT = re.compile(r"\d+(?:\.\d+)?\s*%")
_CMP = re.compile(r"(?:>=|<=|≥|≤|>|<)")
_MONTH = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)


def _norm(t):
    return (t or "").replace(",", "").lower()


def _nums(t):
    return set(_NUM.findall(_norm(t)))


def _units(t):
    return set(u.lower() for u in _UNIT.findall(t or ""))


def _months(t):
    return set(m[:3].lower() for m in _MONTH.findall(t or ""))


def literal_offenses(obj, source):
    """Literals in `obj` absent from `source` = confabulation. Only the PROVEN,
    low-false-positive signals: NUMBERS, DATES(months), PERCENTAGES.

    Comparators (">=" vs "at least") and bare units are phrasing-sensitive and
    were dropped — a test proved they false-positive on equivalent wording, which
    would wrongly delete valid content. Units are surfaced separately as telemetry
    only (see unit_mismatch), never as a drop signal.
    """
    off = []
    snum, smon = _nums(source), _months(source)
    for n in _nums(obj):
        if n not in snum:
            off.append(f"num:{n}")
    for m in _months(obj):
        if m not in smon:
            off.append(f"month:{m}")
    if _PCT.search(obj or "") and "%" not in (source or ""):
        off.append("pct")
    return off


def unit_mismatch(obj, source):
    """Telemetry only: units in obj not in source (noisy — do NOT drop on this)."""
    return sorted(_units(obj) - _units(source))
