"""Deterministic logic + literal-fidelity checks (regex).
- numeric-range satisfiability (e.g. "<40 AND >80" is impossible)
- number fidelity (numbers in the object must appear in the source)
First-pass flaggers; ambiguous cases escalate, never auto-delete.
"""
import re

_NUM = re.compile(r"\d+(?:\.\d+)?")
_LT = r"(?:less than|under|below|lower than|<|≤|<=)"
_GT = r"(?:more than|greater than|over|above|older than|>|≥|>=)"


def numbers_in(text):
    # strip thousands separators so "1,500" == "1500" (avoid false literal flags)
    return set(_NUM.findall((text or "").replace(",", "")))


def numeric_unsat(obj):
    """Flag an impossible AND-range. Catches trial_36 'age less than 40 and more than 80'."""
    o = (obj or "").lower()
    if " and " not in o:
        return None
    m = re.search(_LT + r"\s*(\d+(?:\.\d+)?).*?\band\b.*?" + _GT + r"\s*(\d+(?:\.\d+)?)", o)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if a <= b:
            return f"impossible: <{m.group(1)} AND >{m.group(2)}"
    m = re.search(_GT + r"\s*(\d+(?:\.\d+)?).*?\band\b.*?" + _LT + r"\s*(\d+(?:\.\d+)?)", o)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if a >= b:
            return f"impossible: >{m.group(1)} AND <{m.group(2)}"
    return None


def number_fidelity(obj, source_numbers):
    """Numbers in the object not present anywhere in the source = confabulation."""
    return [n for n in numbers_in(obj) if n not in source_numbers]


# --- Boolean / Temporal / Clinical-qualifier flags (mostly TELEMETRY) --------- #
# These detect subtle issues but are hard to ACT on deterministically (a dropped
# qualifier is a coverage loss the checker can't regenerate). Logged for the
# confidence band, not used to drop, except numeric_unsat which is a hard error.
_TEMPORAL = re.compile(r"\b(?:within|before|after|prior|current|history of|ongoing|recent|previous|past)\b", re.I)
_QUALIFIER = re.compile(r"\b(?:suspected|confirmed|active|resolved|controlled|uncontrolled|stable|unstable|acute|chronic)\b", re.I)
_BOOL = re.compile(r"\b(?:and|or|not|unless|except|only if)\b", re.I)


def cue_mismatch(obj, source, pattern):
    """A cue appears in the object but NOT anywhere in the source (added meaning)."""
    o = set(m.lower() for m in pattern.findall(obj or ""))
    s = set(m.lower() for m in pattern.findall(source or ""))
    return sorted(o - s)


def logic_flags(obj, source):
    """All logic/qualifier flags for one object (for telemetry + the hard drop)."""
    flags = []
    u = numeric_unsat(obj)
    if u:
        flags.append(("numeric_unsat", u))          # HARD error (impossible range)
    for kind, pat in (("temporal", _TEMPORAL), ("qualifier", _QUALIFIER), ("boolean", _BOOL)):
        mm = cue_mismatch(obj, source, pat)
        if mm:
            flags.append((kind, ",".join(mm)))       # telemetry (added cue not in source)
    return flags
