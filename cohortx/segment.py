"""Segment raw eligibility-criteria text into inclusion/exclusion criteria.

Shared by training-data preparation and inference. The segmenter is rule-based
(legitimate pre-processing around the trained model); it splits the text into
sections, then into individual criteria on numbered/bulleted list markers.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Literal

Section = Literal["INCLUSION", "EXCLUSION"]


@dataclass
class Criterion:
    section: Section
    text: str
    index: int  # 1-based position within its section
    # --- audit metadata (additive, non-behavioural) ----------------------- #
    # Best-effort character span of this criterion in the ORIGINAL raw text
    # (None when the normalized text cannot be located, e.g. heavily reflowed).
    start_char: int | None = None
    end_char: int | None = None
    # Chunking-provenance flags for the audit: e.g. "enumeration split applied",
    # "newline fallback (no list markers)", "only exclusion header found".
    warnings: list[str] | None = None


_INC_HDR = re.compile(r"inclusion\s+criteria", re.I)
_EXC_HDR = re.compile(r"exclusion\s+criteria", re.I)
# Line-leading list markers: "1.", "1)", "-", "*", bullet glyphs, "a.", "i."
_MARKER = re.compile(
    r"^\s*(?:\d{1,2}[\.\)]|[a-z][\.\)]|[\*\-•‣●▪·o])\s+",
    re.M | re.I,
)
_WS = re.compile(r"[ \t]+")

# --- enumeration splitting -------------------------------------------------- #
# The ground truth often decomposes a single bullet that contains a list
# ("A, B, and C") into separate criteria. We split on list delimiters, but
# protect example lists (kept by GT as sub-triples) and numbers.
SPLIT_ENUMERATIONS = True
# Minimum number of list items required to split a clause into separate criteria.
# Configurable via env var for sweeping (default 3 = only split genuine lists).
_ENUM_MIN = int(os.environ.get("COHORTX_ENUM_MIN", "3"))
# comma+space, semicolon, " and ", " or " — comma+SPACE avoids "50,000" / "1,234".
_ENUM_DELIM = re.compile(r"\s*;\s*|,\s+|\s+and\s+|\s+or\s+", re.I)
# If a clause introduces examples, keep it whole (GT emits example sub-triples).
_EXAMPLE_MARK = re.compile(r"\b(such as|including|e\.g\.|i\.e\.|for example|like)\b", re.I)
_HAS_WORD = re.compile(r"[A-Za-z]{3,}")

# Coordination-aware splitting (COHORTX_NO_FRAGMENTS=1): refuse to split an
# enumeration when any resulting piece is a FRAGMENT that lost its semantic head
# ("respectively", "50 to 75 years", "> 75 years"). Such shrapnel becomes empty /
# garbage criteria -> 18% empty training targets -> model learns to under-generate.
# Keeping the clause whole lets the model emit triples WITH context. Train+inference
# must agree on this flag.
_NO_FRAGMENTS = os.environ.get("COHORTX_NO_FRAGMENTS") == "1"
_FRAG_STOP = set((
    "to and or of for with the a an at least most more less than greater equal "
    "older younger above below over under within per each between not no any as "
    "is are was were be following prior after before"
).split())
_UNIT_RE = re.compile(
    r"years?|months?|weeks?|days?|hrs?|hours?|mins?|mg|mcg|ug|ng|pg|ml|dl|kg|lbs?|"
    r"mmol|mol|mmhg|cm|mm|percent|iu|bpm|pts?", re.I)
_CONNECTIVE_RE = re.compile(r"(respectively|i\.e\.?|e\.g\.?|etc\.?|and|or|nor|but)\.?", re.I)


def _is_fragment(p: str) -> bool:
    """True if a split-off piece lost its head: a pure connective, or only
    numbers/units/comparators/stopwords with no standalone clinical content word."""
    p = p.strip()
    if not p:
        return True
    if _CONNECTIVE_RE.fullmatch(p):
        return True
    real = [t for t in re.findall(r"[a-z]+", p.lower())
            if len(t) >= 3 and t not in _FRAG_STOP and not _UNIT_RE.fullmatch(t)]
    return len(real) == 0


# Measurement-aware split (COHORTX_MEAS_SPLIT=1): the per-criterion model
# under-decomposes parallel quantified lists (lab panels, vitals) because em6
# leaves their <6 items whole, so the model rarely trained on multi-triple
# targets and emits one triple for the whole panel. Splitting ONLY parallel
# quantified lists (every item carries its own number, none inside parentheses)
# into separate criteria plays to the model's 1-triple-per-criterion strength
# without touching prose/example lists. Must match between train and inference.
_MEAS_SPLIT = os.environ.get("COHORTX_MEAS_SPLIT") == "1"
_MEAS_DELIM_TOK = re.compile(r"(\(|\)|\s*;\s*|,\s+|\s+and\s+|\s+or\s+)", re.I)
_MEAS_DELIM_ONLY = re.compile(r"\s*;\s*|,\s+|\s+and\s+|\s+or\s+", re.I)
_DIGIT = re.compile(r"\d")


def _split_parallel_measurements(clause: str) -> List[str]:
    """Split a clause that is a list of parallel QUANTIFIED items, else [clause].
    Splits only at paren-depth 0; every resulting piece must contain a digit and
    a >=3-letter word (so each item is an independent measurement)."""
    if len(clause) < 14:
        return [clause]
    pieces, buf, depth = [], [], 0
    for tok in _MEAS_DELIM_TOK.split(clause):
        if tok == "(":
            depth += 1; buf.append(tok)
        elif tok == ")":
            depth = max(0, depth - 1); buf.append(tok)
        elif depth == 0 and _MEAS_DELIM_ONLY.fullmatch(tok or ""):
            pieces.append("".join(buf)); buf = []
        else:
            buf.append(tok)
    if buf:
        pieces.append("".join(buf))
    pieces = [p.strip(" :;-•\t") for p in pieces]
    pieces = [p for p in pieces if len(p) >= 3 and _HAS_WORD.search(p)]
    if len(pieces) < 2 or not all(_DIGIT.search(p) for p in pieces):
        return [clause]
    return pieces


def _split_enumerations(clause: str) -> List[str]:
    if not SPLIT_ENUMERATIONS:
        return [clause]
    if _EXAMPLE_MARK.search(clause):
        return [clause]
    pieces = [p.strip(" :;-•\t") for p in _ENUM_DELIM.split(clause)]
    pieces = [p for p in pieces if len(p) >= 3 and _HAS_WORD.search(p)]
    # Only split genuine lists (>=3 items). Short "A and B" conjunctions are
    # kept together — GT typically keeps those as one criterion with sub-triples.
    if len(pieces) >= _ENUM_MIN:
        # Coordination-aware: don't split if it would create headless fragments.
        if not (_NO_FRAGMENTS and any(_is_fragment(p) for p in pieces)):
            return pieces
    # Otherwise, optionally split a parallel-measurement list (lab panel/vitals).
    if _MEAS_SPLIT:
        return _split_parallel_measurements(clause)
    return [clause]


def _split_sections(text: str) -> tuple[str, str]:
    """Return (inclusion_block, exclusion_block). Either may be empty."""
    t = (text or "").replace("\r", "")
    inc_m = _INC_HDR.search(t)
    exc_m = _EXC_HDR.search(t)
    inc_i = inc_m.start() if inc_m else -1
    exc_i = exc_m.start() if exc_m else -1
    if inc_i == -1 and exc_i == -1:
        # No headers: treat the whole thing as inclusion.
        return t, ""
    if exc_i == -1:
        return t[inc_i:], ""
    if inc_i == -1:
        return "", t[exc_i:]
    if inc_i < exc_i:
        return t[inc_i:exc_i], t[exc_i:]
    return t[inc_i:], t[exc_i:inc_i]


def _strip_header(block: str) -> str:
    block = _INC_HDR.sub(" ", block, count=1)
    block = _EXC_HDR.sub(" ", block, count=1)
    # Drop a leading "criteria for ... enrollment" style remnant up to first marker.
    return block


def _segment_block_prov(block: str) -> List[tuple[str, str, set]]:
    """Provenance-carrying segmenter: returns (criterion_text, parent_clause, flags)
    per criterion. The produced criterion TEXTS are identical to _segment_block —
    this only records WHERE each piece came from (its pre-split parent clause) and
    HOW it was produced (flags), for the audit. No behavioural change."""
    if not block or not block.strip():
        return []
    block = _strip_header(block)
    parts = _MARKER.split(block)
    out: List[tuple[str, str, set]] = []
    for p in parts:
        p = _WS.sub(" ", p.replace("\n", " ")).strip(" :;-•\t")
        if len(p) < 4:
            continue
        low = p.lower()
        if low.startswith(("inclusion criteria", "exclusion criteria")):
            continue
        pieces = _split_enumerations(p)
        split = len(pieces) > 1
        for piece in pieces:
            flags = {"enumeration split applied"} if split else set()
            out.append((piece, p, flags))
    # If no markers found, fall back to splitting on newlines / sentences.
    if not out:
        for line in re.split(r"[\n;]+", block):
            line = _WS.sub(" ", line).strip()
            if len(line) >= 4 and not line.lower().startswith(
                ("inclusion criteria", "exclusion criteria")
            ):
                pieces = _split_enumerations(line)
                split = len(pieces) > 1
                for piece in pieces:
                    flags = {"newline fallback (no list markers)"}
                    if split:
                        flags.add("enumeration split applied")
                    out.append((piece, line, flags))
    return out


def _segment_block(block: str) -> List[str]:
    """Back-compat wrapper: the criterion texts only (unchanged behaviour)."""
    return [t for (t, _parent, _flags) in _segment_block_prov(block)]


def _section_flags(text: str) -> set:
    """Document-level chunking warnings about how the inclusion/exclusion split went."""
    t = (text or "").replace("\r", "")
    inc = _INC_HDR.search(t)
    exc = _EXC_HDR.search(t)
    f: set = set()
    if not inc and not exc:
        f.add("no section headers found (treated all as inclusion)")
    elif inc and not exc:
        f.add("only inclusion header found")
    elif exc and not inc:
        f.add("only exclusion header found")
    elif inc and exc and exc.start() < inc.start():
        f.add("exclusion section precedes inclusion")
    return f


def _find_span(text: str, needle: str) -> tuple[int | None, int | None]:
    """Best-effort character span of a (whitespace-normalized) criterion in the raw
    text. Whitespace-flexible so reflowed bullets still match. None if not found."""
    if not text or not needle:
        return None, None
    toks = needle.split()
    if toks:
        try:
            pat = re.compile(r"\s+".join(re.escape(w) for w in toks), re.I)
            m = pat.search(text)
            if m:
                return m.start(), m.end()
        except re.error:
            pass
    i = text.find(needle)
    return (i, i + len(needle)) if i >= 0 else (None, None)


def segment(text: str) -> List[Criterion]:
    """Segment raw criteria text into an ordered list of Criterion objects.

    The (section, text, index) outputs are unchanged; start_char/end_char/warnings
    are additive audit metadata."""
    inc_block, exc_block = _split_sections(text)
    sflags = _section_flags(text)
    out: List[Criterion] = []
    for sect, block in (("INCLUSION", inc_block), ("EXCLUSION", exc_block)):
        for i, (ctext, _parent, flags) in enumerate(_segment_block_prov(block), start=1):
            s, e = _find_span(text or "", ctext)
            warns = sorted(sflags | flags) or None
            out.append(Criterion(sect, ctext, i, start_char=s, end_char=e, warnings=warns))
    return out


def segment_provenance(text: str) -> List[dict]:
    """Audit view of segment(): each item also reports its parent clause (the
    pre-enumeration-split source clause). Does not affect segment()."""
    inc_block, exc_block = _split_sections(text)
    sflags = _section_flags(text)
    out: List[dict] = []
    for sect, block in (("INCLUSION", inc_block), ("EXCLUSION", exc_block)):
        for i, (ctext, parent, flags) in enumerate(_segment_block_prov(block), start=1):
            s, e = _find_span(text or "", ctext)
            out.append({
                "section": sect, "index": i, "text": ctext, "parent": parent,
                "start_char": s, "end_char": e, "warnings": sorted(sflags | flags),
            })
    return out
