"""Parsing and formatting of the triple-based representation.

Exact wire format (verified against Task_2.xlsx):
  - field delimiter : space + EM DASH (U+2014) + space  -> " — "
  - triple separator: a blank line                       -> "\n\n"
  - each field is wrapped in straight double quotes

A "row" is the full structured text for one clinical trial.
A "triple" is (subject, predicate, object).
"""
from __future__ import annotations

from typing import List, Tuple

Triple = Tuple[str, str, str]

EM_DASH = "—"
FIELD_DELIM = f" {EM_DASH} "   # " — "
TRIPLE_SEP = "\n\n"


def _strip_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s.strip()


def parse_row(text: str) -> List[Triple]:
    """Parse one structured-text row into a list of (s, p, o) triples.

    Mirrors the organizers' parse: split on the blank-line separator, then
    split each block on the em-dash delimiter. Robust to ground-truth noise:
    blocks that do not split into exactly 3 fields are skipped (e.g. stray
    "Inclusion Criteria:" headers found in a handful of training rows).
    """
    if text is None:
        return []
    triples: List[Triple] = []
    for block in str(text).split(TRIPLE_SEP):
        block = block.strip()
        if not block:
            continue
        parts = block.split(FIELD_DELIM)
        if len(parts) != 3:
            continue
        s, p, o = (_strip_quotes(p) for p in parts)
        triples.append((s, p, o))
    return triples


def parse_row_raw(text: str) -> List[List[str]]:
    """Parse exactly as the scorer does: keep every block, pad/truncate to 3
    fields, do NOT strip quotes. Used to match the official metric's behaviour
    where a malformed triple still occupies a row in the cost matrix.
    """
    rows: List[List[str]] = []
    if text is None:
        return rows
    for block in str(text).split(TRIPLE_SEP):
        block = block.strip()
        if not block:
            continue
        parts = [p.strip() for p in block.split(FIELD_DELIM)]
        parts = (parts + ["", "", ""])[:3]
        rows.append(parts)
    return rows


def format_triple(t: Triple) -> str:
    s, p, o = t
    return f'"{s}"{FIELD_DELIM}"{p}"{FIELD_DELIM}"{o}"'


def format_row(triples: List[Triple]) -> str:
    """Format a list of triples into the exact submission text for one trial."""
    return TRIPLE_SEP.join(format_triple(t) for t in triples)
