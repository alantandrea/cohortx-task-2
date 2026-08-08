"""Assemble per-criterion model outputs into the official triple format.

Given the raw criteria text and, for each segmented criterion, the model's
predicted triple lines ("SUBJECT ||| PREDICATE ||| OBJECT"), produce the full
structured-text submission for one trial:

  - emit the scaffold using the majority training convention ("... Criteria Set")
  - replace the "Criterion" placeholder subject with "Inclusion/Exclusion
    Criterion N" (N = the criterion's position within its section)
  - keep nested entity triples (real subjects) as-is.

`predictions` is aligned 1:1 with the flat criterion list returned by
`segment()` (inclusion criteria first, then exclusion, in order).
"""
from __future__ import annotations

import os
from typing import List, Sequence, Tuple

from .prepare import PLACEHOLDER, TGT_DELIM
from .segment import Criterion
from .triples import Triple, format_row

INC_SET = "Inclusion Criteria Set"
EXC_SET = "Exclusion Criteria Set"

# Safety cap: the official grader errors on pathologically large rows (a
# non-instruct per-criterion model can over-generate). GT max is ~104 triples,
# so cap comfortably above the natural range and trim trailing content.
MAX_ROW_TRIPLES = 110


def parse_prediction(text: str) -> List[Tuple[str, str, str]]:
    """Parse model output lines into (subject, predicate, object) tuples.

    Tolerant: skips blank lines and lines that don't yield exactly 3 fields.
    """
    out: List[Tuple[str, str, str]] = []
    delim = TGT_DELIM.strip()
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip().strip('"').strip() for p in line.split(delim)]
        if len(parts) == 3 and all(parts):
            out.append((parts[0], parts[1], parts[2]))
    return out


# A segmented criterion the model returns no content for becomes a dangling
# "includes criterion" edge with nothing under it. Measured: GT does this ~0/1116
# times; our pipeline did it 316/1287 times in the oracle ceiling (over-segmentation
# spawns phantom criteria). Each dangling edge is a pure scoring penalty (its only
# match is a free 1.0 IF GT happens to have a spare criterion edge; the excess beyond
# GT's count contribute 0 and inflate the denominator). With COHORTX_DROP_EMPTY=1 we
# drop criteria that yield zero content triples and renumber the survivors densely,
# so numbering stays 1..N with no gaps.
DROP_EMPTY = os.environ.get("COHORTX_DROP_EMPTY") == "1"


def assemble(criteria: Sequence[Criterion], predictions: Sequence[str]) -> str:
    """Build the full structured-text row from per-criterion predictions."""
    assert len(criteria) == len(predictions), "predictions must align with criteria"

    # Pre-parse content per criterion so we can drop empties before numbering.
    parsed: List[Tuple[Criterion, List[Tuple[str, str, str]]]] = [
        (c, parse_prediction(pred)) for c, pred in zip(criteria, predictions)
    ]
    if DROP_EMPTY:
        parsed = [(c, content) for c, content in parsed if content]

    kept = [c for c, _ in parsed]
    triples: List[Triple] = []
    if any(c.section == "INCLUSION" for c in kept):
        triples.append(("Study", "has inclusion criteria", INC_SET))
    if any(c.section == "EXCLUSION" for c in kept):
        triples.append(("Study", "has exclusion criteria", EXC_SET))

    # Per-section running index -> human label + set name.
    counters = {"INCLUSION": 0, "EXCLUSION": 0}
    meta = {"INCLUSION": (INC_SET, "Inclusion"), "EXCLUSION": (EXC_SET, "Exclusion")}

    crit_names: List[str] = []
    # First pass: scaffold "includes criterion" edges, in section order.
    for c in kept:
        counters[c.section] += 1
        set_name, label = meta[c.section]
        name = f"{label} Criterion {counters[c.section]}"
        crit_names.append(name)
        triples.append((set_name, "includes criterion", name))

    # Second pass: content triples per criterion.
    for (c, content), name in zip(parsed, crit_names):
        for s, p, o in content:
            subj = name if s == PLACEHOLDER else s
            triples.append((subj, p, o))

    # De-duplicate, preserve order, drop any triple with an empty field.
    seen, unique = set(), []
    for t in triples:
        if t not in seen and all(f.strip() for f in t):
            seen.add(t)
            unique.append(t)
    # Safety cap (scaffold comes first, so trimming drops trailing content only).
    return format_row(unique[:MAX_ROW_TRIPLES])
