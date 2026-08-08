"""Stage 4 — parse a structured-text row into typed triples + structural flags.
Mirrors the official wire format ( " — " field delim, blank-line triple sep,
double-quoted fields ). Flags empty criteria and malformed blocks.
"""
import re

FIELD = " — "
SEP = "\n\n"
SCAFFOLD_PREDS = {"has inclusion criteria", "has exclusion criteria", "includes criterion"}
_CRIT = re.compile(r"^(Inclusion|Exclusion) Criterion (\d+)$", re.I)


def parse_row(struct):
    """-> (declared, content, malformed)
    declared = list of criterion-node names (objects of 'includes criterion')
    content  = list of (subject, predicate, object) content triples
    malformed = list of blocks that did not split into exactly 3 fields
    """
    declared, content, malformed = [], [], []
    for block in str(struct).split(SEP):
        block = block.strip()
        if not block:
            continue
        parts = block.split(FIELD)
        if len(parts) != 3:
            malformed.append(block[:120])
            continue
        s, p, o = (x.strip().strip('"').strip() for x in parts)
        if p == "includes criterion":
            declared.append(o)
        elif s == "Study":
            continue
        elif not (s and p and o):
            malformed.append(block[:120])
        else:
            content.append((s, p, o))
    return declared, content, malformed


def empty_criteria(declared, content):
    """Declared criterion nodes that carry no content triple."""
    filled = {s for s, _, _ in content}
    return [d for d in declared if d not in filled]


def crit_index(subject):
    """'Inclusion Criterion 3' -> ('INCLUSION', 3); else None (nested entity)."""
    m = _CRIT.match(subject)
    return (m.group(1).upper(), int(m.group(2))) if m else None
