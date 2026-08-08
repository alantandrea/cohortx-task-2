"""Fix A — balanced assembler. Same scaffold/format as cohortx.assemble, but when
a row exceeds the triple cap, the content budget is allocated FAIRLY across
inclusion and exclusion (one-per-criterion first, section-interleaved) instead of
trimming the trailing (always-exclusion) tail.

Guarantees:
  - never empties a criterion that generated content, as long as budget >= #criteria
  - on oversized rows (budget < #criteria) both sections degrade equally (interleave)
  - count-preserving: a no-op vs cohortx.assemble on any row under the cap
`src/cohortx` is not modified.
"""
from itertools import zip_longest
from cohortx.triples import format_row
from cohortx.prepare import PLACEHOLDER

INC_SET = "Inclusion Criteria Set"
EXC_SET = "Exclusion Criteria Set"
MAX_ROW_TRIPLES = 110


def _interleave(criteria):
    inc = [i for i, c in enumerate(criteria) if c.section == "INCLUSION"]
    exc = [i for i, c in enumerate(criteria) if c.section == "EXCLUSION"]
    order = []
    for a, b in zip_longest(inc, exc):
        if a is not None:
            order.append(a)
        if b is not None:
            order.append(b)
    return order


def assemble_balanced(criteria, per_crit_triples):
    """criteria: list of Criterion; per_crit_triples: aligned list of [(s,p,o), ...]
    (placeholder subject 'Criterion' allowed). Returns the structured row text.
    """
    triples = []
    if any(c.section == "INCLUSION" for c in criteria):
        triples.append(("Study", "has inclusion criteria", INC_SET))
    if any(c.section == "EXCLUSION" for c in criteria):
        triples.append(("Study", "has exclusion criteria", EXC_SET))

    counters = {"INCLUSION": 0, "EXCLUSION": 0}
    meta = {"INCLUSION": (INC_SET, "Inclusion"), "EXCLUSION": (EXC_SET, "Exclusion")}
    names = []
    for c in criteria:
        counters[c.section] += 1
        set_name, label = meta[c.section]
        name = f"{label} Criterion {counters[c.section]}"
        names.append(name)
        triples.append((set_name, "includes criterion", name))

    # resolve placeholder subjects to the criterion name
    resolved = []
    for ts, name in zip(per_crit_triples, names):
        resolved.append([(name if s == PLACEHOLDER else s, p, o) for (s, p, o) in ts])

    all_content = [t for rr in resolved for t in rr]  # criterion order
    if len(triples) + len(all_content) <= MAX_ROW_TRIPLES:
        # under cap -> append in natural order: BYTE-IDENTICAL to cohortx.assemble
        triples += all_content
    else:
        # over cap -> balance the budget so the (always-exclusion) tail isn't trimmed
        budget = MAX_ROW_TRIPLES - len(triples)
        used = [0] * len(resolved)
        content = []
        # round 1: one triple per criterion, section-interleaved (fair under starvation)
        for r in _interleave(criteria):
            if budget <= 0:
                break
            if resolved[r]:
                content.append(resolved[r][0])
                used[r] = 1
                budget -= 1
        # round 2: fill the remainder in natural order (no criterion can be emptied now)
        for r, rr in enumerate(resolved):
            k = used[r]
            while k < len(rr) and budget > 0:
                content.append(rr[k])
                k += 1
                budget -= 1
        triples += content

    seen, uniq = set(), []
    for t in triples:
        if t not in seen and all(f.strip() for f in t):
            seen.add(t)
            uniq.append(t)
    return format_row(uniq)
