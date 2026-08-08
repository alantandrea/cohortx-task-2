"""Build per-criterion training pairs (input criterion text -> target triples).

Alignment strategy (robust to segmentation/count mismatches):
  - Segment the raw text into criteria (segment.py).
  - Classify GT triples: scaffold (skeleton) vs content (everything else).
  - Assign each content triple to the segmented criterion whose text best
    overlaps the triple's object/subject/predicate words. Direct
    "Inclusion/Exclusion Criterion N" triples are matched within their own
    section; nested entity triples match across the whole text.
  - Emit (input, target) where target serializes the assigned triples, with the
    "... Criterion N" subject abstracted to the placeholder "Criterion" so the
    model never has to learn the (post-processable) numbering.

Target line format:  SUBJECT ||| PREDICATE ||| OBJECT   (one triple per line)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .segment import Criterion, segment
from .triples import parse_row

SCAFFOLD_PREDS = {"has inclusion criteria", "has exclusion criteria", "includes criterion"}
# Abstract criterion-node subjects to the placeholder so the model never has to
# learn the (post-processable) numbering. The optional leading words match the
# COHORT/ARM prefix the GT uses on multi-arm trials ("CCTA Inclusion Criterion 2",
# "General Exclusion Criterion 1", "CRC"/"IPF"/"PSC"/"Healthy Control" ...). Without
# this, those 3 multi-arm rows trained the model to emit the literal prefix, which it
# then MEMORIZED ("CRC"×42, "IPF"×17) and bled onto unrelated test trials (10/21/34) —
# content attached to an undeclared cohort-prefixed node, orphaning it and leaving the
# real bare "Inclusion/Exclusion Criterion N" node empty. Abstracting the prefix makes
# the model's output consistent with the (arm-blind) scaffold assemble.py emits.
# NOTE: this NARROW form is the version that trained the shipped 0.80-class model
# (2026-06-28). The later broadened form (which also abstracts cohort-prefixed
# subjects) was measured to REGRESS the LB (0.80->0.69 on retrain) and must NOT be
# used for training-reproduction. Only affects TRAINING targets; not used at inference.
CRIT_SUBJECT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion \d+$", re.I)
PLACEHOLDER = "Criterion"
TGT_DELIM = " ||| "

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "in", "with", "and", "or", "for", "patients",
         "patient", "who", "is", "are", "be", "as", "at", "by", "from", "that"}


def _content_tokens(s: str) -> set:
    return {w for w in _WORD.findall((s or "").lower()) if w not in _STOP and len(w) > 1}


def _overlap(triple_text: str, seg_text: str) -> float:
    """Containment of triple words within the segment (how much of the triple's
    vocabulary the segment covers)."""
    tt = _content_tokens(triple_text)
    if not tt:
        return 0.0
    st = _content_tokens(seg_text)
    return len(tt & st) / len(tt)


@dataclass
class Example:
    input: str
    target: str
    row_id: int


def classify_triples(triples) -> Tuple[list, list]:
    """Split into (scaffold, content) triples."""
    scaffold, content = [], []
    for t in triples:
        s, p, o = t
        if p in SCAFFOLD_PREDS or s == "Study":
            scaffold.append(t)
        else:
            content.append(t)
    return scaffold, content


def _triple_section(triple) -> Optional[str]:
    s = triple[0]
    if s.lower().startswith("inclusion criterion"):
        return "INCLUSION"
    if s.lower().startswith("exclusion criterion"):
        return "EXCLUSION"
    return None  # nested entity triple — section unknown a priori


def format_input(section: str, text: str, context: str = "") -> str:
    # Optional whole-trial CONTEXT (COHORTX_PC_CONTEXT=1) gives the per-criterion
    # model the surrounding trial so it can word triples as well as the e2e model
    # (which sees the whole trial and scores ~0.916 content vs per-criterion 0.90).
    if context and os.environ.get("COHORTX_PC_CONTEXT") == "1":
        ctx = " ".join(context.split())[:1200]  # bound length
        return f"extract triples | trial: {ctx} | {section} criterion: {text}"
    return f"extract triples | {section} | {text}"


def _abstract_subject(s: str) -> str:
    return PLACEHOLDER if CRIT_SUBJECT_RE.match(s) else s


def serialize_target(triples) -> str:
    lines = [TGT_DELIM.join((_abstract_subject(s), p, o)) for s, p, o in triples]
    return "\n".join(lines)


def build_examples(struct: str, raw: str, row_id: int = -1) -> List[Example]:
    crits: List[Criterion] = segment(raw)
    if not crits:
        return []
    _, content = classify_triples(parse_row(struct))

    # Assign each content triple to its best-overlapping segment. Triples that
    # match nothing (~3.2%) are intentionally dropped from training targets:
    # forcing them onto a best-guess segment was measured to add noise and hurt.
    buckets: List[list] = [[] for _ in crits]
    for tr in content:
        sec = _triple_section(tr)
        triple_text = f"{tr[0]} {tr[2]}" if sec is None else tr[2]
        best_i, best_score = -1, 0.0
        for i, c in enumerate(crits):
            if sec is not None and c.section != sec:
                continue
            sc = _overlap(triple_text, c.text)
            if sc > best_score:
                best_score, best_i = sc, i
        if best_i >= 0 and best_score > 0.0:
            buckets[best_i].append(tr)

    examples: List[Example] = []
    for c, bucket in zip(crits, buckets):
        examples.append(Example(
            input=format_input(c.section, c.text, context=raw),
            target=serialize_target(bucket),
            row_id=row_id,
        ))
    return examples
