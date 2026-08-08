"""Deterministic repair — NO model, so it structurally cannot hallucinate.

When a criterion's generated content is all-bleed / confabulated (nothing grounded
in THIS source), we do not keep the hallucination and we do not empty the slot.
Instead we EXTRACT the fact straight from the source criterion text and emit a
source-grounded triple. Object = the source clause (verbatim, lightly trimmed);
predicate = a section-appropriate default. The object is literally the source, so
it always passes grounding.
"""
import re

_CLEAN = re.compile(r"^\s*(?:\d+[\.\)]|[a-z][\.\)]|[-*•])\s*", re.I)
_WS = re.compile(r"\s+")


def _clean_clause(text):
    t = _CLEAN.sub("", (text or "").strip())
    t = _WS.sub(" ", t).strip(" .;:-")
    return t[:200]  # bound length


def extractive_triple(criterion):
    """Return a deterministic (subject, predicate, object) built from the source
    criterion text. subject = placeholder 'Criterion'; object = the source clause.
    """
    obj = _clean_clause(criterion.text)
    if not obj:
        return None
    pred = "excludes patients with" if criterion.section == "EXCLUSION" else "criterion"
    return ("Criterion", pred, obj)
