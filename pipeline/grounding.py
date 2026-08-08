"""Evidence/grounding detector (deterministic, RapidFuzz).
Per fix-plan.md: match windows in order criterion-local -> section -> full trial.
FLAGS only — never deletes. Conservative thresholds to avoid false alarms.
"""
from rapidfuzz import fuzz


def _score(obj, window):
    return fuzz.partial_ratio(obj.lower(), window.lower()) if window else 0.0


def check(obj, local, section, trial, local_thr=72, far_thr=90, misattr_local=55):
    """Return (status, reason, score, evidence_window).
    status in PASS | UNGROUNDED | MISATTRIBUTED.
    - local match >= local_thr           -> PASS (grounded in its own criterion)
    - nothing matches anywhere (< far)   -> UNGROUNDED  (bleed / hallucination)
    - grounded far away but not local     -> MISATTRIBUTED (right words, wrong criterion)
    """
    ls = _score(obj, local)
    ss = _score(obj, section)
    ts = _score(obj, trial)
    far = max(ss, ts)
    if ls >= local_thr:
        return ("PASS", f"grounded local={ls:.0f}", ls, local)
    if far < far_thr:
        return ("UNGROUNDED", f"no span (local={ls:.0f} far={far:.0f})", far, None)
    if ls < misattr_local:
        win = section if ss >= ts else "trial"
        return ("MISATTRIBUTED", f"local={ls:.0f} but far={far:.0f}", far, win)
    return ("PASS", f"grounded far={far:.0f}", far, None)
