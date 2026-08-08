"""P1 post-process: apply the (already-built, already-proven) verify->drop->
extractive-repair ACT step to an EXISTING submission CSV. Laptop-only, no model,
no GPU. Deterministic and byte-diffable.

Replays exactly what run_pipeline_det.py does at inference time, but on the
triples already present in the shipped CSV:
  - map each content triple to its criterion-local source clause (like run_verify)
  - grounding.check + literal num/date + logic numeric_unsat  (same drop rules)
  - DROP UNGROUNDED / confabulated-number / impossible-range objects
  - if a criterion would be left empty -> replace with repair.extractive_triple
    (object pulled verbatim from the source clause; cannot hallucinate)
  - everything else (scaffold, nested, criterion count, clean triples) is UNTOUCHED
    -> rows with no flag are byte-identical.

  PYTHONPATH=src python new-development/postprocess_bleed.py IN.csv OUT.csv
"""
import sys, os, io, csv
from collections import defaultdict

csv.field_size_limit(10 ** 7)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # package root
sys.path.insert(0, HERE)
os.environ.setdefault("COHORTX_ENUM_MIN", "6")

import re
from cohortx.segment import segment
from cohortx.triples import FIELD_DELIM, TRIPLE_SEP, format_triple
from pipeline import grounding, literal, logic, repair
from pipeline.parse import crit_index

SCAFFOLD_PREDS = {"has inclusion criteria", "has exclusion criteria", "includes criterion"}

# Precision gate: only DROP a clear bleed, never a faithful paraphrase that merely
# fails fuzzy-grounding. True cross-trial bleeds score far < ~64 (they share no
# content with the trial); paraphrases land 65-90. Confabulated numbers/dates and
# impossible ranges are dropped regardless (independent, high-precision signals).
FAR_BLEED = 64

# Junk-repair guard: a source clause that is a preamble/connective fragment, not a
# real criterion. If the extractive repair would produce one of these, we do NOT
# inject it (and do NOT keep the hallucination either — we leave the row's criterion
# exactly as shipped: a no-op, strictly non-harmful).
_PREAMBLE = re.compile(
    r"^(?:were as follows|as follows|to be eligible|based on these factors"
    r"|determine whether|determine exclusion|may either|which may)\b", re.I)


def _clean_obj(obj):
    """Light cleanup of an extractive-repair clause: drop a trailing citation
    marker '(14)', a leading conjunction, and a stray unbalanced trailing ')'."""
    o = (obj or "").strip()
    o = re.sub(r"\s*\(\d+\)\s*$", "", o).strip()
    o = re.sub(r"^(?:or|and|but)\s+", "", o, flags=re.I).strip()
    if o.count(")") > o.count("("):
        o = o.rstrip(") ").strip()
    return o


def _clean_repair(obj):
    """True if the extractive-repair object is a real, standalone clause worth
    emitting. Rejects anchored preambles ('were as follows', 'to be eligible…')
    and lowercase single-word fragments torn from mid-sentence ('dose', 'anterior',
    'imaging'), but keeps capitalized standalone criteria ('Prisoners')."""
    if not obj:
        return False
    o = obj.strip()
    words = re.findall(r"[A-Za-z0-9]+", o)
    if not words:
        return False
    if o.endswith(":"):
        return False
    if _PREAMBLE.match(o):
        return False
    if len(words) == 1 and not o[:1].isupper():   # lowercase mid-sentence fragment
        return False
    return True


def _blocks(struct):
    """Ordered list of (s,p,o) for well-formed 3-field blocks; raw kept for malformed."""
    out = []
    for block in str(struct).split(TRIPLE_SEP):
        block = block.strip()
        if not block:
            continue
        parts = block.split(FIELD_DELIM)
        if len(parts) != 3:
            out.append(("RAW", block))
            continue
        s, p, o = (x.strip().strip('"').strip() for x in parts)
        out.append(("SPO", (s, p, o)))
    return out


def _drop(obj, local, section, source, snums):
    """High-precision ACT condition: clear cross-trial bleed (far < FAR_BLEED),
    confabulated number/date, or impossible numeric range. Faithful paraphrases
    that merely fail fuzzy-grounding (far >= FAR_BLEED) are NOT dropped."""
    st, _reason, _score, _ev = grounding.check(obj, local, section, source)
    far = max(grounding._score(obj, section), grounding._score(obj, source))
    lit = literal.literal_offenses(obj, source)
    num_date = any(x.startswith(("num:", "month:")) for x in lit)
    unsat = logic.numeric_unsat(obj) is not None
    if st == "UNGROUNDED" and far < FAR_BLEED:
        return "bleed"
    if num_date:
        return "confab-num/date"
    if unsat:
        return "impossible-range"
    return None


def process_row(source, struct, stats):
    crits = segment(source)
    sec_crits = {"INCLUSION": [c for c in crits if c.section == "INCLUSION"],
                 "EXCLUSION": [c for c in crits if c.section == "EXCLUSION"]}
    sec_text = {k: " \n ".join(c.text for c in v) for k, v in sec_crits.items()}
    snums = logic.numbers_in(source)

    recs = _blocks(struct)
    # index content blocks by criterion
    members = defaultdict(list)  # (SECTION, n) -> [rec_idx ...]
    for idx, (kind, val) in enumerate(recs):
        if kind != "SPO":
            continue
        s, p, o = val
        if p in SCAFFOLD_PREDS or s == "Study":
            continue
        ci = crit_index(s)
        if ci:
            members[ci].append(idx)

    decision = {}   # rec_idx -> 'keep' | 'drop'
    replacement = {}  # rec_idx -> (s,p,o)
    for (section, n), idxs in members.items():
        arr = sec_crits[section]
        local = arr[n - 1].text if 1 <= n <= len(arr) else ""
        for idx in idxs:
            s, p, o = recs[idx][1]
            r = _drop(o, local, sec_text[section], source, snums)
            decision[idx] = "drop" if r else "keep"
            if r:
                stats[r] += 1
        # if the whole criterion is dropped -> extractive repair on the first member
        if idxs and all(decision[i] == "drop" for i in idxs):
            rep = repair.extractive_triple(arr[n - 1]) if 1 <= n <= len(arr) else None
            obj = _clean_obj(rep[2]) if rep else ""
            if obj and _clean_repair(obj):
                s0, p0, _ = recs[idxs[0]][1]      # keep the shipped subject AND predicate
                replacement[idxs[0]] = (s0, p0, obj)
                decision[idxs[0]] = "keep"
                stats["extractive_repair"] += 1
                continue
            # no clean source-clause replacement exists -> leave the criterion EXACTLY
            # as shipped (do not inject preamble junk, do not empty). Strictly no-op.
            for i in idxs:
                decision[i] = "keep"
            stats["repair_skipped_junk"] += 1

    changed = any(decision.get(i) == "drop" for i in range(len(recs))) or bool(replacement)
    if not changed:
        return struct, False  # byte-identical

    out = []
    for idx, (kind, val) in enumerate(recs):
        if kind == "RAW":
            out.append(val)
            continue
        if decision.get(idx) == "drop":
            continue
        spo = replacement.get(idx, val)
        out.append(format_triple(spo))
    return TRIPLE_SEP.join(out), True


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs/submission_det.csv")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "outputs/submission_det_p1.csv")
    rows = list(csv.reader(open(src, encoding="utf-8")))
    header, body = rows[0], rows[1:]

    stats = defaultdict(int)
    new_body, changed_rows = [], []
    for i, row in enumerate(body):
        source, struct = row[0], row[1]
        new_struct, changed = process_row(source, struct, stats)
        new_body.append([source, new_struct])
        if changed:
            changed_rows.append(i + 1)  # trial number

    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(new_body)

    print(f"IN : {src}")
    print(f"OUT: {out}")
    print(f"rows total={len(body)}  changed={len(changed_rows)}  unchanged(byte-identical)={len(body)-len(changed_rows)}")
    print(f"changed trials: {changed_rows}")
    print(f"stats: {dict(stats)}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    main()
