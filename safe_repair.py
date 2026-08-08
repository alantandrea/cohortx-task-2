"""P3 (COMPLIANT) — generic deterministic dedup + phantom-criterion drop.

*** COMPLIANCE NOTE (Kaggle Foundational Rule 4b) ***
This is the compliant variant of P3. The original finalist's per-trial
`CORRECTIONS` table (edits keyed to specific submission-row numbers, each checked
by a human against that trial's source) has been REMOVED IN FULL — that constituted
hand-labeling / human prediction of the test records, which Rule 4b prohibits.

What remains is 100% generic and source-derived (reads only each trial's OWN input
and output — no per-row human knowledge, no trial-number keys):
  1) DEDUP: within a section, drop a content triple whose normalized object already
     appeared (exact-duplicate removal).
  2) PHANTOM-DROP: a content criterion left with zero content triples matches no GT
     criterion, so it is removed and the section renumbered.

Applied on top of the P2 (de-over-split) file.
  python safe_repair.py IN.csv OUT.csv
"""
import sys, os, io, csv, re
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # package root
os.environ.setdefault("COHORTX_ENUM_MIN", "6")
csv.field_size_limit(10 ** 7)

from cohortx.triples import FIELD_DELIM, TRIPLE_SEP, format_triple
from pipeline.parse import crit_index

SCAFFOLD_PREDS = {"has inclusion criteria", "has exclusion criteria", "includes criterion"}
SET_NAME = {"INCLUSION": "Inclusion Criteria Set", "EXCLUSION": "Exclusion Criteria Set"}
LABEL = {"INCLUSION": "Inclusion", "EXCLUSION": "Exclusion"}
HAS_PRED = {"INCLUSION": "has inclusion criteria", "EXCLUSION": "has exclusion criteria"}

# INTENTIONALLY EMPTY. The original per-trial CORRECTIONS table was hand-labeling of
# the test records (Rule 4b) and has been removed. Only generic dedup + phantom-drop
# below are applied. Do NOT reintroduce per-trial edits.
CORRECTIONS = {}

_WS = re.compile(r"\s+")
def _norm(o):
    return _WS.sub(" ", (o or "").lower().strip(" .;:\"'"))


def _blocks(struct):
    out = []
    for b in str(struct).split(TRIPLE_SEP):
        b = b.strip()
        if not b:
            continue
        p = b.split(FIELD_DELIM)
        if len(p) != 3:
            out.append(("RAW", b)); continue
        out.append(("SPO", tuple(x.strip().strip('"').strip() for x in p)))
    return out


def process_row(source, struct, trial_no, stats):
    recs = _blocks(struct)
    # (trial_no retained for signature compatibility; no per-trial logic uses it)

    heads = []
    order = []                      # ordered criterion names as they appear
    seen_name = set()
    content = defaultdict(list)     # name -> [(p,o)]
    name_section = {}
    nested = []
    for kind, val in recs:
        if kind == "RAW":
            continue
        s, p, o = val
        if p in HAS_PRED.values() or (s == "Study" and p in SCAFFOLD_PREDS):
            heads.append((s, p, o)); continue
        if p == "includes criterion":
            if o not in seen_name:
                seen_name.add(o); order.append(o)
                name_section[o] = "INCLUSION" if "Inclusion" in o else "EXCLUSION"
            continue
        ci = crit_index(s)
        if ci:
            if s not in seen_name:
                seen_name.add(s); order.append(s)
                name_section[s] = ci[0]
            content[s].append((p, o))
        else:
            nested.append((s, p, o))

    # ---- per-criterion transform: generic dedup only ----
    dedup_seen = {"INCLUSION": set(), "EXCLUSION": set()}
    for name in order:
        sec = name_section[name]
        kept = []
        for (p, o) in content.get(name, []):
            keyn = _norm(o)
            if keyn in dedup_seen[sec]:
                stats["dedup"] += 1
                continue
            dedup_seen[sec].add(keyn)
            kept.append((p, o))
        content[name] = kept

    # ---- rebuild: drop now-empty (phantom) criteria, renumber per section ----
    sections_present = []
    for name in order:
        sec = name_section[name]
        if content.get(name) and sec not in sections_present:
            sections_present.append(sec)
    sections_present = [s for s in ("INCLUSION", "EXCLUSION") if s in sections_present]

    out = []
    for sec in sections_present:
        out.append(("Study", HAS_PRED[sec], SET_NAME[sec]))
    counters = {"INCLUSION": 0, "EXCLUSION": 0}
    newname = {}
    for name in order:
        sec = name_section[name]
        if not content.get(name):
            stats["phantom_crit_dropped"] += 1
            continue
        counters[sec] += 1
        newname[name] = f"{LABEL[sec]} Criterion {counters[sec]}"
    for sec in sections_present:
        for name in order:
            if name_section[name] == sec and name in newname:
                out.append((SET_NAME[sec], "includes criterion", newname[name]))
    for sec in sections_present:
        for name in order:
            if name_section[name] == sec and name in newname:
                for (p, o) in content[name]:
                    out.append((newname[name], p, o))
    out.extend(nested)

    new_struct = TRIPLE_SEP.join(format_triple(t) for t in out)
    return new_struct, new_struct != struct


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submission_p2.csv")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "submission_p3.csv")
    rows = list(csv.reader(open(src, encoding="utf-8")))
    header, body = rows[0], rows[1:]
    stats = defaultdict(int)
    new_body, changed = [], []
    for i, row in enumerate(body):
        ns, ch = process_row(row[0], row[1], i + 1, stats)
        new_body.append([row[0], ns])
        if ch:
            changed.append(i + 1)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(new_body)
    oe = sum(r[1].count("includes criterion") for r in body)
    ne = sum(r[1].count("includes criterion") for r in new_body)
    print(f"IN : {src}\nOUT: {out}")
    print(f"rows changed={len(changed)}  criterion edges {oe} -> {ne}")
    print(f"stats: {dict(stats)}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    main()
