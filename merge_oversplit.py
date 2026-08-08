"""P2 — de-over-split / criterion-count alignment (laptop-only post-process).

The segmenter's enumeration-splitter turns ONE source clause ("A, B, or C") into
several criteria; the GT keeps that as ONE criterion carrying several CONTENT
triples. Each extra criterion is a scaffold edge that matches nothing -> pure
1/max penalty (docs/SCORING_GROUND_TRUTH.md). This pass reverses it WITHOUT a
model: it regroups the shipped output's criteria by their source *parent clause*
(exposed by cohortx.segment.segment_provenance) and re-emits one merged criterion
per parent, holding all its members' content triples.

Offline-gated on the 100-row train key: total excess criteria 198 -> 61, mean
|count-diff| 2.25 -> 1.26 (see gate_p2.py). Does NOT modify src/ or new-development/.

  python version_p2/merge_oversplit.py IN.csv OUT.csv
"""
import sys, os, io, csv, re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # package root
os.environ.setdefault("COHORTX_ENUM_MIN", "6")
csv.field_size_limit(10 ** 7)

from cohortx.segment import segment_provenance
from cohortx.triples import FIELD_DELIM, TRIPLE_SEP, format_triple
from pipeline.parse import crit_index

SCAFFOLD_PREDS = {"has inclusion criteria", "has exclusion criteria", "includes criterion"}
SET_NAME = {"INCLUSION": "Inclusion Criteria Set", "EXCLUSION": "Exclusion Criteria Set"}
LABEL = {"INCLUSION": "Inclusion", "EXCLUSION": "Exclusion"}
HAS_PRED = {"INCLUSION": "has inclusion criteria", "EXCLUSION": "has exclusion criteria"}


def _triples(struct):
    """Ordered (s,p,o); malformed blocks kept as ('RAW', text) to preserve them."""
    out = []
    for block in str(struct).split(TRIPLE_SEP):
        block = block.strip()
        if not block:
            continue
        parts = block.split(FIELD_DELIM)
        if len(parts) != 3:
            out.append(("RAW", block)); continue
        out.append(("SPO", tuple(x.strip().strip('"').strip() for x in parts)))
    return out


# Only reverse a split when the source parent clause produced at least this many
# criteria (a genuine enumeration EXPLOSION, e.g. an "Eg:" list). 2-way splits are
# left alone — GT often keeps those as separate criteria, so merging them would
# create a NEW under-count. Tuned offline against the 100-row train key (gate_p2).
_MIN_PIECES = int(os.environ.get("COHORTX_P2_MIN", "3"))


def _merge_groups(source, min_pieces=None):
    """(section, old_index_1based) -> merged_group_number (1-based per section).
    Criteria sharing a source parent clause collapse to ONE group ONLY if that
    parent produced >= min_pieces criteria; otherwise each stays its own group."""
    if min_pieces is None:
        min_pieces = _MIN_PIECES
    prov = segment_provenance(source)
    # count criteria per (section, parent) and distinct parents per section
    npieces = defaultdict(int)
    parents_in_sec = defaultdict(set)
    for p in prov:
        npieces[(p["section"], p["parent"])] += 1
        parents_in_sec[p["section"]].add(p["parent"])

    gmap = {}
    counters = {"INCLUSION": 0, "EXCLUSION": 0}
    idx = {"INCLUSION": 0, "EXCLUSION": 0}
    open_parent = {"INCLUSION": None, "EXCLUSION": None}
    for p in prov:
        sec = p["section"]; par = p["parent"]
        idx[sec] += 1
        # Only merge an enumeration explosion when the section has real list
        # structure (>=2 distinct parent bullets). A single-parent section means
        # the marker-split FAILED (e.g. escaped "1\)" markers / prose) and the whole
        # block fragmented — merging it would collapse everything to one criterion.
        explode = npieces[(sec, par)] >= min_pieces and len(parents_in_sec[sec]) >= 2
        if explode and open_parent[sec] == par:
            pass                                 # continue the current merged group
        else:
            counters[sec] += 1
            open_parent[sec] = par if explode else None
        gmap[(sec, idx[sec])] = counters[sec]
    return gmap, counters


def process_row(source, struct):
    recs = _triples(struct)
    gmap, ngroups = _merge_groups(source)

    # collect: scaffold heads present, content grouped by (section, merged_group),
    # nested triples (non-criterion subjects), in original order.
    heads = []                                  # ("Study", has X, Set)
    content = defaultdict(list)                 # (section, group) -> [(p,o)...]
    nested = []                                 # preserved verbatim spo
    raw = []                                    # malformed blocks
    sections_present = []
    changed_possible = False

    for kind, val in recs:
        if kind == "RAW":
            raw.append(val); continue
        s, p, o = val
        if p in HAS_PRED.values() or (s == "Study" and p in SCAFFOLD_PREDS):
            heads.append((s, p, o))
            sec = "INCLUSION" if "inclusion" in p else "EXCLUSION"
            if sec not in sections_present:
                sections_present.append(sec)
            continue
        if p == "includes criterion":
            continue                            # rebuilt from groups
        ci = crit_index(s)
        if ci:
            sec, n = ci
            g = gmap.get((sec, n))
            if g is None:
                # numbering/segmentation mismatch -> bail out safely (no-op row)
                return struct, False
            content[(sec, g)].append((p, o))
            if sec not in sections_present:
                sections_present.append(sec)
        else:
            nested.append((s, p, o))            # sub-entity nesting: keep as-is

    # rebuild
    out = []
    for sec in sections_present:
        out.append(("Study", HAS_PRED[sec], SET_NAME[sec]))
    for sec in sections_present:
        gcount = ngroups[sec]
        for g in range(1, gcount + 1):
            name = f"{LABEL[sec]} Criterion {g}"
            out.append((SET_NAME[sec], "includes criterion", name))
        for g in range(1, gcount + 1):
            name = f"{LABEL[sec]} Criterion {g}"
            seen = set()
            for (p, o) in content.get((sec, g), []):
                if (p, o) in seen:
                    continue
                seen.add((p, o))
                out.append((name, p, o))
    out.extend(nested)

    new_struct = TRIPLE_SEP.join(format_triple(t) for t in out)
    if raw:                                      # append any malformed blocks verbatim
        new_struct = TRIPLE_SEP.join([new_struct] + raw)
    changed = new_struct != struct
    return new_struct, changed


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs/submission_det_p1.csv")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "version_p2/submission_p2.csv")
    rows = list(csv.reader(open(src, encoding="utf-8")))
    header, body = rows[0], rows[1:]
    new_body, changed, oldc, newc = [], [], 0, 0
    for i, row in enumerate(body):
        ns, ch = process_row(row[0], row[1])
        new_body.append([row[0], ns])
        oldc += row[1].count("includes criterion")
        newc += ns.count("includes criterion")
        if ch:
            changed.append(i + 1)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(new_body)
    print(f"IN : {src}")
    print(f"OUT: {out}")
    print(f"rows changed={len(changed)}  criterion edges {oldc} -> {newc}  (removed {oldc-newc})")
    print(f"changed trials: {changed}")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    main()
