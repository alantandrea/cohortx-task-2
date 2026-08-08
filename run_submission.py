"""CohortX Task 2 — FINALIST inference (offline, CPU-only, i7/16GB).

Reads clinical-trial eligibility criteria and writes the triple-based submission.
Pipeline: segment -> per-criterion generate (Q4_K_M GGUF via llama.cpp, CPU) ->
assemble scaffold -> P1 hallucination-removal -> P2 de-over-split -> P3 safe repair.

NO GPU, NO internet, NO torch/transformers. Only the GGUF model + light Python deps.

Usage:
  python run_submission.py --input data/test_input.csv --output submission.csv
  (input: a CSV with an 'eligibility_criteria' column; one row per clinical trial)
"""
import argparse, os, sys, csv, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                       # package root: cohortx/ and pipeline/
os.environ.setdefault("COHORTX_ENUM_MIN", "6")
csv.field_size_limit(10 ** 7)

from cohortx.segment import segment
from cohortx.prepare import format_input
from cohortx.assemble import assemble
from cohortx.llm_percrit import build_percrit_chat
from llama_cpp import Llama
import postprocess_bleed as P1        # hallucination removal + extractive repair
import merge_oversplit as P2          # de-over-split (count alignment)
import safe_repair as P3              # dedup + safe corrections

DEFAULT_MODEL = os.path.join(HERE, "model", "mistral-de-all100-q4_k_m.gguf")


def read_inputs(path):
    """Accept a CSV with an 'eligibility_criteria' column (falls back to 1st column)."""
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0]]
    col = header.index("eligibility_criteria") if "eligibility_criteria" in header else 0
    body = rows[1:] if "eligibility_criteria" in header else rows
    return [r[col] for r in body if r and r[col].strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(HERE, "data", "test_input.csv"))
    ap.add_argument("--output", default=os.path.join(HERE, "submission.csv"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    try:
        import psutil
        proc = psutil.Process()
    except Exception:
        proc = None

    inputs = read_inputs(args.input)
    print(f"[input] {len(inputs)} trials from {args.input}", flush=True)

    t0 = time.time()
    llm = Llama(model_path=args.model, n_ctx=4096, n_threads=args.threads,
                n_gpu_layers=0, verbose=False)   # n_gpu_layers=0 -> CPU only
    rss = (proc.memory_info().rss / 1e9) if proc else 0
    print(f"[model] loaded in {time.time()-t0:.1f}s  RSS={rss:.2f} GB  (CPU, no GPU)", flush=True)

    def gen(text):
        out = llm.create_chat_completion(messages=build_percrit_chat(text),
                                         temperature=0.0, max_tokens=args.max_tokens)
        return out["choices"][0]["message"]["content"].strip()

    peak = rss
    rows_out = []
    tg = time.time()
    for i, source in enumerate(inputs):
        source = str(source)
        crits = segment(source)
        preds = [gen(format_input(c.section, c.text, context=source)) for c in crits]
        struct = assemble(crits, preds) if crits else ""
        # deterministic post-processing (pure Python, CPU)
        struct = P1.process_row(source, struct, defaultdict(int))[0]
        struct = P2.process_row(source, struct)[0]
        struct = P3.process_row(source, struct, i + 1, defaultdict(int))[0]
        rows_out.append((source, struct))
        if proc:
            peak = max(peak, proc.memory_info().rss / 1e9)
        print(f"  trial {i+1}/{len(inputs)}  [{len(crits)} criteria]  peak RSS {peak:.2f} GB", flush=True)

    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)                       # CRLF, QUOTE_MINIMAL — verified format
        w.writerow(["eligibility_criteria", "structured"])
        w.writerows(rows_out)

    dt = time.time() - tg
    print(f"\n[done] {len(rows_out)} trials in {dt:.0f}s ({dt/max(1,len(rows_out)):.1f}s/trial)")
    print(f"[compliance] peak RSS = {peak:.2f} GB (< 16 GB required)  |  GPU: none  |  offline")
    print(f"[wrote] {args.output}")


if __name__ == "__main__":
    main()
