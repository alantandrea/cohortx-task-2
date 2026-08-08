# CohortX Task 2 — Solution Outline
*Raw material for the presentation script: the problem, then exactly what the final,
submitted system does — setup, training, and inference — in execution order. This is
NOT the project history/evolution; it documents only what ships in `final_submission/`.*

---

## 1. The Problem

Clinical trials publish their eligibility rules as dense, free-text "Inclusion Criteria" /
"Exclusion Criteria" paragraphs — bullet lists, numbered lists, nested conditions, medical
jargon, numeric thresholds, "or" logic, all mixed together. That free text is easy for a
human to read but hard for any downstream system (search, cohort-matching, meta-analysis)
to use directly.

**Task 2 asks: turn that free text into a structured knowledge graph of triples.**

- Each fact becomes a line of the form: `"Subject" — "predicate" — "object"`
- The triples form a fixed hierarchy for every trial:
  `Study → has inclusion/exclusion criteria → Criteria Set → includes criterion → Criterion N → (detailed fact triples)`
- The target format is strict: an em-dash (`—`) delimiter, double-quoted fields, a blank
  line between triples.

### Data available
- **100 labeled training rows** (free text + expert-validated ground-truth triples).
- **50 unlabeled evaluation rows** (25 public leaderboard, 25 private leaderboard) —
  free text only; we predict the triples.

### How it's scored
Per trial: our predicted triples and the hidden ground-truth triples are optimally
matched 1-to-1 (Hungarian algorithm), each matched pair scored by a WordNet-based
semantic-similarity metric (partial credit for synonyms/near-matches), and the row score
is multiplied by a **count ratio** (`min(predicted, actual) / max(predicted, actual)`)
that punishes generating too few or too many triples. Final score = average over all
trials. So two things must be right at once: the **right number** of triples, and the
**right wording** for each one.

### Hard constraints (govern every design choice in the final system)
- Must run **fully offline**, on a **standard CPU** (Intel i7-class), **≤16 GB RAM**,
  **no GPU** — this applies to the *submitted inference pipeline*, not to training.
- Must be a **trained ML/NLP model** — a rules-only system is not eligible.
- **Training data is restricted to the 100 provided rows.** No external, synthetic,
  paraphrased, or distilled training data.
- The model and all code used to produce the submission must be **OSI-licensed** with no
  commercial-use restriction.
- **No hand-labeling of the validation/test rows** — every prediction must come from the
  model plus generic, source-derived logic; nothing keyed to a specific test row.
- Finalists must deliver **training code + inference code + the trained model +
  execution instructions** so the result can be independently reproduced.

---

## 2. Our Final Submission — Step by Step

The final system has two clearly separate phases: **(A) training**, done once, offline,
on a GPU, to produce a model *file*; and **(B) inference**, run per-trial, entirely on
CPU, using that already-trained model file. Nothing in phase B trains or updates the
model — it only loads it and generates.

### A. Setup
**In one sentence:** We prepare the training data, evaluation data, and two separate software environments — GPU for training, CPU-only for inference — before running anything.

- **Data**: `data/Task_2.xlsx` — `Train` sheet (100 labeled rows, used only in phase A)
  and the 50-row evaluation sheet (used only in phase B).
- **Two separate environments**, deliberately kept apart:
  - *Training-time* deps (GPU): `torch`, `transformers`, `peft`, `trl` — listed in
    `training/requirements-training.txt`.
  - *Inference-time* deps (CPU only, no GPU libraries at all): `llama-cpp-python`,
    `pandas`, `psutil`, `rapidfuzz`, `scipy` — listed in `requirements.txt`. No `torch`
    or `transformers` is installed for inference; the trained model has already been
    converted to a self-contained GGUF file by phase A.

### B. Training (offline, once, GPU) — produces the model file

**B1 — Segment the training text into individual criteria.**
**In one sentence:** We split each training trial's raw text into individual criteria, further splitting comma/and/or lists to match how annotators divided items.

The same rule-based segmenter used later at inference (`cohortx/segment.py`) splits each
of the 100 trials' raw text into an ordered list of criteria: it locates the
"Inclusion Criteria" / "Exclusion Criteria" headers, splits on bullet/numbered list
markers, and additionally splits any clause that is a genuine enumeration (comma/semicolon/
"and"/"or" lists of ≥6 items, `COHORTX_ENUM_MIN=6`) into separate criteria — matching how
the ground truth annotators decomposed multi-item lists. This yields ~1,287 individual
criteria across the 100 trials.

**B2 — Build per-criterion training examples.**
**In one sentence:** For each criterion we pair its text with its correct triples, creating 1,054 example question-answer pairs for the model to learn from.

For each segmented criterion, `cohortx/prepare.py` locates that criterion's corresponding
slice of the ground-truth triples (using a regex, `CRIT_SUBJECT_RE`, to recognize and
abstract criterion-node subjects like "Inclusion Criterion 3" to a placeholder token) and
pairs it with a chat-formatted training example: a fixed system instruction + the
criterion's text as the "user" turn, and its target content triples — formatted as
`SUBJECT ||| PREDICATE ||| OBJECT` lines — as the "assistant" turn. Criteria whose aligned
target is empty are dropped (`--drop-empty-targets`) so the model is never taught to
under-generate. Result: **1,054 training examples** from the 100 rows (no external or
synthetic data at any point).

**B3 — LoRA fine-tune the base model.**
**In one sentence:** We fine-tune Mistral-7B on those 1,054 examples using LoRA, a lightweight technique that adapts only a small fraction of the model's weights.

Base model: **Mistral-7B-Instruct-v0.3** (Apache-2.0, OSI-approved). Fine-tuned with LoRA
(PEFT + TRL `SFTTrainer`) on the 1,054 examples: rank 32, alpha 64, dropout 0.05, applied
to all 7 attention/MLP projection matrices, 5 epochs, effective batch size 16 (4 ×
grad-accum 4), learning rate 2e-4 with linear decay, bf16 precision, seed 42, max sequence
length 1024. All 100 rows are used for the final training run (no held-out split).

**B4 — Merge and quantize for CPU deployment.**
**In one sentence:** We merge the fine-tuned adapter into the base model and compress it to 4-bit precision so the whole thing can run on a CPU.

The LoRA adapter is merged into the base weights (`--merge`) to produce a standalone
fp16 model, converted to GGUF, and quantized to **Q4_K_M (4-bit, ~4.1 GB)** — the single
file (`model/mistral-de-all100-q4_k_m.gguf`) that ships with the submission and is the
only artifact phase B inference depends on.

### C. Inference (per trial, CPU only, offline) — `run_submission.py`

**C1 — Load the model, CPU-only.**
**In one sentence:** We load the compressed model with GPU support explicitly turned off, guaranteeing every generation step runs purely on the CPU.

`llama_cpp.Llama(model_path=..., n_gpu_layers=0, n_ctx=4096, n_threads=8)` — the
`n_gpu_layers=0` flag forces pure-CPU execution; no GPU is touched, no network call is
made.

**C2 — Read the input CSV** (`eligibility_criteria` column, one row per trial).
**In one sentence:** We read the spreadsheet of clinical trials to be processed, one eligibility-criteria text per row.

**C3 — For every trial, run the pipeline:**

1. **Segment** — identical rule-based segmenter as B1 splits the trial's raw text into
   an ordered list of `Criterion` objects (section, text, position).
   *In one sentence:* We split each trial's raw text into individual criteria, using the exact same rules that were used during training.
2. **Generate, per criterion** — each criterion's text is wrapped in the same prompt
   shape used in training (`build_percrit_chat`: a fixed system instruction — *"extract
   structured triples from ONE clinical-trial eligibility criterion... output
   SUBJECT ||| PREDICATE ||| OBJECT lines... preserve the original wording, do not
   reformulate"* — plus the criterion text as the user turn) and passed through the
   quantized model with **greedy decoding** (temperature 0.0, max 256 tokens) — fully
   deterministic, same input always gives the same output.
   *In one sentence:* We ask the fine-tuned model to extract triples from one criterion at a time, using repeatable, deterministic decoding.
3. **Assemble** — `cohortx/assemble.py` takes all criteria and their generated
   triple-lines for the trial and builds the complete triple set: adds the scaffold
   triples (`Study — has inclusion/exclusion criteria — Criteria Set`,
   `Criteria Set — includes criterion — Inclusion/Exclusion Criterion N`), substitutes
   each criterion's numbered name in place of the model's placeholder subject, keeps
   genuine nested-entity subjects as-is, de-duplicates, and caps the row at 110 triples
   (a safety limit against pathological over-generation).
   *In one sentence:* We stitch the model's per-criterion triples together with the required scaffold structure into one complete triple set per trial.
4. **P1 — hallucination removal + extractive repair** (`postprocess_bleed.py`) — maps
   each generated content triple back to the specific source clause it came from *within
   that same trial*, and checks whether its object is actually grounded in that text (plus
   basic numeric/date sanity checks). Anything ungrounded — the model occasionally
   "bleeds" a fact memorized from a different training trial — is dropped; if dropping it
   would leave a criterion empty, it's replaced with an **extractive repair**: a phrase
   copied verbatim from that criterion's own source clause, so nothing is ever invented.
   *In one sentence:* We remove any generated fact not actually supported by that trial's own text, replacing it with a verbatim phrase if needed.
5. **P2 — de-over-split / count alignment** (`merge_oversplit.py`) — the enumeration
   segmenter can occasionally split one source clause into more pieces than the ground
   truth would; P2 uses the segmenter's own record of which pieces came from the same
   parent clause to merge those back into a single criterion, aligning the triple count
   closer to the ground truth's granularity.
   *In one sentence:* We merge criteria that got split more finely than intended, so our triple count better matches the ground truth's granularity.
6. **P3 — generic dedup + phantom-criterion drop** (`safe_repair.py`) — removes exact
   duplicate objects within a section, and drops any criterion left with zero content
   triples (renumbering the rest). This stage is **strictly generic and source-derived**:
   it reads only each trial's own input and already-generated output — no table of
   per-trial or per-row edits. *(An earlier internal build of this file had accumulated a
   hand-authored per-test-trial correction table; it was found in a compliance audit and
   removed in full — `CORRECTIONS = {}` — because it would have constituted hand-labeling
   of the test data, which the rules prohibit.)*
   *In one sentence:* We remove duplicate facts and delete any criterion left with no content, using only generic rules with no per-trial shortcuts.

**C4 — Write the submission.**
**In one sentence:** We save every trial's finished triples into the submission file in the exact format the competition requires.

All trials' `(eligibility_criteria, structured)` rows are written to `submission.csv`
with the exact required formatting: em-dash field delimiter, double-quoted fields,
blank-line triple separator, CRLF line endings.

### D. Compliance verification (done once, to prove the shipped result is legitimate)
**In one sentence:** We measure memory and CPU usage to prove the rules are met, then retrain from scratch to confirm the process is reproducible.

- The full run above was executed with the GPU disabled and RAM tracked via `psutil`:
  **peak RSS 8.37 GB** (< 16 GB required), **GPU: none**, fully offline, 50 trials in
  ~49 minutes.
- The training command (phase B) was **independently re-run from scratch** to confirm
  the delivered training code reproduces an equivalent model: the rerun scored 0.79 vs.
  the shipped model's 0.80 — a 0.01 gap attributable to normal GPU (bf16/cuBLAS)
  training non-determinism, not a difference in recipe.

### Result
**Public leaderboard: 0.80000. Final placement: 3rd.**

---

## 3. Pipeline diagrams (final architecture, for reference)

**Training (offline, once, GPU) →** produces the deployed model file:
```
Task_2.xlsx [Train, 100 rows]
  → segment            (rule-based, enumeration-aware)      → ~1,287 criteria
  → prepare examples   (align each criterion to its GT triples) → 1,054 training pairs
  → LoRA fine-tune      Mistral-7B-Instruct-v0.3, rank 32, 5 epochs
  → merge adapter       → fp16 merged model
  → quantize            → mistral-de-all100-q4_k_m.gguf (Q4_K_M, ~4.1 GB)
```

**Inference (per trial, CPU only, offline) →** produces `submission.csv`:
```
eligibility_criteria (free text)
  → segment            same rule-based segmenter as training  → criterion objects
  → generate           GGUF model via llama.cpp, n_gpu_layers=0, greedy decode
  → assemble           deterministic scaffold + generated content triples
  → P1 postprocess     drop objects ungrounded in this trial's own source + extractive repair
  → P2 merge_oversplit  merge over-split criteria back to GT-like granularity
  → P3 safe_repair      generic within-trial dedup + drop empty phantom criteria
  → submission.csv     "Subject" — "predicate" — "object", blank-line separated, CRLF
```
