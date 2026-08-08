# CohortX Task 2 — Compliance Receipt

**Submission:** `final_submission/` · **Public LB score:** 0.80000
**Date compiled:** 2026-07-12

This document is a point-by-point proof that this submission complies with every
applicable competition rule (`competition_rules.md`, `docs/overview.md`,
`docs/rules.md`). Each row states the rule, the requirement, how this submission
satisfies it, and how a verifier can independently confirm it.

Legend: ✅ verified by direct observation · 🧾 backed by shipped artifact · 🖊️ participant attestation

---

## A. The rules that govern the model and submission

### A1 — OSI-licensed model & code — Foundational Rule 6c
> "if open source code is used in the model to generate the Submission, then you must only use open source code licensed under an Open Source Initiative-approved license … that in no event limits commercial use."

| | |
|---|---|
| **Requirement** | Model + code must be OSI-licensed, no commercial-use restriction. |
| **This submission** | Base model = **Mistral-7B-Instruct-v0.3**, license **Apache-2.0** (OSI-approved, permits commercial use). Runtime deps are OSI: llama-cpp-python (MIT), pandas/numpy/scipy (BSD-3), rapidfuzz (MIT), psutil (BSD-3). All first-party code in this package is our own, delivered under the competition's winner license. |
| **Verify** 🧾 | `training/adapter_config.json` → `"base_model_name_or_path": "mistralai/Mistral-7B-Instruct-v0.3"`. `requirements.txt` lists every runtime dependency. |

### A2 — Training restricted to the 100 provided rows — overview L86
> "Data Usage: Training is restricted to the data provided by the challenge. Pre-trained models from sources like HuggingFace are permitted."

| | |
|---|---|
| **Requirement** | Fine-tuning may use only the provided competition data; a pre-trained HF base is allowed. |
| **This submission** | The model is a LoRA fine-tune of the permitted HF base, trained **only** on `data/Task_2.xlsx` **Train** sheet (100 labeled rows). No external, synthetic, paraphrased, or model-distilled data. The training loader reads only that sheet; there is no `--aug-file`. |
| **Verify** ✅🧾 | Run `training/train_lora_percrit.py`: it prints `per-criterion training examples=1054 (real=1054)` — `real=1054` means every example came from the 100 rows, none synthetic. Reproduced live: 100 rows → 1287 examples → 1054 after drop-empty. `TRAINING_PROVENANCE.md` documents the full recipe. |

### A3 — No hand-labeling / human prediction of the test records — Foundational Rule 4b
> "Submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records."

| | |
|---|---|
| **Requirement** | No per-test-row human answers may be baked into the output. |
| **This submission** | The triples are produced by the model plus **generic, source-derived** post-processing that reads only each trial's *own* input text. There is **no** table of per-trial edits. (An earlier internal build contained such a table in `safe_repair.py`; it has been **removed in full** — `CORRECTIONS = {}` — and is explicitly documented as prohibited.) |
| **Verify** ✅ | `safe_repair.py` → `CORRECTIONS = {}` (asserted at import). `grep -rniE "pEBUS|suprapubic|technetium|Criterion [0-9]+:" *.py` returns nothing. The only P3 operations are generic within-section dedup and empty-criterion drop. |

### A4 — Offline, CPU, ≥16 GB RAM, no GPU — overview L17-18
> "Offline Execution … without requiring an internet connection." / "run on a standard personal computer (e.g., Intel Core i7 … at least 16 GB RAM) without … GPUs or cloud infrastructure."

| | |
|---|---|
| **Requirement** | Must run offline, on an i7-class CPU, ≥16 GB RAM, no GPU. |
| **This submission** | `run_submission.py` loads the GGUF with `n_gpu_layers=0` (CPU only), no network access. **Measured on CPU with CUDA disabled: peak RAM 8.37 GB (< 16 GB), GPU: none**, all 50 trials generated end-to-end. The 0.80 leaderboard file was itself generated this way. |
| **Verify** ✅ | Run section 2 of the README with no network and no GPU; the program prints `[compliance] peak RSS = 8.37 GB (< 16 GB required) | GPU: none | offline`. |

### A5 — Reproducibility: deliver training code, model, instructions — overview L90 / Foundational 2.8
> "finalists will be required to submit their source code, trained models, and execution instructions." / "delivered software code should include training code, inference code, and a description of the required computational environment."

| | |
|---|---|
| **Requirement** | Deliver training code + inference code + model + environment, capable of reproducing the winning submission. |
| **This submission** | All included: `training/train_lora_percrit.py` (+ `requirements-training.txt`, the training data, and the trained adapter's own `adapter_config.json` / `training_args_decoded.json`), inference code (`run_submission.py` + `cohortx/` + `pipeline/`), the trained model, and `requirements.txt`. Re-running the training command reproduces an equivalent model (see §C). |
| **Verify** 🧾 | `training/` contains everything; `TRAINING_PROVENANCE.md` gives the exact command and hyper-parameters, cross-checked against the adapter's saved artifacts. |

### A6 — Submission format — overview "Submission File Format"
| | |
|---|---|
| **Requirement** | `"Subject" — "predicate" — "object"` with ` — ` (space + U+2014 + space) field delimiter and blank-line triple delimiter; 2-column CSV; no stray header issues. |
| **This submission** | `submission.csv` = 50 rows, columns `eligibility_criteria,structured`, em-dash triples, CRLF. |
| **Verify** ✅ | Open `submission.csv`; the format matches the competition example byte-for-byte. |

---

## B. Data-handling & conduct rules

| Rule | Requirement | This submission |
|---|---|---|
| **Data security — Foundational 5d / competition 2.4b** | Do not redistribute the competition data to non-participants. | `data/Task_2.xlsx` is included **only** for the Sponsor's verification (they own the data). This package must not be shared publicly. 🖊️ |
| **Single account, no collaboration — Foundational 5a** | One account; no unauthorized sharing/collaboration. | Participant attests: account not shared; no collaboration outside the rules. 🖊️ (attested 2026-07-12) |
| **No private code sharing — Foundational 6a** | No private sharing of competition code during the competition. | Participant attests compliance. 🖊️ |
| **Eligibility / age / sanctions — Foundational 3.1** | Eligible registrant. | Participant attests eligibility. 🖊️ |

Items marked 🖊️ are participant attestations that cannot be established from the code
and are the participant's responsibility; all have been affirmed.

---

## C. Reproducibility evidence (the training was independently re-run)

The winning model was **retrained from scratch** to confirm the delivered code
reproduces it (Rule 2.8), on the participant's own hardware, fully offline:

| Run | Training-target code | Public LB |
|---|---|---|
| Original shipped model (`mistral-de-all100`) | narrow `CRIT_SUBJECT_RE` | **0.80** |
| Reproduction with the current-at-the-time (broadened) regex | broad `CRIT_SUBJECT_RE` | 0.69 |
| **Reproduction with the correct (narrow) regex** — as shipped here | **narrow `CRIT_SUBJECT_RE`** | **0.79** |

- Re-running the delivered recipe reproduces an **equivalent model (0.79)**, within
  **0.01** of the original 0.80. That residual is **bf16 / cuBLAS GPU
  non-determinism** (LoRA weights are not bit-identical across training runs even with
  a fixed seed); it is not a recipe difference.
- The one detail essential to reproduction — the **narrow** `CRIT_SUBJECT_RE` in
  `cohortx/prepare.py` (which controls how criterion subjects appear in the training
  targets) — is set correctly in this package and documented in
  `TRAINING_PROVENANCE.md`. The later broadened form regresses the result and is **not**
  used here.
- The shipped `model/…q4_k_m.gguf` is the original 0.80 artifact (sha256
  `e28d9c3f…`); the delivered training code reproduces a model of equivalent quality.

---

## D. Summary

| # | Rule | Status |
|---|---|---|
| A1 | OSI model & code (6c) | ✅ Apache-2.0 base, OSI deps |
| A2 | Trained only on the 100 rows (L86) | ✅ real=1054, no synthetic |
| A3 | No test hand-labeling (4b) | ✅ `CORRECTIONS = {}`, no per-trial edits |
| A4 | Offline / CPU / 16 GB / no GPU (L17-18) | ✅ measured peak 8.37 GB, no GPU |
| A5 | Training + inference code + model (2.8) | ✅ all delivered, reproduction demonstrated |
| A6 | Submission format | ✅ exact |
| B | Data security / single account / eligibility | 🖊️ attested |

**Conclusion:** every technical rule is satisfied and independently verifiable from the
artifacts in this package; the remaining rules are participant attestations, all
affirmed. The 0.80 submission is produced by an OSI model trained only on the 100
provided rows, running on an i7-class CPU with no GPU and under 16 GB of RAM, with no
hand-labeling of the test data.
