# CohortX Task 2 — Final Submission (offline · CPU · i7 / 16 GB / no GPU)

Transforms free-text clinical-trial eligibility criteria into the triple-based
representation required by CohortX Task 2. This package is **self-contained**: it
includes the trained model, all inference code, all training code, the training data,
and the artifacts proving how the model was made.

- **Final (private) leaderboard score:** **0.67000**
- **Runs on:** Intel Core i7 (or equiv.), **16 GB RAM, NO GPU**, fully offline
- **Measured peak RAM:** **8.37 GB** (< 16 GB) across all 50 test trials, GPU: none

See **`COMPLIANCE_RECEIPT.md`** for the point-by-point proof of rule compliance.

> **Note on the GitHub copy** (`github.com/alantandrea/cohortx-task-2`): this public
> repository contains the full source code (training-data construction, LoRA
> fine-tuning, and submission-CSV production) but omits two things present in the
> complete package delivered to the organisers:
> 1. **`model/mistral-de-all100-q4_k_m.gguf`** (4.1 GB — over GitHub's file-size
>    limit). SHA-256:
>    `e28d9c3fa619522c69ad270c1ad81d2a38c277d3841874fae2d36adc77bc7ff8`.
>    It is fully reproducible from this repo via §3 below.
> 2. **`data/` and `submission.csv`** — the competition data is sponsor-owned and is
>    not redistributed publicly per the competition's data-security rules. Place
>    `Task_2.xlsx` (and optionally `test_input.csv`) under `data/` to run the code.

---

## 1. Contents

```
final_submission/
  README.md                     this file
  COMPLIANCE_RECEIPT.md         point-by-point compliance proof (READ THIS)
  requirements.txt              CPU inference dependencies (no CUDA / torch)
  run_submission.py             single entry point — generate the submission on CPU
  run_submission.ipynb          same, as a Jupyter notebook
  kaggle_finalist_notebook.ipynb  the exact notebook run on Kaggle for official
                                  verification (same pipeline; /kaggle/input bootstrap)
                                  — kaggle.com/code/alantandrea/cohortx-task-2-finalist-notebook
  submission.csv                the produced final submission (50 test trials)

  model/
    mistral-de-all100-q4_k_m.gguf   trained model, Q4_K_M GGUF (4.1 GB, CPU inference)

  cohortx/                      segmentation, prompt-building, assembly
  pipeline/                     deterministic verify/repair modules
  postprocess_bleed.py          P1 — ungrounded-object removal + extractive repair
  merge_oversplit.py            P2 — de-over-split / criterion-count alignment
  safe_repair.py                P3 — generic dedup + phantom-criterion drop

  data/
    Task_2.xlsx                 competition data: Train (100 labeled) + Test (50)
    test_input.csv              example inference input (the 50 test trials)

  training/
    train_lora_percrit.py       LoRA fine-tuning code (reproduces the model)
    requirements-training.txt    training-time dependencies
    TRAINING_PROVENANCE.md       exact recipe + hyper-parameters (artifact-backed)
    adapter_config.json          the trained adapter's own config (proof)
    training_args_decoded.json   the trained run's hyper-parameters (proof)
```

---

## 2. Run inference on the evaluation machine (CPU, offline)

```bash
# one-time install (no CUDA, no torch, no transformers)
pip install -r requirements.txt

# generate the submission from the 50 test trials, CPU-only
python run_submission.py --input data/test_input.csv --output submission.csv
#   options: --model <path.gguf>   --threads 8   --max-tokens 256
```

The model is loaded with `n_gpu_layers=0` (CPU only). Generation is greedy
(temperature 0.0) and all post-processing is deterministic, so the output is fully
reproducible: same input + same model → identical `submission.csv`.

**Output format** (competition spec): a 2-column CSV (`eligibility_criteria,structured`,
CRLF) whose `structured` field is triples `"Subject" — "predicate" — "object"`
(space + U+2014 em-dash + space), triples separated by a blank line.

**Pipeline**
```
eligibility_criteria
  → segment            (regex)                                   → criterion objects
  → generate           (Q4_K_M GGUF via llama.cpp, CPU, greedy)  → per-criterion triples
  → assemble           (deterministic scaffold + content)
  → P1 postprocess_bleed (drop objects ungrounded in THIS trial's source + extractive repair)
  → P2 merge_oversplit   (merge enumeration-explosion criteria to the GT granularity)
  → P3 safe_repair       (generic within-section dedup + drop empty phantom criteria)
  → submission.csv
```

---

## 3. Reproduce the model from scratch (training)

Only needed to verify how the model was built; the trained model above is sufficient
to generate the submission. Training uses a GPU; inference does not.

```bash
pip install -r training/requirements-training.txt      # torch/transformers/peft/trl

COHORTX_ENUM_MIN=6 PYTHONPATH=. python training/train_lora_percrit.py \
    --model mistralai/Mistral-7B-Instruct-v0.3 \
    --n-val 0 --epochs 5 --lora-r 32 --lora-dropout 0.05 \
    --drop-empty-targets --merge \
    --out models/mistral-de-all100
```

Training reads **only** `data/Task_2.xlsx` (Train sheet = 100 rows) → 1287
per-criterion examples → 1054 after `--drop-empty-targets`. `--merge` writes the
merged fp16 model; convert to GGUF and quantize to Q4_K_M for CPU inference:

```bash
python convert_hf_to_gguf.py models/mistral-de-all100-merged --outfile de-all100-f16.gguf
llama-quantize de-all100-f16.gguf model/mistral-de-all100-q4_k_m.gguf Q4_K_M
```

Full recipe, hyper-parameters, and the important `CRIT_SUBJECT_RE` detail are in
`training/TRAINING_PROVENANCE.md`.

---

## 4. Measured performance (CPU-only, this class of machine)

| Metric | Value |
|---|---|
| Peak RAM | **8.37 GB** (< 16 GB) |
| GPU | **none** (`n_gpu_layers=0`) |
| Model load | ~2.4 s |
| Throughput | ~45–65 s / trial (varies with #criteria) |
| 50 trials | ~40–55 min |
| Final (private) LB score | **0.67000** |
