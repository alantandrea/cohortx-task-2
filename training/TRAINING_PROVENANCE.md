# Training Provenance — `mistral-de-all100` (the finalist generator)

This documents exactly how the shipped model (`../model/mistral-de-all100-q4_k_m.gguf`)
was trained, satisfying competition rules §2.5.b (methodology + hyper-parameters) and
§2.8 (training code + reproducibility). The values below are **not** hand-written — they
were extracted from the trained adapter's own saved artifacts:

- `adapter_config.json` — copied verbatim from the trained LoRA adapter
  (`models/mistral-de-all100/adapter_config.json` on the training machine).
- `training_args_decoded.json` — the HuggingFace `TrainingArguments` decoded from the
  adapter's `training_args.bin`.

## Base model (OSI — Rule 6c)
`mistralai/Mistral-7B-Instruct-v0.3` — **Apache-2.0** (OSI-approved, no commercial
restriction). Confirmed by `adapter_config.json:base_model_name_or_path`.

## Method
LoRA supervised fine-tuning (PEFT + TRL `SFTTrainer`), per-criterion formulation
(one training example per eligibility criterion → its content triples). Scaffold triples
are added deterministically at inference, not learned.

## LoRA configuration (from `adapter_config.json`)
| Field | Value |
|---|---|
| rank `r` | 32 |
| `lora_alpha` | 64 |
| `lora_dropout` | 0.05 |
| `target_modules` | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj (all 7) |
| bias | none |
| task | CAUSAL_LM |

## Training hyper-parameters (from `training_args_decoded.json`)
| Field | Value |
|---|---|
| epochs | 5 |
| per-device batch size | 4 |
| gradient accumulation | 4 (effective batch 16) |
| learning rate | 2e-4 |
| LR scheduler | linear |
| seed | 42 |
| precision | bf16 |
| max sequence length | 1024 |
| gradient checkpointing | true |

## Training data (Rule: training restricted to the 100 provided rows)
- Source: `../data/Task_2.xlsx`, **Train** sheet = **exactly 100 labeled trials**.
- `--n-val 0` → all 100 rows used for training (no held-out split for the final model).
- `COHORTX_ENUM_MIN=6` segmentation → 1287 per-criterion examples.
- `--drop-empty-targets` → **1054** examples kept (empty segmentation-fragment targets
  removed so the model is not taught to under-generate).
- **No external, synthetic, paraphrased, or model-distilled data.** No `--aug-file`.

## Exact command
```bash
COHORTX_ENUM_MIN=6 python train_lora_percrit.py \
    --model mistralai/Mistral-7B-Instruct-v0.3 \
    --n-val 0 --epochs 5 --lora-r 32 --lora-dropout 0.05 \
    --drop-empty-targets --merge \
    --out models/mistral-de-all100
```
`--merge` produces the merged fp16 model; it is then converted to GGUF and quantized to
Q4_K_M for offline CPU inference:
```bash
python convert_hf_to_gguf.py models/mistral-de-all100-merged --outfile mistral-de-all100-f16.gguf
llama-quantize mistral-de-all100-f16.gguf ../model/mistral-de-all100-q4_k_m.gguf Q4_K_M
```

## ⚠️ Essential detail for reproduction: `CRIT_SUBJECT_RE`
The training **targets** are built by `cohortx/prepare.py`. The regex
`CRIT_SUBJECT_RE` decides which criterion-node subjects are abstracted to the
placeholder token before training. The model shipped here (public LB 0.80) was
trained with the **NARROW** form:

```python
CRIT_SUBJECT_RE = re.compile(r"^(Inclusion|Exclusion) Criterion \d+$", re.I)
```

A later broadened form (which also abstracts cohort-prefixed subjects such as
"CRC Inclusion Criterion 2") changes 72 training targets and **regresses the result**
— a controlled retrain measured **0.80 → 0.69** with the broad regex versus
**0.79–0.80** with the narrow regex. `cohortx/prepare.py` in this package is set to the
**narrow** form. Do not broaden it when reproducing.

## Reproducibility note
Re-running the command above on the 100-row Train sheet (with the narrow
`CRIT_SUBJECT_RE`) reproduces an equivalent model. A controlled rerun scored **0.79**,
within **0.01** of the original **0.80**; the residual is bf16/cuBLAS GPU
non-determinism (LoRA weights are not bit-identical across runs even with fixed seed
42), not a recipe difference. This is the verification the organizers may perform
under §2.8.
