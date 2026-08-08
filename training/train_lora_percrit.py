"""LoRA fine-tune in PER-CRITERION mode (criterion -> content triples).

This is the TRAINING code for the finalist submission (Kaggle Rule 2.8: finalists
deliver training code + trained model + execution instructions). It reproduces the
shipped model/mistral-de-all100-q4_k_m.gguf: a LoRA fine-tune of the OSI (Apache-2.0)
base Mistral-7B-Instruct-v0.3 on ONLY the 100 provided competition training rows
(the ./data/Task_2.xlsx Train sheet). No external / synthetic / distilled data.

Exact command used to train the shipped adapter (then merged + quantized to Q4_K_M
GGUF via llama.cpp — see README):

    python training/train_lora_percrit.py \
        --model mistralai/Mistral-7B-Instruct-v0.3 \
        --n-val 0 --epochs 5 --lora-r 32 --drop-empty-targets --merge \
        --out models/mistral-de-all100

Many short examples (one per criterion) instead of 100 long ones -> more, easier
training signal. Scaffold is added deterministically at inference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Self-contained: cohortx/ lives at the package root (one level up from training/).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cohortx import data  # noqa: E402
from cohortx.llm_percrit import training_pairs, build_percrit_chat  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/MediPhi-Clinical")
    ap.add_argument("--out", default="models/mediphi-percrit")
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="cap optimizer steps (smoke test); -1 = full epochs")
    ap.add_argument("--aug-file", default=None,
                    help="JSONL of {input,target} synthetic paraphrase pairs to append "
                         "(use with --n-val 0 / all-100 to avoid held-out leakage)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--drop-empty-targets", action="store_true",
                    help="filter training examples whose target is empty (segmentation "
                         "fragments / orphan criteria) so the model isn't taught to "
                         "under-generate — fixes Mistral's 35.6%% empty-criterion rate")
    ap.add_argument("--keep-junk-empties", action="store_true",
                    help="with --drop-empty-targets: keep empty targets for JUNK fragments "
                         "(short / 'and'/'or'/'respectively') so the model still learns to "
                         "SKIP them — reduces hallucination on fragments")
    ap.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                    help="comma-separated LoRA target module suffixes (Phi-4 uses qkv_proj,o_proj,gate_up_proj,down_proj)")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    train_df, _ = data.train_val_split(data.load_train(), n_val=args.n_val)
    rows = []
    for _, r in train_df.iterrows():
        rows.extend(training_pairs(r["structured"], r["eligibility_criteria"]))
    if args.drop_empty_targets:
        import re as _re
        before = len(rows)

        def _is_junk_fragment(x):
            crit = str(x["messages"][-2]["content"]).split("|")[-1].strip()
            wrds = [w for w in _re.findall(r"[A-Za-z]+", crit) if len(w) >= 3]
            return len(wrds) < 2 or bool(_re.match(r"^(and|or|respectively|i\.e|e\.g)\b", crit, _re.I))

        def _keep(x):
            if str(x["messages"][-1]["content"]).strip():
                return True                      # non-empty target: always keep
            # empty target: drop if it's a REAL orphaned criterion (teach the model to
            # FILL it); keep if it's a junk fragment (teach the model to SKIP it ->
            # avoids hallucinating content for fragments). --keep-junk-empties enables this.
            return _is_junk_fragment(x) if args.keep_junk_empties else False

        rows = [x for x in rows if _keep(x)]
        mode = "selective (real orphans only)" if args.keep_junk_empties else "all empties"
        print(f"drop-empty-targets [{mode}]: removed {before - len(rows)} examples "
              f"({len(rows)} kept)")
    n_real = len(rows)
    if args.aug_file:
        import json
        with open(args.aug_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                rows.append({"messages": build_percrit_chat(ex["input"]) +
                             [{"role": "assistant", "content": ex["target"]}]})
        print(f"augmented with {len(rows) - n_real} synthetic pairs from {args.aug_file}")
    ds = Dataset.from_list(rows)
    print(f"per-criterion training examples={len(ds)} (real={n_real})  model={args.model}")

    from cohortx.llm import ensure_chat_template
    tok = ensure_chat_template(AutoTokenizer.from_pretrained(args.model))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True)

    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                      lora_dropout=args.lora_dropout, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()])
    cfg = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs,
                    max_steps=args.max_steps,
                    per_device_train_batch_size=args.batch_size,
                    gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
                    logging_steps=20, save_strategy="no", bf16=True, seed=args.seed,
                    max_length=args.max_len, report_to=[], gradient_checkpointing=True)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"saved adapter -> {args.out}")
    if args.merge:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(args.out + "-merged")
        tok.save_pretrained(args.out + "-merged")
        print(f"saved merged -> {args.out}-merged")


if __name__ == "__main__":
    main()
