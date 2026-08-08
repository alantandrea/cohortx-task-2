"""Per-criterion MediPhi: clinical-LLM content generation inside our
deterministic scaffold.

Combines the two validated levers:
  - our enum-segmentation gives the right TRIPLE COUNT (flan-t5 hit 27.9/row vs
    MediPhi end-to-end's under-generating 22.9), and the scaffold is guaranteed;
  - MediPhi gives better CONTENT wording (worth +0.03 on the real LB).

The model is given ONE criterion and emits only its content triples as
"SUBJECT ||| PREDICATE ||| OBJECT" lines (placeholder subject "Criterion" for
direct facts, real entity for nested). assemble.py adds the scaffold and the
criterion numbering.
"""
from __future__ import annotations

from typing import List, Optional

from .assemble import assemble
from .prepare import TGT_DELIM, build_examples, format_input
from .segment import segment

import os as _os
from .fewshot import _PRED_VOCAB as _PV

PERCRIT_INSTRUCTION = (
    "You extract structured triples from ONE clinical-trial eligibility "
    "criterion. Output only triple lines, one per line, formatted EXACTLY as:\n"
    "SUBJECT ||| PREDICATE ||| OBJECT\n"
    "Rules:\n"
    "- Use 'Criterion' as SUBJECT for facts about this criterion itself.\n"
    "- Use the specific medical entity as SUBJECT for nested facts "
    "(e.g. 'Identified culprit lesion ||| confirmed by ||| IVUS').\n"
    "- PREDICATE is a short descriptive relation (e.g. 'age', 'procedure', "
    "'excludes patients with').\n"
    "- Preserve the original wording; do not reformulate. Output ONLY the lines."
)
# Predicate guidance (COHORTX_PRED_GUIDE=1): steer toward the GT's canonical
# predicate vocabulary — predicate is the weakest matched field (0.83). Train +
# inference must agree on this flag.
if _os.environ.get("COHORTX_PRED_GUIDE") == "1":
    PERCRIT_INSTRUCTION += (
        "\n- Prefer these exact PREDICATE labels when one fits: " + _PV + ".")
# Verbatim-OBJECT coaching (COHORTX_VERBATIM=1): the annotation analysis showed GT
# objects are ~91% CONTIGUOUS VERBATIM spans of the criterion text, and the metric
# rewards exact words. Coach the model to COPY object spans instead of paraphrasing.
# Train + inference must agree on this flag.
if _os.environ.get("COHORTX_VERBATIM") == "1":
    PERCRIT_INSTRUCTION += (
        "\n- CRITICAL: the OBJECT must be a CONTIGUOUS span of words copied EXACTLY "
        "from the criterion text — identical words, identical order. Do NOT use a "
        "synonym, do NOT summarize, do NOT merge separate clauses, do NOT add words "
        "absent from the criterion. When unsure, copy the literal phrase. For example, "
        "from 'Adults aged 18 to 75 years with type 2 diabetes': "
        "'Criterion ||| age ||| 18 to 75 years' and "
        "'Criterion ||| diagnosis ||| type 2 diabetes' (objects copied verbatim).")


def build_percrit_chat(criterion_input: str) -> List[dict]:
    return [
        {"role": "system", "content": PERCRIT_INSTRUCTION},
        {"role": "user", "content": criterion_input},
    ]


def training_pairs(struct: str, raw: str) -> List[dict]:
    """Chat-format per-criterion training examples for one trial."""
    rows = []
    for ex in build_examples(struct, raw):
        rows.append({"messages": build_percrit_chat(ex.input) +
                     [{"role": "assistant", "content": ex.target}]})
    return rows


class PerCriterionCausalPredictor:
    def __init__(self, model_name: str, adapter: Optional[str] = None,
                 device: str = "cuda", max_new_tokens: int = 256):
        self.model_name = model_name
        self.adapter = adapter
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._tok = None
        self._model = None

    def _ensure(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from .llm import ensure_chat_template
            self._tok = ensure_chat_template(AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True))
            dtype = torch.float32 if self.device == "cpu" else "auto"
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=dtype, trust_remote_code=True)
            if self.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, self.adapter).merge_and_unload()
            self._model = model.to(self.device)
            if self._tok.pad_token_id is None:
                self._tok.pad_token = self._tok.eos_token
        return self._tok, self._model

    def _gen(self, criterion_input: str) -> str:
        return self._gen_batch([criterion_input])[0]

    def _gen_batch(self, criterion_inputs, batch_size: int = 16):
        """Batched greedy generation. LEFT-padding is required for decoder-only
        models so generation isn't corrupted by right-side pad tokens; with left
        padding, batched greedy output is identical to one-at-a-time."""
        import torch
        from .llm import apply_chat
        tok, model = self._ensure()
        tok.padding_side = "left"
        # Stop tokens incl. Qwen3 <|im_end|>, else batched gen rambles to max_new.
        eos_ids = {tok.eos_token_id}
        for t in ("<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(t)
            if tid is not None and tid >= 0 and tid != tok.unk_token_id:
                eos_ids.add(tid)
        eos_ids = [i for i in eos_ids if i is not None]
        out = []
        for i in range(0, len(criterion_inputs), batch_size):
            chunk = criterion_inputs[i : i + batch_size]
            texts = [apply_chat(tok, build_percrit_chat(c), add_generation_prompt=True)
                     for c in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                      max_length=1024).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                     do_sample=False, pad_token_id=tok.pad_token_id,
                                     eos_token_id=eos_ids)
            for j in range(len(chunk)):
                new = gen[j][enc["input_ids"].shape[1]:]
                out.append(tok.decode(new, skip_special_tokens=True).strip())
        return out

    def predict_one(self, raw_text: str) -> str:
        crits = segment(raw_text)
        if not crits:
            return ""
        preds = self._gen_batch([format_input(c.section, c.text, context=raw_text) for c in crits])
        return assemble(crits, preds)
