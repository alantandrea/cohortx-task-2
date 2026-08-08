"""Causal-LM (MediPhi) end-to-end predictor: criteria text -> full triple set.

Used both for LoRA fine-tuning targets and inference. End-to-end (the model
emits the whole hierarchical structure itself), which suits an instruct LLM far
better than the per-criterion scaffolding the tiny flan-t5 needed.
"""
from __future__ import annotations

from typing import List, Optional

# Reuse the shared task instruction / scaffold spec.
from .fewshot import TASK_INSTRUCTION


# Some models (e.g. base Llama-3 derivatives like OpenBioLLM) ship no chat
# template. Fall back to the standard Llama-3 template so apply_chat_template works.
_LLAMA3_TEMPLATE = (
    "{{- bos_token }}{%- for message in messages %}{{- '<|start_header_id|>' "
    "+ message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim "
    "+ '<|eot_id|>' }}{%- endfor %}{%- if add_generation_prompt %}{{- "
    "'<|start_header_id|>assistant<|end_header_id|>\n\n' }}{%- endif %}"
)


def ensure_chat_template(tokenizer):
    if getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = _LLAMA3_TEMPLATE
    return tokenizer


def apply_chat(tok, msgs, add_generation_prompt: bool = True) -> str:
    """apply_chat_template with reasoning DISABLED for models that support it.

    Qwen3 ships a hybrid reasoning template: by default the generation prompt is
    just `...assistant\\n` and the model emits a `<think>...</think>` block before
    the answer — which would corrupt every triple line. Passing
    enable_thinking=False makes the template inject an empty closed
    `<think>\\n\\n</think>\\n\\n`, so the model answers directly. This EXACTLY
    matches how SFTTrainer renders the training targets (the empty think block is
    always present on the final assistant turn), so train and inference align.

    For models whose template ignores/rejects the kwarg (MediPhi, Phi-4,
    Llama-3), behaviour is unchanged — the kwarg is a no-op or dropped.
    """
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
            enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt)


def build_chat(criteria_text: str) -> List[dict]:
    # Fold the instruction into the user turn (no separate system role): some
    # chat templates (e.g. Mistral/BioMistral) reject a leading system message.
    return [
        {"role": "user",
         "content": f"{TASK_INSTRUCTION}\n\nEligibility criteria:\n{criteria_text}"},
    ]


class CausalTriplePredictor:
    def __init__(
        self,
        model_name: str = "microsoft/MediPhi-Clinical",
        adapter: Optional[str] = None,
        device: str = "cuda",
        max_new_tokens: int = 1600,
        min_new_tokens: int = 0,
    ):
        self.model_name = model_name
        self.adapter = adapter
        self.device = device
        self.max_new_tokens = max_new_tokens
        # Decode-time count lever: forces the model past its early EOS so it
        # keeps emitting triples (MediPhi under-generates, stopping ~380 tokens).
        self.min_new_tokens = min_new_tokens
        self._tok = None
        self._model = None

    def _ensure(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = ensure_chat_template(AutoTokenizer.from_pretrained(self.model_name))
            dtype = torch.float32 if self.device == "cpu" else "auto"
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=dtype, trust_remote_code=True,
            )
            if self.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, self.adapter)
                model = model.merge_and_unload()
            self._model = model.to(self.device)
            if self._tok.pad_token_id is None:
                self._tok.pad_token = self._tok.eos_token
        return self._tok, self._model

    def _eos_ids(self, tok):
        """Stop tokens: default EOS + Llama-3's <|eot_id|> if present. Without this
        a Llama-3 model finishes its triples but rambles to max_new_tokens."""
        ids = {tok.eos_token_id}
        for t in ("<|eot_id|>", "<|end|>", "<|endoftext|>", "<|im_end|>"):
            tid = tok.convert_tokens_to_ids(t)
            if tid is not None and tid >= 0 and tid != tok.unk_token_id:
                ids.add(tid)
        return [i for i in ids if i is not None]

    def predict_one(self, criteria_text: str) -> str:
        import torch
        tok, model = self._ensure()
        msgs = build_chat(criteria_text)
        text = apply_chat(tok, msgs, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=3072).to(model.device)
        with torch.no_grad():
            # NOTE: do NOT use repetition_penalty / no_repeat_ngram here — they
            # penalize the format tokens (quotes, " — ", "Inclusion Criterion")
            # that MUST repeat in every triple, which mangles the output format.
            gen = model.generate(
                **enc, max_new_tokens=self.max_new_tokens,
                min_new_tokens=self.min_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=self._eos_ids(tok),
            )
        return tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def predict_many(self, criteria_texts, batch_size: int = 6) -> list:
        """Batched e2e generation (LEFT-padding, like the per-criterion path) — far
        faster than one row at a time. Greedy + left-pad => identical output to
        predict_one. batch_size kept modest because each row can emit up to
        max_new_tokens (memory ~ batch_size * (prompt+max_new_tokens))."""
        import torch
        tok, model = self._ensure()
        tok.padding_side = "left"
        out = []
        for i in range(0, len(criteria_texts), batch_size):
            chunk = list(criteria_texts[i : i + batch_size])
            texts = [apply_chat(tok, build_chat(c), add_generation_prompt=True)
                     for c in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                      max_length=3072).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                     min_new_tokens=self.min_new_tokens,
                                     do_sample=False, pad_token_id=tok.pad_token_id,
                                     eos_token_id=self._eos_ids(tok))
            for j in range(len(chunk)):
                new = gen[j][enc["input_ids"].shape[1]:]
                out.append(tok.decode(new, skip_special_tokens=True).strip())
        return out
