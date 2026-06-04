# utils.py
import os
import logging
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    LogitsProcessorList,
    LogitsProcessor,
)


torch._dynamo.config.suppress_errors = True
torch._dynamo.config.cache_size_limit = 512

GSM8K_SUFFIX = """Your response with reasoning in 30 words:"""

# ---------- Loading (single device, bf16 forward) ----------

def load_model_and_tokenizer(model_name: str, device: str = "cuda"):
    """Load a HF model and tokenizer onto a single device (bf16 forward)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    kwargs = dict(
        torch_dtype=torch.bfloat16,   # use torch.float16 if your GPU lacks bf16
        device_map=None,
        trust_remote_code=True,
    )
    if "gemma-2" in model_name.lower():
        kwargs["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def load_model_and_tokenizer_from_path(
    model_path: str, device: str = "cuda"
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a local model + tokenizer onto a single device (bf16 forward)."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        kwargs = dict(
            torch_dtype=torch.bfloat16,
            device_map=None,
            trust_remote_code=True,
        )
        if "gemma-2" in model_path.lower():
            kwargs["attn_implementation"] = "eager"
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).to(device)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer
    except Exception as e:
        logging.error(f"Failed to load model from {model_path}: {e}")
        raise


# ---------- Generation ----------

class SafeClampLogitsProcessor(LogitsProcessor):
    """Clamp and sanitize logits during generation to avoid NaN/Inf."""
    def __init__(self, min_val: float = -100.0, max_val: float = 100.0):
        self.min_val = min_val
        self.max_val = max_val

    def __call__(self, input_ids, scores):
        orig_dtype = scores.dtype
        scores = scores.to(torch.float32)
        scores = torch.nan_to_num(scores, nan=self.min_val, neginf=self.min_val, posinf=self.max_val)
        scores = torch.clamp(scores, min=self.min_val, max=self.max_val)
        return scores.to(orig_dtype)


from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

def generate_response(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_length: int = 512,      # kept for API compatibility, not used directly
    max_new_tokens: int = 128,
    device: Optional[str] = None,
    temperature: float = 0.7,
    do_sample: bool = True,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
) -> str:
    """Fast, stable text generation on the model's device."""
    model.eval()
    device = device or next(model.parameters()).device

    # --- resolve special tokens safely
    eos_id = eos_token_id if eos_token_id is not None else (
        tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    )
    if eos_id is None:
        raise ValueError("eos_token_id and tokenizer.eos_token_id are both None.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_id
    pad_id = pad_token_id if pad_token_id is not None else tokenizer.pad_token_id

    # --- neutralize leftover generation_config to avoid dual-length paths
    if hasattr(model, "generation_config"):
        try:
            model.generation_config.max_length = None
            model.generation_config.max_new_tokens = None
            # prefer dynamic cache to avoid static max-len mismatches
            model.generation_config.cache_implementation = "dynamic"
        except Exception:
            pass

    # --- tokenize
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_len = int(inputs["input_ids"].shape[1])
    total_max_len = input_len + int(max_new_tokens)   # single source of truth

    # model.config._attn_implementation = "eager"

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=total_max_len,          
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            logits_processor=LogitsProcessorList([SafeClampLogitsProcessor(-100.0, 100.0)]),
            use_cache=True,
            cache_implementation="dynamic",   
        )

    gen = outputs[0, input_len:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


# ---------- Mutual Information ----------

def calculate_mutual_information(
    model,
    tokenizer,
    y_N: str,
    y_i: str,
    device: str = "cuda",
) -> float:
    """
    MI ≈ (log p(y_N | y_i) − log p(y_N)) / |y_N_tokens|
    Uses BOS to align prediction positions and averages per token.
    """
    model.eval()
    if not y_N or y_N.strip() == "":
        return float("nan")

    with torch.no_grad():
        # Get a valid BOS token ID; fall back to EOS if BOS is undefined
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        if bos_id is None:
            raise ValueError("Neither BOS nor EOS token is defined in tokenizer.")

        def add_bos(text: str) -> torch.Tensor:
            """Tokenize text and prepend BOS token."""
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids  # shape [1, T]
            ids = ids.to(dtype=torch.long)  # ensure integer type
            bos = torch.tensor([[bos_id]], dtype=torch.long)
            out = torch.cat([bos, ids], dim=1)  # shape [1, 1+T]
            return out

        # ---- Compute log p(y_N) ----
        ids_N = add_bos(y_N).to(device=device, dtype=torch.long)
        # Create attention mask (1 for valid tokens)
        if tokenizer.pad_token_id is not None:
            att_N = (ids_N != tokenizer.pad_token_id)
        else:
            att_N = torch.ones_like(ids_N, dtype=torch.bool)
        att_N = att_N.to(dtype=torch.long)

        logits = model(input_ids=ids_N, attention_mask=att_N).logits.float()
        logp = F.log_softmax(logits, dim=-1)
        lp = logp[:, :-1, :]                 # prediction for next token
        labels = ids_N[:, 1:]                # target tokens
        tok_logp_base = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        lp_base = tok_logp_base.sum()

        # ---- Compute log p(y_N | y_i) ----
        ids_i = add_bos(y_i).to(device=device, dtype=torch.long)
        # Concatenate input sequences and ensure long dtype
        ids_comb = torch.cat([ids_i, ids_N[:, 1:]], dim=1).to(dtype=torch.long)
        if tokenizer.pad_token_id is not None:
            att_comb = (ids_comb != tokenizer.pad_token_id)
        else:
            att_comb = torch.ones_like(ids_comb, dtype=torch.bool)
        att_comb = att_comb.to(dtype=torch.long)

        logits_c = model(input_ids=ids_comb, attention_mask=att_comb).logits.float()
        logp_c = F.log_softmax(logits_c, dim=-1)

        Ti = ids_i.size(1)          # length of y_i (including BOS)
        Tn = ids_N.size(1) - 1      # length of y_N (excluding its BOS)
        lp_slice = logp_c[:, Ti - 1: Ti - 1 + Tn, :]  # prediction window for y_N
        labels_yN = ids_comb[:, Ti: Ti + Tn]          # true y_N tokens

        tok_logp_cond = lp_slice.gather(-1, labels_yN.unsqueeze(-1)).squeeze(-1)
        lp_cond = tok_logp_cond.sum()

        # ---- Compute normalized MI ----
        L = max(Tn, 1)
        mi = (lp_cond - lp_base) / float(L)
        mi_val = mi.item()
        if not np.isfinite(mi_val):
            return float("nan")
        return float(mi_val)

def create_conversation_prompt(question: str, previous_responses: List[str]) -> str:
    """Build a GSM8K-style prompt including previous responses.
    The model should read them (they may be wrong) and give its own reasoning step by step.
    """
    # prompt = f"Question: {question}"
    prompt = f"{question}"
    for i, response in enumerate(previous_responses, 1):
        prompt += f"\n Reference response {i}: {response}"
    prompt += "\n After reading the above references (may not be correct), please write your own answer in 50 words:"
    return prompt

# ---------- Sanity check ----------

def sanity_check_model_and_generation(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    question: str = "2 + 2 = ?",
    max_new_tokens: int = 16,
    temperature: float = 1.0,
    top_p: float = 0.9,
):
    """Quick one-shot generation to verify model runs end-to-end."""
    device = next(model.parameters()).device
    prompt = f"Q: {question}\nA:"
    enc2 = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **enc2,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen = out[0, enc2.input_ids.shape[1]:]
    answer = tokenizer.decode(gen, skip_special_tokens=True).strip()
    print("Checking model:", model.config.name_or_path)
    print(f"Question: {question}")
    print(f"Answer  : {answer}")


def save_model_and_tokenizer(model, tokenizer, save_path: str) -> None:
    """Save model weights and tokenizer."""
    os.makedirs(save_path, exist_ok=True)
    model_to_save = getattr(model, "module", model)
    try:
        model_to_save.save_pretrained(save_path, safe_serialization=True)
    except TypeError:
        model_to_save.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"[SAVE] Model and tokenizer saved to: {save_path}")
