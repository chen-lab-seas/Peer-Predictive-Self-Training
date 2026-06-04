import os
import json
import logging
import random
from typing import List, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
from peft import LoraConfig, get_peft_model

from utils import (
    load_model_and_tokenizer,
    save_model_and_tokenizer,
    generate_response,
    calculate_mutual_information,
    GSM8K_SUFFIX,
    create_conversation_prompt,
)


class PSTTrainer:
    def __init__(self, args):
        """
        args: PSTConfig
        """
        self.args = args
        self.device = args.device if hasattr(args, "device") else "cuda"

        self.models: List[torch.nn.Module] = []
        self.model_names: List[str] = []
        self.tokenizers = []
        self.optimizers = []
        self.schedulers = []

        self._load_all_models()

        self.training_history = {
            "mutual_information_scores": [],
            "model_responses": [],
            "questions": [],
        }

    # ------------------------ Model loading (LoRA) ------------------------

    def _load_all_models(self):
        """Load base models, wrap with LoRA, and create optimizers (only LoRA params train)."""
        print("Loading models with LoRA adapters...")

        target_devices = self._available_devices()
        model_list = getattr(self.args, "base_model_list", None) or []
        if not model_list:
            raise ValueError("No base_model_list provided in config.")

        print(f"[DEVICES] {target_devices} (round-robin per model)")
        print(f"[MODELS]  {model_list}")

        success = 0

        for idx, model_name in enumerate(tqdm(model_list, desc="Loading models")):
            try:
                target_device = target_devices[idx % len(target_devices)]
                base_model, tokenizer = load_model_and_tokenizer(
                    model_name, device=target_device
                )

                lora_cfg = LoraConfig(
                    r=getattr(self.args, "lora_rank", 16),
                    lora_alpha=getattr(self.args, "lora_alpha", 32),
                    lora_dropout=getattr(self.args, "lora_dropout", 0.05),
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=getattr(
                        self.args,
                        "lora_target_modules",
                        None,
                    )
                    or [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                )

                model = get_peft_model(base_model, lora_cfg)
                model.to(target_device)

                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=self.args.learning_rate,
                    weight_decay=0.01,
                )
                scheduler = lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=self.args.num_epochs
                )

                self.models.append(model)
                self.tokenizers.append(tokenizer)
                self.optimizers.append(optimizer)
                self.schedulers.append(scheduler)
                self.model_names.append(model_name)

                success += 1
                print(f"Successfully loaded {model_name} on {target_device}")
            except Exception as e:
                print(f"Failed to load {model_name}: {e}")

        print(f"Loaded {success}/{len(model_list)} models successfully")

    # ------------------------ Utilities ------------------------

    def _available_devices(self) -> List[str]:
        """
        Return a list of device strings to place models on.
        If args.device is like 'cuda:0,cuda:1', it is honored.
        """
        dev = getattr(self.args, "device", None)

        # Allow comma-separated list of devices
        if isinstance(dev, str) and "cuda" in dev and "," in dev:
            parts = [p.strip() for p in dev.split(",") if p.strip()]
            if parts:
                return parts

        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            if n > 1:
                return [f"cuda:{i}" for i in range(n)]
            else:
                return ["cuda:0"]

        return ["cpu"]

    def _device_of(self, model: torch.nn.Module) -> torch.device:
        """Get the device where the model's parameters live."""
        return next(model.parameters()).device

    def _shuffle_models_inplace(
        self, epoch: int, deterministic: bool = True, base_seed: int = 0
    ):
        """
        Shuffle the order of (models, tokenizers, optimizers, schedulers, model_names) in sync.
        This changes which model becomes 'last' (y_N) for the current epoch without moving tensors.
        """
        bundle = list(
            zip(
                self.models,
                self.tokenizers,
                self.optimizers,
                self.schedulers,
                self.model_names,
            )
        )
        if not bundle:
            return

        if deterministic:
            rng = random.Random(base_seed ^ epoch)
            rng.shuffle(bundle)
        else:
            random.shuffle(bundle)

        (
            self.models,
            self.tokenizers,
            self.optimizers,
            self.schedulers,
            self.model_names,
        ) = map(list, zip(*bundle))

        logging.info(
            f"[SHUFFLE][epoch {epoch+1}] order → {[n.split('/')[-1] for n in self.model_names]}"
        )

    # ------------------------ Generation helpers ------------------------

    def _trim_generated(self, text: str) -> str:
        stop_markers = [
            "\n\nQuestion:",
            "\nQuestion:",
            "Question:",
            "\nResponse:",
            "\nAssistant:",
            "\nUser:",
            "\nQ:",
            "Q:",
            "\nA:",
            "A:",
            "User:",
            "Assistant:",
        ]
        lead_strips = ["Response:", "Answer:", "A:", "Assistant:", "assistant:"]

        cut = len(text)
        for m in stop_markers:
            idx = text.find(m)
            if idx != -1:
                cut = min(cut, idx)
        out = text[:cut].strip()
        for lbl in lead_strips:
            if out.startswith(lbl):
                out = out[len(lbl) :].lstrip()
                break
        return out

    def _generate_responses(self, question: str) -> List[str]:
        """Generate one response per model, later models see previous responses."""
        responses: List[str] = []
        previous_responses: List[str] = []

        for i, (model, tokenizer) in enumerate(zip(self.models, self.tokenizers)):
            if i == 0:
                prompt = f"Question: {question}\n{GSM8K_SUFFIX}"
            else:
                prompt = create_conversation_prompt(question, previous_responses)

            raw = generate_response(
                model,
                tokenizer,
                prompt,
                max_new_tokens=self.args.max_new_tokens,
                temperature=self.args.temperature,
                device=None,
            )
            resp = self._trim_generated(raw)
            if not resp:
                resp = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
            responses.append(resp)
            previous_responses.append(resp)

        return responses

    def _generate_responses_independent(self, question: str) -> List[str]:
        """Generate responses where each model only sees the question."""
        responses: List[str] = []

        for model, tokenizer in zip(self.models, self.tokenizers):
            prompt = f"Question: {question}\n\n{GSM8K_SUFFIX}"
            raw = generate_response(
                model,
                tokenizer,
                prompt,
                max_new_tokens=self.args.max_new_tokens,
                temperature=self.args.temperature,
                device=None,
            )
            resp = self._trim_generated(raw)
            if not resp:
                resp = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
            responses.append(resp)

        return responses

    # ------------------------ MI + Update ------------------------

    def _calculate_mutual_information_scores(self, responses: List[str]) -> List[float]:
        """Calculate MI scores against the last response."""
        if len(responses) < 2:
            return [0.0] * len(responses)

        y_N = responses[-1]
        mi_scores: List[float] = []

        for i, (model, tokenizer) in enumerate(zip(self.models, self.tokenizers)):
            if i == len(responses) - 1:
                mi_scores.append(0.0)
                continue
            y_i = responses[i]
            dev = self._device_of(model)
            mi_score = calculate_mutual_information(
                model, tokenizer, y_N, y_i, device=str(dev)
            )
            mi_scores.append(mi_score)

        return mi_scores

    def _has_nonfinite_grads(self, model) -> bool:
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                return True
        return False

    def _update_models_with_rewards(
        self, mi_scores: List[float], responses: List[str], mi_temp: float = 3.0
    ):
        if not self.models:
            logging.warning("[PST] No models loaded; skipping update.")
            return

        num_models = len(self.models)
        if len(mi_scores) < num_models:
            mi_scores = list(mi_scores) + [float("nan")] * (num_models - len(mi_scores))

        for i, (model, optimizer, scheduler) in enumerate(
            zip(self.models, self.optimizers, self.schedulers)
        ):
            raw = mi_scores[i]
            if raw is None or (
                isinstance(raw, float)
                and (not np.isfinite(raw) or raw in (float("inf"), float("-inf")))
            ):
                logging.warning(
                    f"[PST] MI for model {i} is non-finite; skipping update."
                )
                continue

            if i >= len(responses):
                logging.warning(f"[PST] No response for model {i}; skipping.")
                continue

            response = responses[i]
            tok = self.tokenizers[i]

            dev = self._device_of(model)

            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token

            enc = tok(
                response,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(dev)
            labels = enc["input_ids"].clone()
            if "attention_mask" in enc:
                labels[enc["attention_mask"] == 0] = -100

            model.train()
            optimizer.zero_grad(set_to_none=True)

            try:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(**enc)
                    logits = outputs.logits

                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()

                    loss_ce = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                    )

                    coeff = torch.sigmoid(
                        torch.tensor(-raw, device=dev, dtype=torch.float32)
                        / max(mi_temp, 1e-6)
                    )
                    scaled_loss = (loss_ce * coeff).float()

                scaled_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if self._has_nonfinite_grads(model):
                    logging.warning(
                        f"[PST] non-finite gradients; skipping optimizer.step() for model {i}"
                    )
                    optimizer.zero_grad(set_to_none=True)
                    model.eval()
                    continue

                optimizer.step()
                scheduler.step()

            except RuntimeError as e:
                logging.error(f"[PST] update failed on model {i}: {e}")
                optimizer.zero_grad(set_to_none=True)
            finally:
                model.eval()

    # ------------------------ Train & Evaluate ------------------------

    def train(self, questions: List[str], num_epochs: int = 10):
        print(
            f"Starting PST training with {len(self.models)} models for {num_epochs} epochs"
        )

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            seed = getattr(self.args, "shuffle_seed", 12345)
            self._shuffle_models_inplace(epoch, deterministic=True, base_seed=seed)

            epoch_mi_scores = []

            for question in tqdm(questions, desc=f"Epoch {epoch + 1}"):
                responses = self._generate_responses(question)
                mi_scores = self._calculate_mutual_information_scores(responses)
                self._update_models_with_rewards(mi_scores, responses)

                epoch_mi_scores.append(mi_scores)
                self.training_history["mutual_information_scores"].append(mi_scores)
                self.training_history["model_responses"].append(responses)
                self.training_history["questions"].append(question)

            if len(epoch_mi_scores) == 0:
                avg_mi_scores = np.array([np.nan] * len(self.models))
            else:
                avg_mi_scores = np.nanmean(
                    np.array(epoch_mi_scores, dtype=np.float64), axis=0
                )

            print(f"[Epoch {epoch+1}] Average MI scores per model: {avg_mi_scores}")

            if getattr(self.args, "save_every_epoch", True):
                self._save_models(epoch)
                print(f"Epoch {epoch + 1} completed. Models saved.")

    def train_from_checkpoint(
        self, checkpoint_path: str, questions: List[str], num_epochs: int = 10
    ):
        raise NotImplementedError(
            "LoRA version currently does not support train_from_checkpoint. "
            "Please start a new run, or we can wire up PeftModel.from_pretrained separately."
        )

    def evaluate(self, test_questions: List[str]) -> Dict:
        """Evaluate the trained models on test questions (independent generation)."""
        print("Evaluating models...")

        results = {
            "questions": test_questions,
            "responses": [],
            "mutual_information_scores": [],
            "average_mi_scores": [],
        }

        for question in tqdm(test_questions, desc="Evaluating"):
            responses = self._generate_responses_independent(question)
            mi_scores = self._calculate_mutual_information_scores(responses)
            results["responses"].append(responses)
            results["mutual_information_scores"].append(mi_scores)

        if len(results["mutual_information_scores"]) == 0:
            avg_mi = [float("nan")] * len(self.models)
        else:
            arr = np.array(results["mutual_information_scores"], dtype=np.float64)
            avg_mi = np.nanmean(arr, axis=0).tolist()

        results["average_mi_scores"] = avg_mi
        print(f"Evaluation completed. Average MI scores: {avg_mi}")
        return results

    # ------------------------ Save ------------------------

    def _save_models(self, epoch: int):
        """Save all models after training epoch."""
        save_dir = os.path.join(self.args.output_dir, f"epoch_{epoch}")
        os.makedirs(save_dir, exist_ok=True)

        for i, (model, tokenizer) in enumerate(zip(self.models, self.tokenizers)):
            model_name = self.model_names[i].split("/")[-1]
            model_path = os.path.join(save_dir, model_name)
            save_model_and_tokenizer(model, tokenizer, model_path)

        history_path = os.path.join(save_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.training_history, f, indent=2)

    def save_final_models(self, output_dir: str):
        """Save the final trained models."""
        os.makedirs(output_dir, exist_ok=True)

        for i, (model, tokenizer) in enumerate(zip(self.models, self.tokenizers)):
            model_name = self.model_names[i].split("/")[-1]
            model_path = os.path.join(output_dir, model_name)
            save_model_and_tokenizer(model, tokenizer, model_path)

        history_path = os.path.join(output_dir, "final_training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.training_history, f, indent=2)

        print(f"Final models saved to {output_dir}")
