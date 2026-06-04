# PST: Peer Self-Training — Submission Package

This package contains the PST source code, trained LoRA adapters, and the three datasets used in the paper.

## Package Contents

```
paper_submission/
├── src/
│   ├── main.py           # Training entry point
│   ├── trainer.py        # PSTTrainer: generation, MI reward, LoRA update
│   ├── config.py         # PSTConfig: all hyperparameters
│   ├── utils/__init__.py # Model loading, generation, MI computation
│   └── requirements.txt
├── datasets/
│   ├── math500_numeric_answer.jsonl   # MATH-500 (numeric answers only)
│   ├── multiarith_train.json          # MultiArith (allenai/lila)
│   └── simuleq.json                   # SimulEq (allenai/lila)
└── pst_models/
    ├── math500/
    │   ├── gemma-2-2b-it/             # LoRA adapter + tokenizer
    │   ├── Llama-3.2-1B-Instruct/
    │   └── Qwen2.5-1.5B-Instruct/
    ├── multiarith/
    │   ├── gemma-2-2b-it/
    │   ├── Llama-3.2-1B-Instruct/
    │   └── Qwen2.5-1.5B-Instruct/
    └── simuleq/
        ├── gemma-2-2b-it/
        ├── Llama-3.2-1B-Instruct/
        └── Qwen2.5-1.5B-Instruct/
```

Each model directory under `pst_models/` contains only the LoRA adapter weights (`adapter_model.safetensors`, `adapter_config.json`) and tokenizer files. The base model weights are loaded automatically from Hugging Face using the path stored in `adapter_config.json`.

## Environment Setup

Python 3.10 is recommended.

```bash
pip install -r src/requirements.txt
```

All scripts below should be run from the **package root** (`paper_submission/`).

## Loading a PST-Trained Model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

dataset = "math500"          # math500 | multiarith | simuleq
model_name = "gemma-2-2b-it" # gemma-2-2b-it | Llama-3.2-1B-Instruct | Qwen2.5-1.5B-Instruct

adapter_path = f"pst_models/{dataset}/{model_name}"

# base model is fetched from HuggingFace (path in adapter_config.json)
import json
base_model_id = json.load(open(f"{adapter_path}/adapter_config.json"))["base_model_name_or_path"]

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_path)
model.eval()
```

## Reproducing PST Training

To retrain PST on a dataset, edit the `data_files=` path in `src/main.py`'s `create_sample_questions` to point to the desired dataset, then run:

```bash
python src/main.py \
  --mode train_and_evaluate \
  --num_epochs 5 \
  --output_dir pst_output
```

Key hyperparameters (all defaults match the paper):

| Argument | Paper value | Description |
|----------|-------------|-------------|
| `--num_epochs` | `5` | Training epochs |
| `--learning_rate` | `1e-6` | AdamW learning rate |
| `--max_new_tokens` | `96` | Max tokens per generation |
| `--lora_rank` | `16` | LoRA rank r |
| `--lora_alpha` | `32` | LoRA alpha |
| `--temperature` | `0.7` | Sampling temperature |

The following hyperparameters are fixed in `src/trainer.py` and are not exposed as CLI arguments:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Optimizer | AdamW | weight_decay = 0.01 |
| LR schedule | Cosine Annealing | T_max = num_epochs |
| Precision | bfloat16 | Automatic mixed precision |
| PMI temperature τ | 3.0 | α_i = σ(−r_i / τ) |
| Gradient clipping | max_norm = 1.0 | Step skipped on non-finite gradients |
| Model order | Reshuffled each epoch | Ensures each model acts as aggregator |

The default model list is defined in `src/config.py` (`PSTConfig.base_model_list`).

After training, the final LoRA adapters are saved to `pst_output/final_models/<model_name>/`.
