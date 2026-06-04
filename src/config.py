"""
Configuration file for PST (Peer Self-Training) algorithm.
"""

import argparse
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PSTConfig:
    """Configuration class for PST training."""

    # Model configuration
    base_model_list: List[str] = field(default_factory=list)
    device: str = "cuda"

    # Training configuration
    learning_rate: float = 1e-6
    num_epochs: int = 5
    batch_size: int = 1  # Currently supports only batch size 1

    # Generation configuration
    max_length: int = 512
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True

    # Output configuration
    output_dir: str = "./pst_output"
    save_every_epoch: bool = True
    checkpoint_path: Optional[str] = None

    # Logging configuration
    log_level: str = "INFO"
    save_training_history: bool = True

    # ---- LoRA configuration ----
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None

    def __post_init__(self):
        if not self.base_model_list:
            self.base_model_list = [
                "google/gemma-2-2b-it",
                # "meta-llama/Llama-3.2-1B-Instruct",
                # "meta-llama/Llama-3.2-3B-Instruct",
                "Qwen/Qwen2.5-1.5B-Instruct",
                "zhenting/evolm-1B-160BT-cpt-MixedFW8FM42-sftep1-sampled500k_first200k_qwen7b",
            ]

        if self.lora_target_modules is None:
            self.lora_target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser with all PST configuration options."""
    parser = argparse.ArgumentParser(description="PST Training Configuration")

    # Model configuration
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run training on (cuda/cpu or 'cuda:0,cuda:1')",
    )

    # Training configuration
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-6,
        help="Learning rate for model optimization",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=5,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for training",
    )

    # Generation configuration
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum length for generated responses",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=96,
        help="Maximum new tokens",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for text generation",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p sampling parameter",
    )
    parser.add_argument(
        "--do_sample",
        action="store_true",
        default=True,
        help="Whether to use sampling for generation",
    )

    # Output configuration
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./pst_output",
        help="Directory to save trained models and checkpoints",
    )
    parser.add_argument(
        "--save_every_epoch",
        action="store_true",
        default=True,
        help="Save models after every epoch",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from (DISABLED for LoRA version)",
    )

    # Logging configuration
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument(
        "--save_training_history",
        action="store_true",
        default=True,
        help="Save training history to file",
    )

    # Mode configuration
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "evaluate", "train_and_evaluate"],
        default="train_and_evaluate",
        help="Mode to run the script in",
    )

    # LoRA configuration
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=16,
        help="LoRA rank r",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout",
    )

    return parser


def load_config_from_args(args) -> PSTConfig:
    """Create PSTConfig from parsed arguments."""
    return PSTConfig(
        device=args.device,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
        output_dir=args.output_dir,
        save_every_epoch=args.save_every_epoch,
        checkpoint_path=args.checkpoint_path,
        log_level=args.log_level,
        save_training_history=args.save_training_history,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )


# Default configuration
DEFAULT_CONFIG = PSTConfig()
