#!/usr/bin/env python3
"""
Main script for running PST (Peer Self-Training).
Collects responses before and after training and saves them.
"""

import argparse
import os
import logging
from typing import List, Any
import json

from datasets import load_dataset
from trainer import PSTTrainer
from config import create_parser, load_config_from_args


def create_sample_questions(limit: int = 500) -> List[str]:
    """Load questions from local simuleq.json (allenai/lila format)."""
    ds = load_dataset(
        "json",
        data_files="datasets/simuleq.json",
        field="Instances",
    )
    split = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    if "split" in split.column_names:
        split = split.filter(lambda ex: ex.get("split", "").lower().startswith("train"))

    questions: List[str] = []
    for ex in split:
        q = ex.get("Input") or ex.get("question") or ex.get("text") or ex.get("input")
        if not q:
            continue
        q = str(q).strip()
        if not q:
            continue
        questions.append(f"Question: {q}")
        if limit is not None and len(questions) >= limit:
            break
    return questions

def setup_logging(log_level: str):
    """Configure logging to file and stdout."""
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler("logs/pst_training.log"),
            logging.StreamHandler(),
        ],
    )


def save_json(obj: Any, path: str):
    """Save a Python object as pretty JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    logging.getLogger(__name__).info(f"Saved JSON to {path}")


def collect_responses_block(trainer: PSTTrainer, questions: List[str]):
    """Collect one response per model for each question."""
    results = {
        "model_order": list(
            getattr(
                trainer,
                "model_names",
                [f"Model_{i}" for i in range(len(trainer.models))],
            )
        ),
        "items": [],
    }
    logger = logging.getLogger(__name__)
    for q in questions:
        try:
            rs = trainer._generate_responses_independent(q)
        except Exception as e:
            logger.error(f"Failed to generate response for question: {q}\n{e}")
            rs = []
        results["items"].append(
            {
                "question": q,
                "responses": rs,
            }
        )
    return results


def main():
    parser = create_parser()
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    config = load_config_from_args(args)
    os.makedirs(config.output_dir, exist_ok=True)

    questions = create_sample_questions()
    train_questions = questions

    logger.info(f"Training questions: {len(train_questions)}")
    logger.info(f"Configuration: {config}")

    logger.info("Initializing PST trainer...")
    trainer = PSTTrainer(config)

    # Baseline (before training)
    logger.info("Collecting baseline responses (before training)...")
    baseline_train = collect_responses_block(trainer, train_questions)
    save_json(
        baseline_train,
        os.path.join(config.output_dir, "baseline_train_responses.json"),
    )

    did_train = False
    if args.mode in ["train", "train_and_evaluate"]:
        did_train = True
        if getattr(config, "checkpoint_path", None) and os.path.exists(
            config.checkpoint_path
        ):
            logger.info(f"Resuming training from checkpoint: {config.checkpoint_path}")
            trainer.train_from_checkpoint(
                config.checkpoint_path, train_questions, config.num_epochs
            )
        else:
            logger.info("Starting new training...")
            trainer.train(train_questions, config.num_epochs)

        final_output_dir = os.path.join(config.output_dir, "final_models")
        trainer.save_final_models(final_output_dir)

    if did_train:
        logger.info("Collecting final responses (after training)...")
        final_train = collect_responses_block(trainer, train_questions)
        save_json(
            final_train,
            os.path.join(config.output_dir, "final_train_responses.json"),
        )
    else:
        logger.info("No training performed; skipping final response collection.")

    logger.info(f"All outputs saved to: {config.output_dir}")


if __name__ == "__main__":
    main()
