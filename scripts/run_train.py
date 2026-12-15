"""Sample CLI script: train and run inference for Part 1 (Transformer) or Part 2 (LLM < 3B).

Usage:
    python scripts/run_train.py --task transformer --config configs/transformer.yaml --variant base
    python scripts/run_train.py --task llm --config configs/llm.yaml --variant sft_base
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run training and prediction for NLP_KG.")
    parser.add_argument("--task", choices=["transformer", "llm"], required=True, help="Which track to run.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--variant", type=str, default="base", help="Config profile (e.g., base, sft_base, improved).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: dispatch to src.transformer.train or src.llm.train_sft / src.llm.train_improved
    raise NotImplementedError(
        f"Implement training entrypoint for task={args.task}, variant={args.variant} (config={args.config})"
    )


if __name__ == "__main__":
    main()
