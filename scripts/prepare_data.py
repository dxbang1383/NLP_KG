"""Sample CLI script: download WebNLG+ 2020 and prepare data/processed/{train,val,test}.jsonl.

Usage:
    python scripts/prepare_data.py --config configs/transformer.yaml
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare WebNLG+ 2020 Text-to-Triples dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/transformer.yaml"), help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: call pipeline function from src.data using args.config
    raise NotImplementedError(f"Implement data preparation in src/data.py (config={args.config})")


if __name__ == "__main__":
    main()
