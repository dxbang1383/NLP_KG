"""Sample CLI script: evaluate standardized predictions and optionally build merged Knowledge Graph.

Usage:
    python scripts/run_eval.py --gold data/processed/test.jsonl --pred outputs/predictions/transformer_base_test.jsonl --build-kg
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Text-to-Triples predictions and build KG.")
    parser.add_argument("--gold", type=Path, default=Path("data/processed/test.jsonl"), help="Gold JSONL file.")
    parser.add_argument("--pred", type=Path, required=True, help="Prediction JSONL file.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory for tables/figures/KG.")
    parser.add_argument("--build-kg", action="store_true", help="Also merge deduplicated triples into a Knowledge Graph.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO: call src.evaluate and (if args.build_kg) src.kg
    raise NotImplementedError(f"Implement evaluation & KG pipeline (gold={args.gold}, pred={args.pred})")


if __name__ == "__main__":
    main()
