"""Script dòng lệnh (CLI): chạy huấn luyện & sinh dự đoán cho Bài 1 (transformer) hoặc Bài 2 (llm).

Cách chạy Bài 1 (Transformer từ đầu):
    python scripts/run_train.py --task transformer --config configs/transformer.yaml --variant base
    python scripts/run_train.py --task transformer --config configs/transformer.yaml --variant improved
    # Smoke test nhanh 1 epoch với 64 mẫu:
    python scripts/run_train.py --task transformer --config configs/transformer.yaml --variant base --epochs 1 --max-samples 64
"""

import argparse
import sys
from pathlib import Path

# Thêm thư mục gốc dự án vào sys.path để import được package `src`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy huấn luyện và suy luận cho NLP_KG.")
    parser.add_argument(
        "--task",
        choices=["transformer", "llm"],
        required=True,
        help="Chọn hướng chạy: 'transformer' (Bài 1) hoặc 'llm' (Bài 2).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Đường dẫn tới file YAML cấu hình (configs/transformer.yaml hoặc configs/llm.yaml).",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="base",
        help="Profile cấu hình cần chạy (VD: base / improved cho Bài 1; sft_base / improved cho Bài 2).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Ghi đè số epoch trong file YAML (tiện khi test nhanh).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Giới hạn số mẫu tối đa để smoke test nhanh trên CPU/GPU.",
    )
    parser.add_argument(
        "--skip-predict",
        action="store_true",
        help="Chỉ train và lưu checkpoint, bỏ qua bước sinh dự đoán val/test.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.task == "transformer":
        from src.transformer.train import run_training

        run_training(
            config_path=args.config,
            variant=args.variant,
            epochs_override=args.epochs,
            max_samples=args.max_samples,
            skip_predict=args.skip_predict,
        )
        return

    if args.task == "llm":
        if args.variant == "improved":
            from src.llm.train_improved import run_improved_training

            run_improved_training(
                config_path=args.config,
                variant=args.variant,
                epochs_override=args.epochs,
                max_samples=args.max_samples,
                skip_predict=args.skip_predict,
            )
        else:
            from src.llm.train_sft import run_sft_training

            run_sft_training(
                config_path=args.config,
                variant=args.variant,
                epochs_override=args.epochs,
                max_samples=args.max_samples,
                skip_predict=args.skip_predict,
            )
        return


if __name__ == "__main__":
    main()
