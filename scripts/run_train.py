
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Thêm thư mục gốc dự án vào sys.path để import được package `src`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy huấn luyện và suy luận cho dự án NLP_KG.")
    parser.add_argument("--task", choices=["transformer", "llm"], required=True, help="Nhánh cần chạy (Bài 1 hoặc Bài 2).")
    parser.add_argument("--config", type=Path, required=True, help="Đường dẫn tới file YAML cấu hình.")
    parser.add_argument(
        "--variant",
        type=str,
        default="sft_base",
        help="Biến thể cấu hình (VD: base, improved cho transformer; sft_base, improved cho llm).",
    )
    parser.add_argument("--mode", choices=["train", "predict", "all"], default="all", help="Chế độ chạy.")
    parser.add_argument("--run-name", type=str, default=None, help="Tên thực nghiệm tùy chọn.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu checkpoint/log.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint khi chạy --mode predict.")
    parser.add_argument(
        "--sft-checkpoint",
        type=Path,
        default=Path("outputs/llm_sft_base/best_model"),
        help="Checkpoint SFT khởi đầu cho Bài 2 bản improved (GRPO/DPO).",
    )
    parser.add_argument("--splits", nargs="+", default=["val", "test"], help="Các tập dữ liệu cần sinh dự đoán.")
    parser.add_argument("--eval-batch-size", type=int, default=8, help="Batch size khi suy luận.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Giới hạn số mẫu train (smoke test).")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Giới hạn số mẫu val/test (smoke test).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.task == "llm":
        if args.variant == "sft_base":
            from src.llm.train_sft import run_sft_pipeline

            run_name = args.run_name or "llm_sft_base"
            run_sft_pipeline(
                config_path=args.config,
                mode=args.mode,
                run_name=run_name,
                output_dir=args.output_dir,
                checkpoint_dir=args.checkpoint,
                splits=args.splits,
                eval_batch_size=args.eval_batch_size,
                max_train_samples=args.max_train_samples,
                max_eval_samples=args.max_eval_samples,
            )
            return

        if args.variant == "improved":
            from src.llm.train_improved import run_improved_pipeline

            run_name = args.run_name or "llm_improved"
            run_improved_pipeline(
                config_path=args.config,
                mode=args.mode,
                run_name=run_name,
                sft_checkpoint=args.sft_checkpoint,
                output_dir=args.output_dir,
                checkpoint_dir=args.checkpoint,
                splits=args.splits,
                eval_batch_size=args.eval_batch_size,
                max_train_samples=args.max_train_samples,
                max_eval_samples=args.max_eval_samples,
            )
            return

        raise ValueError(f"Variant không hợp lệ cho task='llm': {args.variant!r} (chọn 'sft_base' hoặc 'improved')")

    raise NotImplementedError(
        f"Bài 1 (task='transformer', variant={args.variant!r}) chưa được cài đặt trong src/transformer/."
    )


if __name__ == "__main__":
    main()
