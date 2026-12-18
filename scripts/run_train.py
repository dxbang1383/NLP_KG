"""Script CLI chạy huấn luyện và suy luận cho Bài 1 (transformer) và Bài 2 (llm)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy huấn luyện và suy luận cho dự án NLP_KG.")
    parser.add_argument("--task", choices=["transformer", "llm"], required=True, help="Hướng chạy: transformer hoặc llm.")
    parser.add_argument("--config", type=Path, required=True, help="Đường dẫn tới file YAML cấu hình.")
    parser.add_argument(
        "--variant",
        type=str,
        default="base",
        help="Biến thể cấu hình (base/improved cho transformer; sft_base/improved cho llm).",
    )
    # Tham số cho transformer
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch trong file YAML.")
    parser.add_argument("--max-samples", type=int, default=None, help="Giới hạn số mẫu tối đa để smoke test.")
    parser.add_argument("--skip-predict", action="store_true", help="Chỉ train và lưu checkpoint, bỏ qua bước predict.")
    # Tham số cho llm (feat/llm)
    parser.add_argument("--mode", choices=["train", "predict", "all"], default="all", help="Chế độ chạy cho LLM.")
    parser.add_argument("--run-name", type=str, default=None, help="Tên thực nghiệm tùy chọn.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu checkpoint/log.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint khi chạy --mode predict.")
    parser.add_argument(
        "--sft-checkpoint",
        type=Path,
        default=Path("outputs/llm_sft_base/best_model"),
        help="Checkpoint SFT khởi đầu cho bản improved (GRPO/DPO).",
    )
    parser.add_argument("--splits", nargs="+", default=["val", "test"], help="Các tập dữ liệu cần sinh dự đoán.")
    parser.add_argument("--eval-batch-size", type=int, default=8, help="Batch size khi suy luận.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Giới hạn số mẫu train (smoke test).")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Giới hạn số mẫu val/test (smoke test).")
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


if __name__ == "__main__":
    main()
