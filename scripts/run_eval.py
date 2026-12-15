"""Script dòng lệnh (CLI): chấm điểm dự đoán Text-to-Triples và tùy chọn hợp nhất Knowledge Graph.

Cách chạy:
    python scripts/run_eval.py --gold data/processed/test.jsonl --pred outputs/predictions/transformer_base_test.jsonl --build-kg
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

# Thêm thư mục gốc dự án vào sys.path để import được package `src`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import evaluate_predictions, print_eval_summary
from src.kg import build_and_export_from_jsonl
from src.utils import load_json


def parse_args() -> argparse.Namespace:
    """Đọc các tham số dòng lệnh cho bước đánh giá và dựng đồ thị KG."""
    parser = argparse.ArgumentParser(description="Đánh giá kết quả Text-to-Triples và xây dựng Knowledge Graph.")
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("data/processed/test.jsonl"),
        help="File JSONL chứa đáp án chuẩn (val.jsonl hoặc test.jsonl).",
    )
    parser.add_argument(
        "--pred",
        type=Path,
        required=True,
        help="File JSONL chứa dự đoán của mô hình (outputs/predictions/<run>.jsonl).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results"),
        help="Thư mục gốc lưu bảng kết quả (results/tables) và mẫu KG (results/kg_samples).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Tên thực nghiệm để đặt tên file xuất (mặc định lấy theo tên file --pred).",
    )
    parser.add_argument(
        "--train-stats",
        type=Path,
        default=Path("data/processed/stats.json"),
        help="File stats.json để tự động tách domain đã gặp (seen) vs chưa gặp (unseen) lúc train.",
    )
    parser.add_argument(
        "--fmt",
        choices=["tagged", "json"],
        default="tagged",
        help="Định dạng serialization dùng để parse nếu file pred chỉ có raw_output.",
    )
    parser.add_argument(
        "--build-kg",
        action="store_true",
        help="Bật cờ này để hợp nhất & loại trùng các bộ ba dự đoán thành Knowledge Graph.",
    )
    parser.add_argument(
        "--visualize-kg",
        action="store_true",
        help="Vẽ thêm hình minh họa đồ thị con KG (yêu cầu cài networkx và matplotlib).",
    )
    return parser.parse_args()


def _load_train_domains(stats_path: Path) -> Optional[Sequence[str]]:
    """Đọc danh sách các domain có trong tập train từ file stats.json (nếu tồn tại)."""
    if not stats_path.exists():
        return None
    stats = load_json(stats_path)
    train_domains = stats.get("train", {}).get("domains")
    return list(train_domains.keys()) if isinstance(train_domains, dict) else None


def main() -> None:
    args = parse_args()
    train_domains = _load_train_domains(args.train_stats)

    # 1. Chấm điểm toàn diện (Micro/Macro F1, Exact-set, Unparseable, phân tầng 1/2/>=3 & domain, phân loại lỗi)
    report = evaluate_predictions(
        gold_path=args.gold,
        pred_path=args.pred,
        out_dir=args.out_dir,
        run_name=args.run_name,
        serialization_fmt=args.fmt,
        train_domains=train_domains,
    )
    print_eval_summary(report)

    # 2. Hợp nhất bộ ba từ nhiều văn bản thành Knowledge Graph (nếu người dùng bật --build-kg)
    if args.build_kg:
        kg_name = f"{report['run_name']}_kg"
        build_and_export_from_jsonl(
            jsonl_path=args.pred,
            out_dir=args.out_dir / "kg_samples",
            name=kg_name,
            visualize=args.visualize_kg,
        )


if __name__ == "__main__":
    main()
