"""Script dòng lệnh (CLI): tải WebNLG+ 2020 (tiếng Anh) và tạo data/processed/{train,val,test}.jsonl.

Cách chạy:
    python scripts/prepare_data.py --config configs/transformer.yaml
    python scripts/prepare_data.py --config configs/transformer.yaml --force-download
"""

import argparse
import sys
from pathlib import Path

# Thêm thư mục gốc dự án vào sys.path để import được package `src` khi chạy trực tiếp từ `scripts/`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import prepare_from_config


def parse_args() -> argparse.Namespace:
    """Đọc các tham số dòng lệnh truyền vào script."""
    parser = argparse.ArgumentParser(description="Tải và chuẩn hóa tập dữ liệu WebNLG+ 2020 (Text -> Triples).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/transformer.yaml"),
        help="Đường dẫn tới file cấu hình YAML.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Tải lại file JSON gốc kể cả khi đã có sẵn trong data/raw/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Chạy toàn bộ pipeline tải dữ liệu, đảo chiều Text -> Triples và lưu thống kê stats.json
    prepare_from_config(config_path=args.config, force_download=args.force_download)


if __name__ == "__main__":
    main()
