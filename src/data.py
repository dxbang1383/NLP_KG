"""Tải dữ liệu WebNLG+ 2020 (GEM/web_nlg, bản tiếng Anh), đảo chiều thành Text -> Triples,
chuẩn hóa chuỗi bộ ba (serialize/parse) và cung cấp Dataset cho PyTorch.

Lưu ý:
    Repo GEM/web_nlg trên HuggingFace dùng loading script cũ (`web_nlg.py`), không còn được
    hỗ trợ ở các phiên bản thư viện `datasets` mới. Vì vậy module này tải trực tiếp 3 file JSON
    chính thức được khai báo trong `GEM/web_nlg/web_nlg.py` để chạy ổn định trên mọi môi trường
    (Windows, Linux, Kaggle, Colab) mà không phụ thuộc thư viện phức tạp.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests
import yaml

# Link chính thức của 3 tập train / val / test (tiếng Anh) từ GEM/web_nlg
WEBNLG_EN_URLS: Dict[str, str] = {
    "train": "https://storage.googleapis.com/huggingface-nlp/datasets/gem/gem_web_nlg/webnlg_en_train.json",
    "val": "https://storage.googleapis.com/huggingface-nlp/datasets/gem/gem_web_nlg/webnlg_en_val.json",
    "test": "https://storage.googleapis.com/huggingface-nlp/datasets/gem/gem_web_nlg/webnlg_en_test.json",
}

# Các thẻ đặc biệt dùng để biểu diễn bộ ba (subject, predicate, object) thành chuỗi văn bản
SUBJ_TOKEN = "<subj>"
REL_TOKEN = "<rel>"
OBJ_TOKEN = "<obj>"
SEP_TOKEN = "<sep>"

Triple = Tuple[str, str, str]

# Regex tách đúng 1 bộ ba dạng: <subj> S <rel> P <obj> O (dừng khi gặp hết chuỗi, <sep> hoặc <subj> mới)
_TAGGED_TRIPLE_RE = re.compile(
    r"<subj>\s*(?P<s>.*?)\s*<rel>\s*(?P<p>.*?)\s*<obj>\s*(?P<o>.*?)\s*(?=$|<sep>|<subj>)",
    flags=re.DOTALL,
)


def parse_raw_triple(triple_str: str) -> Triple:
    """ Tách chuỗi bộ ba gốc của WebNLG dạng 'subject | predicate | object' thành tuple (s, p, o). """
    parts = [part.strip() for part in triple_str.split(" | ")]
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError(f"Chuỗi bộ ba WebNLG không hợp lệ: {triple_str!r}")
    return (parts[0], parts[1], parts[2])


def serialize_triples(
    triples: Sequence[Sequence[str]],
    fmt: str = "tagged",
    sort_triples: bool = False,
) -> str:
    """Chuyển danh sách bộ ba [(s, p, o), ...] thành chuỗi đích (target_text) để huấn luyện mô hình."""
    cleaned: List[Triple] = [
        (str(t[0]).strip(), str(t[1]).strip(), str(t[2]).strip()) for t in triples
    ]
    # Tùy chọn sắp xếp bộ ba theo thứ tự từ điển để đầu ra nhất quán hơn
    if sort_triples:
        cleaned = sorted(cleaned)

    if fmt == "tagged":
        # Nối nhiều bộ ba bằng thẻ <sep>
        return f" {SEP_TOKEN} ".join(
            f"{SUBJ_TOKEN} {s} {REL_TOKEN} {p} {OBJ_TOKEN} {o}" for s, p, o in cleaned
        )
    if fmt == "json":
        return json.dumps([list(t) for t in cleaned], ensure_ascii=False)
    raise ValueError(f"Định dạng serialization không được hỗ trợ: {fmt!r}")


def parse_serialized_triples(
    raw_output: str,
    fmt: str = "tagged",
) -> Tuple[List[Triple], bool]:
    """Parse chuỗi đầu ra do mô hình sinh ra thành danh sách bộ ba và cờ `parse_ok`.

    Trả về:
        (triples, parse_ok):
            - triples: danh sách các bộ ba hợp lệ trích xuất được.
            - parse_ok: True nếu toàn bộ chuỗi đúng định dạng và có ít nhất 1 bộ ba hợp lệ
              (dùng để tính tỷ lệ đầu ra không parse được — Unparseable Rate).
    """
    text = (raw_output or "").strip()
    if not text:
        return [], False

    if fmt == "json":
        try:
            obj = json.loads(text)
            if not isinstance(obj, list) or len(obj) == 0:
                return [], False
            triples: List[Triple] = []
            for item in obj:
                if not isinstance(item, (list, tuple)) or len(item) != 3:
                    return [], False
                s, p, o = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
                if not (s and p and o):
                    return [], False
                triples.append((s, p, o))
            return triples, True
        except Exception:
            return [], False

    if fmt == "tagged":
        # Tách chuỗi thành từng đoạn bộ ba theo thẻ <sep>
        segments = [seg.strip() for seg in text.split(SEP_TOKEN) if seg.strip()]
        if not segments:
            return [], False
        triples = []
        all_valid = True
        for seg in segments:
            matches = list(_TAGGED_TRIPLE_RE.finditer(seg))
            # Nếu đoạn không khớp trọn vẹn 1 bộ ba (thừa chữ rác hoặc thiếu thẻ) -> đánh dấu lỗi định dạng
            if len(matches) != 1 or matches[0].span() != (0, len(seg)):
                all_valid = False
            for m in matches:
                s = m.group("s").strip()
                p = m.group("p").strip()
                o = m.group("o").strip()
                if s and p and o:
                    triples.append((s, p, o))
                else:
                    all_valid = False
        return triples, (all_valid and len(triples) > 0)

    raise ValueError(f"Định dạng serialization không được hỗ trợ: {fmt!r}")


def download_raw_webnlg(
    raw_dir: Path | str = Path("data/raw"),
    force: bool = False,
    timeout: int = 60,
) -> Dict[str, Path]:
    """Tải 3 file JSON gốc (train, val, test) của WebNLG+ 2020 vào thư mục `raw_dir`."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    local_files: Dict[str, Path] = {}

    for split, url in WEBNLG_EN_URLS.items():
        dest = raw_path / f"webnlg_en_{split}.json"
        # Chỉ tải lại nếu file chưa tồn tại, bị rỗng, hoặc người dùng bật cờ --force-download
        if force or not dest.exists() or dest.stat().st_size == 0:
            print(f"[download] Fetching {split} from {url} ...")
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[download] Saved {dest} ({size_mb:.2f} MB)")
        else:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[cache] Found existing {dest} ({size_mb:.2f} MB)")
        local_files[split] = dest

    return local_files


def convert_split(
    raw_json_path: Path,
    split: str,
    serialization_fmt: str = "tagged",
    expand_all_texts: Optional[bool] = None,
    sort_triples: bool = False,
) -> List[Dict[str, Any]]:
    """Chuyển đổi 1 tập raw WebNLG (Triples -> Text) sang bài toán đảo chiều (Text -> Triples).

    Mặc định khớp đúng quy ước chia tập của GEM/web_nlg:
    - `train`: mở rộng mọi câu diễn đạt (lexicalizations) thành các cặp (text, triples) riêng (35,426 mẫu).
    - `val` / `test`: lấy câu tham chiếu đầu tiên của mỗi tập bộ ba (1,667 mẫu val / 1,779 mẫu test)
      để tránh lặp tập bộ ba nhiều lần khi tính Micro F1 và hợp nhất Knowledge Graph.
    """
    if expand_all_texts is None:
        expand_all_texts = split == "train"

    payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    values = payload["values"]
    records: List[Dict[str, Any]] = []
    idx = 0

    for entry in values:
        # Trong WebNLG gốc: 'input' là danh sách bộ ba, 'target' là danh sách câu tiếng Anh
        triples = [list(parse_raw_triple(t)) for t in entry.get("input", [])]
        texts = [t.strip() for t in entry.get("target", []) if t and t.strip()]
        if not triples or not texts:
            continue

        selected_texts = texts if expand_all_texts else [texts[0]]
        domain = str(entry.get("category", "Unknown")).strip()
        webnlg_id = str(entry.get("webnlg-id", "")).strip()
        # Chuỗi mục tiêu đã chuẩn hóa để cả Bài 1 và Bài 2 dùng chung
        target_text = serialize_triples(triples, fmt=serialization_fmt, sort_triples=sort_triples)

        for text in selected_texts:
            records.append(
                {
                    "id": f"{split}_{idx:05d}",
                    "webnlg_id": webnlg_id,
                    "text": text,                  # Đầu vào: đoạn văn tiếng Anh
                    "triples": triples,            # Nhãn chuẩn: danh sách [subject, predicate, object]
                    "target_text": target_text,    # Nhãn dạng chuỗi đã tuần tự hóa
                    "num_triples": len(triples),   # Số lượng bộ ba (dùng phân tích 1, 2, >=3)
                    "domain": domain,              # Nhóm lĩnh vực (dùng phân tích theo domain)
                }
            )
            idx += 1

    return records


def save_jsonl(records: Iterable[Dict[str, Any]], path: Path | str) -> Path:
    """Lưu danh sách dict ra file JSONL (mỗi dòng là 1 JSON object)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def load_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Đọc toàn bộ mẫu dữ liệu từ file JSONL."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_split_stats(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Tính thống kê tổng quan của tập dữ liệu (số mẫu, phân nhóm 1/2/>=3 bộ ba, domain, độ dài câu)."""
    triple_buckets = Counter()
    domains = Counter()
    predicates = Counter()
    word_lens: List[int] = []

    for rec in records:
        n = int(rec["num_triples"])
        bucket = "1" if n == 1 else ("2" if n == 2 else ">=3")
        triple_buckets[bucket] += 1
        domains[rec["domain"]] += 1
        word_lens.append(len(rec["text"].split()))
        for _, pred, _ in rec["triples"]:
            predicates[pred] += 1

    return {
        "num_examples": len(records),
        "total_triples": sum(int(r["num_triples"]) for r in records),
        "triple_count_buckets": {k: triple_buckets[k] for k in ["1", "2", ">=3"]},
        "num_domains": len(domains),
        "domains": dict(sorted(domains.items())),
        "num_unique_predicates": len(predicates),
        "text_words_avg": round(sum(word_lens) / max(len(word_lens), 1), 2),
        "text_words_max": max(word_lens) if word_lens else 0,
    }


def prepare_webnlg(
    raw_dir: Path | str = Path("data/raw"),
    processed_dir: Path | str = Path("data/processed"),
    serialization_fmt: str = "tagged",
    expand_eval: bool = False,
    sort_triples: bool = False,
    force_download: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Chạy trọn quy trình: tải raw -> đảo chiều & chuẩn hóa -> lưu train/val/test.jsonl và stats.json."""
    raw_files = download_raw_webnlg(raw_dir=raw_dir, force=force_download)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)

    all_stats: Dict[str, Dict[str, Any]] = {}
    for split, raw_file in raw_files.items():
        # Tập train luôn mở rộng toàn bộ câu; val/test mặc định giữ 1 câu/tập bộ ba (trừ khi bật expand_eval)
        expand = True if split == "train" else expand_eval
        records = convert_split(
            raw_json_path=raw_file,
            split=split,
            serialization_fmt=serialization_fmt,
            expand_all_texts=expand,
            sort_triples=sort_triples,
        )
        out_file = save_jsonl(records, proc_path / f"{split}.jsonl")
        stats = compute_split_stats(records)
        all_stats[split] = stats
        print(
            f"[processed] {out_file}: {stats['num_examples']} examples | "
            f"{stats['total_triples']} triples | buckets={stats['triple_count_buckets']} | "
            f"domains={stats['num_domains']} | predicates={stats['num_unique_predicates']}"
        )

    # Lưu bảng thống kê ra stats.json để tiện trích dẫn vào mục Experiments của báo cáo IEEE
    stats_path = proc_path / "stats.json"
    stats_path.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stats] Saved summary to {stats_path}")
    return all_stats


def prepare_from_config(config_path: Path | str, force_download: bool = False) -> Dict[str, Dict[str, Any]]:
    """Đọc mục `data:` từ file YAML cấu hình rồi gọi `prepare_webnlg`."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    data_cfg = cfg.get("data", {})
    return prepare_webnlg(
        raw_dir=data_cfg.get("raw_dir", "data/raw"),
        processed_dir=data_cfg.get("processed_dir", "data/processed"),
        serialization_fmt=data_cfg.get("serialization", "tagged"),
        expand_eval=bool(data_cfg.get("expand_eval", False)),
        sort_triples=bool(data_cfg.get("sort_triples", False)),
        force_download=force_download,
    )


# Cho phép import src/data.py bình thường ngay cả trên máy chưa cài PyTorch
try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object  # type: ignore[misc, assignment]


class TextToTriplesDataset(_TorchDataset):
    """Lớp Dataset tương thích PyTorch DataLoader, đọc trực tiếp từ file JSONL đã chuẩn hóa."""

    def __init__(self, jsonl_path: Path | str) -> None:
        self.records = load_jsonl(jsonl_path)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


if __name__ == "__main__":
    prepare_webnlg()
