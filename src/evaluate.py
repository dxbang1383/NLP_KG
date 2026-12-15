"""Bộ đánh giá chuẩn hóa dùng chung cho cả Bài 1 (Transformer từ đầu) và Bài 2 (Pretrained LLM < 3B).

Bám sát yêu cầu Mục 5 & Mục 6 đề bài:
1. Chỉ số chính ở mức FULL TRIPLE (khớp đồng thời subject + predicate + object):
   - Micro Precision, Micro Recall, Micro F1 (dự đoán trùng chỉ tính 1 lần; thứ tự không ảnh hưởng).
2. Chỉ số bổ sung:
   - Macro F1 theo từng văn bản.
   - Exact-set Accuracy (tỷ lệ văn bản khớp trọn vẹn 100% tập bộ ba).
   - Unparseable Rate (tỷ lệ đầu ra không parse được thành bộ ba hợp lệ).
3. Phân tích phân tầng (Stratified Analysis):
   - Theo số lượng bộ ba / văn bản: 1, 2, >=3.
   - Theo lĩnh vực (domain) — hỗ trợ đánh dấu domain đã gặp (seen) vs chưa gặp (unseen) lúc train.
   - Theo quan hệ (predicate) — liệt kê các quan hệ dễ/khó nhất.
4. Phân tích lỗi định lượng & trích ví dụ định tính (Error Analysis) cho báo cáo IEEE.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.data import load_jsonl, parse_serialized_triples
from src.utils import save_json

Triple = Tuple[str, str, str]


def to_triple_set(
    triples: Sequence[Sequence[str]],
    lowercase: bool = False,
) -> Set[Triple]:
    """Chuyển danh sách bộ ba về tập hợp (set) để loại trùng và đảm bảo bất biến thứ tự.

    - Nếu mô hình sinh trùng 1 bộ ba nhiều lần -> set chỉ giữ lại đúng 1 lần.
    - Đảo thứ tự các bộ ba trong dự đoán -> không làm thay đổi kết quả chấm điểm.
    """
    result: Set[Triple] = set()
    for t in triples:
        if len(t) != 3:
            continue
        s, p, o = str(t[0]).strip(), str(t[1]).strip(), str(t[2]).strip()
        if lowercase:
            s, p, o = s.lower(), p.lower(), o.lower()
        if s and p and o:
            result.add((s, p, o))
    return result


def safe_div(num: float, den: float) -> float:
    """Chia an toàn, trả về 0.0 nếu mẫu số bằng 0."""
    return num / den if den > 0 else 0.0


def compute_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Tính Precision, Recall và F1 từ tổng số TP, FP, FN."""
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2.0 * precision * recall, precision + recall)
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def compute_core_metrics(
    gold_sets: Sequence[Set[Triple]],
    pred_sets: Sequence[Set[Triple]],
    parse_flags: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Tính toàn bộ chỉ số cốt lõi cho một danh sách các cặp (tập đáp án, tập dự đoán).

    Trả về dict gồm:
    - micro_precision, micro_recall, micro_f1 (cộng dồn TP/FP/FN trên toàn tập).
    - macro_f1 (tính F1 riêng cho từng văn bản rồi lấy trung bình cộng).
    - exact_set_acc (tỷ lệ văn bản có `pred_set == gold_set`).
    - unparseable_rate (tỷ lệ văn bản có `parse_ok == False`).
    """
    assert len(gold_sets) == len(pred_sets), "Số lượng mẫu gold và pred không khớp!"
    n = len(gold_sets)
    if n == 0:
        return {
            "num_examples": 0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "exact_set_acc": 0.0,
            "unparseable_rate": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }

    total_tp = 0
    total_fp = 0
    total_fn = 0
    doc_f1_sum = 0.0
    exact_matches = 0

    for gold, pred in zip(gold_sets, pred_sets):
        # Giao của 2 tập hợp = số bộ ba khớp ĐẦY ĐỦ cả (subject, predicate, object)
        tp = len(gold & pred)
        fp = len(pred - gold)  # Bộ ba dự đoán dư / sai
        fn = len(gold - pred)  # Bộ ba bị bỏ sót

        total_tp += tp
        total_fp += fp
        total_fn += fn

        # F1 của riêng từng văn bản (nếu cả gold và pred cùng rỗng thì F1 = 1.0)
        if not gold and not pred:
            doc_f1 = 1.0
        else:
            p_i = safe_div(tp, tp + fp)
            r_i = safe_div(tp, tp + fn)
            doc_f1 = safe_div(2.0 * p_i * r_i, p_i + r_i)
        doc_f1_sum += doc_f1

        # Exact-set: khớp 100% tập bộ ba, không thiếu và không thừa
        if gold == pred:
            exact_matches += 1

    micro = compute_prf(total_tp, total_fp, total_fn)

    if parse_flags is not None and len(parse_flags) == n:
        unparseable = sum(1 for ok in parse_flags if not ok)
        unparseable_rate = unparseable / n
    else:
        unparseable = 0
        unparseable_rate = 0.0

    return {
        "num_examples": n,
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "macro_f1": round(doc_f1_sum / n, 6),
        "exact_set_acc": round(exact_matches / n, 6),
        "unparseable_count": int(unparseable),
        "unparseable_rate": round(unparseable_rate, 6),
        "tp": micro["tp"],
        "fp": micro["fp"],
        "fn": micro["fn"],
    }


def has_overlapping_relations(triples: Set[Triple]) -> bool:
    """Kiểm tra tập bộ ba có chứa quan hệ chồng lấn hay không.

    Quan hệ chồng lấn xảy ra khi >= 2 bộ ba chia sẻ chung ít nhất 1 thực thể
    (Single Entity Overlap - SEO hoặc Entity Pair Overlap - EPO).
    """
    if len(triples) < 2:
        return False
    seen_entities: Set[str] = set()
    for s, _, o in triples:
        if s in seen_entities or o in seen_entities:
            return True
        seen_entities.add(s)
        seen_entities.add(o)
    return False


def classify_example_errors(
    gold: Set[Triple],
    pred: Set[Triple],
    parse_ok: bool,
) -> List[str]:
    """Phân loại các kiểu lỗi xuất hiện ở 1 văn bản (phục vụ mục VI Discussion & Error Analysis).

    Một văn bản sai có thể mang nhiều nhãn lỗi cùng lúc:
    - `unparseable`: đầu ra bị lỗi định dạng không parse trọn vẹn.
    - `missing_triples`: bỏ sót ít nhất 1 bộ ba đáp án (FN > 0).
    - `hallucination_or_extra`: sinh dư bộ ba không có trong đáp án (FP > 0).
    - `wrong_predicate`: đoán đúng cặp (subject, object) nhưng sai tên quan hệ predicate.
    - `wrong_entity`: đoán đúng quan hệ và 1 vế (subject hoặc object) nhưng sai thực thể còn lại.
    - `overlapping_relation_error`: sai trên câu có quan hệ chồng lấn thực thể.
    """
    if gold == pred and parse_ok:
        return []

    tags: List[str] = []
    if not parse_ok:
        tags.append("unparseable")

    missed = gold - pred
    extra = pred - gold

    if missed:
        tags.append("missing_triples")
    if extra:
        tags.append("hallucination_or_extra")

    # Kiểm tra lỗi sai quan hệ (đúng cặp S-O, sai P) và sai thực thể (đúng P + 1 vế)
    gold_so = {(s, o) for s, _, o in missed}
    gold_sp = {(s, p) for s, p, _ in missed}
    gold_po = {(p, o) for _, p, o in missed}

    if any((s, o) in gold_so for s, _, o in extra):
        tags.append("wrong_predicate")
    if any(((s, p) in gold_sp or (p, o) in gold_po) for s, p, o in extra):
        tags.append("wrong_entity")

    if has_overlapping_relations(gold) and gold != pred:
        tags.append("overlapping_relation_error")

    return tags


def compute_predicate_breakdown(
    gold_sets: Sequence[Set[Triple]],
    pred_sets: Sequence[Set[Triple]],
    top_k: int = 15,
) -> Dict[str, Any]:
    """Tính TP/FP/FN và F1 theo từng loại quan hệ (predicate) để tìm quan hệ dễ/khó nhất."""
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])  # [tp, fp, fn]

    for gold, pred in zip(gold_sets, pred_sets):
        for s, p, o in gold & pred:
            counts[p][0] += 1
        for s, p, o in pred - gold:
            counts[p][1] += 1
        for s, p, o in gold - pred:
            counts[p][2] += 1

    rows = []
    for pred_name, (tp, fp, fn) in counts.items():
        support = tp + fn
        prf = compute_prf(tp, fp, fn)
        rows.append(
            {
                "predicate": pred_name,
                "support": support,
                "precision": prf["precision"],
                "recall": prf["recall"],
                "f1": prf["f1"],
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    # Sắp xếp quan hệ có tần suất đáng kể (support >= 5) để bảng phân tích không bị nhiễu bởi mẫu hiếm
    frequent = [r for r in rows if r["support"] >= 5]
    hardest = sorted(frequent, key=lambda x: (x["f1"], -x["support"]))[:top_k]
    easiest = sorted(frequent, key=lambda x: (-x["f1"], -x["support"]))[:top_k]

    return {
        "total_predicates": len(rows),
        "hardest_predicates_support_ge_5": hardest,
        "easiest_predicates_support_ge_5": easiest,
    }


def _write_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    """Xuất danh sách dict thành file CSV gọn gàng để copy thẳng vào bảng LaTeX/Excel."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_predictions(
    gold_path: Path | str,
    pred_path: Path | str,
    out_dir: Path | str = Path("results"),
    run_name: Optional[str] = None,
    serialization_fmt: str = "tagged",
    lowercase: bool = False,
    train_domains: Optional[Iterable[str]] = None,
    max_qualitative_examples: int = 20,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline đánh giá từ file đáp án chuẩn và file dự đoán JSONL.

    - Khớp từng mẫu theo trường `id` (nếu thiếu mẫu dự đoán nào thì coi như dự đoán rỗng & `parse_ok=False`).
    - Nếu file dự đoán chưa có sẵn `pred_triples` nhưng có `raw_output`, tự động gọi parser dùng chung.
    - Lưu kết quả tổng hợp vào `results/tables/<run_name>_eval.json` và các file CSV tương ứng.
    """
    gold_records = load_jsonl(gold_path)
    pred_records = load_jsonl(pred_path)
    pred_by_id = {rec["id"]: rec for rec in pred_records}

    if run_name is None:
        run_name = Path(pred_path).stem

    seen_domain_set = set(train_domains) if train_domains is not None else None

    gold_sets: List[Set[Triple]] = []
    pred_sets: List[Set[Triple]] = []
    parse_flags: List[bool] = []

    # Gom nhóm chỉ số theo số bộ ba (1, 2, >=3) và theo domain
    bucket_indices: Dict[str, List[int]] = {"1": [], "2": [], ">=3": []}
    domain_indices: Dict[str, List[int]] = defaultdict(list)

    error_counter: Counter[str] = Counter()
    perfect_examples: List[Dict[str, Any]] = []
    error_examples: List[Dict[str, Any]] = []

    for i, g_rec in enumerate(gold_records):
        rec_id = g_rec["id"]
        g_set = to_triple_set(g_rec["triples"], lowercase=lowercase)
        p_rec = pred_by_id.get(rec_id)

        if p_rec is None:
            p_set: Set[Triple] = set()
            parse_ok = False
            raw_output = ""
        else:
            raw_output = str(p_rec.get("raw_output", ""))
            if "pred_triples" in p_rec and p_rec["pred_triples"] is not None:
                p_set = to_triple_set(p_rec["pred_triples"], lowercase=lowercase)
                parse_ok = bool(p_rec.get("parse_ok", len(p_set) > 0))
            else:
                parsed, parse_ok = parse_serialized_triples(raw_output, fmt=serialization_fmt)
                p_set = to_triple_set(parsed, lowercase=lowercase)

        gold_sets.append(g_set)
        pred_sets.append(p_set)
        parse_flags.append(parse_ok)

        # Phân tầng theo số lượng bộ ba đáp án
        n_triples = len(g_set)
        bucket = "1" if n_triples == 1 else ("2" if n_triples == 2 else ">=3")
        bucket_indices[bucket].append(i)

        # Phân tầng theo domain
        domain = str(g_rec.get("domain", "Unknown"))
        domain_indices[domain].append(i)

        # Phân loại lỗi & gom ví dụ định tính cho báo cáo
        err_tags = classify_example_errors(g_set, p_set, parse_ok)
        for tag in err_tags:
            error_counter[tag] += 1

        sample_snapshot = {
            "id": rec_id,
            "domain": domain,
            "text": g_rec["text"],
            "gold_triples": sorted([list(t) for t in g_set]),
            "pred_triples": sorted([list(t) for t in p_set]),
            "raw_output": raw_output,
            "parse_ok": parse_ok,
            "error_tags": err_tags,
        }
        if not err_tags and len(perfect_examples) < max_qualitative_examples:
            perfect_examples.append(sample_snapshot)
        elif err_tags and len(error_examples) < max_qualitative_examples:
            error_examples.append(sample_snapshot)

    # 1. Điểm tổng thể
    overall = compute_core_metrics(gold_sets, pred_sets, parse_flags)

    # 2. Phân tích theo số bộ ba (1, 2, >=3)
    by_triple_count: Dict[str, Dict[str, Any]] = {}
    bucket_rows = []
    for bucket in ["1", "2", ">=3"]:
        idxs = bucket_indices[bucket]
        metrics = compute_core_metrics(
            [gold_sets[i] for i in idxs],
            [pred_sets[i] for i in idxs],
            [parse_flags[i] for i in idxs],
        )
        by_triple_count[bucket] = metrics
        bucket_rows.append({"triple_bucket": bucket, **metrics})

    # 3. Phân tích theo domain (kèm nhãn seen/unseen nếu có danh sách domain tập train)
    by_domain: Dict[str, Dict[str, Any]] = {}
    domain_rows = []
    seen_idxs: List[int] = []
    unseen_idxs: List[int] = []
    for domain in sorted(domain_indices.keys()):
        idxs = domain_indices[domain]
        metrics = compute_core_metrics(
            [gold_sets[i] for i in idxs],
            [pred_sets[i] for i in idxs],
            [parse_flags[i] for i in idxs],
        )
        if seen_domain_set is not None:
            is_seen = domain in seen_domain_set
            metrics["seen_in_train"] = is_seen
            (seen_idxs if is_seen else unseen_idxs).extend(idxs)
        by_domain[domain] = metrics
        domain_rows.append({"domain": domain, **metrics})

    seen_vs_unseen: Optional[Dict[str, Any]] = None
    if seen_domain_set is not None:
        seen_vs_unseen = {
            "seen_domains": compute_core_metrics(
                [gold_sets[i] for i in seen_idxs],
                [pred_sets[i] for i in seen_idxs],
                [parse_flags[i] for i in seen_idxs],
            ),
            "unseen_domains": compute_core_metrics(
                [gold_sets[i] for i in unseen_idxs],
                [pred_sets[i] for i in unseen_idxs],
                [parse_flags[i] for i in unseen_idxs],
            ),
        }

    # 4. Phân tích theo quan hệ (predicate)
    by_predicate = compute_predicate_breakdown(gold_sets, pred_sets)

    report: Dict[str, Any] = {
        "run_name": run_name,
        "gold_path": str(gold_path),
        "pred_path": str(pred_path),
        "overall": overall,
        "by_triple_count": by_triple_count,
        "seen_vs_unseen_domains": seen_vs_unseen,
        "by_domain": by_domain,
        "by_predicate": by_predicate,
        "error_summary": {
            "total_error_examples": sum(
                1 for g, p, ok in zip(gold_sets, pred_sets, parse_flags) if not (g == p and ok)
            ),
            "error_tag_counts": dict(error_counter),
        },
    }

    # Lưu kết quả vào results/tables/
    tables_dir = Path(out_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    save_json(report, tables_dir / f"{run_name}_eval.json")
    save_json(
        {"perfect_examples": perfect_examples, "error_examples": error_examples},
        tables_dir / f"{run_name}_qualitative.json",
    )
    _write_csv([{"run_name": run_name, **overall}], tables_dir / f"{run_name}_summary.csv")
    _write_csv(bucket_rows, tables_dir / f"{run_name}_by_triple_count.csv")
    _write_csv(domain_rows, tables_dir / f"{run_name}_by_domain.csv")

    return report


def print_eval_summary(report: Dict[str, Any]) -> None:
    """In tóm tắt kết quả đánh giá gọn gàng ra màn hình terminal."""
    o = report["overall"]
    print(f"\n================ EVALUATION: {report['run_name']} ================")
    print(
        f"Examples: {o['num_examples']} | "
        f"Micro P: {o['micro_precision']*100:.2f}% | "
        f"Micro R: {o['micro_recall']*100:.2f}% | "
        f"Micro F1: {o['micro_f1']*100:.2f}%"
    )
    print(
        f"Macro F1: {o['macro_f1']*100:.2f}% | "
        f"Exact-set Acc: {o['exact_set_acc']*100:.2f}% | "
        f"Unparseable: {o['unparseable_rate']*100:.2f}% ({o['unparseable_count']})"
    )
    print("--- Theo số bộ ba / văn bản ---")
    for bucket, m in report["by_triple_count"].items():
        print(
            f"  {bucket:>3} triples (n={m['num_examples']:4d}): "
            f"Micro F1={m['micro_f1']*100:6.2f}% | Macro F1={m['macro_f1']*100:6.2f}% | "
            f"Exact={m['exact_set_acc']*100:6.2f}%"
        )
    if report.get("seen_vs_unseen_domains"):
        su = report["seen_vs_unseen_domains"]
        print("--- Domain Seen vs Unseen ---")
        for key in ["seen_domains", "unseen_domains"]:
            m = su[key]
            print(
                f"  {key:14s} (n={m['num_examples']:4d}): "
                f"Micro F1={m['micro_f1']*100:6.2f}% | Exact={m['exact_set_acc']*100:6.2f}%"
            )
    print(f"Error tags: {report['error_summary']['error_tag_counts']}")
    print("=================================================================\n")
