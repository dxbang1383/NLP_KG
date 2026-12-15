"""Bộ kiểm thử đơn vị (Unit Tests) cho toàn bộ phần lõi dùng chung của NLP_KG.

Kiểm tra các phần dễ sai ngầm trước khi train tốn GPU:
1. Chuẩn hóa & parse chuỗi bộ ba (`src/data.py`): round-trip tagged/json và xử lý chuỗi lỗi định dạng.
2. Công thức đánh giá (`src/evaluate.py`):
   - Full-Triple Micro P/R/F1, Macro F1, Exact-set Accuracy, Unparseable Rate.
   - Dự đoán trùng lặp chỉ tính 1 lần (deduplication).
   - Đảo thứ tự bộ ba không ảnh hưởng kết quả (order-invariance).
   - Phân loại lỗi (`wrong_predicate`, `wrong_entity`, `missing_triples`, `hallucination_or_extra`, `unparseable`).
3. Hợp nhất Knowledge Graph (`src/kg.py`): loại trùng đa văn bản, số đỉnh, số cạnh, thành phần liên thông.
4. Tiện ích (`src/utils.py`): cố định seed, đo thời gian, lấy thông tin phần cứng.

Cách chạy:
    python tests/test_core.py
    # hoặc nếu đã cài pytest:
    pytest -v tests/test_core.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

# Thêm thư mục gốc dự án vào sys.path để chạy trực tiếp bằng `python tests/test_core.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import parse_serialized_triples, save_jsonl, serialize_triples
from src.evaluate import (
    classify_example_errors,
    compute_core_metrics,
    evaluate_predictions,
    to_triple_set,
)
from src.kg import build_knowledge_graph
from src.utils import RunTimer, get_hardware_info, set_seed


class TestSerialization(unittest.TestCase):
    """Kiểm thử chuyển đổi bộ ba <-> chuỗi văn bản."""

    def test_tagged_round_trip(self) -> None:
        triples = [
            ("Aarhus_Airport", "cityServed", '"Aarhus, Denmark"'),
            ("Aarhus", "leader", "Jacob_Bundsgaard"),
        ]
        encoded = serialize_triples(triples, fmt="tagged")
        decoded, ok = parse_serialized_triples(encoded, fmt="tagged")
        self.assertTrue(ok)
        self.assertEqual(decoded, triples)

    def test_json_round_trip(self) -> None:
        triples = [("Aarhus", "country", "Denmark")]
        encoded = serialize_triples(triples, fmt="json")
        decoded, ok = parse_serialized_triples(encoded, fmt="json")
        self.assertTrue(ok)
        self.assertEqual(decoded, triples)

    def test_malformed_outputs_marked_unparseable(self) -> None:
        # Chuỗi rỗng, thiếu thẻ <obj>, hoặc dính chữ giải thích thừa đều phải bị đánh dấu parse_ok=False
        for bad in [
            "",
            "Here are the triples: <subj> A <rel> B <obj> C",
            "<subj> Aarhus <rel> leader",
            "random gibberish text",
        ]:
            _, ok = parse_serialized_triples(bad, fmt="tagged")
            self.assertFalse(ok, f"Chuỗi lỗi {bad!r} phải có parse_ok=False")


class TestEvaluationMetrics(unittest.TestCase):
    """Kiểm thử công thức Full-Triple Micro/Macro F1, loại trùng và bất biến thứ tự."""

    def test_order_invariance_and_deduplication(self) -> None:
        gold = [
            to_triple_set([("A", "r1", "B"), ("B", "r2", "C")]),
        ]
        # Dự đoán đảo ngược thứ tự + lặp lại bộ ba ("A", "r1", "B") 2 lần -> vẫn phải khớp 100%
        pred = [
            to_triple_set([("B", "r2", "C"), ("A", "r1", "B"), ("A", "r1", "B")]),
        ]
        m = compute_core_metrics(gold, pred, parse_flags=[True])
        self.assertEqual(m["micro_precision"], 1.0)
        self.assertEqual(m["micro_recall"], 1.0)
        self.assertEqual(m["micro_f1"], 1.0)
        self.assertEqual(m["macro_f1"], 1.0)
        self.assertEqual(m["exact_set_acc"], 1.0)
        self.assertEqual(m["unparseable_rate"], 0.0)

    def test_exact_manual_micro_and_macro_f1(self) -> None:
        # Mẫu 1: gold 2 bộ ba, pred đúng 1 & sai 1 -> TP=1, FP=1, FN=1 -> doc1_F1 = 0.5
        # Mẫu 2: gold 1 bộ ba, pred đúng 1 -> TP=1, FP=0, FN=0 -> doc2_F1 = 1.0 (Exact match)
        # Tổng Micro: TP=2, FP=1, FN=1 -> P=2/3, R=2/3, F1=2/3; Macro F1 = (0.5 + 1.0)/2 = 0.75
        gold = [
            to_triple_set([("A", "p1", "B"), ("A", "p2", "C")]),
            to_triple_set([("X", "p3", "Y")]),
        ]
        pred = [
            to_triple_set([("A", "p1", "B"), ("A", "wrong_p", "C")]),
            to_triple_set([("X", "p3", "Y")]),
        ]
        m = compute_core_metrics(gold, pred, parse_flags=[True, False])
        self.assertAlmostEqual(m["micro_precision"], 2 / 3, places=5)
        self.assertAlmostEqual(m["micro_recall"], 2 / 3, places=5)
        self.assertAlmostEqual(m["micro_f1"], 2 / 3, places=5)
        self.assertAlmostEqual(m["macro_f1"], 0.75, places=5)
        self.assertAlmostEqual(m["exact_set_acc"], 0.5, places=5)
        self.assertAlmostEqual(m["unparseable_rate"], 0.5, places=5)

    def test_error_classification_tags(self) -> None:
        gold = {("A", "cityServed", "B"), ("B", "country", "C")}
        # Đúng cặp (A, B) nhưng sai quan hệ -> wrong_predicate; đúng ("B", "country") nhưng sai object -> wrong_entity
        pred = {("A", "location", "B"), ("B", "country", "WRONG")}
        tags = classify_example_errors(gold, pred, parse_ok=True)
        self.assertIn("missing_triples", tags)
        self.assertIn("hallucination_or_extra", tags)
        self.assertIn("wrong_predicate", tags)
        self.assertIn("wrong_entity", tags)
        self.assertIn("overlapping_relation_error", tags)
        self.assertNotIn("unparseable", tags)

    def test_end_to_end_evaluate_predictions_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gold_path = tmp_dir / "gold.jsonl"
            pred_path = tmp_dir / "pred.jsonl"

            save_jsonl(
                [
                    {
                        "id": "t_0",
                        "text": "Sentence 1.",
                        "triples": [["A", "r1", "B"]],
                        "num_triples": 1,
                        "domain": "Airport",
                    },
                    {
                        "id": "t_1",
                        "text": "Sentence 2.",
                        "triples": [["X", "r2", "Y"], ["Y", "r3", "Z"]],
                        "num_triples": 2,
                        "domain": "Film",
                    },
                ],
                gold_path,
            )
            save_jsonl(
                [
                    {
                        "id": "t_0",
                        "model": "dummy",
                        "raw_output": "<subj> A <rel> r1 <obj> B",
                    },
                    {
                        "id": "t_1",
                        "model": "dummy",
                        "raw_output": "broken output",
                    },
                ],
                pred_path,
            )

            report = evaluate_predictions(
                gold_path=gold_path,
                pred_path=pred_path,
                out_dir=tmp_dir / "results",
                run_name="dummy_test",
                train_domains=["Airport"],
            )
            self.assertEqual(report["overall"]["tp"], 1)
            self.assertEqual(report["overall"]["fn"], 2)
            self.assertEqual(report["overall"]["unparseable_count"], 1)
            # Kiểm tra tách seen (Airport) vs unseen (Film)
            self.assertEqual(report["seen_vs_unseen_domains"]["seen_domains"]["micro_f1"], 1.0)
            self.assertEqual(report["seen_vs_unseen_domains"]["unseen_domains"]["micro_f1"], 0.0)
            self.assertTrue((tmp_dir / "results" / "tables" / "dummy_test_eval.json").exists())


class TestKnowledgeGraphAndUtils(unittest.TestCase):
    """Kiểm thử hợp nhất Knowledge Graph đa văn bản và các hàm tiện ích."""

    def test_kg_deduplication_and_components(self) -> None:
        records = [
            {
                "id": "doc_1",
                "pred_triples": [
                    ["Aarhus_Airport", "cityServed", "Aarhus"],
                    ["Aarhus", "country", "Denmark"],
                ],
            },
            {
                "id": "doc_2",
                "pred_triples": [
                    # Trùng bộ ba với doc_1 -> phải được hợp nhất và tăng count=2, doc_freq=2
                    ["Aarhus", "country", "Denmark"],
                    ["Aarhus", "leader", "Jacob_Bundsgaard"],
                ],
            },
            {
                "id": "doc_3",
                "pred_triples": [
                    # Thành phần liên thông thứ 2 tách biệt hoàn toàn
                    ["Paris", "country", "France"],
                ],
            },
        ]
        kg = build_knowledge_graph(records)
        stats = kg["stats"]
        self.assertEqual(stats["raw_triple_count"], 5)
        self.assertEqual(stats["unique_triple_count"], 4)
        self.assertEqual(stats["duplicates_removed"], 1)
        self.assertEqual(stats["num_nodes"], 6)
        self.assertEqual(stats["num_connected_components"], 2)
        self.assertEqual(stats["largest_component_size"], 4)
        # Nút trung tâm lớn nhất phải là Aarhus (bậc = 3)
        self.assertEqual(stats["top_hub_entities"][0]["entity"], "Aarhus")
        self.assertEqual(stats["top_hub_entities"][0]["degree"], 3)

    def test_utils_seed_timer_and_hardware(self) -> None:
        set_seed(42)
        with RunTimer() as timer:
            _ = sum(range(1000))
        summary = timer.summary()
        self.assertGreaterEqual(summary["elapsed_seconds"], 0.0)
        hw = get_hardware_info()
        self.assertIn("os", hw)
        self.assertIn("cpu_count", hw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
