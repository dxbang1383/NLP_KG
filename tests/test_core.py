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

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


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


@unittest.skipUnless(_HAS_TORCH, "Cần cài PyTorch để chạy unit test cho Transformer (Bài 1).")
class TestTransformerFromScratch(unittest.TestCase):
    """Kiểm thử kiến trúc Transformer tự cài đặt: Causal Mask, Padding Mask, Base/Improved và Decoding."""

    def _make_small_model(self, variant: str = "base"):
        from src.transformer.model import TransformerConfig, TransformerSeq2Seq

        if variant == "base":
            cfg = TransformerConfig(
                vocab_size=64,
                n_enc_layers=2,
                n_dec_layers=2,
                d_model=32,
                n_heads=4,
                d_ff=64,
                dropout=0.0,
                pos_encoding="sinusoidal",
                norm_type="layernorm",
                norm_first=False,
                ffn_type="relu",
                tie_embeddings=False,
            )
        else:
            cfg = TransformerConfig(
                vocab_size=64,
                n_enc_layers=2,
                n_dec_layers=2,
                d_model=32,
                n_heads=4,
                d_ff=64,
                dropout=0.0,
                pos_encoding="rope",
                norm_type="rmsnorm",
                norm_first=True,
                ffn_type="swiglu",
                tie_embeddings=True,
            )
        return TransformerSeq2Seq(cfg)

    def test_causal_mask_no_future_leakage(self) -> None:
        """Thay đổi token cuối ở `tgt_in` tuyệt đối KHÔNG được làm thay đổi logits ở các vị trí trước đó."""
        for variant in ("base", "improved"):
            torch.manual_seed(42)
            model = self._make_small_model(variant).eval()
            src = torch.randint(3, 60, (2, 8))
            tgt = torch.randint(3, 60, (2, 6))
            tgt_mod = tgt.clone()
            tgt_mod[:, -1] = (tgt_mod[:, -1] + 5) % 55 + 3

            logits_1 = model(src, tgt)
            logits_2 = model(src, tgt_mod)
            self.assertEqual(logits_1.shape, (2, 6, 64))
            self.assertTrue(
                torch.allclose(logits_1[:, :-1, :], logits_2[:, :-1, :], atol=1e-5),
                f"Causal mask bị rò rỉ tương lai ở variant={variant}!",
            )

    def test_padding_mask_zeros_pad_attention(self) -> None:
        """Trọng số Attention tại các cột `<pad>` (id=0) phải bằng 0."""
        torch.manual_seed(42)
        model = self._make_small_model("base").eval()
        src = torch.randint(3, 60, (2, 8))
        src[:, -2:] = 0  # 2 vị trí cuối là <pad>
        _ = model.encode(src)
        attn = model.encoder_layers[0].self_attn.last_attn
        self.assertIsNotNone(attn)
        self.assertLess(attn[:, :, :, -2:].abs().max().item(), 1e-6)

    def test_backward_and_decoding(self) -> None:
        """Kiểm tra lan truyền ngược (gradient flow) + Greedy & Beam Search decoding."""
        for variant in ("base", "improved"):
            torch.manual_seed(42)
            model = self._make_small_model(variant).train()
            src = torch.randint(3, 60, (2, 8))
            tgt = torch.randint(3, 60, (2, 6))
            logits = model(src, tgt)
            logits.sum().backward()

            greedy_out = model.greedy_decode(src, max_new_tokens=5)
            beam_out = model.beam_search_decode(src, beam_size=2, max_new_tokens=5)
            self.assertEqual(len(greedy_out), 2)
            self.assertEqual(len(beam_out), 2)
            self.assertTrue(all(1 <= len(seq) <= 5 for seq in greedy_out))
            self.assertTrue(all(1 <= len(seq) <= 5 for seq in beam_out))


class TestPart2LLMHelpers(unittest.TestCase):
    """Kiểm thử 2 phần lõi bắt buộc của Bài 2: mask `-100` phần prompt & hàm thưởng Triple-F1 cho DPO."""

    def test_completion_only_loss_masking(self) -> None:
        from src.llm.train_sft import build_completion_only_example

        prompt_ids = [10, 20, 30, 40]
        target_ids = [50, 60]
        eos_id = 2
        ex = build_completion_only_example(
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            eos_token_id=eos_id,
            max_seq_length=32,
            completion_only_loss=True,
        )
        self.assertEqual(ex["input_ids"], [10, 20, 30, 40, 50, 60, 2])
        # Toàn bộ 4 token prompt phải mang nhãn -100; chỉ 3 token trả lời (+eos) được tính loss
        self.assertEqual(ex["labels"], [-100, -100, -100, -100, 50, 60, 2])
        self.assertEqual(ex["attention_mask"], [1] * 7)

    def test_dpo_triple_reward_scoring(self) -> None:
        from src.llm.train_improved import compute_triple_reward

        gold = [["Aarhus", "leader", "Jacob_Bundsgaard"], ["Aarhus", "country", "Denmark"]]
        # 1) Khớp 100% + đúng format -> thưởng tối đa 1.0
        r_perfect, comp = compute_triple_reward(
            "<subj> Aarhus <rel> country <obj> Denmark <sep> <subj> Aarhus <rel> leader <obj> Jacob_Bundsgaard",
            gold,
        )
        self.assertAlmostEqual(r_perfect, 1.0, places=5)
        self.assertEqual(comp["exact_set"], 1.0)

        # 2) Đúng 1/2 bộ ba, đúng format -> F1 = 2/3, format = 1, exact = 0 -> 0.7*(2/3) + 0.2 = 0.666667
        r_partial, _ = compute_triple_reward("<subj> Aarhus <rel> leader <obj> Jacob_Bundsgaard", gold)
        self.assertAlmostEqual(r_partial, 0.7 * (2 / 3) + 0.2, places=5)

        # 3) Chuỗi rác lỗi định dạng -> thưởng 0.0
        r_bad, _ = compute_triple_reward("invalid output text", gold)
        self.assertAlmostEqual(r_bad, 0.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
