
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm.train_improved import (
    compute_composite_reward,
    compute_exact_set_reward,
    compute_format_reward,
    compute_triple_f1_reward,
    make_grpo_reward_fn,
)
from src.llm.train_sft import (
    SFTTextToTriplesDataset,
    encode_sft_example,
    format_prompt,
)


class _DummyTokenizer:
    """Tokenizer giả lập tách theo khoảng trắng để kiểm thử chuẩn xác logic mask loss -100."""

    def __init__(self, with_chat_template: bool = True) -> None:
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.chat_template = "dummy" if with_chat_template else None
        self._vocab: Dict[str, int] = {}

    def apply_chat_template(self, messages: List[Dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        for tok in text.split():
            if tok not in self._vocab:
                self._vocab[tok] = 10 + len(self._vocab)
            ids.append(self._vocab[tok])
        return ids


class TestPart2SFT(unittest.TestCase):
    """Kiểm thử định dạng prompt và mask loss (-100) cho Bài 2 SFT."""

    def test_prompt_formatting_chat_and_plain(self) -> None:
        tok_chat = _DummyTokenizer(with_chat_template=True)
        p_chat = format_prompt("Aarhus Airport serves Aarhus.", tokenizer=tok_chat, serialization_fmt="tagged")
        self.assertIn("<system>", p_chat)
        self.assertIn("<assistant>", p_chat)
        self.assertIn("Aarhus Airport serves Aarhus.", p_chat)

        tok_plain = _DummyTokenizer(with_chat_template=False)
        p_plain = format_prompt("Aarhus Airport serves Aarhus.", tokenizer=tok_plain, serialization_fmt="tagged")
        self.assertIn("Text: Aarhus Airport serves Aarhus.", p_plain)
        self.assertIn("Triples:", p_plain)

    def test_completion_only_loss_masking(self) -> None:
        tok = _DummyTokenizer(with_chat_template=True)
        prompt = "system user Text: Aarhus serves Denmark. Triples:"
        target = "<subj> Aarhus <rel> country <obj> Denmark"

        encoded = encode_sft_example(
            prompt_text=prompt,
            target_text=target,
            tokenizer=tok,
            max_seq_length=128,
            completion_only_loss=True,
        )
        prompt_len = len(tok.encode(prompt))
        target_ids = tok.encode(target) + [tok.eos_token_id]

        # Toàn bộ phần prompt phải mang nhãn -100
        self.assertEqual(encoded["labels"][:prompt_len], [-100] * prompt_len)
        # Toàn bộ phần trả lời (kèm EOS) phải giữ nguyên token id để tính Cross-Entropy
        self.assertEqual(encoded["labels"][prompt_len:], target_ids)
        self.assertEqual(len(encoded["input_ids"]), len(encoded["labels"]))
        self.assertEqual(encoded["attention_mask"], [1] * len(encoded["input_ids"]))

    def test_truncation_preserves_target_tokens(self) -> None:
        tok = _DummyTokenizer(with_chat_template=True)
        long_prompt = " ".join(f"w{i}" for i in range(60))
        target = "<subj> A <rel> r <obj> B"
        encoded = encode_sft_example(
            prompt_text=long_prompt,
            target_text=target,
            tokenizer=tok,
            max_seq_length=20,
            completion_only_loss=True,
        )
        self.assertEqual(len(encoded["input_ids"]), 20)
        self.assertEqual(encoded["input_ids"][-1], tok.eos_token_id)
        # Phải còn nguyên 7 token của target (6 từ + 1 EOS) ở cuối chuỗi không bị cắt
        non_masked = [x for x in encoded["labels"] if x != -100]
        self.assertEqual(len(non_masked), len(tok.encode(target)) + 1)

    def test_sft_dataset_builds_records(self) -> None:
        tok = _DummyTokenizer(with_chat_template=True)
        records = [
            {
                "id": "train_00000",
                "text": "Aarhus is in Denmark.",
                "triples": [["Aarhus", "country", "Denmark"]],
                "target_text": "<subj> Aarhus <rel> country <obj> Denmark",
            }
        ]
        ds = SFTTextToTriplesDataset(records=records, tokenizer=tok, max_seq_length=128)
        self.assertEqual(len(ds), 1)
        item = ds[0]
        self.assertIn(-100, item["labels"])
        self.assertEqual(item["labels"][-1], tok.eos_token_id)


class TestPart2GRPORewards(unittest.TestCase):
    """Kiểm thử hàm thưởng kiểm chứng cho Bài 2 cải tiến (GRPO/DPO)."""

    def test_exact_match_order_invariant_and_dedup(self) -> None:
        gold = [["A", "r1", "B"], ["B", "r2", "C"]]
        # Đảo thứ tự + lặp lại 1 bộ ba -> vẫn phải đạt F1=1.0, format=1.0, exact_set=1.0, tổng=1.0
        comp = "<subj> B <rel> r2 <obj> C <sep> <subj> A <rel> r1 <obj> B <sep> <subj> A <rel> r1 <obj> B"
        self.assertAlmostEqual(compute_triple_f1_reward(comp, gold), 1.0)
        self.assertAlmostEqual(compute_format_reward(comp), 1.0)
        self.assertAlmostEqual(compute_exact_set_reward(comp, gold), 1.0)
        self.assertAlmostEqual(compute_composite_reward(comp, gold), 1.0)

    def test_partial_and_malformed_rewards(self) -> None:
        gold = [["A", "r1", "B"], ["B", "r2", "C"]]
        # Đúng 1/2 bộ ba, đúng format -> P=1.0, R=0.5 -> F1=2/3; format=1.0; exact=0.0
        comp_partial = "<subj> A <rel> r1 <obj> B"
        expected = round(0.7 * (2.0 / 3.0) + 0.2 * 1.0 + 0.1 * 0.0, 6)
        self.assertAlmostEqual(compute_composite_reward(comp_partial, gold), expected, places=5)

        # Dính chữ giải thích thừa -> format bị phạt còn 0.2, exact_set = 0.0
        comp_noisy = "Here are the triples: <subj> A <rel> r1 <obj> B"
        self.assertAlmostEqual(compute_format_reward(comp_noisy), 0.2)
        self.assertAlmostEqual(compute_exact_set_reward(comp_noisy, gold), 0.0)

        # Rác hoàn toàn -> tổng reward = 0.0
        self.assertAlmostEqual(compute_composite_reward("no triples here", gold), 0.0)

    def test_grpo_batch_reward_callable(self) -> None:
        fn = make_grpo_reward_fn({"triple_f1": 0.7, "format_valid": 0.2, "exact_set": 0.1})
        scores = fn(
            completions=[
                "<subj> A <rel> r1 <obj> B",
                [{"role": "assistant", "content": "garbage"}],
            ],
            gold_triples=[
                [["A", "r1", "B"]],
                [["A", "r1", "B"]],
            ],
        )
        self.assertEqual(scores, [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
