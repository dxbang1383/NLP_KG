"""Bài 1 — Bộ BPE Tokenizer huấn luyện CHỈ trên tập `train.jsonl`.

Đảm bảo yêu cầu Mục 4.1:
- Không fit trên `val` hoặc `test` (tránh rò rỉ dữ liệu).
- Giữ nguyên 4 thẻ bộ ba `<subj>`, `<rel>`, `<obj>`, `<sep>` thành 1 token duy nhất khi encode và decode.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from src.data import load_jsonl

# 4 token điều khiển (bị loại bỏ khi decode ra văn bản kết quả)
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

# 4 thẻ cấu trúc bộ ba (phải giữ nguyên khi decode để parser tách được (S, P, O))
TRIPLE_TAG_TOKENS: List[str] = ["<subj>", "<rel>", "<obj>", "<sep>"]

SPECIAL_TOKENS: List[str] = [
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    *TRIPLE_TAG_TOKENS,
]


class ScratchBPETokenizer:
    """Lớp bọc BPE Tokenizer (thư viện `tokenizers`) cho Bài 1."""

    def __init__(self, backend_tokenizer: object) -> None:
        self.tokenizer = backend_tokenizer

    @property
    def vocab_size(self) -> int:
        """Tổng số token trong từ điển."""
        return int(self.tokenizer.get_vocab_size())  # type: ignore[attr-defined]

    def token_to_id(self, token: str) -> int:
        """Tra ID số nguyên của 1 token cụ thể."""
        tid = self.tokenizer.token_to_id(token)  # type: ignore[attr-defined]
        if tid is None:
            raise KeyError(f"Không tìm thấy token {token!r} trong từ điển.")
        return int(tid)

    @property
    def pad_id(self) -> int:
        return self.token_to_id(PAD_TOKEN)

    @property
    def bos_id(self) -> int:
        return self.token_to_id(BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        return self.token_to_id(EOS_TOKEN)

    @property
    def unk_id(self) -> int:
        return self.token_to_id(UNK_TOKEN)

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16000,
        min_frequency: int = 2,
    ) -> "ScratchBPETokenizer":
        """Huấn luyện BPE tokenizer mới từ danh sách văn bản (chỉ của tập train)."""
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        # ByteLevel BPE xử lý an toàn mọi ký tự Unicode (tên riêng có dấu trong WebNLG)
        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_len: Optional[int] = None,
    ) -> List[int]:
        """Đổi chuỗi văn bản -> danh sách token ID (tự chừa chỗ cho <bos>/<eos> khi cắt theo max_len)."""
        ids: List[int] = list(self.tokenizer.encode(text).ids)  # type: ignore[attr-defined]

        if max_len is not None:
            reserve = int(add_bos) + int(add_eos)
            ids = ids[: max(0, max_len - reserve)]

        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, token_ids: Sequence[int], stop_at_eos: bool = True) -> str:
        """Đổi danh sách token ID -> chuỗi bộ ba văn bản.

        - Dừng ngay tại `<eos>` đầu tiên (nếu `stop_at_eos=True`).
        - Lọc thủ công `<pad>`, `<bos>`, `<eos>` và truyền `skip_special_tokens=False`
          để GIỮ NGUYÊN 4 thẻ `<subj>`, `<rel>`, `<obj>`, `<sep>` cho parser.
        """
        pad_id, bos_id, eos_id = self.pad_id, self.bos_id, self.eos_id

        cleaned: List[int] = []
        for tid in token_ids:
            tid_int = int(tid)
            if stop_at_eos and tid_int == eos_id:
                break
            if tid_int in (pad_id, bos_id, eos_id):
                continue
            cleaned.append(tid_int)

        text: str = self.tokenizer.decode(cleaned, skip_special_tokens=False)  # type: ignore[attr-defined]
        return re.sub(r"\s+", " ", text).strip()

    def save(self, save_dir: Path | str) -> Path:
        """Lưu từ điển ra `save_dir/tokenizer.json`."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "tokenizer.json"
        self.tokenizer.save(str(out_file))  # type: ignore[attr-defined]
        return out_file

    @classmethod
    def load(cls, save_dir: Path | str) -> "ScratchBPETokenizer":
        """Nạp lại tokenizer từ đĩa."""
        from tokenizers import Tokenizer

        in_path = Path(save_dir)
        tok_file = in_path / "tokenizer.json" if in_path.is_dir() else in_path
        if not tok_file.exists():
            raise FileNotFoundError(f"Không tìm thấy tokenizer tại: {tok_file}")
        return cls(Tokenizer.from_file(str(tok_file)))


def build_or_load_tokenizer(
    train_jsonl: Path | str,
    save_dir: Path | str,
    vocab_size: int = 16000,
    min_frequency: int = 2,
    force_retrain: bool = False,
) -> ScratchBPETokenizer:
    """Nếu đã có `tokenizer.json` thì nạp lại; chưa có thì train mới CHỈ trên `train.jsonl`."""
    out_dir = Path(save_dir)
    tok_file = out_dir / "tokenizer.json"
    if tok_file.exists() and not force_retrain:
        print(f"[tokenizer] Nạp tokenizer từ {tok_file}")
        return ScratchBPETokenizer.load(out_dir)

    print(f"[tokenizer] Huấn luyện BPE tokenizer chỉ trên tập train: {train_jsonl} ...")
    train_records = load_jsonl(train_jsonl)

    # Dùng chung 1 từ điển cho cả `text` và `target_text` để thực thể chia sẻ subword giữa Encoder & Decoder
    def _text_iterator() -> Iterable[str]:
        for rec in train_records:
            yield rec["text"]
            yield rec["target_text"]

    tokenizer = ScratchBPETokenizer.train_from_texts(
        texts=_text_iterator(),
        vocab_size=vocab_size,
        min_frequency=min_frequency,
    )
    saved = tokenizer.save(out_dir)
    print(f"[tokenizer] Đã lưu {tokenizer.vocab_size} tokens tại {saved}")
    return tokenizer


def get_special_token_ids(tokenizer: ScratchBPETokenizer) -> Dict[str, int]:
    """Trả về dict ID của `<pad>`, `<bos>`, `<eos>`, `<unk>` để ghi vào log."""
    return {
        "pad_id": tokenizer.pad_id,
        "bos_id": tokenizer.bos_id,
        "eos_id": tokenizer.eos_id,
        "unk_id": tokenizer.unk_id,
    }
