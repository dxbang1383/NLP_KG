# NLP_KG — Knowledge Graph Construction (Text-to-Triples)

Hệ thống trích xuất bộ ba tri thức `(subject, predicate, object)` từ văn bản tiếng Anh và hợp nhất thành Knowledge Graph trên tập **WebNLG+ 2020** (`GEM/web_nlg`).

## Hai hướng triển khai song song
1. **Bài 1 — Transformer từ đầu (`src/transformer/`)**: Tự cài đặt đầy đủ theo *Attention Is All You Need* (không dùng `nn.Transformer*`) + bản cải tiến.
2. **Bài 2 — Fine-tune Pretrained LLM `< 3B` (`src/llm/`)**: SFT (Full FT / LoRA / QLoRA, chỉ tính loss phần trả lời) + bản cải tiến.

## Cài đặt nhanh
```bash
pip install -r requirements.txt
```

## Tài liệu
- Đề bài gốc: [docs/Bài tập lớn.docx](docs/B%C3%A0i%20t%E1%BA%ADp%20l%E1%BB%9Bn.docx)
- Quy ước cấu trúc thư mục: [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)
