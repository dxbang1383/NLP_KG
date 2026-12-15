# Cấu trúc thư mục dự án — NLP_KG

Bố cục rút gọn cho bài tập lớn **Knowledge Graph Construction (Text-to-Triples)** trên **WebNLG+ 2020** (song song 2 hướng: Transformer từ đầu 50% + Fine-tune LLM `< 3B` 50%).

## 1. Cây thư mục

```text
NLP_KG/
├── README.md
├── .gitignore
├── requirements.txt
├── docs/
│   ├── Bài tập lớn.docx             # Đề bài gốc
│   └── PROJECT_STRUCTURE.md         # File này
├── configs/
│   ├── transformer.yaml             # Cấu hình Bài 1 (base & improved) + data
│   └── llm.yaml                     # Cấu hình Bài 2 (sft_base & improved) + data
├── src/
│   ├── __init__.py
│   ├── data.py                      # Tải WebNLG+ 2020, Text->Triples, serialize/parse & Dataset
│   ├── utils.py                     # Seed, log phần cứng/thời gian/VRAM, vẽ biểu đồ Loss
│   ├── evaluate.py                  # Full-Triple Micro/Macro F1, Exact-set, phân tích lỗi & domain/số bộ ba
│   ├── kg.py                        # Loại trùng, hợp nhất bộ ba đa văn bản thành KG & vẽ đồ thị
│   ├── transformer/                 # BÀI 1 (50%): Tự cài đặt 100%, KHÔNG dùng nn.Transformer*
│   │   ├── __init__.py
│   │   ├── tokenizer.py             # Train/load tokenizer CHỈ trên tập train
│   │   ├── model.py                 # Masks, Embedding+PE, Attention, Encoder/Decoder, Greedy/Beam
│   │   └── train.py                 # Train (teacher forcing), lưu best val ckpt & predict
│   └── llm/                         # BÀI 2 (50%): Fine-tune Pretrained LLM < 3B
│       ├── __init__.py
│       ├── train_sft.py             # Prompt, mask loss (-100) phần prompt, SFT & predict
│       └── train_improved.py        # Cải tiến sau SFT (GRPO/DPO hoặc constrained decoding)
├── scripts/                         # Một vài file CLI mẫu cho toàn bộ pipeline
│   ├── prepare_data.py              # Chuẩn bị tập WebNLG+ 2020 (Text -> Triples)
│   ├── run_train.py                 # Chạy train & predict cho Bài 1 (transformer) hoặc Bài 2 (llm)
│   └── run_eval.py                  # Chấm Full-Triple F1, phân tích lỗi & hợp nhất KG
├── tests/
│   └── test_core.py                 # Unit test cho mask/attention, parser bộ ba & công thức F1
├── notebooks/                       # (Tùy chọn) EDA & notebook chạy GPU trên Colab/Kaggle
├── data/                            # (Gitignore) Dữ liệu raw & processed (tự tạo khi chạy)
├── outputs/                         # (Gitignore) Tokenizer, checkpoint, logs, predictions
└── results/                         # (Commit) Bảng số liệu, biểu đồ, KG mẫu cho báo cáo IEEE
```

## 2. Chuẩn dữ liệu giao tiếp (JSONL)

- **`data/processed/{train,val,test}.jsonl`**:
  ```json
  {"id": "val_00012", "text": "...", "triples": [["S", "P", "O"]], "num_triples": 1, "domain": "Airport"}
  ```
- **`outputs/predictions/<run_name>_<split>.jsonl`** *(cả 2 bài xuất cùng format để `src/evaluate.py` chấm chung)*:
  ```json
  {"id": "val_00012", "model": "transformer_base", "raw_output": "...", "pred_triples": [["S", "P", "O"]], "parse_ok": true}
  ```

## 3. Quy ước làm việc nhóm

- **Chia phần**: Dùng chung `src/{data,utils,evaluate,kg}.py`, `tests/test_core.py`; tách riêng `src/transformer/` (Bài 1) và `src/llm/` (Bài 2).
- **Chạy lệnh**: Chạy trực tiếp theo module (`python -m src.transformer.train ...`) hoặc viết thêm file CLI ngắn trong `scripts/` theo mẫu `scripts/prepare_data.py`.
- **Git**: Tạo nhánh theo tính năng (`feat/data-eval`, `feat/transformer`, `feat/llm`, `feat/kg-report`); **không commit** file nặng trong `data/` và `outputs/`; chỉ commit kết quả nhẹ vào `results/`.
- **Tái lập**: Mọi thực nghiệm đều chạy qua `configs/*.yaml` kèm `seed` và log phần cứng/thời gian.
