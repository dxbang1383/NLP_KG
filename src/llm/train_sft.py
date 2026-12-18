
from __future__ import annotations

import argparse
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from src.data import (
    OBJ_TOKEN,
    REL_TOKEN,
    SEP_TOKEN,
    SUBJ_TOKEN,
    load_jsonl,
    parse_serialized_triples,
    save_jsonl,
    serialize_triples,
)
from src.utils import (
    RunTimer,
    count_parameters,
    get_hardware_info,
    plot_loss_curves,
    save_json,
    set_seed,
)

# ---------------------------------------------------------------------------
# 1. Prompt template chuẩn hóa (dùng chung cho cả SFT và Post-SFT GRPO/DPO)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TAGGED = (
    "You are an expert Information Extraction system for Knowledge Graph Construction. "
    "Extract all factual (subject, predicate, object) triples explicitly stated in the input text. "
    f"Output ONLY the triples in the exact format: "
    f"{SUBJ_TOKEN} subject {REL_TOKEN} predicate {OBJ_TOKEN} object "
    f"separated by {SEP_TOKEN} for multiple triples. "
    "Do not add explanations, numbering, or extra text."
)

SYSTEM_PROMPT_JSON = (
    "You are an expert Information Extraction system for Knowledge Graph Construction. "
    "Extract all factual (subject, predicate, object) triples explicitly stated in the input text. "
    'Output ONLY a valid JSON list of [subject, predicate, object] arrays, e.g. [["S", "P", "O"]]. '
    "Do not add explanations or extra text."
)


def get_system_prompt(serialization_fmt: str = "tagged") -> str:
    """Trả về system prompt tương ứng với định dạng serialization (`tagged` hoặc `json`)."""
    if serialization_fmt == "tagged":
        return SYSTEM_PROMPT_TAGGED
    if serialization_fmt == "json":
        return SYSTEM_PROMPT_JSON
    raise ValueError(f"Định dạng serialization không được hỗ trợ: {serialization_fmt!r}")


def build_prompt_messages(text: str, serialization_fmt: str = "tagged") -> List[Dict[str, str]]:
    """Tạo danh sách message chuẩn OpenAI/HF chat template cho 1 đoạn văn đầu vào."""
    return [
        {"role": "system", "content": get_system_prompt(serialization_fmt)},
        {"role": "user", "content": f"Text: {text.strip()}\nTriples:"},
    ]


def format_prompt(
    text: str,
    tokenizer: Any = None,
    serialization_fmt: str = "tagged",
) -> str:
    """Chuyển đoạn văn thành chuỗi prompt hoàn chỉnh sẵn sàng đưa vào LLM.

    - Nếu tokenizer có `apply_chat_template` và `chat_template` không rỗng -> dùng chat template
      của mô hình (VD: Qwen2.5-Instruct, Llama-3.2-Instruct, Gemma-2-it) kèm `add_generation_prompt=True`.
    - Ngược lại -> dùng plain instruction prompt chuẩn để vẫn chạy tốt với base model.
    """
    messages = build_prompt_messages(text, serialization_fmt=serialization_fmt)
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"{messages[0]['content']}\n\n{messages[1]['content']} "


def extract_target_text(record: Mapping[str, Any], serialization_fmt: str = "tagged") -> str:
    """Lấy chuỗi mục tiêu từ bản ghi JSONL (ưu tiên `target_text`, fallback serialize từ `triples`)."""
    if serialization_fmt == "tagged" and record.get("target_text"):
        return str(record["target_text"]).strip()
    return serialize_triples(record["triples"], fmt=serialization_fmt)


# ---------------------------------------------------------------------------
# 2. Tokenization & Completion-only Loss Masking (-100)
# ---------------------------------------------------------------------------

def encode_sft_example(
    prompt_text: str,
    target_text: str,
    tokenizer: Any,
    max_seq_length: int = 512,
    completion_only_loss: bool = True,
) -> Dict[str, List[int]]:
    """Mã hóa 1 mẫu (prompt, target) thành `input_ids`, `attention_mask`, `labels`.

    Quy tắc mask loss (`completion_only_loss=True`):
    - Toàn bộ token thuộc `prompt_ids` được gán nhãn `-100` (PyTorch CrossEntropyLoss bỏ qua).
    - Chỉ các token thuộc `target_ids` (kèm `eos_token_id` ở cuối) được tính loss.
    - Khi tổng độ dài vượt `max_seq_length`: giữ tối đa phần target (tối thiểu 1 token) và cắt bớt
      phần prompt từ phía cuối nếu cần để mô hình luôn học đủ chuỗi bộ ba đích.
    """
    prompt_ids: List[int] = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    target_ids: List[int] = list(tokenizer.encode(target_text, add_special_tokens=False))

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
        target_ids.append(int(eos_id))

    # Nếu tokenizer có BOS token và chuỗi prompt chưa bắt đầu bằng BOS (phòng trường hợp plain prompt)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and (not prompt_ids or prompt_ids[0] != bos_id):
        if not getattr(tokenizer, "chat_template", None):
            prompt_ids = [int(bos_id)] + prompt_ids

    # Đảm bảo không vượt quá max_seq_length nhưng ưu tiên giữ nguyên target_ids
    if len(prompt_ids) + len(target_ids) > max_seq_length:
        if len(target_ids) >= max_seq_length:
            prompt_ids = []
            target_ids = target_ids[:max_seq_length]
            if eos_id is not None and target_ids:
                target_ids[-1] = int(eos_id)
        else:
            keep_prompt = max_seq_length - len(target_ids)
            prompt_ids = prompt_ids[:keep_prompt]

    input_ids = prompt_ids + target_ids
    attention_mask = [1] * len(input_ids)
    if completion_only_loss:
        labels = ([-100] * len(prompt_ids)) + list(target_ids)
    else:
        labels = list(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover
    _TorchDataset = object  # type: ignore[misc, assignment]


class SFTTextToTriplesDataset(_TorchDataset):
    """Dataset PyTorch cho SFT: chuẩn hóa prompt và mask loss (-100) cho từng mẫu."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        tokenizer: Any,
        serialization_fmt: str = "tagged",
        max_seq_length: int = 512,
        completion_only_loss: bool = True,
    ) -> None:
        self.samples: List[Dict[str, List[int]]] = []
        for rec in records:
            prompt_text = format_prompt(
                rec["text"],
                tokenizer=tokenizer,
                serialization_fmt=serialization_fmt,
            )
            target_text = extract_target_text(rec, serialization_fmt=serialization_fmt)
            encoded = encode_sft_example(
                prompt_text=prompt_text,
                target_text=target_text,
                tokenizer=tokenizer,
                max_seq_length=max_seq_length,
                completion_only_loss=completion_only_loss,
            )
            self.samples.append(encoded)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class SFTDataCollator:
    """Collator đệm batch động (dynamic right-padding) cho SFT.

    - `input_ids`: pad bằng `pad_token_id`.
    - `attention_mask`: pad bằng `0`.
    - `labels`: pad bằng `-100` để không tính loss trên vị trí padding.
    """

    def __init__(self, pad_token_id: int, pad_to_multiple_of: Optional[int] = 8) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> Dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_input_ids: List[List[int]] = []
        batch_attention_mask: List[List[int]] = []
        batch_labels: List[List[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(list(f["attention_mask"]) + [0] * pad_len)
            batch_labels.append(list(f["labels"]) + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# 3. Nạp mô hình Pretrained (< 3B), cấu hình QLoRA/LoRA & suy luận theo batch
# ---------------------------------------------------------------------------

def load_config(config_path: Path | str) -> Dict[str, Any]:
    """Đọc file YAML cấu hình cho Bài 2."""
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def _resolve_compute_dtype(prefer_bf16: bool = True) -> Any:
    """Chọn kiểu dấu phẩy động phù hợp với phần cứng hiện có (bf16 -> fp16 -> fp32)."""
    import torch

    if torch.cuda.is_available():
        if prefer_bf16 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def load_tokenizer(model_name_or_path: str) -> Any:
    """Nạp tokenizer HuggingFace và đảm bảo có `pad_token` hợp lệ."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(
    pretrained_name: str,
    load_in_4bit: bool = True,
    prefer_bf16: bool = True,
) -> Any:
    """Nạp Pretrained Causal LM (< 3B tham số) ở chế độ 4-bit QLoRA hoặc bf16/fp16/fp32."""
    import torch
    from transformers import AutoModelForCausalLM

    compute_dtype = _resolve_compute_dtype(prefer_bf16=prefer_bf16)
    kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
    }

    if load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = compute_dtype
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(pretrained_name, **kwargs)
    model.config.use_cache = False  # Bắt buộc tắt cache khi bật gradient checkpointing
    return model


def apply_peft_if_needed(
    model: Any,
    sft_cfg: Mapping[str, Any],
    load_in_4bit: bool = True,
) -> Any:
    """Gắn adapter LoRA/QLoRA nếu `peft_method == 'lora'`, hoặc trả về full model."""
    peft_method = str(sft_cfg.get("peft_method", "lora")).lower()
    if peft_method == "full":
        return model
    if peft_method != "lora":
        raise ValueError(f"peft_method không được hỗ trợ: {peft_method!r} (chỉ hỗ trợ 'lora' | 'full')")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    if load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(sft_cfg.get("lora_r", 16)),
        lora_alpha=int(sft_cfg.get("lora_alpha", 32)),
        lora_dropout=float(sft_cfg.get("lora_dropout", 0.05)),
        target_modules=list(
            sft_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        ),
        bias="none",
    )
    return get_peft_model(model, lora_config)


def load_model_for_inference(
    checkpoint_dir: Path | str,
    pretrained_name: str,
    load_in_4bit: bool = True,
    prefer_bf16: bool = True,
) -> Tuple[Any, Any]:
    """Nạp lại mô hình đã fine-tune (hỗ trợ cả LoRA adapter lẫn full checkpoint) để suy luận."""
    ckpt_path = Path(checkpoint_dir)
    is_adapter = (ckpt_path / "adapter_config.json").exists()

    tokenizer_src = str(ckpt_path) if (ckpt_path / "tokenizer_config.json").exists() else pretrained_name
    tokenizer = load_tokenizer(tokenizer_src)

    if is_adapter:
        from peft import PeftModel

        base_model = load_base_model(
            pretrained_name=pretrained_name,
            load_in_4bit=load_in_4bit,
            prefer_bf16=prefer_bf16,
        )
        model = PeftModel.from_pretrained(base_model, str(ckpt_path))
    else:
        model = load_base_model(
            pretrained_name=str(ckpt_path),
            load_in_4bit=load_in_4bit,
            prefer_bf16=prefer_bf16,
        )

    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def _extract_loss_history(log_history: Sequence[Mapping[str, Any]]) -> Dict[str, List[float]]:
    """Tách chuỗi `train_loss` và `val_loss` từ `trainer.state.log_history` để vẽ biểu đồ."""
    train_losses: List[float] = []
    val_losses: List[float] = []
    for entry in log_history:
        if "loss" in entry and "eval_loss" not in entry:
            train_losses.append(round(float(entry["loss"]), 6))
        if "eval_loss" in entry:
            val_losses.append(round(float(entry["eval_loss"]), 6))
    return {"train_loss": train_losses, "val_loss": val_losses}


def generate_predictions(
    model: Any,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    out_path: Path | str,
    model_tag: str,
    serialization_fmt: str = "tagged",
    decoding_cfg: Optional[Mapping[str, Any]] = None,
    batch_size: int = 8,
    max_input_length: int = 512,
) -> Path:
    """Sinh chuỗi bộ ba theo batch (`padding_side='left'`), parse và lưu file JSONL chuẩn đánh giá."""
    import torch
    from tqdm import tqdm

    dec = dict(decoding_cfg or {})
    do_sample = bool(dec.get("do_sample", False))
    num_beams = int(dec.get("num_beams", 1))
    max_new_tokens = int(dec.get("max_new_tokens", 256))

    # Decoder-only LLM bắt buộc pad bên trái khi generate theo batch
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.config.use_cache = True
    model.eval()

    device = next(model.parameters()).device
    prompts = [
        format_prompt(rec["text"], tokenizer=tokenizer, serialization_fmt=serialization_fmt)
        for rec in records
    ]

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_beams": num_beams,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        if "temperature" in dec:
            gen_kwargs["temperature"] = float(dec["temperature"])
        if "top_p" in dec:
            gen_kwargs["top_p"] = float(dec["top_p"])
    elif num_beams > 1 and "length_penalty" in dec:
        gen_kwargs["length_penalty"] = float(dec["length_penalty"])

    predictions: List[Dict[str, Any]] = []
    num_batches = math.ceil(len(records) / max(batch_size, 1))

    try:
        with torch.no_grad():
            for start in tqdm(
                range(0, len(records), batch_size),
                total=num_batches,
                desc=f"[predict:{model_tag}]",
            ):
                batch_records = records[start : start + batch_size]
                batch_prompts = prompts[start : start + batch_size]
                inputs = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_input_length,
                ).to(device)

                prompt_len = inputs["input_ids"].shape[1]
                output_ids = model.generate(**inputs, **gen_kwargs)
                generated_ids = output_ids[:, prompt_len:]
                decoded_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

                for rec, raw_out in zip(batch_records, decoded_texts):
                    raw_clean = raw_out.strip()
                    pred_triples, parse_ok = parse_serialized_triples(
                        raw_clean,
                        fmt=serialization_fmt,
                    )
                    predictions.append(
                        {
                            "id": rec["id"],
                            "model": model_tag,
                            "raw_output": raw_clean,
                            "pred_triples": [list(t) for t in pred_triples],
                            "parse_ok": bool(parse_ok),
                        }
                    )
    finally:
        tokenizer.padding_side = orig_padding_side

    saved = save_jsonl(predictions, out_path)
    parse_ok_count = sum(1 for p in predictions if p["parse_ok"])
    print(
        f"[predict] Saved {len(predictions)} predictions -> {saved} "
        f"(parse_ok={parse_ok_count}/{len(predictions)})"
    )
    return saved


# ---------------------------------------------------------------------------
# 4. Pipeline huấn luyện SFT & xuất log/checkpoint/biểu đồ
# ---------------------------------------------------------------------------

def _build_training_arguments(**kwargs: Any) -> Any:
    """Tạo `TrainingArguments` tương thích cả transformers 4.44+ lẫn các phiên bản mới hơn."""
    from transformers import TrainingArguments

    sig = inspect.signature(TrainingArguments.__init__)
    params = set(sig.parameters.keys())
    if "eval_strategy" in params and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    elif "evaluation_strategy" in params and "eval_strategy" in kwargs:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return TrainingArguments(**filtered)


def train_sft(
    config_path: Path | str = Path("configs/llm.yaml"),
    output_dir: Optional[Path | str] = None,
    run_name: str = "llm_sft_base",
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ quy trình Supervised Fine-Tuning (SFT) cho Bài 2."""
    import torch
    from transformers import Trainer

    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    sft_cfg = cfg.get("sft_base", {})

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    serialization_fmt = str(data_cfg.get("serialization", "tagged"))
    max_seq_length = int(data_cfg.get("max_seq_length", 512))

    pretrained_name = str(model_cfg.get("pretrained_name", "Qwen/Qwen2.5-1.5B-Instruct"))
    load_in_4bit = bool(model_cfg.get("load_in_4bit", True))
    prefer_bf16 = bool(sft_cfg.get("bf16", True))

    out_root = Path(output_dir) if output_dir else Path("outputs") / run_name
    out_root.mkdir(parents=True, exist_ok=True)
    best_model_dir = out_root / "best_model"

    # 1. Đọc dữ liệu WebNLG+ 2020 đã chuẩn hóa
    train_records = load_jsonl(processed_dir / "train.jsonl")
    val_records = load_jsonl(processed_dir / "val.jsonl")
    if max_train_samples is not None:
        train_records = train_records[:max_train_samples]
    if max_eval_samples is not None:
        val_records = val_records[:max_eval_samples]

    print(
        f"[sft] Model={pretrained_name} | 4bit={load_in_4bit} | "
        f"train={len(train_records)} | val={len(val_records)} | max_len={max_seq_length}"
    )

    # 2. Nạp tokenizer, dataset (mask loss -100 phần prompt) và mô hình
    tokenizer = load_tokenizer(pretrained_name)
    completion_only_loss = bool(sft_cfg.get("completion_only_loss", True))

    train_dataset = SFTTextToTriplesDataset(
        records=train_records,
        tokenizer=tokenizer,
        serialization_fmt=serialization_fmt,
        max_seq_length=max_seq_length,
        completion_only_loss=completion_only_loss,
    )
    val_dataset = SFTTextToTriplesDataset(
        records=val_records,
        tokenizer=tokenizer,
        serialization_fmt=serialization_fmt,
        max_seq_length=max_seq_length,
        completion_only_loss=completion_only_loss,
    )
    collator = SFTDataCollator(pad_token_id=int(tokenizer.pad_token_id))

    model = load_base_model(
        pretrained_name=pretrained_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=prefer_bf16,
    )
    model = apply_peft_if_needed(model, sft_cfg=sft_cfg, load_in_4bit=load_in_4bit)

    param_info = count_parameters(model)
    hw_info = get_hardware_info()
    print(
        f"[sft] Params: total={param_info['total_params']:,} | "
        f"trainable={param_info['trainable_params']:,} ({param_info['trainable_percent']}%)"
    )

    # 3. Cấu hình Trainer (lưu best checkpoint theo eval_loss)
    use_bf16 = bool(prefer_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool((not use_bf16) and torch.cuda.is_available())
    optim_name = "paged_adamw_8bit" if (load_in_4bit and torch.cuda.is_available()) else "adamw_torch"

    training_args = _build_training_arguments(
        output_dir=str(out_root / "checkpoints"),
        num_train_epochs=float(sft_cfg.get("epochs", 3)),
        per_device_train_batch_size=int(sft_cfg.get("batch_size", 4)),
        per_device_eval_batch_size=int(sft_cfg.get("eval_batch_size", sft_cfg.get("batch_size", 4))),
        gradient_accumulation_steps=int(sft_cfg.get("grad_accum_steps", 8)),
        learning_rate=float(sft_cfg.get("learning_rate", 2.0e-4)),
        warmup_ratio=float(sft_cfg.get("warmup_ratio", 0.05)),
        lr_scheduler_type=str(sft_cfg.get("lr_scheduler_type", "cosine")),
        weight_decay=float(sft_cfg.get("weight_decay", 0.01)),
        logging_steps=int(sft_cfg.get("logging_steps", 25)),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=bool(torch.cuda.is_available()),
        optim=optim_name,
        seed=seed,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": collator,
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    # 4. Chạy huấn luyện và đo thời gian + đỉnh VRAM
    with RunTimer() as timer:
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()

    # 5. Lưu adapter/checkpoint tốt nhất + tokenizer
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    print(f"[sft] Saved best model/adapter -> {best_model_dir}")

    # 6. Lưu log đầy đủ để tái lập và đưa vào báo cáo IEEE
    loss_curves = _extract_loss_history(trainer.state.log_history)
    fig_path = plot_loss_curves(
        curves={"train_loss": loss_curves["train_loss"]},
        save_path=Path("results/figures") / f"{run_name}_train_loss.png",
        title=f"{run_name} — Training Loss ({pretrained_name})",
        xlabel="Logging Step",
        ylabel="Cross-Entropy Loss (Completion-only)",
    )
    val_fig_path = plot_loss_curves(
        curves={"val_loss": loss_curves["val_loss"]},
        save_path=Path("results/figures") / f"{run_name}_val_loss.png",
        title=f"{run_name} — Validation Loss ({pretrained_name})",
        xlabel="Epoch",
        ylabel="Validation Loss",
    )

    summary = {
        "run_name": run_name,
        "pretrained_name": pretrained_name,
        "load_in_4bit": load_in_4bit,
        "serialization_fmt": serialization_fmt,
        "max_seq_length": max_seq_length,
        "seed": seed,
        "sft_config": dict(sft_cfg),
        "num_train_examples": len(train_records),
        "num_val_examples": len(val_records),
        "parameters": param_info,
        "hardware": hw_info,
        "runtime": timer.summary(),
        "train_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "loss_curves": loss_curves,
        "best_model_dir": str(best_model_dir),
        "train_loss_figure": str(fig_path) if fig_path else None,
        "val_loss_figure": str(val_fig_path) if val_fig_path else None,
    }
    save_json(summary, out_root / "train_summary.json")
    save_json(trainer.state.log_history, out_root / "trainer_log_history.json")
    return summary


def predict_sft(
    config_path: Path | str = Path("configs/llm.yaml"),
    checkpoint_dir: Optional[Path | str] = None,
    run_name: str = "llm_sft_base",
    splits: Sequence[str] = ("val", "test"),
    eval_batch_size: int = 8,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Path]:
    """Chạy suy luận từ checkpoint SFT và xuất các file JSONL vào `outputs/predictions/`."""
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    sft_cfg = cfg.get("sft_base", {})

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    serialization_fmt = str(data_cfg.get("serialization", "tagged"))
    max_seq_length = int(data_cfg.get("max_seq_length", 512))

    pretrained_name = str(model_cfg.get("pretrained_name", "Qwen/Qwen2.5-1.5B-Instruct"))
    load_in_4bit = bool(model_cfg.get("load_in_4bit", True))
    prefer_bf16 = bool(sft_cfg.get("bf16", True))

    ckpt = Path(checkpoint_dir) if checkpoint_dir else Path("outputs") / run_name / "best_model"
    model, tokenizer = load_model_for_inference(
        checkpoint_dir=ckpt,
        pretrained_name=pretrained_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=prefer_bf16,
    )

    outputs: Dict[str, Path] = {}
    for split in splits:
        records = load_jsonl(processed_dir / f"{split}.jsonl")
        if max_eval_samples is not None:
            records = records[:max_eval_samples]
        out_path = Path("outputs/predictions") / f"{run_name}_{split}.jsonl"
        outputs[split] = generate_predictions(
            model=model,
            tokenizer=tokenizer,
            records=records,
            out_path=out_path,
            model_tag=run_name,
            serialization_fmt=serialization_fmt,
            decoding_cfg=sft_cfg.get("decoding", {}),
            batch_size=eval_batch_size,
            max_input_length=max_seq_length,
        )
    return outputs


def run_sft_pipeline(
    config_path: Path | str = Path("configs/llm.yaml"),
    mode: str = "all",
    run_name: str = "llm_sft_base",
    output_dir: Optional[Path | str] = None,
    checkpoint_dir: Optional[Path | str] = None,
    splits: Sequence[str] = ("val", "test"),
    eval_batch_size: int = 8,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Hàm điều phối gọn cho `scripts/run_train.py` hoặc CLI trực tiếp."""
    result: Dict[str, Any] = {}
    ckpt = checkpoint_dir
    if mode in ("train", "all"):
        summary = train_sft(
            config_path=config_path,
            output_dir=output_dir,
            run_name=run_name,
            max_train_samples=max_train_samples,
            max_eval_samples=max_eval_samples,
        )
        result["train_summary"] = summary
        ckpt = summary["best_model_dir"]
    if mode in ("predict", "all"):
        preds = predict_sft(
            config_path=config_path,
            checkpoint_dir=ckpt,
            run_name=run_name,
            splits=splits,
            eval_batch_size=eval_batch_size,
            max_eval_samples=max_eval_samples,
        )
        result["predictions"] = {k: str(v) for k, v in preds.items()}
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bài 2 (SFT): Fine-tune Pretrained LLM < 3B cho Text-to-Triples.")
    parser.add_argument("--config", type=Path, default=Path("configs/llm.yaml"), help="File YAML cấu hình.")
    parser.add_argument("--mode", choices=["train", "predict", "all"], default="all", help="Chế độ chạy.")
    parser.add_argument("--run-name", type=str, default="llm_sft_base", help="Tên thực nghiệm.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu checkpoint/log.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Đường dẫn checkpoint khi chạy predict.")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], help="Các tập cần sinh dự đoán.")
    parser.add_argument("--eval-batch-size", type=int, default=8, help="Batch size khi suy luận.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Giới hạn mẫu train (smoke test).")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Giới hạn mẫu val/test (smoke test).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_sft_pipeline(
        config_path=args.config,
        mode=args.mode,
        run_name=args.run_name,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint,
        splits=args.splits,
        eval_batch_size=args.eval_batch_size,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )


if __name__ == "__main__":
    main()
