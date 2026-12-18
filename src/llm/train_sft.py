"""Supervised Fine-Tuning (SFT) cho Pretrained LLM (< 3B tham số) cho bài toán Text-to-Triples."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.data import load_jsonl, parse_serialized_triples, save_jsonl
from src.utils import (
    RunTimer,
    count_parameters,
    get_hardware_info,
    plot_loss_curves,
    save_json,
    set_seed,
)

# Prompt template chuẩn hóa dùng chung cho cả SFT, DPO và Inference
SYSTEM_PROMPT = (
    "You are an expert Knowledge Graph extraction system. "
    "Extract all factual (subject, predicate, object) triples from the given English text "
    "strictly in the format: <subj> subject <rel> predicate <obj> object, separated by <sep>. "
    "Output only the triples with no extra explanation."
)

USER_PROMPT_TEMPLATE = "Text: {text}\nTriples:"


def format_prompt(text: str, tokenizer: Any) -> str:
    """Đóng gói câu tiếng Anh đầu vào thành prompt chuẩn (dùng chat template nếu model có)."""
    user_msg = USER_PROMPT_TEMPLATE.format(text=text.strip())
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return f"{SYSTEM_PROMPT}\n\n{user_msg} "


def build_completion_only_example(
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
    eos_token_id: int,
    max_seq_length: int,
    completion_only_loss: bool = True,
) -> Dict[str, List[int]]:
    """Ghép `[prompt_ids + target_ids + eos]` và mask `-100` cho phần prompt."""
    p_ids = list(prompt_ids)
    t_ids = list(target_ids)
    if not t_ids or t_ids[-1] != eos_token_id:
        t_ids = t_ids + [eos_token_id]

    # Nếu tổng độ dài vượt max_seq_length: ưu tiên giữ trọn target_ids, cắt bớt phần đầu/cuối prompt nếu cần
    if len(p_ids) + len(t_ids) > max_seq_length:
        keep_prompt = max(1, max_seq_length - len(t_ids))
        p_ids = p_ids[:keep_prompt]
        t_ids = t_ids[: max_seq_length - len(p_ids)]

    input_ids = p_ids + t_ids
    attention_mask = [1] * len(input_ids)
    if completion_only_loss:
        labels = ([-100] * len(p_ids)) + t_ids
    else:
        labels = list(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _enable_fast_cuda_math() -> None:
    """Bật TF32 trên GPU Ampere/Hopper (A100, L4) để tăng tốc phép nhân ma trận mà không giảm chất lượng."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _should_enable_grad_checkpointing(cfg_val: Any, device: Any) -> bool:
    """Quyết định bật hay tắt gradient checkpointing: auto sẽ tắt trên GPU >= 38 GB (A100) để tăng tốc."""
    import torch

    if isinstance(cfg_val, bool):
        return cfg_val
    if str(cfg_val).strip().lower() == "auto":
        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            return vram_gb < 38.0
        return False
    return True


def _enable_grad_checkpointing(model: Any) -> None:
    """Bật gradient/activation checkpointing tương thích cả transformers cũ lẫn mới."""
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "activation_checkpointing_enable"):
        try:
            model.activation_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return
        except TypeError:
            pass
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def _resolve_compute_dtype(prefer_bf16: bool):
    """Chọn kiểu số học tối ưu cho GPU hiện tại: bf16 trên L4/A100, fp16 trên T4, fp32 trên CPU."""
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    if prefer_bf16 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_base_model_and_tokenizer(
    pretrained_name: str,
    load_in_4bit: bool = False,
    prefer_bf16: bool = True,
) -> Tuple[Any, Any, Any]:
    """Tải mô hình Pretrained LLM (< 3B) và tokenizer tương ứng từ HuggingFace."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    compute_dtype = _resolve_compute_dtype(prefer_bf16)
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {
        "dtype": compute_dtype,
    }
    if load_in_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"

    # Ghi chú: Gemma-2 cần eager attention để tránh sai lệch logit soft-capping trên một số bản PyTorch
    if "gemma-2" in pretrained_name.lower():
        model_kwargs["attn_implementation"] = "eager"

    try:
        model = AutoModelForCausalLM.from_pretrained(pretrained_name, **model_kwargs)
    except TypeError:
        # Tương thích ngược với phiên bản transformers cũ chỉ nhận `torch_dtype`
        model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(pretrained_name, **model_kwargs)
    if not (load_in_4bit and torch.cuda.is_available()) and torch.cuda.is_available():
        model = model.to("cuda")

    # Kiểm tra ràng buộc số tham số (< 3B)
    base_params = count_parameters(model)["total_params"]
    if not load_in_4bit and base_params >= 3_000_000_000:
        raise ValueError(
            f"Mô hình {pretrained_name} có {base_params:,} tham số (>= 3B), vi phạm yêu cầu đề bài (< 3B)!"
        )

    return model, tokenizer, compute_dtype


class CompletionOnlySFTDataset:
    """Dataset tiền mã hóa (pre-tokenize) từng mẫu `(text, target_text)` kèm mask `-100` phần prompt."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        max_seq_length: int = 384,
        completion_only_loss: bool = True,
    ) -> None:
        self.examples: List[Dict[str, List[int]]] = []
        eos_id = int(tokenizer.eos_token_id)

        for rec in records:
            prompt_str = format_prompt(rec["text"], tokenizer)
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            target_ids = tokenizer.encode(rec["target_text"], add_special_tokens=False)
            ex = build_completion_only_example(
                prompt_ids=prompt_ids,
                target_ids=target_ids,
                eos_token_id=eos_id,
                max_seq_length=max_seq_length,
                completion_only_loss=completion_only_loss,
            )
            self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.examples[idx]


def build_sft_collate_fn(pad_token_id: int):
    """Đệm động (dynamic right-padding) theo mẫu dài nhất trong batch; đệm `labels` bằng `-100`."""
    import torch

    def collate(batch: Sequence[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def _evaluate_sft_val_loss(model: Any, val_loader: Any, device: Any, compute_dtype: Any) -> float:
    """Tính Validation Loss trung bình (chỉ trên các token nhãn != -100)."""
    import torch

    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            # Đếm đúng số token trả lời có nhãn != -100 để tính trung bình chuẩn xác
            n_tok = int((labels[:, 1:] != -100).sum().item())
            total_loss_sum += float(out.loss.item()) * max(n_tok, 1)
            total_tokens += max(n_tok, 1)

    return total_loss_sum / max(total_tokens, 1)


def predict_split_llm(
    model: Any,
    tokenizer: Any,
    split_jsonl: Path | str,
    out_pred_path: Path | str,
    run_name: str,
    decoding_cfg: Dict[str, Any],
    batch_size: int = 16,
    serialization_fmt: str = "tagged",
    max_samples: Optional[int] = None,
) -> Path:
    """Sinh chuỗi bộ ba theo batch (dùng left-padding + KV cache) và xuất JSONL chuẩn dự án."""
    import torch

    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True

    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    records = load_jsonl(split_jsonl)
    if max_samples is not None:
        records = records[:max_samples]

    do_sample = bool(decoding_cfg.get("do_sample", False))
    num_beams = int(decoding_cfg.get("num_beams", 1))
    max_new_tokens = int(decoding_cfg.get("max_new_tokens", 220))
    device = next(model.parameters()).device

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "num_beams": num_beams,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(decoding_cfg.get("temperature", 0.7))
        gen_kwargs["top_p"] = float(decoding_cfg.get("top_p", 0.9))

    predictions: List[Dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch_recs = records[start : start + batch_size]
            prompts = [format_prompt(r["text"], tokenizer) for r in batch_recs]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=320,
                add_special_tokens=False,
            ).to(device)

            prompt_width = enc["input_ids"].size(1)
            out_ids = model.generate(**enc, **gen_kwargs)
            new_tokens = out_ids[:, prompt_width:]

            decoded_texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for rec, raw_text in zip(batch_recs, decoded_texts):
                raw_output = raw_text.strip()
                triples, parse_ok = parse_serialized_triples(raw_output, fmt=serialization_fmt)
                predictions.append(
                    {
                        "id": rec["id"],
                        "model": run_name,
                        "raw_output": raw_output,
                        "pred_triples": [list(t) for t in triples],
                        "parse_ok": parse_ok,
                    }
                )

            done = len(predictions)
            if done % (batch_size * 10) == 0 or done == len(records):
                print(f"[llm-predict] {Path(split_jsonl).stem}: {done}/{len(records)} mẫu ...", flush=True)

    tokenizer.padding_side = prev_padding_side
    model.config.use_cache = prev_use_cache

    out_path = save_jsonl(predictions, out_pred_path)
    print(f"[llm-predict] Đã xuất {len(predictions)} dự đoán ra {out_path}")
    return out_path


def run_sft_training(
    config_path: Path | str = Path("configs/llm.yaml"),
    variant: str = "sft_base",
    epochs_override: Optional[int] = None,
    max_samples: Optional[int] = None,
    skip_predict: bool = False,
) -> Dict[str, Any]:
    """Chạy huấn luyện SFT cho Pretrained LLM."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if variant not in cfg:
        raise ValueError(f"Không tìm thấy profile {variant!r} trong {config_path}")

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    _enable_fast_cuda_math()

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    sft_cfg = cfg[variant]

    run_name = f"llm_{variant}"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    serialization_fmt = str(data_cfg.get("serialization", "tagged"))
    max_seq_length = int(data_cfg.get("max_seq_length", 384))

    pretrained_name = str(model_cfg["pretrained_name"])
    load_in_4bit = bool(model_cfg.get("load_in_4bit", False))
    prefer_bf16 = bool(sft_cfg.get("bf16", True))

    ckpt_dir = Path("outputs/checkpoints") / run_name
    best_adapter_dir = ckpt_dir / "best_adapter"
    log_dir = Path("outputs/logs") / run_name
    pred_dir = Path("outputs/predictions")
    fig_dir = Path("results/figures")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tải pretrained LLM (< 3B) & tokenizer
    model, tokenizer, compute_dtype = load_base_model_and_tokenizer(
        pretrained_name=pretrained_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=prefer_bf16,
    )
    model.config.use_cache = False

    # 2. Gắn LoRA / QLoRA (hoặc giữ Full FT)
    peft_method = str(sft_cfg.get("peft_method", "lora")).lower()
    if peft_method == "lora":
        if load_in_4bit:
            model = prepare_model_for_kbit_training(model)
        lora_cfg = LoraConfig(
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
        model = get_peft_model(model, lora_cfg)

    param_info = count_parameters(model)
    hw_info = get_hardware_info()
    device = next(model.parameters()).device

    use_grad_ckpt = _should_enable_grad_checkpointing(sft_cfg.get("gradient_checkpointing", "auto"), device)
    if use_grad_ckpt:
        _enable_grad_checkpointing(model)

    print(
        f"[llm-sft] {run_name} ({pretrained_name}) trên {device} ({compute_dtype}) | "
        f"total={param_info['total_params']:,} | trainable={param_info['trainable_params']:,} "
        f"({param_info['trainable_percent']:.2f}%) | grad_ckpt={'ON' if use_grad_ckpt else 'OFF'}"
    )

    # 3. Chuẩn bị tập train/val với completion-only loss masking (-100)
    train_recs = load_jsonl(processed_dir / "train.jsonl")
    val_recs = load_jsonl(processed_dir / "val.jsonl")
    if max_samples is not None:
        train_recs = train_recs[:max_samples]
        val_recs = val_recs[:max_samples]

    completion_only = bool(sft_cfg.get("completion_only_loss", True))
    train_ds = CompletionOnlySFTDataset(train_recs, tokenizer, max_seq_length, completion_only)
    val_ds = CompletionOnlySFTDataset(val_recs, tokenizer, max_seq_length, completion_only)

    batch_size = int(sft_cfg.get("batch_size", 16))
    grad_accum = int(sft_cfg.get("grad_accum_steps", 2))
    collate_fn = build_sft_collate_fn(int(tokenizer.pad_token_id))
    dl_kwargs = {"pin_memory": device.type == "cuda", "num_workers": 2 if device.type == "cuda" else 0}
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, **dl_kwargs)

    # 4. Optimizer, Cosine Scheduler & AMP Scaler (chỉ dùng GradScaler nếu fp16)
    epochs = int(epochs_override if epochs_override is not None else sft_cfg.get("epochs", 3))
    lr = float(sft_cfg.get("learning_rate", 2e-4))
    warmup_ratio = float(sft_cfg.get("warmup_ratio", 0.05))
    grad_clip = float(sft_cfg.get("grad_clip", 1.0))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=float(sft_cfg.get("weight_decay", 0.01)),
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_opt_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = int(total_opt_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    use_amp = device.type == "cuda"
    use_scaler = use_amp and compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    # 5. Vòng lặp SFT & lưu best adapter theo validation loss
    train_losses: List[float] = []
    val_losses: List[float] = []
    best_val_loss = float("inf")
    best_epoch = -1

    with RunTimer() as timer:
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss_sum = 0.0
            running_tokens = 0

            for step_idx, batch in enumerate(train_loader, 1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = out.loss / grad_accum

                if use_scaler and scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                n_tok = int((labels[:, 1:] != -100).sum().item())
                running_loss_sum += float(out.loss.item()) * max(n_tok, 1)
                running_tokens += max(n_tok, 1)

                if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                    if use_scaler and scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                log_every = max(1, len(train_loader) // 10)
                if step_idx % log_every == 0:
                    cur_avg = running_loss_sum / max(running_tokens, 1)
                    print(
                        f"  [Ep {epoch}/{epochs} | batch {step_idx}/{len(train_loader)}] "
                        f"loss={cur_avg:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}",
                        flush=True,
                    )

            tr_loss = running_loss_sum / max(running_tokens, 1)
            va_loss = _evaluate_sft_val_loss(model, val_loader, device, compute_dtype)
            train_losses.append(round(tr_loss, 5))
            val_losses.append(round(va_loss, 5))

            is_best = va_loss < best_val_loss
            if is_best:
                best_val_loss = va_loss
                best_epoch = epoch
                best_adapter_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_adapter_dir)
                tokenizer.save_pretrained(best_adapter_dir)

            mark = " *BEST*" if is_best else ""
            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] train_loss={tr_loss:.4f} | "
                f"val_loss={va_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}{mark}",
                flush=True,
            )

    # 6. Lưu đầy đủ log báo cáo & vẽ biểu đồ Loss
    train_log: Dict[str, Any] = {
        "run_name": run_name,
        "variant": variant,
        "seed": seed,
        "pretrained_name": pretrained_name,
        "load_in_4bit": load_in_4bit,
        "compute_dtype": str(compute_dtype),
        "prompt_template": {"system": SYSTEM_PROMPT, "user": USER_PROMPT_TEMPLATE},
        "max_seq_length": max_seq_length,
        "completion_only_loss": completion_only,
        "peft_config": {
            "method": peft_method,
            "lora_r": sft_cfg.get("lora_r", 16),
            "lora_alpha": sft_cfg.get("lora_alpha", 32),
            "lora_dropout": sft_cfg.get("lora_dropout", 0.05),
            "target_modules": sft_cfg.get("target_modules", []),
        },
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "learning_rate": lr,
            "warmup_ratio": warmup_ratio,
        },
        "decoding_config": sft_cfg.get("decoding", {"do_sample": False, "num_beams": 1, "max_new_tokens": 220}),
        "hardware": hw_info,
        "parameters": param_info,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "runtime": timer.summary(),
        "best_adapter_dir": str(best_adapter_dir),
    }
    save_json(train_log, log_dir / "train_log.json")
    plot_loss_curves(
        {"Train Loss": train_losses, "Validation Loss": val_losses},
        save_path=fig_dir / f"{run_name}_loss.png",
        title=f"{run_name} ({pretrained_name}) — SFT Loss",
    )

    # 7. Nạp lại best adapter và chạy suy luận trên val & test
    if not skip_predict and best_adapter_dir.exists():
        if peft_method == "lora":
            # Tải lại trọng số adapter tốt nhất vào chính model hiện tại
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file as load_safetensors

            sf_path = best_adapter_dir / "adapter_model.safetensors"
            bin_path = best_adapter_dir / "adapter_model.bin"
            if sf_path.exists():
                set_peft_model_state_dict(model, load_safetensors(str(sf_path)))
            elif bin_path.exists():
                set_peft_model_state_dict(model, torch.load(bin_path, map_location=device))

        decoding_cfg = sft_cfg.get("decoding", {"do_sample": False, "num_beams": 1, "max_new_tokens": 220})
        infer_bs = int(sft_cfg.get("infer_batch_size", 16))
        for split_name in ["val", "test"]:
            predict_split_llm(
                model=model,
                tokenizer=tokenizer,
                split_jsonl=processed_dir / f"{split_name}.jsonl",
                out_pred_path=pred_dir / f"{run_name}_{split_name}.jsonl",
                run_name=run_name,
                decoding_cfg=decoding_cfg,
                batch_size=infer_bs,
                serialization_fmt=serialization_fmt,
                max_samples=max_samples,
            )

    return train_log
