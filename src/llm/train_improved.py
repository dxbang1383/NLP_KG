from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.data import load_jsonl, parse_serialized_triples
from src.evaluate import safe_div, to_triple_set
from src.llm.train_sft import (
    format_prompt,
    generate_predictions,
    load_base_model,
    load_config,
    load_model_for_inference,
    load_tokenizer,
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
# 1. Các hàm thưởng kiểm chứng được (Verifiable Rewards) cho Text-to-Triples
# ---------------------------------------------------------------------------

def _completion_to_text(completion: Any) -> str:
    """Chuẩn hóa đầu ra completion từ TRL (có thể là str hoặc list[dict] kiểu conversational)."""
    if isinstance(completion, str):
        return completion.strip()
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"]).strip()
    return str(completion or "").strip()


def compute_triple_f1_reward(
    completion: str,
    gold_triples: Sequence[Sequence[str]],
    serialization_fmt: str = "tagged",
) -> float:
    """Tính Full-Triple F1 ở mức tập hợp (loại trùng, bất biến thứ tự) cho 1 đầu ra sinh ra."""
    pred_triples, _ = parse_serialized_triples(completion, fmt=serialization_fmt)
    gold_set = to_triple_set(gold_triples)
    pred_set = to_triple_set(pred_triples)

    if not gold_set and not pred_set:
        return 1.0
    if not pred_set:
        return 0.0

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return float(safe_div(2.0 * precision * recall, precision + recall))


def compute_format_reward(
    completion: str,
    serialization_fmt: str = "tagged",
) -> float:
    """Đánh giá mức độ tuân thủ định dạng bộ ba:
    - 1.0: parse trọn vẹn 100% không thừa chữ rác (`parse_ok == True`).
    - 0.2: parse được ít nhất 1 bộ ba hợp lệ nhưng vẫn còn nhiễu/thiếu thẻ.
    - 0.0: không trích xuất được bộ ba nào.
    """
    pred_triples, parse_ok = parse_serialized_triples(completion, fmt=serialization_fmt)
    if parse_ok:
        return 1.0
    if len(pred_triples) > 0:
        return 0.2
    return 0.0


def compute_exact_set_reward(
    completion: str,
    gold_triples: Sequence[Sequence[str]],
    serialization_fmt: str = "tagged",
) -> float:
    """Thưởng 1.0 nếu khớp tuyệt đối 100% tập bộ ba đáp án và đúng định dạng; ngược lại 0.0."""
    pred_triples, parse_ok = parse_serialized_triples(completion, fmt=serialization_fmt)
    if not parse_ok:
        return 0.0
    return 1.0 if to_triple_set(pred_triples) == to_triple_set(gold_triples) else 0.0


def compute_composite_reward(
    completion: str,
    gold_triples: Sequence[Sequence[str]],
    reward_weights: Optional[Mapping[str, float]] = None,
    serialization_fmt: str = "tagged",
) -> float:
    """Tính tổng reward có trọng số theo `configs/llm.yaml` (`triple_f1`, `format_valid`, `exact_set`)."""
    weights = dict(reward_weights or {"triple_f1": 0.7, "format_valid": 0.2, "exact_set": 0.1})
    r_f1 = compute_triple_f1_reward(completion, gold_triples, serialization_fmt=serialization_fmt)
    r_fmt = compute_format_reward(completion, serialization_fmt=serialization_fmt)
    r_exact = compute_exact_set_reward(completion, gold_triples, serialization_fmt=serialization_fmt)

    total = (
        float(weights.get("triple_f1", 0.7)) * r_f1
        + float(weights.get("format_valid", 0.2)) * r_fmt
        + float(weights.get("exact_set", 0.1)) * r_exact
    )
    return round(float(total), 6)


def make_grpo_reward_fn(
    reward_weights: Mapping[str, float],
    serialization_fmt: str = "tagged",
) -> Callable[..., List[float]]:
    """Tạo hàm reward tương thích chữ ký của `trl.GRPOTrainer` (nhận `completions` và cột `gold_triples`)."""

    def reward_fn(
        completions: Sequence[Any],
        gold_triples: Sequence[Sequence[Sequence[str]]],
        **_: Any,
    ) -> List[float]:
        scores: List[float] = []
        for comp, gold in zip(completions, gold_triples):
            text = _completion_to_text(comp)
            scores.append(
                compute_composite_reward(
                    completion=text,
                    gold_triples=gold,
                    reward_weights=reward_weights,
                    serialization_fmt=serialization_fmt,
                )
            )
        return scores

    reward_fn.__name__ = "text_to_triples_composite_reward"
    return reward_fn


# ---------------------------------------------------------------------------
# 2. Nạp checkpoint SFT làm điểm khởi đầu cho Post-SFT (GRPO / DPO)
# ---------------------------------------------------------------------------

def _load_trainable_sft_model(
    sft_checkpoint: Path | str,
    pretrained_name: str,
    load_in_4bit: bool = True,
    prefer_bf16: bool = True,
) -> Tuple[Any, Any]:
    """Nạp checkpoint SFT ở chế độ có thể tiếp tục huấn luyện (trainable LoRA hoặc full)."""
    import torch

    ckpt_path = Path(sft_checkpoint)
    is_adapter = (ckpt_path / "adapter_config.json").exists()
    tokenizer_src = str(ckpt_path) if (ckpt_path / "tokenizer_config.json").exists() else pretrained_name
    tokenizer = load_tokenizer(tokenizer_src)
    tokenizer.padding_side = "left"  # GRPO sinh nhiều completions theo batch nên cần left-padding

    if is_adapter:
        from peft import PeftModel, prepare_model_for_kbit_training

        base_model = load_base_model(
            pretrained_name=pretrained_name,
            load_in_4bit=load_in_4bit,
            prefer_bf16=prefer_bf16,
        )
        if load_in_4bit and torch.cuda.is_available():
            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
        model = PeftModel.from_pretrained(base_model, str(ckpt_path), is_trainable=True)
    else:
        model = load_base_model(
            pretrained_name=str(ckpt_path),
            load_in_4bit=load_in_4bit,
            prefer_bf16=prefer_bf16,
        )

    model.config.use_cache = False
    return model, tokenizer


def _filter_kwargs(cls_or_fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Lọc kwargs theo chữ ký thực tế của class/function để tương thích nhiều phiên bản `trl`."""
    params = set(inspect.signature(cls_or_fn).parameters.keys())
    return {k: v for k, v in kwargs.items() if k in params}


# ---------------------------------------------------------------------------
# 3. Huấn luyện GRPO (mặc định) và DPO (tùy chọn)
# ---------------------------------------------------------------------------

def _train_grpo(
    model: Any,
    tokenizer: Any,
    train_records: Sequence[Mapping[str, Any]],
    imp_cfg: Mapping[str, Any],
    serialization_fmt: str,
    max_seq_length: int,
    out_root: Path,
    seed: int,
) -> Tuple[Any, List[Dict[str, Any]], Dict[str, Any]]:
    """Chạy GRPOTrainer với hàm thưởng tổng hợp (Triple-F1 + Format + Exact-Set)."""
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    reward_weights = dict(imp_cfg.get("reward_weights", {"triple_f1": 0.7, "format_valid": 0.2, "exact_set": 0.1}))
    reward_fn = make_grpo_reward_fn(reward_weights=reward_weights, serialization_fmt=serialization_fmt)

    grpo_rows = [
        {
            "prompt": format_prompt(rec["text"], tokenizer=tokenizer, serialization_fmt=serialization_fmt),
            "gold_triples": rec["triples"],
        }
        for rec in train_records
    ]
    grpo_dataset = Dataset.from_list(grpo_rows)

    prefer_bf16 = bool(imp_cfg.get("bf16", True))
    use_bf16 = bool(prefer_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool((not use_bf16) and torch.cuda.is_available())
    max_new_tokens = int(imp_cfg.get("decoding", {}).get("max_new_tokens", 256))

    raw_grpo_args: Dict[str, Any] = {
        "output_dir": str(out_root / "checkpoints"),
        "num_train_epochs": float(imp_cfg.get("epochs", 1)),
        "per_device_train_batch_size": int(imp_cfg.get("batch_size", 2)),
        "gradient_accumulation_steps": int(imp_cfg.get("grad_accum_steps", 8)),
        "learning_rate": float(imp_cfg.get("learning_rate", 5.0e-5)),
        "num_generations": int(imp_cfg.get("num_generations", 4)),
        "beta": float(imp_cfg.get("beta", 0.04)),
        "max_prompt_length": max_seq_length,
        "max_completion_length": max_new_tokens,
        "logging_steps": int(imp_cfg.get("logging_steps", 10)),
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "seed": seed,
        "report_to": "none",
        "remove_unused_columns": False,
    }
    grpo_config = GRPOConfig(**_filter_kwargs(GRPOConfig.__init__, raw_grpo_args))

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": grpo_config,
        "train_dataset": grpo_dataset,
        "reward_funcs": [reward_fn],
    }
    trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    train_result = trainer.train()
    return trainer, list(trainer.state.log_history), dict(train_result.metrics)


def _build_dpo_pairs(
    model: Any,
    tokenizer: Any,
    train_records: Sequence[Mapping[str, Any]],
    reward_weights: Mapping[str, float],
    serialization_fmt: str,
    max_seq_length: int,
    max_new_tokens: int = 256,
    num_candidates: int = 2,
) -> List[Dict[str, str]]:
    """Tạo cặp sở thích `(prompt, chosen, rejected)` bằng cách chấm điểm candidate từ mô hình SFT."""
    import torch
    from tqdm import tqdm

    model.config.use_cache = True
    model.eval()
    device = next(model.parameters()).device
    pairs: List[Dict[str, str]] = []

    with torch.no_grad():
        for rec in tqdm(train_records, desc="[dpo:generate-pairs]"):
            prompt = format_prompt(rec["text"], tokenizer=tokenizer, serialization_fmt=serialization_fmt)
            gold_text = str(rec.get("target_text", "")).strip()
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_seq_length,
            ).to(device)

            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_return_sequences=max(num_candidates, 2),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_len = inputs["input_ids"].shape[1]
            cands = tokenizer.batch_decode(output_ids[:, prompt_len:], skip_special_tokens=True)
            scored = sorted(
                [
                    (
                        compute_composite_reward(
                            c.strip(),
                            rec["triples"],
                            reward_weights=reward_weights,
                            serialization_fmt=serialization_fmt,
                        ),
                        c.strip(),
                    )
                    for c in cands
                ],
                key=lambda x: x[0],
            )
            worst_score, worst_text = scored[0]
            best_score, best_text = scored[-1]

            # Nếu mẫu tệ nhất vẫn thua gold_text -> ghép (gold_text, worst_text)
            if worst_text and worst_score < 1.0 and worst_text != gold_text:
                chosen = best_text if best_score >= 1.0 else gold_text
                pairs.append({"prompt": prompt, "chosen": chosen, "rejected": worst_text})

    model.config.use_cache = False
    model.train()
    return pairs


def _train_dpo(
    model: Any,
    tokenizer: Any,
    train_records: Sequence[Mapping[str, Any]],
    imp_cfg: Mapping[str, Any],
    serialization_fmt: str,
    max_seq_length: int,
    out_root: Path,
    seed: int,
) -> Tuple[Any, List[Dict[str, Any]], Dict[str, Any]]:
    """Chạy DPOTrainer dựa trên các cặp sở thích (chosen = gold/high-reward, rejected = low-reward)."""
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    reward_weights = dict(imp_cfg.get("reward_weights", {"triple_f1": 0.7, "format_valid": 0.2, "exact_set": 0.1}))
    max_new_tokens = int(imp_cfg.get("decoding", {}).get("max_new_tokens", 256))
    pairs = _build_dpo_pairs(
        model=model,
        tokenizer=tokenizer,
        train_records=train_records,
        reward_weights=reward_weights,
        serialization_fmt=serialization_fmt,
        max_seq_length=max_seq_length,
        max_new_tokens=max_new_tokens,
        num_candidates=int(imp_cfg.get("num_generations", 2)),
    )
    if not pairs:
        raise RuntimeError("Không tạo được cặp DPO nào (tất cả candidate đều khớp tuyệt đối đáp án).")

    dpo_dataset = Dataset.from_list(pairs)
    prefer_bf16 = bool(imp_cfg.get("bf16", True))
    use_bf16 = bool(prefer_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool((not use_bf16) and torch.cuda.is_available())

    raw_dpo_args: Dict[str, Any] = {
        "output_dir": str(out_root / "checkpoints"),
        "num_train_epochs": float(imp_cfg.get("epochs", 1)),
        "per_device_train_batch_size": int(imp_cfg.get("batch_size", 2)),
        "gradient_accumulation_steps": int(imp_cfg.get("grad_accum_steps", 8)),
        "learning_rate": float(imp_cfg.get("learning_rate", 5.0e-5)),
        "beta": float(imp_cfg.get("beta", 0.04)),
        "max_length": max_seq_length + max_new_tokens,
        "max_prompt_length": max_seq_length,
        "logging_steps": int(imp_cfg.get("logging_steps", 10)),
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "seed": seed,
        "report_to": "none",
    }
    dpo_config = DPOConfig(**_filter_kwargs(DPOConfig.__init__, raw_dpo_args))

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "ref_model": None,
        "args": dpo_config,
        "train_dataset": dpo_dataset,
    }
    trainer_params = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    train_result = trainer.train()
    return trainer, list(trainer.state.log_history), dict(train_result.metrics)


# ---------------------------------------------------------------------------
# 4. Pipeline huấn luyện cải tiến & suy luận
# ---------------------------------------------------------------------------

def train_improved(
    config_path: Path | str = Path("configs/llm.yaml"),
    sft_checkpoint: Path | str = Path("outputs/llm_sft_base/best_model"),
    output_dir: Optional[Path | str] = None,
    run_name: str = "llm_improved",
    max_train_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Chạy huấn luyện cải tiến sau SFT (GRPO hoặc DPO theo `configs/llm.yaml`)."""
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    imp_cfg = cfg.get("improved", {})

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    serialization_fmt = str(data_cfg.get("serialization", "tagged"))
    max_seq_length = int(data_cfg.get("max_seq_length", 512))

    pretrained_name = str(model_cfg.get("pretrained_name", "Qwen/Qwen2.5-1.5B-Instruct"))
    load_in_4bit = bool(model_cfg.get("load_in_4bit", True))
    prefer_bf16 = bool(imp_cfg.get("bf16", True))
    method = str(imp_cfg.get("method", "grpo")).lower()

    out_root = Path(output_dir) if output_dir else Path("outputs") / run_name
    out_root.mkdir(parents=True, exist_ok=True)
    best_model_dir = out_root / "best_model"

    train_records = load_jsonl(processed_dir / "train.jsonl")
    if max_train_samples is not None:
        train_records = train_records[:max_train_samples]

    print(
        f"[improved:{method}] Init from {sft_checkpoint} | "
        f"base={pretrained_name} | train={len(train_records)}"
    )

    model, tokenizer = _load_trainable_sft_model(
        sft_checkpoint=sft_checkpoint,
        pretrained_name=pretrained_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=prefer_bf16,
    )
    param_info = count_parameters(model)
    hw_info = get_hardware_info()

    with RunTimer() as timer:
        if method == "grpo":
            trainer, log_history, train_metrics = _train_grpo(
                model=model,
                tokenizer=tokenizer,
                train_records=train_records,
                imp_cfg=imp_cfg,
                serialization_fmt=serialization_fmt,
                max_seq_length=max_seq_length,
                out_root=out_root,
                seed=seed,
            )
        elif method == "dpo":
            trainer, log_history, train_metrics = _train_dpo(
                model=model,
                tokenizer=tokenizer,
                train_records=train_records,
                imp_cfg=imp_cfg,
                serialization_fmt=serialization_fmt,
                max_seq_length=max_seq_length,
                out_root=out_root,
                seed=seed,
            )
        else:
            raise ValueError(f"Phương pháp cải tiến không được hỗ trợ: {method!r} (chỉ hỗ trợ 'grpo' | 'dpo')")

    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    print(f"[improved:{method}] Saved improved model/adapter -> {best_model_dir}")

    # Trích xuất loss & reward từ log_history để vẽ biểu đồ báo cáo
    losses = [round(float(e["loss"]), 6) for e in log_history if "loss" in e]
    rewards = [
        round(float(e["reward"]), 6)
        for e in log_history
        if "reward" in e
    ]
    loss_fig = plot_loss_curves(
        curves={f"{method}_loss": losses},
        save_path=Path("results/figures") / f"{run_name}_loss.png",
        title=f"{run_name} ({method.upper()}) — Training Loss",
        xlabel="Logging Step",
        ylabel="Loss",
    )
    reward_fig = None
    if rewards:
        reward_fig = plot_loss_curves(
            curves={"composite_reward": rewards},
            save_path=Path("results/figures") / f"{run_name}_reward.png",
            title=f"{run_name} ({method.upper()}) — Composite Triple-F1 Reward",
            xlabel="Logging Step",
            ylabel="Reward",
        )

    summary = {
        "run_name": run_name,
        "method": method,
        "pretrained_name": pretrained_name,
        "sft_checkpoint": str(sft_checkpoint),
        "load_in_4bit": load_in_4bit,
        "seed": seed,
        "improved_config": dict(imp_cfg),
        "num_train_examples": len(train_records),
        "parameters": param_info,
        "hardware": hw_info,
        "runtime": timer.summary(),
        "train_metrics": train_metrics,
        "best_model_dir": str(best_model_dir),
        "loss_figure": str(loss_fig) if loss_fig else None,
        "reward_figure": str(reward_fig) if reward_fig else None,
    }
    save_json(summary, out_root / "train_summary.json")
    save_json(log_history, out_root / "trainer_log_history.json")
    return summary


def predict_improved(
    config_path: Path | str = Path("configs/llm.yaml"),
    checkpoint_dir: Optional[Path | str] = None,
    run_name: str = "llm_improved",
    splits: Sequence[str] = ("val", "test"),
    eval_batch_size: int = 4,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Path]:
    """Chạy suy luận cho mô hình Bài 2 cải tiến (mặc định Beam Search `num_beams=4`)."""
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    imp_cfg = cfg.get("improved", {})

    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    serialization_fmt = str(data_cfg.get("serialization", "tagged"))
    max_seq_length = int(data_cfg.get("max_seq_length", 512))

    pretrained_name = str(model_cfg.get("pretrained_name", "Qwen/Qwen2.5-1.5B-Instruct"))
    load_in_4bit = bool(model_cfg.get("load_in_4bit", True))
    prefer_bf16 = bool(imp_cfg.get("bf16", True))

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
            decoding_cfg=imp_cfg.get("decoding", {"do_sample": False, "num_beams": 4, "max_new_tokens": 256}),
            batch_size=eval_batch_size,
            max_input_length=max_seq_length,
        )
    return outputs


def run_improved_pipeline(
    config_path: Path | str = Path("configs/llm.yaml"),
    mode: str = "all",
    run_name: str = "llm_improved",
    sft_checkpoint: Path | str = Path("outputs/llm_sft_base/best_model"),
    output_dir: Optional[Path | str] = None,
    checkpoint_dir: Optional[Path | str] = None,
    splits: Sequence[str] = ("val", "test"),
    eval_batch_size: int = 4,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Hàm điều phối gọn cho `scripts/run_train.py` hoặc CLI trực tiếp."""
    result: Dict[str, Any] = {}
    ckpt = checkpoint_dir
    if mode in ("train", "all"):
        summary = train_improved(
            config_path=config_path,
            sft_checkpoint=sft_checkpoint,
            output_dir=output_dir,
            run_name=run_name,
            max_train_samples=max_train_samples,
        )
        result["train_summary"] = summary
        ckpt = summary["best_model_dir"]
    if mode in ("predict", "all"):
        preds = predict_improved(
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
    parser = argparse.ArgumentParser(description="Bài 2 (Cải tiến): Tối ưu Post-SFT bằng GRPO/DPO.")
    parser.add_argument("--config", type=Path, default=Path("configs/llm.yaml"), help="File YAML cấu hình.")
    parser.add_argument("--mode", choices=["train", "predict", "all"], default="all", help="Chế độ chạy.")
    parser.add_argument("--run-name", type=str, default="llm_improved", help="Tên thực nghiệm.")
    parser.add_argument(
        "--sft-checkpoint",
        type=Path,
        default=Path("outputs/llm_sft_base/best_model"),
        help="Checkpoint/adapter SFT dùng làm điểm khởi đầu.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu checkpoint/log cải tiến.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint cải tiến khi chạy predict.")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], help="Các tập cần sinh dự đoán.")
    parser.add_argument("--eval-batch-size", type=int, default=4, help="Batch size khi suy luận beam search.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Giới hạn mẫu train (smoke test).")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Giới hạn mẫu val/test (smoke test).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_improved_pipeline(
        config_path=args.config,
        mode=args.mode,
        run_name=args.run_name,
        sft_checkpoint=args.sft_checkpoint,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint,
        splits=args.splits,
        eval_batch_size=args.eval_batch_size,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )


if __name__ == "__main__":
    main()
