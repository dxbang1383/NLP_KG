"""Bài 2 (Cải tiến — Mục 4.3): Hậu huấn luyện LLM bằng Reward-Guided DPO.

Ý tưởng cải tiến so với SFT Baseline:
1. SFT chỉ tối ưu Cross-Entropy từng token nên LLM vẫn có thể bỏ sót bộ ba hoặc sinh dư (hallucination).
2. Ta dùng chính adapter SFT sinh nhiều ứng viên (`num_generations=4`) trên tập mẫu khó (`>=2` bộ ba),
   rồi chấm từng ứng viên bằng hàm thưởng trực tiếp theo mục tiêu bài toán:
       R(y, y*) = 0.7 * TripleF1(y, y*) + 0.2 * FormatValid(y) + 0.1 * ExactSet(y, y*)
3. Ghép cặp sở thích `(chosen = đáp án đúng, rejected = ứng viên lỗi của SFT có biên thưởng >= min_margin)`
   và tối ưu trực tiếp bằng hàm mất mát DPO (Rafailov et al., NeurIPS 2023).
4. Tối ưu VRAM: nạp 2 adapter `"policy"` (trainable) và `"ref"` (đóng băng từ SFT) trên CÙNG 1 base model
   nên gần như không tốn thêm VRAM GPU (chỉ thêm ~36 MB cho adapter tham chiếu).
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.data import load_jsonl, parse_serialized_triples, save_jsonl
from src.evaluate import safe_div, to_triple_set
from src.llm.train_sft import (
    build_completion_only_example,
    format_prompt,
    load_base_model_and_tokenizer,
    predict_split_llm,
)
from src.utils import (
    RunTimer,
    count_parameters,
    get_hardware_info,
    plot_loss_curves,
    save_json,
    set_seed,
)


def compute_triple_reward(
    raw_output: str,
    gold_triples: Sequence[Sequence[str]],
    reward_weights: Optional[Dict[str, float]] = None,
    serialization_fmt: str = "tagged",
) -> Tuple[float, Dict[str, float]]:
    """Chấm điểm thưởng tổng hợp trong [0.0, 1.0] cho 1 câu trả lời ứng viên do LLM sinh ra.

    Gồm 3 thành phần khớp trực tiếp thước đo chấm bài:
    - `triple_f1`: Full-Triple F1 (loại trùng, bất biến thứ tự).
    - `format_valid`: 1.0 nếu parse sạch 100% đúng định dạng, 0.0 nếu lỗi cú pháp.
    - `exact_set`: 1.0 nếu khớp trọn vẹn tập bộ ba đáp án, 0.0 nếu thiếu hoặc thừa.
    """
    weights = reward_weights or {"triple_f1": 0.7, "format_valid": 0.2, "exact_set": 0.1}
    pred_list, parse_ok = parse_serialized_triples(raw_output, fmt=serialization_fmt)
    gold_set = to_triple_set(gold_triples)
    pred_set = to_triple_set(pred_list)

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    f1 = safe_div(2.0 * p * r, p + r)

    fmt_score = 1.0 if parse_ok else 0.0
    exact_score = 1.0 if (gold_set == pred_set and parse_ok) else 0.0

    total = (
        float(weights.get("triple_f1", 0.7)) * f1
        + float(weights.get("format_valid", 0.2)) * fmt_score
        + float(weights.get("exact_set", 0.1)) * exact_score
    )
    return round(total, 6), {
        "triple_f1": round(f1, 6),
        "format_valid": fmt_score,
        "exact_set": exact_score,
    }


def generate_preference_pairs(
    model: Any,
    tokenizer: Any,
    train_records: Sequence[Dict[str, Any]],
    cache_path: Path,
    num_source: int = 2500,
    num_generations: int = 4,
    temperature: float = 0.7,
    top_p: float = 0.9,
    min_reward_margin: float = 0.15,
    reward_weights: Optional[Dict[str, float]] = None,
    serialization_fmt: str = "tagged",
    max_new_tokens: int = 220,
    batch_size: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Tự sinh ứng viên từ SFT và lọc các cặp `(prompt, chosen, rejected)` giàu tín hiệu sửa lỗi."""
    import torch

    if cache_path.exists():
        cached = load_jsonl(cache_path)
        if cached:
            print(f"[dpo-pairs] Nạp {len(cached)} cặp preference đã tạo sẵn từ {cache_path}")
            return cached

    rng = random.Random(seed)
    # Ưu tiên lấy mẫu nhiều bộ ba (>=2) nơi SFT hay bỏ sót hoặc hallucination, cộng thêm 20% mẫu 1 bộ ba
    multi = [r for r in train_records if int(r.get("num_triples", 1)) >= 2]
    single = [r for r in train_records if int(r.get("num_triples", 1)) == 1]
    rng.shuffle(multi)
    rng.shuffle(single)

    n_multi = min(len(multi), int(num_source * 0.8))
    n_single = min(len(single), max(0, num_source - n_multi))
    selected = multi[:n_multi] + single[:n_single]
    rng.shuffle(selected)

    model.eval()
    prev_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    pairs: List[Dict[str, Any]] = []
    print(
        f"[dpo-pairs] Sinh {num_generations} ứng viên/câu trên {len(selected)} mẫu train "
        f"(temp={temperature}, top_p={top_p}) ...",
        flush=True,
    )

    with torch.no_grad():
        for start in range(0, len(selected), batch_size):
            batch_recs = selected[start : start + batch_size]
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

            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_generations,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen_texts = tokenizer.batch_decode(out_ids[:, prompt_width:], skip_special_tokens=True)

            for i, rec in enumerate(batch_recs):
                cands = [t.strip() for t in gen_texts[i * num_generations : (i + 1) * num_generations]]
                scored = [
                    (c, *compute_triple_reward(c, rec["triples"], reward_weights, serialization_fmt))
                    for c in cands
                    if c
                ]
                if not scored:
                    continue

                # Chọn ứng viên tệ nhất làm `rejected` (thường chứa lỗi hallucination/thiếu bộ ba thật của SFT)
                worst_text, worst_reward, _ = min(scored, key=lambda x: x[1])
                chosen_text = rec["target_text"].strip()
                margin = 1.0 - worst_reward

                if worst_text != chosen_text and margin >= min_reward_margin:
                    pairs.append(
                        {
                            "id": rec["id"],
                            "text": rec["text"],
                            "chosen": chosen_text,
                            "rejected": worst_text,
                            "rejected_reward": worst_reward,
                            "margin": round(margin, 4),
                        }
                    )

            done = min(start + batch_size, len(selected))
            if done % (batch_size * 20) == 0 or done == len(selected):
                print(
                    f"  [dpo-pairs] Đã duyệt {done}/{len(selected)} mẫu -> thu được {len(pairs)} cặp học chất lượng",
                    flush=True,
                )

    tokenizer.padding_side = prev_padding_side
    model.config.use_cache = prev_use_cache

    save_jsonl(pairs, cache_path)
    print(f"[dpo-pairs] Đã lưu {len(pairs)} cặp preference tại {cache_path}")
    return pairs


def _compute_completion_logps(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    compute_dtype: Any,
) -> Any:
    """Tính tổng log-xác suất `log P(y | x)` CHỈ trên các token trả lời (`labels != -100`)."""
    import torch
    import torch.nn.functional as F

    use_amp = input_ids.device.type == "cuda"
    with torch.amp.autocast(device_type=input_ids.device.type, dtype=compute_dtype, enabled=use_amp):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    # Dịch 1 bước chuẩn Causal LM: logits[:-1] dự đoán labels[1:]
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (per_token_logp * valid_mask.float()).sum(dim=-1)


def _collate_dpo_batch(batch: Sequence[Dict[str, Any]], tokenizer: Any, max_seq_length: int) -> Dict[str, Any]:
    """Đệm batch DPO gồm cả nhánh `chosen` và nhánh `rejected` (cùng mask `-100` phần prompt)."""
    import torch

    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)

    def _pack(key: str) -> Tuple[Any, Any, Any]:
        encoded = []
        for rec in batch:
            p_ids = tokenizer.encode(format_prompt(rec["text"], tokenizer), add_special_tokens=False)
            t_ids = tokenizer.encode(rec[key], add_special_tokens=False)
            encoded.append(build_completion_only_example(p_ids, t_ids, eos_id, max_seq_length, True))

        max_len = max(len(x["input_ids"]) for x in encoded)
        ids, mask, lbls = [], [], []
        for x in encoded:
            pad_n = max_len - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * pad_n)
            mask.append(x["attention_mask"] + [0] * pad_n)
            lbls.append(x["labels"] + [-100] * pad_n)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
            torch.tensor(lbls, dtype=torch.long),
        )

    c_ids, c_mask, c_lbl = _pack("chosen")
    r_ids, r_mask, r_lbl = _pack("rejected")
    return {
        "chosen_ids": c_ids,
        "chosen_mask": c_mask,
        "chosen_labels": c_lbl,
        "rejected_ids": r_ids,
        "rejected_mask": r_mask,
        "rejected_labels": r_lbl,
    }


def run_improved_training(
    config_path: Path | str = Path("configs/llm.yaml"),
    variant: str = "improved",
    epochs_override: Optional[int] = None,
    max_samples: Optional[int] = None,
    skip_predict: bool = False,
) -> Dict[str, Any]:
    """Hàm điều phối trọn gói Bài 2 Cải tiến — Reward-Guided DPO (`--task llm --variant improved`)."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if variant not in cfg:
        raise ValueError(f"Không tìm thấy profile {variant!r} trong {config_path}")

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    imp_cfg = cfg[variant]

    run_name = f"llm_{variant}"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    serialization_fmt = str(data_cfg.get("serialization", "tagged"))
    max_seq_length = int(data_cfg.get("max_seq_length", 384))

    pretrained_name = str(model_cfg["pretrained_name"])
    load_in_4bit = bool(model_cfg.get("load_in_4bit", False))
    prefer_bf16 = bool(imp_cfg.get("bf16", True))

    sft_adapter_dir = Path(imp_cfg.get("sft_adapter_dir", "outputs/checkpoints/llm_sft_base/best_adapter"))
    if not sft_adapter_dir.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy SFT adapter tại {sft_adapter_dir}. Hãy chạy `--variant sft_base` trước!"
        )

    ckpt_dir = Path("outputs/checkpoints") / run_name
    best_adapter_dir = ckpt_dir / "best_adapter"
    log_dir = Path("outputs/logs") / run_name
    pred_dir = Path("outputs/predictions")
    fig_dir = Path("results/figures")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1. Nạp base model 1 lần duy nhất + 2 adapter ("policy" trainable và "ref" đóng băng từ SFT)
    base_model, tokenizer, compute_dtype = load_base_model_and_tokenizer(
        pretrained_name=pretrained_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=prefer_bf16,
    )
    model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(sft_adapter_dir), adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")

    param_info = count_parameters(model)
    hw_info = get_hardware_info()
    device = next(model.parameters()).device
    print(
        f"[llm-dpo] {run_name} ({pretrained_name}) từ SFT {sft_adapter_dir} | "
        f"trainable={param_info['trainable_params']:,} ({param_info['trainable_percent']:.2f}%)"
    )

    with RunTimer() as timer:
        # 2. Sinh tập cặp sở thích (chosen, rejected) có dẫn hướng bằng Triple-F1 + Format Reward
        train_recs = load_jsonl(processed_dir / "train.jsonl")
        num_source = int(imp_cfg.get("num_pref_source", 2500))
        if max_samples is not None:
            num_source = min(num_source, max_samples)

        pairs_cache = ckpt_dir / ("dpo_pairs_smoke.jsonl" if max_samples is not None else "dpo_pairs.jsonl")
        pairs = generate_preference_pairs(
            model=model,
            tokenizer=tokenizer,
            train_records=train_recs,
            cache_path=pairs_cache,
            num_source=num_source,
            num_generations=int(imp_cfg.get("num_generations", 4)),
            temperature=float(imp_cfg.get("sample_temperature", 0.7)),
            top_p=float(imp_cfg.get("sample_top_p", 0.9)),
            min_reward_margin=float(imp_cfg.get("min_reward_margin", 0.15)),
            reward_weights=imp_cfg.get("reward_weights"),
            serialization_fmt=serialization_fmt,
            max_new_tokens=int(imp_cfg.get("decoding", {}).get("max_new_tokens", 220)),
            batch_size=max(2, int(imp_cfg.get("infer_batch_size", 16)) // 2),
            seed=seed,
        )
        if not pairs:
            raise RuntimeError("Không tạo được cặp preference nào (hãy giảm min_reward_margin hoặc tăng num_pref_source).")

        # 3. Huấn luyện DPO trên adapter `"policy"` (đối chiếu với `"ref"` đóng băng)
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        epochs = int(epochs_override if epochs_override is not None else imp_cfg.get("epochs", 1))
        batch_size = int(imp_cfg.get("batch_size", 2))
        grad_accum = int(imp_cfg.get("grad_accum_steps", 8))
        lr = float(imp_cfg.get("learning_rate", 5e-5))
        beta = float(imp_cfg.get("beta", 0.1))
        grad_clip = float(imp_cfg.get("grad_clip", 1.0))

        loader = DataLoader(
            pairs,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda b: _collate_dpo_batch(b, tokenizer, max_seq_length),
        )
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
        total_steps = max(1, epochs * math.ceil(len(loader) / grad_accum))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            int(total_steps * float(imp_cfg.get("warmup_ratio", 0.1))),
            total_steps,
        )

        step_losses: List[float] = []
        step_margins: List[float] = []
        step_accs: List[float] = []

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_loss, ep_acc, ep_margin, n_batches = 0.0, 0.0, 0.0, 0

            for step_idx, batch in enumerate(loader, 1):
                c_ids = batch["chosen_ids"].to(device, non_blocking=True)
                c_mask = batch["chosen_mask"].to(device, non_blocking=True)
                c_lbl = batch["chosen_labels"].to(device, non_blocking=True)
                r_ids = batch["rejected_ids"].to(device, non_blocking=True)
                r_mask = batch["rejected_mask"].to(device, non_blocking=True)
                r_lbl = batch["rejected_labels"].to(device, non_blocking=True)

                # Tính log-prob tham chiếu từ adapter "ref" (đóng băng, không tính gradient)
                model.set_adapter("ref")
                with torch.no_grad():
                    ref_c = _compute_completion_logps(model, c_ids, c_mask, c_lbl, compute_dtype)
                    ref_r = _compute_completion_logps(model, r_ids, r_mask, r_lbl, compute_dtype)

                # Tính log-prob chính sách hiện tại từ adapter "policy"
                model.set_adapter("policy")
                pol_c = _compute_completion_logps(model, c_ids, c_mask, c_lbl, compute_dtype)
                pol_r = _compute_completion_logps(model, r_ids, r_mask, r_lbl, compute_dtype)

                # Hàm mất mát DPO chuẩn: -log sigmoid(beta * ((pol_c - ref_c) - (pol_r - ref_r)))
                chosen_rewards = beta * (pol_c - ref_c)
                rejected_rewards = beta * (pol_r - ref_r)
                margin = chosen_rewards - rejected_rewards
                loss = -F.logsigmoid(margin).mean()

                (loss / grad_accum).backward()

                ep_loss += float(loss.item())
                ep_margin += float(margin.mean().item())
                ep_acc += float((margin > 0).float().mean().item())
                n_batches += 1

                if step_idx % grad_accum == 0 or step_idx == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    step_losses.append(round(ep_loss / n_batches, 5))
                    step_margins.append(round(ep_margin / n_batches, 5))
                    step_accs.append(round(ep_acc / n_batches, 5))

            print(
                f"[DPO Epoch {epoch:02d}/{epochs:02d}] loss={ep_loss/max(n_batches,1):.4f} | "
                f"reward_acc={ep_acc/max(n_batches,1)*100:.1f}% | "
                f"reward_margin={ep_margin/max(n_batches,1):.4f}",
                flush=True,
            )

        # Lưu adapter "policy" sau DPO
        model.set_adapter("policy")
        best_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(best_adapter_dir, selected_adapters=["policy"])
        tokenizer.save_pretrained(best_adapter_dir)

    # 4. Lưu log đầy đủ & vẽ biểu đồ DPO Loss
    train_log: Dict[str, Any] = {
        "run_name": run_name,
        "variant": variant,
        "method": "reward_guided_dpo",
        "seed": seed,
        "pretrained_name": pretrained_name,
        "sft_adapter_dir": str(sft_adapter_dir),
        "num_preference_pairs": len(pairs),
        "dpo_config": {
            "beta": beta,
            "reward_weights": imp_cfg.get("reward_weights"),
            "min_reward_margin": imp_cfg.get("min_reward_margin", 0.15),
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum,
            "learning_rate": lr,
        },
        "decoding_config": imp_cfg.get("decoding", {"do_sample": False, "num_beams": 1, "max_new_tokens": 220}),
        "hardware": hw_info,
        "parameters": param_info,
        "step_losses": step_losses,
        "step_reward_margins": step_margins,
        "step_reward_accs": step_accs,
        "runtime": timer.summary(),
        "best_adapter_dir": str(best_adapter_dir),
    }
    save_json(train_log, log_dir / "train_log.json")
    plot_loss_curves(
        {"DPO Loss": step_losses},
        save_path=fig_dir / f"{run_name}_loss.png",
        title=f"{run_name} ({pretrained_name}) — Reward-Guided DPO Loss",
        xlabel="Optimizer Step",
    )

    # 5. Chạy dự đoán trên val & test bằng adapter "policy" sau DPO
    if not skip_predict:
        model.set_adapter("policy")
        decoding_cfg = imp_cfg.get("decoding", {"do_sample": False, "num_beams": 1, "max_new_tokens": 220})
        infer_bs = int(imp_cfg.get("infer_batch_size", 16))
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
