"""Bài 1 — Vòng lặp Huấn luyện (Teacher Forcing), Validation, Lưu Best Checkpoint và Dự đoán.

Đảm bảo đầy đủ các yêu cầu bắt buộc của Mục 4.1 đề bài:
- Tokenizer huấn luyện chỉ trên tập `train.jsonl`.
- Huấn luyện bằng Teacher Forcing + Cross-Entropy Loss (bỏ qua `<pad>`).
- Lưu checkpoint tốt nhất theo tập `validation` (`best.pt`).
- Tự động xuất log đầy đủ: train/val loss theo epoch, độ dài tối đa, decoding (greedy/beam),
  seed, số tham số, thời gian chạy, cấu hình phần cứng/VRAM và biểu đồ Loss.
- Xuất dự đoán chuẩn `outputs/predictions/<run_name>_{val,test}.jsonl` cho `scripts/run_eval.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import yaml

from src.data import TextToTriplesDataset, load_jsonl, parse_serialized_triples, save_jsonl
from src.transformer.model import TransformerConfig, TransformerSeq2Seq
from src.transformer.tokenizer import (
    ScratchBPETokenizer,
    build_or_load_tokenizer,
    get_special_token_ids,
)
from src.utils import (
    RunTimer,
    count_parameters,
    get_hardware_info,
    plot_loss_curves,
    save_json,
    set_seed,
)


def _pad_sequences(seqs: Sequence[Sequence[int]], pad_id: int) -> torch.Tensor:
    """Đệm các chuỗi ID về cùng độ dài lớn nhất trong batch bằng `pad_id`."""
    max_len = max(len(s) for s in seqs)
    padded = [list(s) + [pad_id] * (max_len - len(s)) for s in seqs]
    return torch.tensor(padded, dtype=torch.long)


def build_collate_fn(
    tokenizer: ScratchBPETokenizer,
    max_source_len: int,
    max_target_len: int,
):
    """Tạo hàm gom batch (`collate_fn`) cho PyTorch DataLoader.

    Với mỗi mẫu `(text, target_text)`:
    - `src_ids`: mã hóa `text` (tiếng Anh).
    - `tgt_full`: mã hóa `target_text` kèm `<bos>` ở đầu và `<eos>` ở cuối:
        * `tgt_in  = tgt_full[:-1]` = `[<bos>, y_1, y_2, ..., y_n]` (đầu vào Decoder — dịch phải 1 bước)
        * `tgt_out = tgt_full[1:]`  = `[y_1, y_2, ..., y_n, <eos>]` (nhãn tính Cross-Entropy Loss)
    """
    pad_id = tokenizer.pad_id

    def collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        src_list = [
            tokenizer.encode(rec["text"], add_bos=False, add_eos=True, max_len=max_source_len)
            for rec in batch
        ]
        tgt_full_list = [
            tokenizer.encode(rec["target_text"], add_bos=True, add_eos=True, max_len=max_target_len + 1)
            for rec in batch
        ]
        tgt_in_list = [seq[:-1] for seq in tgt_full_list]
        tgt_out_list = [seq[1:] for seq in tgt_full_list]

        return {
            "src_ids": _pad_sequences(src_list, pad_id),
            "tgt_in": _pad_sequences(tgt_in_list, pad_id),
            "tgt_out": _pad_sequences(tgt_out_list, pad_id),
        }

    return collate


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    variant: str = "base",
) -> torch.optim.lr_scheduler.LambdaLR:
    """Tạo bộ điều chỉnh Learning Rate:
    - `base`: Noam Warmup chuẩn hóa đỉnh = 1.0 tại `step == warmup_steps` (nên đỉnh LR = `learning_rate`).
    - `improved`: Linear Warmup + Cosine Decay mượt xuống tối thiểu 5% LR ban đầu.
    """
    warmup = max(1, int(warmup_steps))
    total = max(warmup + 1, int(total_steps))

    if variant == "base":
        def lr_lambda(step: int) -> float:
            s = max(1, step + 1)
            if s <= warmup:
                return s / warmup
            return math.sqrt(warmup / s)
    else:
        def lr_lambda(step: int) -> float:
            s = step + 1
            if s <= warmup:
                return s / warmup
            progress = min(1.0, (s - warmup) / max(1, total - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_one_epoch(
    model: TransformerSeq2Seq,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    criterion: nn.Module,
    pad_id: int,
    device: torch.device,
    grad_clip: float = 1.0,
    scaler: Optional[Any] = None,
) -> float:
    """Chạy 1 epoch huấn luyện với Teacher Forcing, Gradient Clipping và FP16 AMP (nếu có CUDA)."""
    model.train()
    use_amp = scaler is not None and device.type == "cuda"

    total_loss_sum = 0.0
    total_tokens = 0

    for batch in dataloader:
        src_ids = batch["src_ids"].to(device, non_blocking=True)
        tgt_in = batch["tgt_in"].to(device, non_blocking=True)
        tgt_out = batch["tgt_out"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(src_ids, tgt_in)  # (B, T, V)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        scheduler.step()

        # Tính tổng loss có trọng số theo đúng số token hợp lệ (khác <pad>)
        n_tok = int((tgt_out != pad_id).sum().item())
        total_loss_sum += float(loss.item()) * max(n_tok, 1)
        total_tokens += max(n_tok, 1)

    return total_loss_sum / max(total_tokens, 1)


@torch.no_grad()
def evaluate_val_loss(
    model: TransformerSeq2Seq,
    dataloader: DataLoader,
    criterion: nn.Module,
    pad_id: int,
    device: torch.device,
) -> float:
    """Tính Validation Cross-Entropy Loss trung bình theo từng token (bỏ qua `<pad>`)."""
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0

    for batch in dataloader:
        src_ids = batch["src_ids"].to(device, non_blocking=True)
        tgt_in = batch["tgt_in"].to(device, non_blocking=True)
        tgt_out = batch["tgt_out"].to(device, non_blocking=True)

        logits = model(src_ids, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        n_tok = int((tgt_out != pad_id).sum().item())
        total_loss_sum += float(loss.item()) * max(n_tok, 1)
        total_tokens += max(n_tok, 1)

    return total_loss_sum / max(total_tokens, 1)


@torch.no_grad()
def predict_split(
    model: TransformerSeq2Seq,
    tokenizer: ScratchBPETokenizer,
    split_jsonl: Path | str,
    out_pred_path: Path | str,
    run_name: str,
    decoding_cfg: Dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
    max_source_len: int = 256,
    serialization_fmt: str = "tagged",
    max_samples: Optional[int] = None,
) -> Path:
    """Sinh chuỗi tự hồi quy (Greedy hoặc Beam Search) trên `val`/`test` và xuất JSONL chuẩn dự án."""
    model.eval()
    records = load_jsonl(split_jsonl)
    if max_samples is not None:
        records = records[:max_samples]

    strategy = str(decoding_cfg.get("strategy", "greedy")).lower()
    beam_size = int(decoding_cfg.get("beam_size", 4))
    length_penalty = float(decoding_cfg.get("length_penalty", 0.6))
    max_new_tokens = int(decoding_cfg.get("max_new_tokens", 256))
    pad_id = tokenizer.pad_id

    predictions: List[Dict[str, Any]] = []

    for start in range(0, len(records), batch_size):
        batch_recs = records[start : start + batch_size]
        src_seqs = [
            tokenizer.encode(r["text"], add_bos=False, add_eos=True, max_len=max_source_len)
            for r in batch_recs
        ]
        src_ids = _pad_sequences(src_seqs, pad_id).to(device)

        if strategy == "beam":
            gen_ids_list = model.beam_search_decode(
                src_ids,
                beam_size=beam_size,
                length_penalty=length_penalty,
                max_new_tokens=max_new_tokens,
            )
        else:
            gen_ids_list = model.greedy_decode(src_ids, max_new_tokens=max_new_tokens)

        for rec, gen_ids in zip(batch_recs, gen_ids_list):
            raw_output = tokenizer.decode(gen_ids, stop_at_eos=True)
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
        if done % (batch_size * 5) == 0 or done == len(records):
            print(f"[predict] {Path(split_jsonl).stem}: {done}/{len(records)} mẫu ...", flush=True)

    out_path = save_jsonl(predictions, out_pred_path)
    print(f"[predict] Đã xuất {len(predictions)} dự đoán ({strategy}) ra {out_path}")
    return out_path


def run_training(
    config_path: Path | str = Path("configs/transformer.yaml"),
    variant: str = "base",
    epochs_override: Optional[int] = None,
    max_samples: Optional[int] = None,
    skip_predict: bool = False,
) -> Dict[str, Any]:
    """Hàm điều phối trọn gói Bài 1 (gọi từ `scripts/run_train.py --task transformer`).

    Tham số tiện ích:
        epochs_override: ghi đè số epoch (VD `--epochs 1` để smoke test nhanh).
        max_samples: giới hạn số mẫu train/val/test (VD `--max-samples 64` để test trên CPU).
    """
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if variant not in cfg:
        raise ValueError(f"Không tìm thấy profile {variant!r} trong {config_path}")

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    data_cfg = cfg["data"]
    tok_cfg = cfg["tokenizer"]
    v_cfg = cfg[variant]

    run_name = f"transformer_{variant}"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    serialization_fmt = str(data_cfg.get("serialization", "tagged"))
    max_source_len = int(data_cfg.get("max_source_len", 256))
    max_target_len = int(data_cfg.get("max_target_len", 256))

    ckpt_dir = Path("outputs/checkpoints") / run_name
    log_dir = Path("outputs/logs") / run_name
    pred_dir = Path("outputs/predictions")
    fig_dir = Path("results/figures")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1. Huấn luyện / nạp BPE Tokenizer CHỈ trên tập train.jsonl
    tokenizer = build_or_load_tokenizer(
        train_jsonl=processed_dir / "train.jsonl",
        save_dir=tok_cfg.get("save_dir", "outputs/tokenizers/bpe_train_only"),
        vocab_size=int(tok_cfg.get("vocab_size", 16000)),
        min_frequency=int(tok_cfg.get("min_frequency", 2)),
    )

    # 2. Khởi tạo mô hình Transformer tự cài đặt (base hoặc improved)
    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        n_enc_layers=int(v_cfg.get("n_enc_layers", 6)),
        n_dec_layers=int(v_cfg.get("n_dec_layers", 6)),
        d_model=int(v_cfg.get("d_model", 512)),
        n_heads=int(v_cfg.get("n_heads", 8)),
        d_ff=int(v_cfg.get("d_ff", 2048)),
        dropout=float(v_cfg.get("dropout", 0.1)),
        max_source_len=max_source_len,
        max_target_len=max_target_len,
        pos_encoding=str(v_cfg.get("pos_encoding", "sinusoidal")),
        norm_type=str(v_cfg.get("norm_type", "layernorm")),
        norm_first=bool(v_cfg.get("norm_first", False)),
        ffn_type=str(v_cfg.get("ffn_type", "relu")),
        tie_embeddings=bool(v_cfg.get("tie_embeddings", False)),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerSeq2Seq(model_cfg).to(device)
    param_info = count_parameters(model)
    hw_info = get_hardware_info()
    print(f"[model] {run_name} trên {device} | params={param_info['total_params']:,}")

    # 3. Chuẩn bị DataLoader cho train và validation
    train_ds: Any = TextToTriplesDataset(processed_dir / "train.jsonl")
    val_ds: Any = TextToTriplesDataset(processed_dir / "val.jsonl")
    if max_samples is not None:
        train_ds = Subset(train_ds, range(min(max_samples, len(train_ds))))
        val_ds = Subset(val_ds, range(min(max_samples, len(val_ds))))

    batch_size = int(v_cfg.get("batch_size", 32))
    collate_fn = build_collate_fn(tokenizer, max_source_len, max_target_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    # 4. Optimizer, Scheduler, Cross-Entropy Loss (bỏ qua <pad>) và AMP Scaler
    epochs = int(epochs_override if epochs_override is not None else v_cfg.get("epochs", 30))
    lr = float(v_cfg.get("learning_rate", 5e-4))
    warmup_steps = int(v_cfg.get("warmup_steps", 4000))
    label_smoothing = float(v_cfg.get("label_smoothing", 0.0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=float(v_cfg.get("weight_decay", 0.01)),
    )
    total_steps = max(1, epochs * len(train_loader))
    scheduler = build_lr_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps, variant=variant)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # 5. Vòng lặp huấn luyện & lưu best checkpoint theo validation loss
    train_losses: List[float] = []
    val_losses: List[float] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_ckpt_path = ckpt_dir / "best.pt"

    with RunTimer() as timer:
        for epoch in range(1, epochs + 1):
            tr_loss = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                pad_id=tokenizer.pad_id,
                device=device,
                grad_clip=float(v_cfg.get("grad_clip", 1.0)),
                scaler=scaler,
            )
            va_loss = evaluate_val_loss(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                pad_id=tokenizer.pad_id,
                device=device,
            )
            train_losses.append(round(tr_loss, 5))
            val_losses.append(round(va_loss, 5))

            is_best = va_loss < best_val_loss
            if is_best:
                best_val_loss = va_loss
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "variant": variant,
                        "model_config": model_cfg.__dict__,
                        "model_state_dict": model.state_dict(),
                        "val_loss": va_loss,
                        "seed": seed,
                    },
                    best_ckpt_path,
                )

            cur_lr = optimizer.param_groups[0]["lr"]
            mark = " *BEST*" if is_best else ""
            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] train_loss={tr_loss:.4f} | "
                f"val_loss={va_loss:.4f} | lr={cur_lr:.2e}{mark}"
            )

    # 6. Lưu đầy đủ log báo cáo & vẽ biểu đồ Loss
    train_log: Dict[str, Any] = {
        "run_name": run_name,
        "variant": variant,
        "seed": seed,
        "hardware": hw_info,
        "parameters": param_info,
        "special_token_ids": get_special_token_ids(tokenizer),
        "model_config": model_cfg.__dict__,
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "warmup_steps": warmup_steps,
            "label_smoothing": label_smoothing,
        },
        "decoding_config": v_cfg.get("decoding", {"strategy": "greedy", "max_new_tokens": max_target_len}),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "runtime": timer.summary(),
        "best_checkpoint": str(best_ckpt_path),
    }
    save_json(train_log, log_dir / "train_log.json")
    plot_loss_curves(
        {"Train Loss": train_losses, "Validation Loss": val_losses},
        save_path=fig_dir / f"{run_name}_loss.png",
        title=f"{run_name} — Training & Validation Loss",
    )

    # 7. Nạp lại best checkpoint và sinh dự đoán trên val & test
    if not skip_predict and best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        decoding_cfg = v_cfg.get("decoding", {"strategy": "greedy", "max_new_tokens": max_target_len})

        for split_name in ["val", "test"]:
            predict_split(
                model=model,
                tokenizer=tokenizer,
                split_jsonl=processed_dir / f"{split_name}.jsonl",
                out_pred_path=pred_dir / f"{run_name}_{split_name}.jsonl",
                run_name=run_name,
                decoding_cfg=decoding_cfg,
                device=device,
                batch_size=batch_size,
                max_source_len=max_source_len,
                serialization_fmt=serialization_fmt,
                max_samples=max_samples,
            )

    return train_log
