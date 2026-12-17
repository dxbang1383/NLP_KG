"""Bài 1 (50%) — Kiến trúc Transformer Encoder–Decoder tự cài đặt 100% từ đầu.

Tuân thủ Mục 4.1 đề bài:
- Không dùng `nn.Transformer`, `nn.TransformerEncoder`/`Decoder` hay `nn.MultiheadAttention`.
- Baseline (2017): 6 enc / 6 dec, d_model=512, 8 heads, d_ff=2048, Sinusoidal PE, Post-LN, LayerNorm, ReLU.
- Improved: Pre-LN, RMSNorm, SwiGLU, RoPE, Weight Tying (chọn qua `TransformerConfig`).

Ký hiệu shape tensor: B=batch, S=src_len, T=tgt_len, D=d_model, H=n_heads, d_k=D//H.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    """Siêu tham số kiến trúc Transformer (đọc từ `configs/transformer.yaml`)."""

    vocab_size: int
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_source_len: int = 256
    max_target_len: int = 256
    pos_encoding: str = "sinusoidal"   # "sinusoidal" (base) | "rope" (improved)
    norm_type: str = "layernorm"       # "layernorm" (base)  | "rmsnorm" (improved)
    norm_first: bool = False           # False = Post-LN (base) | True = Pre-LN (improved)
    ffn_type: str = "relu"             # "relu" (base)       | "swiglu" (improved)
    tie_embeddings: bool = False       # Dùng chung trọng số Embedding <-> Output Projection


def make_padding_mask(token_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Tạo Padding Mask shape `(B, 1, 1, L)`: True tại token hợp lệ, False tại `<pad>`."""
    return (token_ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Tạo Causal Mask shape `(1, 1, T, T)` (tam giác dưới): cấm Decoder nhìn token tương lai."""
    tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    return tril.unsqueeze(0).unsqueeze(0)


class SinusoidalPositionalEncoding(nn.Module):
    """Mã hóa vị trí sin/cos cố định (Vaswani et al., 2017 — không có tham số học)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Lưu thành buffer để tự chuyển GPU cùng mô hình nhưng không cập nhật gradient
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe_slice = self.pe[:, : x.size(1), :].to(dtype=x.dtype)  # type: ignore[index]
        return self.dropout(x + pe_slice)


class RotaryPositionalEmbedding(nn.Module):
    """(Cải tiến) RoPE — xoay cặp tọa độ Q và K theo vị trí tương đối."""

    def __init__(self, head_dim: int, max_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim phải là số chẵn để dùng RoPE."
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(0, max_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # (max_len, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.size(-1) // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def apply_rotary(self, x: torch.Tensor) -> torch.Tensor:
        """Áp phép quay RoPE lên Q hoặc K shape `(B, H, L, d_k)`."""
        seq_len = x.size(2)
        cos = self.cos_cached[:, :, :seq_len, :].to(dtype=x.dtype)  # type: ignore[index]
        sin = self.sin_cached[:, :, :seq_len, :].to(dtype=x.dtype)  # type: ignore[index]
        return (x * cos) + (self._rotate_half(x) * sin)


class RMSNorm(nn.Module):
    """(Cải tiến) Root Mean Square Normalization — tính ở float32 để ổn định với FP16."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(dtype=x.dtype) * self.weight


def build_norm(norm_type: str, d_model: int) -> nn.Module:
    """Chọn LayerNorm (base) hoặc RMSNorm (improved)."""
    if norm_type == "layernorm":
        return nn.LayerNorm(d_model)
    if norm_type == "rmsnorm":
        return RMSNorm(d_model)
    raise ValueError(f"norm_type không hợp lệ: {norm_type!r}")


class FeedForward(nn.Module):
    """Lớp Feed-Forward: bản gốc ReLU (`D -> d_ff -> D`) hoặc cải tiến SwiGLU."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, ffn_type: str = "relu") -> None:
        super().__init__()
        self.ffn_type = ffn_type
        self.dropout = nn.Dropout(p=dropout)

        if ffn_type == "relu":
            self.w1 = nn.Linear(d_model, d_ff)
            self.w2 = nn.Linear(d_ff, d_model)
        elif ffn_type == "swiglu":
            # Chiều ẩn ~2/3 d_ff (bội của 64) để số tham số tương đương FFN 2 lớp
            hidden = ((int(2 * d_ff / 3) + 63) // 64) * 64
            self.w_gate = nn.Linear(d_model, hidden, bias=False)
            self.w_up = nn.Linear(d_model, hidden, bias=False)
            self.w_down = nn.Linear(hidden, d_model, bias=False)
        else:
            raise ValueError(f"ffn_type không hợp lệ: {ffn_type!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "relu":
            return self.w2(self.dropout(F.relu(self.w1(x))))
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    Tính điểm và softmax trên float32 rồi ép ngược về `v.dtype` để tránh tràn số `-1e9` khi bật FP16 trên T4.
    """
    d_k = q.size(-1)
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0).to(dtype=v.dtype)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    return torch.matmul(attn_weights, v), attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention chạy song song toàn bộ `n_heads` trên GPU.

    Dùng chung cho Encoder Self-Attention, Decoder Masked Self-Attention và Cross-Attention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        rope: Optional[RotaryPositionalEmbedding] = None,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model phải chia hết cho n_heads."
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope = rope

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(p=dropout)
        self.last_attn: Optional[torch.Tensor] = None  # Lưu trọng số attention gần nhất để kiểm thử / vẽ heatmap

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, D) -> (B, H, L, d_k)."""
        bsz, seq_len, _ = x.size()
        return x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, H, L, d_k) -> (B, L, D)."""
        bsz, _, seq_len, _ = x.size()
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        apply_rope: bool = False,
    ) -> torch.Tensor:
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        # Chỉ áp RoPE cho Self-Attention (cùng trục vị trí), không áp cho Cross-Attention
        if apply_rope and self.rope is not None:
            q = self.rope.apply_rotary(q)
            k = self.rope.apply_rotary(k)

        out, attn = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.attn_dropout)
        self.last_attn = attn.detach()
        return self.w_o(self._merge_heads(out))


class EncoderLayer(nn.Module):
    """Một lớp Encoder: Self-Attention + FFN, bọc Residual + Norm (Post-LN hoặc Pre-LN)."""

    def __init__(self, cfg: TransformerConfig, rope: Optional[RotaryPositionalEmbedding] = None) -> None:
        super().__init__()
        self.norm_first = cfg.norm_first
        self.use_rope = cfg.pos_encoding == "rope"
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, rope=rope)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout, ffn_type=cfg.ffn_type)
        self.norm1 = build_norm(cfg.norm_type, cfg.d_model)
        self.norm2 = build_norm(cfg.norm_type, cfg.d_model)
        self.dropout = nn.Dropout(p=cfg.dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        if self.norm_first:
            h = self.norm1(x)
            x = x + self.dropout(self.self_attn(h, h, h, mask=src_mask, apply_rope=self.use_rope))
            x = x + self.dropout(self.ffn(self.norm2(x)))
        else:
            x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask=src_mask, apply_rope=self.use_rope)))
            x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    """Một lớp Decoder: Masked Self-Attention -> Cross-Attention -> FFN, bọc Residual + Norm."""

    def __init__(self, cfg: TransformerConfig, rope: Optional[RotaryPositionalEmbedding] = None) -> None:
        super().__init__()
        self.norm_first = cfg.norm_first
        self.use_rope = cfg.pos_encoding == "rope"
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, rope=rope)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout, rope=None)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout, ffn_type=cfg.ffn_type)
        self.norm1 = build_norm(cfg.norm_type, cfg.d_model)
        self.norm2 = build_norm(cfg.norm_type, cfg.d_model)
        self.norm3 = build_norm(cfg.norm_type, cfg.d_model)
        self.dropout = nn.Dropout(p=cfg.dropout)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.norm_first:
            h = self.norm1(y)
            y = y + self.dropout(self.self_attn(h, h, h, mask=tgt_mask, apply_rope=self.use_rope))
            h = self.norm2(y)
            y = y + self.dropout(self.cross_attn(h, memory, memory, mask=src_mask, apply_rope=False))
            y = y + self.dropout(self.ffn(self.norm3(y)))
        else:
            y = self.norm1(y + self.dropout(self.self_attn(y, y, y, mask=tgt_mask, apply_rope=self.use_rope)))
            y = self.norm2(y + self.dropout(self.cross_attn(y, memory, memory, mask=src_mask, apply_rope=False)))
            y = self.norm3(y + self.dropout(self.ffn(y)))
        return y


class TransformerSeq2Seq(nn.Module):
    """Mô hình Transformer Encoder–Decoder đầy đủ kèm Greedy và Beam Search decoding."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_scale = math.sqrt(cfg.d_model)

        self.src_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.tgt_embed = (
            self.src_embed
            if cfg.tie_embeddings
            else nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        )

        self.pos_enc: Optional[SinusoidalPositionalEncoding] = None
        self.rope: Optional[RotaryPositionalEmbedding] = None
        self.embed_dropout = nn.Dropout(p=cfg.dropout)

        max_len = max(cfg.max_source_len, cfg.max_target_len) + 16
        if cfg.pos_encoding == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=max_len, dropout=cfg.dropout)
        elif cfg.pos_encoding == "rope":
            self.rope = RotaryPositionalEmbedding(cfg.d_model // cfg.n_heads, max_len=max_len)
        else:
            raise ValueError(f"pos_encoding không hợp lệ: {cfg.pos_encoding!r}")

        self.encoder_layers = nn.ModuleList([EncoderLayer(cfg, rope=self.rope) for _ in range(cfg.n_enc_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(cfg, rope=self.rope) for _ in range(cfg.n_dec_layers)])

        # Pre-LN cần thêm 1 lớp Norm ở cuối Encoder và Decoder
        self.enc_final_norm = build_norm(cfg.norm_type, cfg.d_model) if cfg.norm_first else nn.Identity()
        self.dec_final_norm = build_norm(cfg.norm_type, cfg.d_model) if cfg.norm_first else nn.Identity()

        self.output_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_parameters()

        if cfg.tie_embeddings:
            self.output_proj.weight = self.tgt_embed.weight

    def _init_parameters(self) -> None:
        """Khởi tạo Xavier Uniform giúp mạng sâu 6/6 hội tụ ổn định, giữ embedding của `<pad>` = 0."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.src_embed.weight[self.cfg.pad_id].zero_()
            self.tgt_embed.weight[self.cfg.pad_id].zero_()

    def _embed_tokens(self, embed_layer: nn.Embedding, token_ids: torch.Tensor) -> torch.Tensor:
        x = embed_layer(token_ids) * self.embed_scale
        return self.pos_enc(x) if self.pos_enc is not None else self.embed_dropout(x)

    def encode(self, src_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chạy Encoder trên câu tiếng Anh `src_ids` `(B, S)` -> `(memory, src_mask)`."""
        src_mask = make_padding_mask(src_ids, self.cfg.pad_id)
        x = self._embed_tokens(self.src_embed, src_ids)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.enc_final_norm(x), src_mask

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Chạy Decoder trên chuỗi đích `tgt_ids` `(B, T)` -> `logits` `(B, T, V)`."""
        tgt_pad_mask = make_padding_mask(tgt_ids, self.cfg.pad_id)
        causal_mask = make_causal_mask(tgt_ids.size(1), device=tgt_ids.device)
        tgt_mask = tgt_pad_mask & causal_mask  # Kết hợp cả che `<pad>` và che tương lai

        y = self._embed_tokens(self.tgt_embed, tgt_ids)
        for layer in self.decoder_layers:
            y = layer(y, memory, tgt_mask=tgt_mask, src_mask=src_mask)
        return self.output_proj(self.dec_final_norm(y))

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        """Forward dùng lúc TRAIN (Teacher Forcing) -> trả về `logits` cho CrossEntropyLoss."""
        memory, src_mask = self.encode(src_ids)
        return self.decode(tgt_in_ids, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, max_new_tokens: int = 256) -> List[List[int]]:
        """Sinh chuỗi tự hồi quy Greedy theo batch: mỗi bước chọn 1 token xác suất cao nhất."""
        self.eval()
        device = src_ids.device
        use_amp = device.type == "cuda"
        batch_size = src_ids.size(0)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            memory, src_mask = self.encode(src_ids)

            ys = torch.full((batch_size, 1), self.cfg.bos_id, dtype=torch.long, device=device)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

            for _ in range(min(max_new_tokens, self.cfg.max_target_len)):
                logits = self.decode(ys, memory, src_mask)
                next_token = logits[:, -1, :].argmax(dim=-1)
                next_token = torch.where(finished, torch.full_like(next_token, self.cfg.eos_id), next_token)
                ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
                finished = finished | (next_token == self.cfg.eos_id)
                if finished.all():
                    break

        return [seq[1:].tolist() for seq in ys]

    @torch.no_grad()
    def beam_search_decode(
        self,
        src_ids: torch.Tensor,
        beam_size: int = 4,
        length_penalty: float = 0.6,
        max_new_tokens: int = 256,
    ) -> List[List[int]]:
        """Sinh chuỗi tự hồi quy Beam Search: giữ `beam_size` nhánh tốt nhất + phạt độ dài."""
        self.eval()
        if beam_size <= 1:
            return self.greedy_decode(src_ids, max_new_tokens=max_new_tokens)

        device = src_ids.device
        use_amp = device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            memory_batch, src_mask_batch = self.encode(src_ids)
        max_steps = min(max_new_tokens, self.cfg.max_target_len)
        results: List[List[int]] = []

        for b in range(src_ids.size(0)):
            mem = memory_batch[b : b + 1]
            s_mask = src_mask_batch[b : b + 1]
            # Mỗi nhánh là (chuỗi_token, tổng_log_prob, đã_gặp_eos)
            beams: List[Tuple[torch.Tensor, float, bool]] = [
                (torch.tensor([self.cfg.bos_id], dtype=torch.long, device=device), 0.0, False)
            ]

            for _ in range(max_steps):
                active_indices = [i for i, (_, _, done) in enumerate(beams) if not done]
                if not active_indices:
                    break

                cur_seqs = torch.stack([beams[i][0] for i in active_indices], dim=0)
                k_act = cur_seqs.size(0)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = self.decode(
                        cur_seqs,
                        mem.expand(k_act, -1, -1),
                        s_mask.expand(k_act, -1, -1, -1),
                    )
                log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1)
                top_logp, top_ids = torch.topk(log_probs, k=beam_size, dim=-1)

                candidates: List[Tuple[torch.Tensor, float, bool]] = [
                    item for item in beams if item[2]
                ]
                for row_idx, beam_idx in enumerate(active_indices):
                    seq, score, _ = beams[beam_idx]
                    for k_idx in range(beam_size):
                        tok = top_ids[row_idx, k_idx].view(1)
                        new_score = score + float(top_logp[row_idx, k_idx].item())
                        new_seq = torch.cat([seq, tok], dim=0)
                        candidates.append((new_seq, new_score, int(tok.item()) == self.cfg.eos_id))

                def _norm_score(item: Tuple[torch.Tensor, float, bool]) -> float:
                    seq_len = max(1, item[0].size(0) - 1)
                    return item[1] / (((5.0 + seq_len) / 6.0) ** length_penalty)

                candidates.sort(key=_norm_score, reverse=True)
                beams = candidates[:beam_size]

            finished_beams = [item for item in beams if item[2]]
            best_seq = (finished_beams[0] if finished_beams else beams[0])[0]
            results.append(best_seq[1:].tolist())

        return results
