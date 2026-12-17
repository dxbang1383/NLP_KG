"""Bài 1 (50%) — Kiến trúc Transformer Encoder–Decoder tự cài đặt 100% từ đầu.

Bám sát bài báo "Attention Is All You Need" (Vaswani et al., 2017) & yêu cầu Mục 4.1 đề bài:
- TUYỆT ĐỐI KHÔNG dùng `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`
  hay `nn.MultiheadAttention`.
- Chỉ sử dụng các khối sơ cấp: `nn.Embedding`, `nn.Linear`, `nn.LayerNorm`, `nn.Dropout` và phép toán tensor.
- Hỗ trợ chuyển đổi sạch sẽ giữa 2 cấu hình qua `TransformerConfig`:
  * **Baseline (2017)**: 6 enc / 6 dec, d_model=512, 8 heads, d_ff=2048, Sinusoidal PE, Post-LN, LayerNorm, ReLU FFN.
  * **Improved (Cải tiến)**: Pre-LN + RMSNorm + SwiGLU + RoPE + Weight Tying.

Ký hiệu kích thước tensor dùng xuyên suốt file này:
- `B`: batch_size (số câu trong 1 lô)
- `S`: độ dài câu nguồn (tiếng Anh)
- `T`: độ dài chuỗi đích (chuỗi bộ ba)
- `D`: `d_model` (512)
- `H`: `n_heads` (8)
- `d_k`: chiều mỗi head (`D // H = 64`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. CẤU HÌNH MÔ HÌNH (khớp trực tiếp với configs/transformer.yaml)
# ==============================================================================
@dataclass
class TransformerConfig:
    """Chứa toàn bộ siêu tham số kiến trúc cho bản Baseline hoặc Improved."""

    vocab_size: int
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    # Thông số Baseline gốc Vaswani et al. (2017)
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_source_len: int = 256
    max_target_len: int = 256

    # Các cờ bật/tắt cải tiến kiến trúc (mặc định là Baseline gốc 2017)
    pos_encoding: str = "sinusoidal"   # "sinusoidal" (base) | "rope" (improved)
    norm_type: str = "layernorm"       # "layernorm" (base)  | "rmsnorm" (improved)
    norm_first: bool = False           # False = Post-LN (base) | True = Pre-LN (improved)
    ffn_type: str = "relu"             # "relu" (base)       | "swiglu" (improved)
    tie_embeddings: bool = False       # Chia sẻ trọng số Embedding <-> Output Projection


# ==============================================================================
# 2. MẶT NẠ (MASKS): Padding Mask & Causal Mask
# ==============================================================================
def make_padding_mask(token_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Tạo Padding Mask để Attention bỏ qua các vị trí đệm `<pad>`.

    Đầu vào:
        token_ids: shape `(B, L)`
    Đầu ra:
        mask boolean shape `(B, 1, 1, L)` — `True` tại vị trí hợp lệ, `False` tại `<pad>`.
        Chiều `(1, 1)` giúp broadcast trực tiếp lên ma trận điểm Attention `(B, H, L_q, L_k)`.
    """
    return (token_ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Tạo Causal (Look-Ahead) Mask che toàn bộ token tương lai (nửa tam giác trên).

    Đầu ra:
        mask boolean shape `(1, 1, T, T)` — `True` ở tam giác dưới (gồm đường chéo), `False` ở phía trên.
        Nhờ mask này, vị trí `t` ở Decoder CHỈ được chú ý vào các vị trí `0..t`.
    """
    tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    return tril.unsqueeze(0).unsqueeze(0)


# ==============================================================================
# 3. EMBEDDING & POSITIONAL ENCODING (Sinusoidal / RoPE)
# ==============================================================================
class SinusoidalPositionalEncoding(nn.Module):
    """Mã hóa vị trí cố định bằng hàm sin/cos (Vaswani et al., 2017 — không có tham số học)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Tính sẵn bảng PE(pos, 2i) = sin(pos / 10000^(2i/d_model)), PE(pos, 2i+1) = cos(...)
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Lưu dưới dạng buffer để tự động chuyển sang GPU cùng mô hình nhưng không cập nhật gradient
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # shape: (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cộng vector vị trí vào embedding `x` shape `(B, L, D)` rồi áp dụng dropout."""
        seq_len = x.size(1)
        pe_slice = self.pe[:, :seq_len, :].to(dtype=x.dtype)  # type: ignore[index]
        return self.dropout(x + pe_slice)


class RotaryPositionalEmbedding(nn.Module):
    """(Cải tiến) RoPE — xoay cặp tọa độ của Q và K theo vị trí tương đối (Su et al., 2021)."""

    def __init__(self, head_dim: int, max_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim phải là số chẵn để dùng RoPE!"
        self.head_dim = head_dim
        self.max_len = max_len

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(0, max_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)          # (max_len, head_dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)           # (max_len, head_dim)

        # Shape (1, 1, max_len, head_dim) để broadcast lên (B, H, L, d_k)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.size(-1) // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary(self, x: torch.Tensor) -> torch.Tensor:
        """Áp phép quay RoPE lên tensor Q hoặc K có shape `(B, H, L, d_k)`."""
        seq_len = x.size(2)
        cos = self.cos_cached[:, :, :seq_len, :].to(dtype=x.dtype)  # type: ignore[index]
        sin = self.sin_cached[:, :, :seq_len, :].to(dtype=x.dtype)  # type: ignore[index]
        return (x * cos) + (self._rotate_half(x) * sin)


# ==============================================================================
# 4. CHUẨN HÓA (LayerNorm / RMSNorm) & FEED-FORWARD NETWORK (ReLU / SwiGLU)
# ==============================================================================
class RMSNorm(nn.Module):
    """(Cải tiến) Root Mean Square Layer Normalization — tính trên float32 để ổn định khi bật FP16."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(dtype=x.dtype) * self.weight


def build_norm(norm_type: str, d_model: int) -> nn.Module:
    """Chọn `nn.LayerNorm` (Baseline 2017) hoặc `RMSNorm` (Improved) theo config."""
    if norm_type == "layernorm":
        return nn.LayerNorm(d_model)
    if norm_type == "rmsnorm":
        return RMSNorm(d_model)
    raise ValueError(f"norm_type không hợp lệ: {norm_type!r}")


class FeedForward(nn.Module):
    """Mạng Feed-Forward đặt sau Attention trong mỗi lớp Encoder/Decoder.

    - `ffn_type == "relu"` (Baseline 2017): Linear(D -> d_ff) -> ReLU -> Dropout -> Linear(d_ff -> D).
    - `ffn_type == "swiglu"` (Improved):    Linear_out(Dropout(SiLU(Linear_gate(x)) * Linear_up(x))).
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, ffn_type: str = "relu") -> None:
        super().__init__()
        self.ffn_type = ffn_type
        self.dropout = nn.Dropout(p=dropout)

        if ffn_type == "relu":
            self.w1 = nn.Linear(d_model, d_ff)
            self.w2 = nn.Linear(d_ff, d_model)
        elif ffn_type == "swiglu":
            # Điều chỉnh chiều ẩn ~2/3 d_ff (làm tròn bội của 64) để tổng số tham số tương đương FFN 2 lớp
            hidden = ((int(2 * d_ff / 3) + 63) // 64) * 64
            self.w_gate = nn.Linear(d_model, hidden, bias=False)
            self.w_up = nn.Linear(d_model, hidden, bias=False)
            self.w_down = nn.Linear(hidden, d_model, bias=False)
        else:
            raise ValueError(f"ffn_type không hợp lệ: {ffn_type!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Biến đổi phi tuyến từng vị trí độc lập: `(B, L, D) -> (B, L, D)`."""
        if self.ffn_type == "relu":
            return self.w2(self.dropout(F.relu(self.w1(x))))
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


# ==============================================================================
# 5. ATTENTION: Scaled Dot-Product & Multi-Head Attention (Vectorized)
# ==============================================================================
def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cài đặt tường minh công thức Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    Đầu vào:
        q: `(B, H, L_q, d_k)`
        k: `(B, H, L_k, d_k)`
        v: `(B, H, L_k, d_k)`
        mask: boolean broadcastable sang `(B, H, L_q, L_k)` — vị trí `False` bị che.
    Đầu ra:
        output: `(B, H, L_q, d_k)`
        attn_weights: `(B, H, L_q, L_k)`

    Lưu ý an toàn FP16 trên GPU T4:
        Tính `masked_fill` và `softmax` trên `float32` rồi ép ngược về `v.dtype` để tuyệt đối
        không bao giờ bị tràn số (Overflow / NaN) như khi điền `-1e9` vào `float16`.
    """
    d_k = q.size(-1)
    # Tắt autocast cục bộ để matmul, masked_fill(-1e9) và softmax luôn chạy ở float32 (tránh tràn số FP16)
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        # Phòng trường hợp hàng toàn bộ bị che (all-pad) gây NaN -> thay bằng 0
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0).to(dtype=v.dtype)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    output = torch.matmul(attn_weights, v)
    return output, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention vector hóa (chạy song song cả 8 heads cùng lúc trên GPU).

    Dùng chung cho cả 3 vai trò trong Transformer:
    1. Encoder Self-Attention (q = k = v = x, src padding mask).
    2. Decoder Masked Self-Attention (q = k = v = y, tgt padding mask & causal mask).
    3. Encoder–Decoder Cross-Attention (q = y từ Decoder; k = v = memory từ Encoder; src padding mask).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        rope: Optional[RotaryPositionalEmbedding] = None,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model phải chia hết cho n_heads!"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope = rope

        # 4 ma trận chiếu tuyến tính W_Q, W_K, W_V và W_O
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(p=dropout)

        # Lưu trọng số attention lần chạy gần nhất (dùng cho unit test mask & vẽ heatmap báo cáo)
        self.last_attn: Optional[torch.Tensor] = None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Biến đổi `(B, L, D)` -> `(B, H, L, d_k)` để tính song song `H` heads."""
        bsz, seq_len, _ = x.size()
        return x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Ghép ngược `(B, H, L, d_k)` -> `(B, L, D)`."""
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

        # Chỉ áp dụng RoPE cho Self-Attention (cùng trục vị trí), không áp dụng cho Cross-Attention
        if apply_rope and self.rope is not None:
            q = self.rope.apply_rotary(q)
            k = self.rope.apply_rotary(k)

        out, attn = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.attn_dropout)
        self.last_attn = attn.detach()
        return self.w_o(self._merge_heads(out))


# ==============================================================================
# 6. ENCODER & DECODER (mỗi bên 6 lớp theo Baseline gốc)
# ==============================================================================
class EncoderLayer(nn.Module):
    """Một lớp Encoder: Multi-Head Self-Attention + Feed-Forward, bọc Residual + Norm."""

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
            # Pre-LN (Improved): Norm trước rồi mới vào Attention / FFN -> train sâu ổn định hơn
            h = self.norm1(x)
            x = x + self.dropout(self.self_attn(h, h, h, mask=src_mask, apply_rope=self.use_rope))
            x = x + self.dropout(self.ffn(self.norm2(x)))
        else:
            # Post-LN (Baseline Vaswani et al., 2017): Attention / FFN -> cộng Residual -> Norm
            x = self.norm1(
                x + self.dropout(self.self_attn(x, x, x, mask=src_mask, apply_rope=self.use_rope))
            )
            x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    """Một lớp Decoder: Masked Self-Attention -> Cross-Attention -> Feed-Forward, bọc Residual + Norm."""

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
            # 1) Masked Self-Attention (nhìn quá khứ của chuỗi bộ ba)
            h = self.norm1(y)
            y = y + self.dropout(self.self_attn(h, h, h, mask=tgt_mask, apply_rope=self.use_rope))
            # 2) Encoder–Decoder Cross-Attention (tra cứu sang câu tiếng Anh)
            h = self.norm2(y)
            y = y + self.dropout(self.cross_attn(h, memory, memory, mask=src_mask, apply_rope=False))
            # 3) Feed-Forward Network
            y = y + self.dropout(self.ffn(self.norm3(y)))
        else:
            y = self.norm1(
                y + self.dropout(self.self_attn(y, y, y, mask=tgt_mask, apply_rope=self.use_rope))
            )
            y = self.norm2(
                y + self.dropout(self.cross_attn(y, memory, memory, mask=src_mask, apply_rope=False))
            )
            y = self.norm3(y + self.dropout(self.ffn(y)))
        return y


# ==============================================================================
# 7. MÔ HÌNH TRANSFORMER ENCODER–DECODER HOÀN CHỈNH + DECODING (GREEDY / BEAM)
# ==============================================================================
class TransformerSeq2Seq(nn.Module):
    """Mô hình Transformer Encoder–Decoder đầy đủ cho tác vụ Text -> Triples."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_scale = math.sqrt(cfg.d_model)

        # Input & Output Embeddings (chia sẻ trọng số khi tie_embeddings=True)
        self.src_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.tgt_embed = self.src_embed if cfg.tie_embeddings else nn.Embedding(
            cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id
        )

        # Positional Encoding (Sinusoidal cho Baseline, RoPE cho Improved)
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

        # Chồng N lớp Encoder và N lớp Decoder (Baseline: 6 / 6)
        self.encoder_layers = nn.ModuleList([EncoderLayer(cfg, rope=self.rope) for _ in range(cfg.n_enc_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(cfg, rope=self.rope) for _ in range(cfg.n_dec_layers)])

        # Pre-LN cần lớp Norm cuối cùng ở đầu ra Encoder và Decoder
        self.enc_final_norm = build_norm(cfg.norm_type, cfg.d_model) if cfg.norm_first else nn.Identity()
        self.dec_final_norm = build_norm(cfg.norm_type, cfg.d_model) if cfg.norm_first else nn.Identity()

        # Output Projection: chiếu từ d_model (512) -> vocab_size (16,000)
        self.output_proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_parameters()

        # Gắn weight tying sau khi khởi tạo để 2 tensor dùng chung cùng 1 vùng nhớ trọng số
        if cfg.tie_embeddings:
            self.output_proj.weight = self.tgt_embed.weight

    def _init_parameters(self) -> None:
        """Khởi tạo trọng số chuẩn Xavier Uniform giúp Transformer sâu 6/6 hội tụ ổn định."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # Giữ vector của `<pad>` luôn bằng 0
        with torch.no_grad():
            self.src_embed.weight[self.cfg.pad_id].zero_()
            self.tgt_embed.weight[self.cfg.pad_id].zero_()

    def _embed_tokens(self, embed_layer: nn.Embedding, token_ids: torch.Tensor) -> torch.Tensor:
        x = embed_layer(token_ids) * self.embed_scale
        if self.pos_enc is not None:
            return self.pos_enc(x)
        return self.embed_dropout(x)

    def encode(self, src_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chạy nhánh Encoder trên câu tiếng Anh `src_ids` shape `(B, S)` -> `(memory, src_mask)`."""
        src_mask = make_padding_mask(src_ids, self.cfg.pad_id)  # (B, 1, 1, S)
        x = self._embed_tokens(self.src_embed, src_ids)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        memory = self.enc_final_norm(x)
        return memory, src_mask

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Chạy nhánh Decoder trên chuỗi đích `tgt_ids` shape `(B, T)` -> `logits` shape `(B, T, V)`."""
        tgt_len = tgt_ids.size(1)
        tgt_pad_mask = make_padding_mask(tgt_ids, self.cfg.pad_id)    # (B, 1, 1, T)
        causal_mask = make_causal_mask(tgt_len, device=tgt_ids.device) # (1, 1, T, T)
        tgt_mask = tgt_pad_mask & causal_mask                          # (B, 1, T, T)

        y = self._embed_tokens(self.tgt_embed, tgt_ids)
        for layer in self.decoder_layers:
            y = layer(y, memory, tgt_mask=tgt_mask, src_mask=src_mask)
        y = self.dec_final_norm(y)
        return self.output_proj(y)

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        """Forward khi TRAIN (Teacher Forcing): trả về `logits` shape `(B, T, vocab_size)`."""
        memory, src_mask = self.encode(src_ids)
        return self.decode(tgt_in_ids, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, max_new_tokens: int = 256) -> List[List[int]]:
        """Sinh chuỗi tự hồi quy kiểu Greedy theo cả batch (nhanh trên GPU)."""
        self.eval()
        device = src_ids.device
        use_amp = device.type == "cuda"
        batch_size = src_ids.size(0)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            memory, src_mask = self.encode(src_ids)

            # Khởi tạo chuỗi đích với 1 token `<bos>` cho mọi câu trong batch
            ys = torch.full((batch_size, 1), self.cfg.bos_id, dtype=torch.long, device=device)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

            max_steps = min(max_new_tokens, self.cfg.max_target_len)
            for _ in range(max_steps):
                logits = self.decode(ys, memory, src_mask)        # (B, cur_len, V)
                next_token = logits[:, -1, :].argmax(dim=-1)      # (B,) — chọn token xác suất cao nhất

                # Với các câu đã gặp `<eos>` trước đó, giữ `<eos>` thay vì sinh thêm
                next_token = torch.where(finished, torch.full_like(next_token, self.cfg.eos_id), next_token)
                ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
                finished = finished | (next_token == self.cfg.eos_id)

                if finished.all():
                    break

        # Bỏ token `<bos>` ở đầu mỗi chuỗi kết quả
        return [seq[1:].tolist() for seq in ys]

    @torch.no_grad()
    def beam_search_decode(
        self,
        src_ids: torch.Tensor,
        beam_size: int = 4,
        length_penalty: float = 0.6,
        max_new_tokens: int = 256,
    ) -> List[List[int]]:
        """Sinh chuỗi tự hồi quy kiểu Beam Search (giữ `beam_size` nhánh tốt nhất + phạt độ dài).

        Công thức phạt độ dài chuẩn Wu et al. (Google NMT):
            score_norm = sum_log_prob / (((5 + len) / 6) ** length_penalty)
        """
        self.eval()
        if beam_size <= 1:
            return self.greedy_decode(src_ids, max_new_tokens=max_new_tokens)

        device = src_ids.device
        use_amp = device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            memory_batch, src_mask_batch = self.encode(src_ids)
        max_steps = min(max_new_tokens, self.cfg.max_target_len)
        results: List[List[int]] = []

        # Chạy Beam Search cho từng câu trong batch (Encoder đã chạy 1 lần duy nhất ở trên)
        for b in range(src_ids.size(0)):
            mem = memory_batch[b : b + 1]        # (1, S, D)
            s_mask = src_mask_batch[b : b + 1]   # (1, 1, 1, S)

            # Khởi đầu với 1 nhánh duy nhất: [<bos>], điểm log_prob = 0.0
            beams: List[Tuple[torch.Tensor, float, bool]] = [
                (torch.tensor([self.cfg.bos_id], dtype=torch.long, device=device), 0.0, False)
            ]

            for _ in range(max_steps):
                active_indices = [idx for idx, (_, _, done) in enumerate(beams) if not done]
                if not active_indices:
                    break

                # Ghép tất cả nhánh đang hoạt động thành 1 mini-batch để Decoder chạy song song
                cur_seqs = torch.stack([beams[i][0] for i in active_indices], dim=0)  # (k_act, L)
                k_act = cur_seqs.size(0)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = self.decode(
                        cur_seqs,
                        mem.expand(k_act, -1, -1),
                        s_mask.expand(k_act, -1, -1, -1),
                    )
                log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1)  # (k_act, V)
                top_logp, top_ids = torch.topk(log_probs, k=beam_size, dim=-1)

                candidates: List[Tuple[torch.Tensor, float, bool]] = []
                # Giữ lại các nhánh đã hoàn thành (đã gặp <eos>)
                for seq, score, done in beams:
                    if done:
                        candidates.append((seq, score, True))

                # Mở rộng các nhánh đang hoạt động
                for row_idx, beam_idx in enumerate(active_indices):
                    seq, score, _ = beams[beam_idx]
                    for k_idx in range(beam_size):
                        tok = top_ids[row_idx, k_idx].view(1)
                        new_score = score + float(top_logp[row_idx, k_idx].item())
                        new_seq = torch.cat([seq, tok], dim=0)
                        is_done = int(tok.item()) == self.cfg.eos_id
                        candidates.append((new_seq, new_score, is_done))

                # Chọn top `beam_size` ứng viên tốt nhất theo điểm đã chuẩn hóa độ dài
                def _norm_score(item: Tuple[torch.Tensor, float, bool]) -> float:
                    seq_len = max(1, item[0].size(0) - 1)
                    lp = ((5.0 + seq_len) / 6.0) ** length_penalty
                    return item[1] / lp

                candidates.sort(key=_norm_score, reverse=True)
                beams = candidates[:beam_size]

            # Ưu tiên nhánh tốt nhất đã gặp <eos>; nếu chưa có thì lấy nhánh cao điểm nhất
            finished_beams = [b_item for b_item in beams if b_item[2]]
            best_seq = (finished_beams[0] if finished_beams else beams[0])[0]
            results.append(best_seq[1:].tolist())

        return results
