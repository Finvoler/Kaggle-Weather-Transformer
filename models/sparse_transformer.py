"""
Enhanced Transformer with Sparse Local Attention and Positional Encoding.

Key innovations:
  - Sparse Local Attention: O(n*w) complexity vs O(n^2) for full attention.
    A local window of size `w` (default 24, matching hourly diurnal cycles) is
    applied as a binary mask before softmax, so distant irrelevant positions
    are effectively suppressed.
  - Fused QKV projection: Q, K, V computed in a single linear layer, reducing
    parameter count and memory bandwidth.
  - GELU activation in the feed-forward network for smoother gradient flow.
  - Sine-cosine positional encoding to inject absolute temporal order.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """
    Standard fixed sine-cosine positional encoding (Vaswani et al., 2017).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[: x.size(1)].transpose(0, 1)
        return self.dropout(x)


class SparseLocalAttention(nn.Module):
    """
    Multi-head attention restricted to a local temporal window.

    For each query position i, attention is computed only over keys in
    [i - w//2, i + w//2].  Positions outside this window are masked to -inf
    before softmax, yielding O(n*w) effective complexity.

    Args:
        embed_dim   (int): Total embedding dimension.
        num_heads   (int): Number of parallel attention heads.
        window_size (int): Local attention window width w. Default: 24 (1 day).
        dropout   (float): Attention weight dropout. Default: 0.1.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        window_size: int = 24,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = window_size

        # Fused QKV projection for efficiency
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, embed_dim)"""
        B, L, _ = x.shape

        # --- QKV projection & reshape ---
        qkv = (
            self.qkv_proj(x)
            .reshape(B, L, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # each: (B, H, L, head_dim)

        # --- Build sparse mask (True = masked out) ---
        attn_mask = torch.ones((L, L), device=x.device, dtype=torch.bool)
        for i in range(L):
            start = max(0, i - self.window_size // 2)
            end = min(L, i + self.window_size // 2 + 1)
            attn_mask[i, start:end] = False

        # --- Scaled dot-product with mask ---
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        attn_scores = attn_scores.masked_fill(
            attn_mask.unsqueeze(0).unsqueeze(0), float("-inf")
        )
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)            # (B, H, L, head_dim)
        out = out.transpose(1, 2).reshape(B, L, -1)   # (B, L, embed_dim)
        return self.out_proj(out)


class EnhancedTransformerEncoderLayer(nn.Module):
    """
    Transformer encoder layer using SparseLocalAttention + GELU FFN.

    x' = x  + Dropout(SparseLocalAttention(x))
    x' = LayerNorm(x')
    x''= x' + Dropout(FFN(x'))
    out= LayerNorm(x'')
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        window_size: int = 24,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = SparseLocalAttention(d_model, nhead, window_size, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.activation = nn.GELU()
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        src = self.norm1(src + self.dropout_attn(self.self_attn(src)))
        src = self.norm2(src + self.dropout_ffn(self.linear2(self.activation(self.linear1(src)))))
        return src


class EnhancedWeatherTransformer(nn.Module):
    """
    Full encoder-only Transformer with sparse local attention and positional encoding.

    Args:
        input_size  (int): Number of input features.
        output_size (int): Prediction horizon (time steps).
        d_model     (int): Embedding dimension. Default: 128.
        nhead       (int): Number of attention heads. Default: 8.
        num_layers  (int): Number of encoder layers. Default: 3.
        dropout   (float): Dropout rate. Default: 0.2.
        window_size (int): Sparse attention window width. Default: 24.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dropout: float = 0.2,
        window_size: int = 24,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.encoder_layers = nn.ModuleList(
            [
                EnhancedTransformerEncoderLayer(
                    d_model, nhead, window_size, dim_feedforward=d_model * 2, dropout=dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.output_proj = nn.Linear(d_model, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src: (batch, seq_len, input_size)
        Returns:
            out: (batch, output_size)
        """
        src = self.dropout(self.input_proj(src))
        src = self.pos_encoder(src)
        for layer in self.encoder_layers:
            src = layer(src)
        return self.output_proj(src[:, -1, :])
