"""Building blocks: AdaLN, RoPE multi-head self-attention, Conformer block, sinusoidal time embedding."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal diffusion/flow time embedding followed by a 2-layer SiLU MLP."""

    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        self.dim = dim
        h = hidden_dim or dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(dim, h),
            nn.SiLU(),
            nn.Linear(h, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Embed scalar timesteps ``t`` of shape ``[B]`` in ``[0, 1]`` -> ``[B, dim]``."""
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * 1000.0 * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(t.dtype))


class AdaLN(nn.Module):
    """Adaptive LayerNorm conditioned on a global vector (speaker + optional time)."""

    def __init__(self, d_model: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, d_model * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)  # [B, d_model]
        return self.norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to ``x`` of shape ``[B, H, T, D]``."""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rx = torch.cat([-x2, x1], dim=-1)
    return x * cos + rx * sin


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention with Rotary Position Embeddings (RoPE)."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE.")
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def _rope_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("t,f->tf", pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(dtype)[None, None, :, :]
        sin = emb.sin().to(dtype)[None, None, :, :]
        return cos, sin

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, t_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, t_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = self._rope_cache(t_len, x.device, x.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, None, :]  # broadcast [B, 1, 1, T], True = keep

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bsz, t_len, dim)
        return self.out_proj(out)


class ConformerConvModule(nn.Module):
    """Depthwise separable convolution block from Conformer."""

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.norm = nn.GroupNorm(1, d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = F.glu(self.pw1(x), dim=-1)  # [B, T, d]
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        h = h.transpose(1, 2)  # [B, d, T]
        h = self.dw(h)
        h = F.silu(self.norm(h)).transpose(1, 2)
        h = self.drop(self.pw2(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        return h


class AdaLNConformerBlock(nn.Module):
    """Conformer block where attention, FFN, and conv sub-layers each use AdaLN conditioning."""

    def __init__(
        self,
        d_model: int,
        cond_dim: int,
        n_heads: int = 4,
        ffn_mult: int = 4,
        conv_kernel: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.adaln_attn = AdaLN(d_model, cond_dim)
        self.attn = RoPESelfAttention(d_model, n_heads=n_heads, dropout=dropout)

        self.adaln_conv = AdaLN(d_model, cond_dim)
        self.conv = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.adaln_ffn = AdaLN(d_model, cond_dim)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.drop(self.attn(self.adaln_attn(x, cond), mask=mask))
        x = x + self.conv(self.adaln_conv(x, cond), mask=mask)
        x = x + self.ffn(self.adaln_ffn(x, cond))
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x
