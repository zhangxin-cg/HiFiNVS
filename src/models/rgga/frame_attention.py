from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


class FlashSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).transpose(1, 3)
        q, k, v = (qkv[:, :, i] for i in range(3))
        if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
            try:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    out = scaled_dot_product_attention(q, k, v)
            except RuntimeError:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    out = scaled_dot_product_attention(q, k, v)
        else:
            out = scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class FrameAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(dim * float(mlp_ratio))
        self.norm1 = nn.LayerNorm(dim)
        self.attn = FlashSelfAttention(dim=dim, num_heads=num_heads, qkv_bias=True, proj_bias=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class FrameAttentionMixer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.block = FrameAttentionBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, patches_per_view: int) -> torch.Tensor:
        if patches_per_view <= 0:
            raise ValueError(f"patches_per_view must be positive, got {patches_per_view}")
        b, total_patches, c = x.shape
        if total_patches % patches_per_view != 0:
            raise ValueError(
                f"Token count {total_patches} is not divisible by patches_per_view={patches_per_view}"
            )
        num_views = total_patches // patches_per_view
        frame_tokens = x.reshape(b * num_views, patches_per_view, c)
        frame_tokens = self.block(frame_tokens)
        return frame_tokens.reshape(b, total_patches, c)
