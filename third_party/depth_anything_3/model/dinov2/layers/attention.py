# Modified by HiFiNVS for source and target view attention.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging
import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger("dinov2")


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,  # use F.scaled_dot_product_attention or not
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def forward(
        self,
        x: Tensor,
        pos=None,
        attn_mask=None,
        source_token_count: int | None = None,
    ) -> Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None and pos is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        if self.fused_attn:
            dropout_p = self.attn_drop.p if self.training else 0.0
            if source_token_count is not None:
                if attn_mask is not None:
                    raise ValueError("source_token_count and attn_mask are mutually exclusive")
                if self.training or dropout_p != 0.0:
                    raise RuntimeError("split source-target SDPA is inference-only")
                source_token_count = int(source_token_count)
                if not 0 < source_token_count < N:
                    raise ValueError(
                        f"source_token_count must be in (0, {N}), got {source_token_count}"
                    )
                # Exact factorization of the source-only visibility mask:
                # source queries attend to source keys; target queries attend to all keys.
                source_out = F.scaled_dot_product_attention(
                    q[:, :, :source_token_count],
                    k[:, :, :source_token_count],
                    v[:, :, :source_token_count],
                    dropout_p=0.0,
                )
                target_out = F.scaled_dot_product_attention(
                    q[:, :, source_token_count:],
                    k,
                    v,
                    dropout_p=0.0,
                )
                x = torch.cat([source_out, target_out], dim=2)
            else:
                # Legacy dense-mask implementation. Keep this path unchanged for
                # training and for evals that do not explicitly opt into split SDPA.
                attn_mask_in = attn_mask
                if attn_mask_in is not None:
                    if attn_mask_in.ndim == 3:
                        attn_mask_in = attn_mask_in[:, None, :, :]
                    if not torch.is_floating_point(attn_mask_in):
                        attn_mask_in = attn_mask_in.bool()
                x = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    dropout_p=dropout_p,
                    attn_mask=attn_mask_in,
                )
        else:
            if attn_mask is not None or source_token_count is not None:
                raise RuntimeError(
                    "attn_mask/source_token_count are only supported when fused_attn=True"
                )
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def _forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )

        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
