import torch
from torch import nn


class CrossAttentionReadBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        all_invalid = None
        if key_padding_mask is not None:
            all_invalid = key_padding_mask.all(dim=1)
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_invalid, 0] = False
        out, _ = self.attn(qn, kvn, kvn, key_padding_mask=key_padding_mask, need_weights=False)
        if all_invalid is not None:
            out = out.masked_fill(all_invalid[:, None, None], 0.0)
        q = q + out
        return q + self.ffn(self.norm_ffn(q))
