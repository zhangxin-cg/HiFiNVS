from __future__ import annotations

import torch
import torch.nn as nn


class TokenWriteBack(nn.Module):
    def __init__(self, token_dim: int, shared_dim: int, num_layers: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            [
                nn.Linear(token_dim + shared_dim, token_dim, bias=True)
                for _ in range(int(num_layers))
            ]
        )
        for layer in self.heads:
            self._init_fuse(layer, token_dim, shared_dim)

    @staticmethod
    def _init_fuse(layer: nn.Linear, token_dim: int, shared_dim: int) -> None:
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.zero_()
            eye = torch.eye(token_dim, device=layer.weight.device, dtype=layer.weight.dtype)
            layer.weight[:, :token_dim] = eye
            layer.weight[:, token_dim : token_dim + shared_dim].normal_(mean=0.0, std=1e-3)

    def forward(
        self,
        layer_tokens: list[torch.Tensor],
        shared_feat: torch.Tensor,
    ) -> list[torch.Tensor]:
        if len(layer_tokens) != len(self.heads):
            raise ValueError(
                f"Expected {len(self.heads)} layer token tensors, got {len(layer_tokens)}"
            )
        return [
            head(torch.cat([tokens, shared_feat], dim=-1))
            for head, tokens in zip(self.heads, layer_tokens)
        ]
