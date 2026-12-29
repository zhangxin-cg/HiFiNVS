"""Fixed reprojection-patch graph and TransformerConv refiner."""

from __future__ import annotations

import torch
import torch.nn as nn

from .frame_attention import FrameAttentionMixer

try:
    from torch_geometric import EdgeIndex
    from torch_geometric.nn.conv import TransformerConv
    from torch_geometric.utils import sort_edge_index
except Exception as _pyg_exc:
    EdgeIndex = None
    TransformerConv = None
    sort_edge_index = None
    _PYG_IMPORT_ERROR = _pyg_exc
else:
    _PYG_IMPORT_ERROR = None


def build_knn_edge_index(
    knn_idx: torch.Tensor,
    knn_valid: torch.Tensor | None = None,
) -> "EdgeIndex":
    if EdgeIndex is None or sort_edge_index is None:
        raise ImportError(
            "torch_geometric.EdgeIndex is required for TransformerConv."
        ) from _PYG_IMPORT_ERROR
    if knn_idx.ndim != 3:
        raise ValueError(f"Expected knn_idx [B,N,K], got {tuple(knn_idx.shape)}")
    b, n, k = knn_idx.shape
    if knn_valid is not None and knn_valid.shape != knn_idx.shape:
        raise ValueError(
            f"knn_valid shape mismatch: expected {tuple(knn_idx.shape)}, got {tuple(knn_valid.shape)}"
        )
    device = knn_idx.device
    base = torch.arange(b, device=device, dtype=knn_idx.dtype).view(b, 1, 1) * n
    src = (knn_idx + base).reshape(-1)
    dst = (
        (
            torch.arange(b, device=device, dtype=knn_idx.dtype).view(b, 1, 1) * n
            + torch.arange(n, device=device, dtype=knn_idx.dtype).view(1, n, 1)
        )
        .expand(-1, -1, k)
        .reshape(-1)
    )
    if knn_valid is not None:
        mask = knn_valid.reshape(-1)
        src = src[mask]
        dst = dst[mask]
    edge_index_tensor = torch.stack([src.long(), dst.long()], dim=0)
    edge_index_tensor = sort_edge_index(edge_index_tensor, num_nodes=b * n, sort_by_row=True)
    edge_index = EdgeIndex(
        edge_index_tensor,
        sparse_size=(b * n, b * n),
        sort_order="row",
    )
    return edge_index.validate()


class TransformerKNNLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        if TransformerConv is None:
            raise ImportError(
                "torch_geometric TransformerConv is required for RGGA."
            ) from _PYG_IMPORT_ERROR
        self.num_heads = 8 if dim % 8 == 0 else 1
        self.out_per_head = dim // self.num_heads
        self.norm = nn.LayerNorm(dim)
        self.conv = TransformerConv(
            in_channels=dim,
            out_channels=self.out_per_head,
            heads=self.num_heads,
            concat=True,
            beta=False,
            dropout=0.0,
            edge_dim=None,
            bias=True,
            root_weight=False,
        )
        self.conv.lin_skip.requires_grad_(False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4, bias=True),
            nn.GELU(),
            nn.Linear(dim * 4, dim, bias=True),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        batch, nodes, channels = x.shape
        x_flat = self.norm(x).reshape(batch * nodes, channels)
        aggregate = self.conv(x=x_flat, edge_index=edge_index).reshape(batch, nodes, channels)
        x = x + aggregate
        return x + self.ffn(x)


class RelationKNNTower(nn.Module):
    def __init__(self, dim: int = 1024) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerKNNLayer(dim) for _ in range(2)])
        self.frame_blocks = nn.ModuleList(
            [FrameAttentionMixer(dim=dim, num_heads=8, mlp_ratio=4.0) for _ in range(2)]
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        knn_idx: torch.Tensor,
        knn_valid: torch.Tensor,
        patches_per_view: int,
    ) -> torch.Tensor:
        edge_index = build_knn_edge_index(knn_idx, knn_valid=knn_valid)
        output = x
        for layer, frame_block in zip(self.layers, self.frame_blocks):
            output = layer(output, edge_index=edge_index)
            output = frame_block(output, patches_per_view=patches_per_view)
        return output
