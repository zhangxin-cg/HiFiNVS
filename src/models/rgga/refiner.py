"""Fixed four-level reprojection-graph feature refiner."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .graph import build_reprojection_patch_graph
from .graph_attention import RelationKNNTower
from .scaffold import build_patch_subpoint_scaffold
from .writeback import TokenWriteBack


@dataclass
class LayerTokenItem:
    layer_index: int
    full_tokens: torch.Tensor
    patch_tokens: torch.Tensor


class DualScaleGeometryRefiner(nn.Module):
    """RGGA feature refinement shared by the NVS heads."""

    def __init__(self, token_dim: int):
        super().__init__()
        self.query_chunk = 4096
        self.patch_size = 14
        self.selected_layers = (0, 1, 2, 3)
        self.layer_projs = nn.ModuleList(
            [nn.Linear(token_dim, 512, bias=False) for _ in self.selected_layers]
        )
        self.fuse = nn.Sequential(
            nn.Linear(4 * 512, 1024, bias=True),
            nn.GELU(),
            nn.Linear(1024, 1024, bias=True),
        )
        self.knn = RelationKNNTower(dim=1024)
        self.writeback = TokenWriteBack(
            token_dim=token_dim,
            shared_dim=1024,
            num_layers=len(self.selected_layers),
        )

    def forward(
        self,
        *,
        layer_items: list[LayerTokenItem],
        depth_for_graph: torch.Tensor,
        extrinsics_w2c: torch.Tensor,
        intrinsics: torch.Tensor,
        image_h: int,
        image_w: int,
    ) -> list[tuple[int, torch.Tensor]]:
        if len(layer_items) < 4:
            raise ValueError(f"Expected four feature levels, got {len(layer_items)}")
        selected = [layer_items[index] for index in self.selected_layers]
        batch, views, _, token_dim = selected[0].full_tokens.shape
        crop_h = (int(image_h) // self.patch_size) * self.patch_size
        crop_w = (int(image_w) // self.patch_size) * self.patch_size
        patch_h = crop_h // self.patch_size
        patch_w = crop_w // self.patch_size
        patches_per_view = patch_h * patch_w
        patch_tokens = [item.patch_tokens[:, : views * patches_per_view] for item in selected]
        compressed = [
            projection(tokens) for projection, tokens in zip(self.layer_projs, patch_tokens)
        ]
        fused = self.fuse(torch.cat(compressed, dim=-1))

        with torch.no_grad():
            scaffold = build_patch_subpoint_scaffold(
                depth=depth_for_graph,
                extrinsics_w2c=extrinsics_w2c,
                intrinsics=intrinsics,
                image_h=image_h,
                image_w=image_w,
                patch_size=self.patch_size,
                subgrid=7,
                crop_h=crop_h,
                crop_w=crop_w,
            )
            knn_idx, knn_valid = build_reprojection_patch_graph(
                subpoints=scaffold.points,
                subpoint_valid=scaffold.valid,
                subpoint_normals=scaffold.normals,
                subpoint_normal_valid=scaffold.normal_valid,
                depth=depth_for_graph,
                extrinsics_w2c=extrinsics_w2c,
                intrinsics=intrinsics,
                num_views=views,
                ph=patch_h,
                pw=patch_w,
                crop_h=crop_h,
                crop_w=crop_w,
                max_neighbors=48,
                depth_rel_thresh=0.1,
                min_coverage=0.1,
                normal_min_cos=0.0,
                include_same_view=False,
                query_chunk=self.query_chunk,
            )
        refined = self.knn(
            fused,
            knn_idx=knn_idx,
            knn_valid=knn_valid,
            patches_per_view=patches_per_view,
        )
        written = self.writeback(patch_tokens, refined)
        output = []
        for item, new_patch_tokens in zip(selected, written):
            new_patch_tokens = new_patch_tokens.view(batch, views, patches_per_view, token_dim)
            output.append(
                (
                    item.layer_index,
                    torch.cat(
                        [
                            new_patch_tokens,
                            item.full_tokens[:, :, patches_per_view:, :],
                        ],
                        dim=2,
                    ),
                )
            )
        return output
