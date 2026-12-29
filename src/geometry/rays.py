"""World rays without expanding inverse camera matrices per pixel."""

import torch


def compact_world_rays(coordinates, extrinsics, intrinsics):
    """Invert broadcast camera matrices before, rather than after, expansion."""
    index = tuple(
        slice(0, 1) if stride == 0 else slice(None) for stride in intrinsics.stride()[:-2]
    )
    k_inv = intrinsics[index].float().inverse().to(intrinsics.dtype)
    uv1 = torch.cat((coordinates, torch.ones_like(coordinates[..., :1])), dim=-1)
    directions = (k_inv @ uv1.to(intrinsics.dtype).unsqueeze(-1)).squeeze(-1)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    index = tuple(
        slice(0, 1) if stride == 0 else slice(None) for stride in extrinsics.stride()[:-2]
    )
    c2w = extrinsics[index]
    # Preserve the original homogeneous-vector multiplication and normalization.
    vectors = torch.cat((directions, torch.zeros_like(directions[..., :1])), dim=-1)
    directions = (c2w @ vectors.unsqueeze(-1)).squeeze(-1)[..., :3]
    origins = c2w[..., :3, 3].expand_as(directions)
    return origins, directions


def view_ray9(camera, intrinsics, uv, height, width):
    rotation = camera[:3, :3].T
    center = -rotation @ camera[:3, 3:4]
    c2w = torch.cat((torch.cat((rotation, center), dim=1), camera[3:4]), dim=0)
    k = intrinsics / intrinsics.new_tensor([width, height, 1.0]).view(3, 1)
    origins, directions = compact_world_rays(uv, c2w[None, None], k[None, None])
    return torch.cat((origins, directions, torch.cross(origins, directions, dim=-1)), dim=-1)
