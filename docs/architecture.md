# Architecture

The installed `hifinvs` package maps to `src/`. The DL3DV evaluation runs from `scripts/evaluation/`.

| Location | Responsibility |
|---|---|
| `src/models/backbones/` | Source-only DA3, Pi3 and VGGT adapters |
| `src/models/rgga/` | Geometry scaffold, graph construction, graph/frame attention and feature writeback |
| `src/models/nvs/` | Backbone-specific depth heads, decoder and Gaussian parameter prediction |
| `src/models/camera_refiner/` | Image features, projected evidence, routing, attention and SE(3)/intrinsic updates |
| `src/models/model.py` | Registered model components and their fixed checkpoint-compatible names |
| `src/rendering/` | Renderer interface, gsplat backend and spherical-harmonic operations |
| `src/geometry/` | Rays, projections and focal estimation |
| `src/inference/` | Source encoding, reconstruction orchestration and image CLI |
| `src/weights/` | Model registry, fixed dimensions, strict checkpoint loading and official-asset acquisition |
| `src/datasets/dl3dv/` | DL3DV camera/image reading and resolution-specific preprocessing |
| `scripts/evaluation/` | Protocol, scene runner, target-pose optimization, metrics and results |
| `manifests/` | Fixed 140-scene source/target view selections |
| `third_party/` | Explicitly packaged upstream inference dependencies |

## Reconstruction

The backbone encodes the source views once. RGGA connects patches across views by reprojection and updates their features with graph and frame attention. The NVS head decodes the updated features into Gaussians.

The Camera Refiner uses source-view renderings from the initial Gaussian reconstruction to update the source extrinsics and shared intrinsics. The model then rebuilds the Gaussians with the refined cameras and the same encoded source features.

## Execution

The backbone and learned feature processing use BF16 autocast. The renderer passes FP32 Gaussian parameters and cameras to gsplat. The evaluation code optimizes target poses with the Gaussians held fixed.
