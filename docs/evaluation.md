# DL3DV evaluation protocol

Each [manifest](../manifests/) specifies 8, 16, or 32 source views and eight target views for each of the same 140 scenes. Pass the [preprocessed benchmark directory](../data/README.md) to `--data_root`.

The 448p presets (`da3_448p`, `pi3_448p`, `vggt_448p`) use the corresponding 480p checkpoints.

## Paths

| Asset | Default | Override |
|---|---|---|
| DL3DV benchmark | `data/dl3dv_benchmark/` | `--data_root` or `DL3DV_ROOT` |
| HiFiNVS checkpoints | `weights/` | `OURS_WEIGHTS` |
| Backbone weights | `backbones/` | `BACKBONES_ROOT` |
| Results | `results/<preset>/` | `OUTPUT_ROOT` |

Inside Docker, pass the mounted path to `eval.sh`. To launch from the host, use `eval_docker.sh` with the host dataset path. It mounts the dataset read-only at `/data`.

LPIPS uses VGG. The `before` and `after` settings also use XFeat for target alignment. Both download automatically on first use. With `eval.sh`, set `TORCH_HOME` to reuse a Torch cache. The host launcher `eval_docker.sh` uses `HIFINVS_CACHE_DIR` (default `results/.cache/docker`). Both support `XFEAT_WEIGHTS` for a local XFeat checkpoint.

## Cameras

| Setting | Reconstruction cameras | Target cameras |
|---|---|---|
| `gt` | GT source cameras/intrinsics aligned by source-only Sim3 | Corresponding GT target cameras/intrinsics; no EPA |
| `before` | Backbone source cameras and shared intrinsics | Initial source-only Sim3 seed, followed by MatchBA-2/EPA-100 |
| `after` | One Camera Refiner update to source extrinsics and shared intrinsics | The same initial Sim3 target seed, followed by MatchBA-2/EPA-100 |

Both estimated-camera settings initialize target poses with the same similarity transform fitted to the initial source cameras. Only target alignment and image metrics use target RGB.

MatchBA performs two geometric refinement rounds. EPA optimizes the eight target poses jointly for 100 Adam steps (MSE, learning rate `1e-4` for rotation and translation). Gaussians and intrinsics stay fixed. We score the final poses.

## Images and metrics

| Protocol | Metric canvas (W × H) | Model canvas (W × H) |
|---|---|---|
| 448p | 448 × 256 | 448 × 252 |
| 480p | 480 × 270 | 476 × 266 |
| 960p | 960 × 540 | 952 × 532 |

The 448p path first resizes to 480 × 270 and center-crops to 448 × 256. For 480p and 960p, original images are independently resized to the model and metric canvases using PIL Lanczos. Renders are resized to the metric canvas with FP32 bicubic interpolation.

We average PSNR, valid-window SSIM and VGG LPIPS over target views, then average across scenes.

For source cameras, we follow the [DA3 pose evaluation](../scripts/evaluation/metrics/pose.py). For world-to-camera matrices `W_i`, the code computes `A_i = W_i @ inv(W_0)` and evaluates `inv(A_i) @ A_j` for each pair. Translation directions are compared up to sign. We report mean angular errors and AUC at 3°, 5°, 15° and 30°.

## Running a subset

```bash
OUTPUT_ROOT=results/check bash eval.sh da3_960p --data_root /path/to/dl3dv_benchmark \
  --scene_start 0 --scene_count 1 --views 16 --modes after
```

GPU indices are relative to `CUDA_VISIBLE_DEVICES` when set. For multiple GPUs, pass a comma-separated list after the preset, e.g. `bash eval.sh da3_960p 0,1 --data_root /path/to/dl3dv_benchmark`.

Rerun the same command to skip completed scenes. Each invocation replaces `overall.json` with a summary of the requested scenes, views and modes. Use a separate `OUTPUT_ROOT` for subsets or changes to the code, model, or dataset. Only a run covering all 140 scenes sets `full_benchmark` to `true`.
