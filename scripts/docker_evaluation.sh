#!/usr/bin/env bash
set -euo pipefail
: "${DL3DV_ROOT:?Set DL3DV_ROOT to the preprocessed DL3DV directory}"
: "${OURS_WEIGHTS:?Set OURS_WEIGHTS to the HiFiNVS checkpoint directory}"
: "${BACKBONES_ROOT:?Set BACKBONES_ROOT to the foundation checkpoints}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a writable result directory}"
mkdir -p "$OUTPUT_ROOT/cache"
data="$(cd "$DL3DV_ROOT" && pwd -P)"
weights="$(cd "$OURS_WEIGHTS" && pwd -P)"
backbones="$(cd "$BACKBONES_ROOT" && pwd -P)"
output="$(cd "$OUTPUT_ROOT" && pwd -P)"
exec docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES --ipc=host --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$data,dst=/data,readonly" \
  --mount "type=bind,src=$weights,dst=/weights,readonly" \
  --mount "type=bind,src=$backbones,dst=/backbones,readonly" \
  --mount "type=bind,src=$output,dst=/output" \
  -e HIFINVS_HOST_DATA_ROOT="$data" \
  -e HIFINVS_HOST_WEIGHTS_ROOT="$weights" \
  -e HIFINVS_HOST_BACKBONES_ROOT="$backbones" \
  -e TORCH_EXTENSIONS_DIR=/output/cache/extensions \
  -e XDG_CACHE_HOME=/output/cache/xdg \
  "${HIFINVS_IMAGE:-hifinvs:cu128}" \
  bash scripts/evaluation.sh --data_root /data --weights_root /weights \
  --backbones_root /backbones --output /output "$@"
