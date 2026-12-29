#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$repo/scripts/eval_args.sh"
parse_eval_args "$@"

data="${eval_data_root:-${DL3DV_ROOT:-$repo/data/dl3dv_benchmark}}"
weights="${OURS_WEIGHTS:-$repo/weights}"
backbones="${BACKBONES_ROOT:-$repo/backbones}"
output="${OUTPUT_ROOT:-$repo/results/$eval_preset}"
cache="${HIFINVS_CACHE_DIR:-$repo/results/.cache/docker}"
for path in "$data" "$weights" "$backbones"; do
    if [[ ! -d $path ]]; then
        echo "Missing input directory: $path" >&2
        exit 2
    fi
done
mkdir -p "$output" "$cache/extensions" "$cache/xdg"
data="$(cd -- "$data" && pwd -P)"
weights="$(cd -- "$weights" && pwd -P)"
backbones="$(cd -- "$backbones" && pwd -P)"
output="$(cd -- "$output" && pwd -P)"
cache="$(cd -- "$cache" && pwd -P)"

xfeat_mount=()
if [[ -n ${XFEAT_WEIGHTS:-} ]]; then
    if [[ ! -f $XFEAT_WEIGHTS ]]; then
        echo "Missing XFeat weights: $XFEAT_WEIGHTS" >&2
        exit 2
    fi
    xfeat="$(cd -- "$(dirname -- "$XFEAT_WEIGHTS")" && pwd -P)/$(basename -- "$XFEAT_WEIGHTS")"
    xfeat_mount=(--mount "type=bind,src=$xfeat,dst=/xfeat.pt,readonly"
        -e XFEAT_WEIGHTS=/xfeat.pt -e HIFINVS_HOST_XFEAT_WEIGHTS="$xfeat")
fi

exec docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES --ipc=host --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$data,dst=/data,readonly" \
    --mount "type=bind,src=$weights,dst=/weights,readonly" \
    --mount "type=bind,src=$backbones,dst=/backbones,readonly" \
    --mount "type=bind,src=$output,dst=/output" \
    --mount "type=bind,src=$cache,dst=/cache" \
    -e DL3DV_ROOT=/data -e OURS_WEIGHTS=/weights -e BACKBONES_ROOT=/backbones \
    -e OUTPUT_ROOT=/output \
    -e TORCH_EXTENSIONS_DIR=/cache/extensions -e XDG_CACHE_HOME=/cache/xdg \
    -e HIFINVS_HOST_DATA_ROOT="$data" -e HIFINVS_HOST_WEIGHTS_ROOT="$weights" \
    -e HIFINVS_HOST_BACKBONES_ROOT="$backbones" \
    ${xfeat_mount[@]+"${xfeat_mount[@]}"} "${HIFINVS_IMAGE:-hifinvs:cu128}" \
    bash eval.sh "$eval_preset" "$eval_gpus" ${eval_options[@]+"${eval_options[@]}"}
