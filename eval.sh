#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$repo/scripts/eval_args.sh"
parse_eval_args "$@"

xfeat_arg=()
if [[ -n ${XFEAT_WEIGHTS:-} ]]; then
    xfeat_arg=(--xfeat_weights "$XFEAT_WEIGHTS")
fi
export MAX_JOBS="${MAX_JOBS:-4}"

exec bash "$repo/scripts/evaluation.sh" \
    --model "$eval_model" --resolution "$eval_resolution" --gpus "$eval_gpus" \
    --views 8 16 32 --data_root "${eval_data_root:-${DL3DV_ROOT:-$repo/data/dl3dv_benchmark}}" \
    --weights_root "${OURS_WEIGHTS:-$repo/weights}" \
    --backbones_root "${BACKBONES_ROOT:-$repo/backbones}" \
    --output "${OUTPUT_ROOT:-$repo/results/$eval_preset}" \
    ${xfeat_arg[@]+"${xfeat_arg[@]}"} ${eval_options[@]+"${eval_options[@]}"}
