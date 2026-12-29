#!/usr/bin/env bash
set -euo pipefail

if ! command -v hifinvs-infer >/dev/null; then
    echo '[error] hifinvs-infer is unavailable. Activate the HiFiNVS environment and install requirements.txt.' >&2
    exit 1
fi
if [[ $# -gt 0 && $1 != -* ]]; then
    image_dir=$1
    shift
    set -- --image_dir "$image_dir" "$@"
fi
export MAX_JOBS="${MAX_JOBS:-4}"
exec hifinvs-infer "$@"
