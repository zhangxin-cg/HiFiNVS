# Shared model presets for the native and Docker entrypoints.
parse_eval_args() {
    if [[ $# -eq 0 || $1 == --help || $1 == -h ]]; then
        cat <<EOF
Usage: bash $(basename "$0") MODEL [GPU_IDS] [options]

Models: da3_960p, da3_480p, pi3_480p, vggt_480p,
        da3_448p, pi3_448p, vggt_448p
GPU_IDS indexes visible devices (default: 0). For multiple GPUs use e.g. 0,1.
Use --data_root PATH to select the DL3DV benchmark (overrides DL3DV_ROOT).

By default, run DL3DV for all 140 scenes, 8/16/32 input views, and
GT, backbone and refined cameras. Options include --views and --modes.
EOF
        if [[ $# -eq 0 ]]; then
            exit 2
        fi
        exit 0
    fi

    eval_preset=$1
    shift
    case "$eval_preset" in
        da3_960p) eval_model=da3_960p; eval_resolution=960 ;;
        da3_480p|pi3_480p|vggt_480p) eval_model=$eval_preset; eval_resolution=480 ;;
        da3_448p|pi3_448p|vggt_448p) eval_model=${eval_preset%448p}480p; eval_resolution=448 ;;
        *)
            echo "Unknown model preset: $eval_preset. See --help." >&2
            exit 2
            ;;
    esac

    eval_gpus=0
    if [[ $# -gt 0 && $1 != -* ]]; then
        eval_gpus=$1
        shift
    fi
    if [[ ! $eval_gpus =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "GPU IDs must be comma-separated integers, for example 0 or 0,1." >&2
        exit 2
    fi
    eval_data_root=""
    eval_options=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --data_root)
                if [[ $# -lt 2 || -z ${2:-} || ${2:-} == -* ]]; then
                    echo "Expected a dataset path after --data_root." >&2
                    exit 2
                fi
                eval_data_root=$2
                shift 2
                ;;
            --data_root=*)
                eval_data_root=${1#*=}
                if [[ -z $eval_data_root ]]; then
                    echo "Expected a dataset path after --data_root=." >&2
                    exit 2
                fi
                shift
                ;;
            *)
                eval_options+=("$1")
                shift
                ;;
        esac
    done
}
