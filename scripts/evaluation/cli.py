"""Run the fixed DL3DV benchmark from an installed HiFiNVS release."""

import argparse
import fcntl
import os
import signal
from pathlib import Path

from .assets import default_xfeat_path
from .protocols import MODES, protocol, source_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("da3_480p", "pi3_480p", "vggt_480p", "da3_960p"), required=True
    )
    parser.add_argument("--resolution", type=int, choices=(448, 480, 960))
    parser.add_argument("--views", type=int, choices=(8, 16, 32), nargs="+", default=[8])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--weights_root", type=Path, required=True)
    parser.add_argument("--backbones_root", type=Path, required=True)
    parser.add_argument("--xfeat_weights", type=Path)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument(
        "--scene_count", type=int, default=140, help="Number of scenes to evaluate (default: 140)"
    )
    args = parser.parse_args()
    args.resolution = args.resolution or (960 if args.model == "da3_960p" else 480)
    args.gpus = [int(x) for x in args.gpus.split(",")]
    if any(gpu < 0 for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU IDs must be distinct")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        devices = [device.strip() for device in visible.split(",")]
        if any(not d or d == "-1" for d in devices) or any(
            gpu < 0 or gpu >= len(devices) for gpu in args.gpus
        ):
            parser.error("GPU IDs must index devices available in CUDA_VISIBLE_DEVICES")
        if len(set(devices)) != len(devices):
            parser.error("CUDA_VISIBLE_DEVICES contains duplicate devices")
        args.gpus = [devices[gpu] for gpu in args.gpus]
    if args.scene_count <= 0 or args.scene_start < 0 or args.scene_start + args.scene_count > 140:
        parser.error("The requested scene range must be within [0, 140)")
    for key in ("data_root", "weights_root", "backbones_root"):
        path = getattr(args, key).expanduser().resolve()
        if not path.is_dir():
            parser.error(f"Missing directory: {path}")
        setattr(args, key, path)
    args.output = args.output.expanduser().resolve()
    args.auto_xfeat = args.xfeat_weights is None
    if args.auto_xfeat:
        args.xfeat_weights = default_xfeat_path(args.backbones_root)
    else:
        args.xfeat_weights = args.xfeat_weights.expanduser().resolve()
        if any(m != "gt" for m in args.modes) and not args.xfeat_weights.is_file():
            parser.error(f"Missing XFeat weights: {args.xfeat_weights}")
    identity = source_identity()
    indices = list(range(args.scene_start, args.scene_start + args.scene_count))
    jobs = []
    for views in dict.fromkeys(args.views):
        samples, record = protocol(args.model, views, args.resolution, identity)
        record["inputs"] = {
            "data_root": str(args.data_root),
            "weights_root": str(args.weights_root),
            "backbones_root": str(args.backbones_root),
            "xfeat_weights": str(args.xfeat_weights),
        }
        # Docker mount destinations stay fixed when the host inputs change.
        for key in ("data_root", "weights_root", "backbones_root", "xfeat_weights"):
            host_path = os.environ.get(f"HIFINVS_HOST_{key.upper()}")
            if host_path:
                record["inputs"][f"host_{key}"] = host_path
        jobs.append((views, samples, record, indices))
    print(
        "[evaluation-start]",
        args.model,
        args.resolution,
        args.views,
        args.modes,
        f"scenes={len(indices)} start={indices[0]}",
        flush=True,
    )

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    from .runner import run

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, jobs)
    print("[evaluation-complete]", args.output / "overall.json", flush=True)
    print("[run-complete]", flush=True)


if __name__ == "__main__":
    main()
