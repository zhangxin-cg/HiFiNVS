"""Distribute scenes across GPUs and load the model once per worker."""

import multiprocessing as mp
import os
import random
import time

from .assets import load_lpips, prepare_xfeat
from .results import collect, read_scene


def worker(args, jobs, rank, count, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    pending = []
    for views, samples, protocol, indices in jobs:
        for index in indices[rank::count]:
            path = args.output / f"{views}v" / f"{index:03d}.json"
            row = read_scene(path, samples[index], protocol)
            if any(mode not in row["modes"] for mode in args.modes):
                pending.append((samples[index], row, path))
    if not pending:
        print(
            f"[skip-complete] GPU={gpu} all requested scenes complete",
            flush=True,
        )
        return

    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation")

    from hifinvs.weights.loader import load_model
    from hifinvs.weights.registry import get_model_spec

    from .dl3dv import evaluate_scene
    from .target_pose.xfeat import XFeatMatcher

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    use_xfeat = any(mode != "gt" for mode in args.modes)
    if use_xfeat and args.auto_xfeat:
        prepare_xfeat(args.xfeat_weights)
    backbone = {
        "da3": "DA3NESTED-GIANT-LARGE-1.1",
        "pi3": "pi3/model.safetensors",
        "vggt": "vggt/model.pt",
    }[get_model_spec(args.model).backbone]
    print(f"[model-load-start] {args.model} GPU={gpu}", flush=True)
    model = load_model(
        args.model,
        weights=args.weights_root,
        backbone_checkpoint=args.backbones_root / backbone,
        resnet_checkpoint=args.backbones_root / "resnet18/resnet18-f37072fd.pth",
        device="cuda:0",
    )
    metric = load_lpips(args.backbones_root).cuda()
    matcher = XFeatMatcher(args.xfeat_weights) if use_xfeat else None
    print(f"[model-load-complete] {args.model} GPU={gpu}", flush=True)
    for sample, row, path in pending:
        print("[scene-start]", row["protocol"]["source_views"], sample["scene"], flush=True)
        evaluate_scene(
            model, metric, matcher, sample, row, args.modes, args.data_root, args.resolution, path
        )
    print(f"[worker-complete] GPU={gpu}", flush=True)


def run(args, jobs):
    processes = []
    context = mp.get_context("spawn")
    try:
        for rank, gpu in enumerate(args.gpus):
            process = context.Process(target=worker, args=(args, jobs, rank, len(args.gpus), gpu))
            process.start()
            processes.append(process)
        while any(p.is_alive() for p in processes):
            if any(p.exitcode not in (None, 0) for p in processes):
                raise RuntimeError("An evaluation worker failed; see its error above")
            time.sleep(0.2)
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError("An evaluation worker failed")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
    print("[collection-start]", flush=True)
    collect(args.output, jobs, args.modes)
    print("[collection-complete]", flush=True)
