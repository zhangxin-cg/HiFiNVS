"""Atomic scene records and complete, equally weighted scene summaries."""

import json
import math

METRICS = ("psnr", "ssim", "lpips")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_scene(path, sample, protocol):
    if not path.exists():
        return {
            "scene": sample["scene"],
            "source": sample["source"],
            "target": sample["target"],
            "protocol": protocol,
            "modes": {},
        }
    row = json.loads(path.read_text())
    if (
        any(row[k] != sample[k] for k in ("scene", "source", "target"))
        or row["protocol"] != protocol
    ):
        raise ValueError(f"Existing result belongs to another input/protocol: {path}")
    for mode, result in row["modes"].items():
        if mode not in ("gt", "before", "after") or len(result["nvs"]["per_view"]) != 8:
            raise ValueError(f"Incomplete result: {path}")
        if not all(math.isfinite(v[k]) for v in result["nvs"]["per_view"] for k in METRICS):
            raise ValueError(f"Nonfinite result: {path}")
    return row


def collect(output, jobs, modes):
    summaries = {}
    for views, samples, protocol, indices in jobs:
        folder = output / f"{views}v"
        rows = []
        for index in indices:
            path = folder / f"{index:03d}.json"
            row = read_scene(path, samples[index], protocol)
            if any(m not in row["modes"] for m in modes):
                raise RuntimeError(f"Evaluation is incomplete: {path}")
            rows.append(row)
        summary = {
            "complete": True,
            "full_benchmark": len(rows) == 140,
            "num_scenes": len(rows),
            "scene_indices": list(indices),
            "protocol": protocol,
            "modes": {},
        }
        for mode in modes:
            values = [row["modes"][mode] for row in rows]
            summary["modes"][mode] = {
                "nvs": {
                    k: sum(v["nvs"][k + "_mean"] for v in values) / len(values) for k in METRICS
                },
                "pose": None
                if mode == "gt"
                else {
                    k: sum(v["pose"][k] for v in values) / len(values)
                    for k in values[0]["pose"]
                    if k != "pair_count"
                },
            }
        save(folder / "overall.json", summary)
        summaries[str(views)] = summary
        print("[overall]", views, summary["modes"], flush=True)
    save(output / "overall.json", summaries)
