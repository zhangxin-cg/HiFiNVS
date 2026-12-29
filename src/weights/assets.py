"""Download or verify the immutable foundation-model assets used at inference."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from .io import sha256_file

MANIFEST = Path(__file__).with_name("backbone_assets.json")


def verify_asset_file(path: Path, record: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    expected_bytes = record.get("bytes")
    if expected_bytes is not None and path.stat().st_size != int(expected_bytes):
        raise RuntimeError(
            f"Backbone size mismatch for {path}: {path.stat().st_size} != {expected_bytes}"
        )
    actual_sha256 = None
    expected_sha256 = record.get("sha256")
    if expected_sha256 is not None:
        actual_sha256 = sha256_file(path)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(f"Backbone SHA256 mismatch for {path}")
    expected_prefix = record.get("sha256_prefix")
    if expected_prefix is not None:
        actual_sha256 = actual_sha256 or sha256_file(path)
        if not actual_sha256.startswith(expected_prefix):
            raise RuntimeError(f"Backbone SHA256 prefix mismatch for {path}")


def _download_huggingface(asset: dict, destination: Path) -> None:
    from huggingface_hub import hf_hub_download

    for record in asset["files"]:
        path = destination / record["name"]
        if path.is_file():
            verify_asset_file(path, record)
            continue
        hf_hub_download(
            repo_id=asset["repo_id"],
            filename=record["name"],
            revision=asset["revision"],
            local_dir=str(destination),
        )


def _download_url(asset: dict, destination: Path) -> None:
    record = asset["files"][0]
    path = destination / record["name"]
    if path.is_file():
        verify_asset_file(path, record)
        return
    temporary = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(asset["url"], temporary)
    os.replace(temporary, path)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assets = manifest["assets"]
    parser = argparse.ArgumentParser(description="Download or verify HiFiNVS backbone assets.")
    parser.add_argument("--root", type=Path, default=Path("backbones"))
    parser.add_argument(
        "--only",
        nargs="+",
        choices=tuple(assets),
        default=list(assets),
    )
    parser.add_argument("--verify_only", action="store_true")
    args = parser.parse_args()

    total = sum(record.get("bytes", 0) for name in args.only for record in assets[name]["files"])
    print(f"[assets] {', '.join(args.only)}: {total / 1e9:.2f} GB in total", flush=True)

    for name in args.only:
        asset = assets[name]
        destination = args.root.expanduser().resolve() / asset["directory"]
        destination.mkdir(parents=True, exist_ok=True)
        if not args.verify_only:
            if asset["kind"] == "huggingface":
                _download_huggingface(asset, destination)
            elif asset["kind"] == "url":
                _download_url(asset, destination)
            else:
                raise RuntimeError(f"Unknown backbone source kind: {asset['kind']}")
        for record in asset["files"]:
            path = destination / record["name"]
            verify_asset_file(path, record)
            print(f"[backbone-ok] {name} {path}")
    print("[complete] requested backbone assets verified")


if __name__ == "__main__":
    main()
