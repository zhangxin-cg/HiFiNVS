"""HiFiNVS checkpoint pairs, tensor counts and checksums."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    backbone: str
    resolution: tuple[int, int]
    attention: str
    nvs_file: str
    nvs_bytes: int
    nvs_sha256: str
    nvs_tensors: int
    architecture: str
    camera_file: str
    camera_bytes: int
    camera_sha256: str
    camera_tensors: int = 145
    camera_architecture: str = "0b683bde6a57e23b59b3e52c559c3b8d363664ebf8f8732df6f087bfd780edfe"


MODEL_SPECS = {
    "da3_480p": ModelSpec(
        model_id="da3_480p",
        backbone="da3",
        resolution=(480, 270),
        attention="split_sdpa",
        nvs_file="da3_480p_nvs.safetensors",
        nvs_bytes=783_722_768,
        nvs_sha256="f296ddb479603ec47aeda9c25b748b1220147f06facf6b6048000c1d79f6e693",
        nvs_tensors=300,
        architecture="6bbfe801b546ff446f2926cf8fdcf6e44265f70502e364dffde35f843221aa0c",
        camera_file="da3_480p_cam_refiner.pt",
        camera_bytes=26_959_261,
        camera_sha256="46fa9ad15ebf0f8df87a968d79efe6e4992c5b883f1454827c07ca87d03573dc",
    ),
    "vggt_480p": ModelSpec(
        model_id="vggt_480p",
        backbone="vggt",
        resolution=(480, 270),
        attention="dense_mask",
        nvs_file="vggt_480p_nvs.safetensors",
        nvs_bytes=814_531_400,
        nvs_sha256="d354d70101d84947dc0d1e8e521c94b14b1eb9b0be5ad2894205390bd1c8e977",
        nvs_tensors=204,
        architecture="395715eefd008b05367096b82068d7cc5db60082aa77f7a73a0a7589d3b967bd",
        camera_file="vggt_480p_cam_refiner.pt",
        camera_bytes=26_959_261,
        camera_sha256="185a76ceb5e6d388d3fb207f3d9233fd7e99200d8e966bd14c1f894d080daf88",
    ),
    "pi3_480p": ModelSpec(
        model_id="pi3_480p",
        backbone="pi3",
        resolution=(480, 270),
        attention="dense_mask",
        nvs_file="pi3_480p_nvs.safetensors",
        nvs_bytes=950_958_992,
        nvs_sha256="e21d50f90b22b63e25e668bbf28cb1556c674098cc1fa90eb1bdded2cbd0f038",
        nvs_tensors=212,
        architecture="f6c7ddc99383fda06f6d9b29ae63239cc2b8030290561c3e4438204862d283bd",
        camera_file="pi3_480p_cam_refiner.pt",
        camera_bytes=26_959_261,
        camera_sha256="a05ca81b82b1317a8a6d1f1cfbd181464d6dbc7e617fca34405521fe33f7a5cb",
    ),
    "da3_960p": ModelSpec(
        model_id="da3_960p",
        backbone="da3",
        resolution=(960, 540),
        attention="split_sdpa",
        nvs_file="da3_960p_nvs.safetensors",
        nvs_bytes=783_722_768,
        nvs_sha256="03d9881f3491cf6efc83abbc34eb5c9901622861e412a9d1e2d19acf2ca6b0bc",
        nvs_tensors=300,
        architecture="6bbfe801b546ff446f2926cf8fdcf6e44265f70502e364dffde35f843221aa0c",
        camera_file="da3_960p_cam_refiner.pt",
        camera_bytes=26_959_261,
        camera_sha256="b9a83d8c2f77e97ca7729778ca4a120706a6a4add8a6fa85c6e9d344f3edbb6a",
    ),
}


def get_model_spec(model_id: str) -> ModelSpec:
    try:
        return MODEL_SPECS[model_id]
    except KeyError as exc:
        supported = ", ".join(MODEL_SPECS)
        raise ValueError(f"Unknown model {model_id!r}; choose one of: {supported}") from exc
