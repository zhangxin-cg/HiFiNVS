# DL3DV benchmark

Pass the root of your preprocessed benchmark as `--data_root`. It should contain the scene directories directly.

```text
dl3dv_benchmark/
└── <scene_id>/
    ├── opencv_cameras.json
    └── images referenced by frames[*].file_path
```

Image paths in `opencv_cameras.json` are relative to the scene directory. Keep the camera entries in their original order because the supplied view manifests index them directly.

To set up the benchmark, download and extract `dl3dv_benchmark.zip` from the [140-scene DL3DV benchmark](https://huggingface.co/datasets/hwjiang/DL3DV-benchmark-preprocessed/tree/9d040c887f89aada56213476087bb6688d880b0a).
