# Source and weight licenses

The [MIT License](../LICENSE) applies to the original HiFiNVS code. The [HiFiNVS checkpoints](https://huggingface.co/ZZzhangxin/HiFiNVS) are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Third-party code

| Included code | Source and applicable notice |
|---|---|
| `third_party/depth_anything_3/` | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), Apache 2.0; see `DA3-Apache-2.0.txt`. Meta/DINOv2 notices remain in their files. |
| `third_party/pi3/` | [Pi3](https://github.com/yyfz/Pi3), BSD 3-Clause at repository level, with Apache and Naver CC BY-NC-SA components; see [PI3-NOTICE.md](PI3-NOTICE.md). The π³ camera head is obtained separately from the upstream repository. |
| `third_party/vggt/` | [VGGT](https://github.com/facebookresearch/vggt), custom VGGT License; see `VGGT-License.txt` and the retained per-file notices. |
| `third_party/xfeat/` | [XFeat](https://github.com/verlab/accelerated_features), Apache 2.0; see `XFEAT-LICENSE.txt`. Local changes adapt package imports and checkpoint loading. |
| `third_party/wheels/gsplat-1.5.2-py3-none-any.whl` | [gsplat](https://github.com/nerfstudio-project/gsplat), Apache 2.0. The wheel retains gsplat's `LICENSE` and [GLM](https://github.com/g-truc/glm)'s `copying.txt`. |
| Focal-estimation functions in `src/geometry/focal.py` | Adapted from [MoGe geometry_torch.py](https://github.com/microsoft/MoGe/blob/main/moge/utils/geometry_torch.py) and [geometry_numpy.py](https://github.com/microsoft/MoGe/blob/main/moge/utils/geometry_numpy.py), Copyright Microsoft Corporation, MIT. Local changes consolidate helpers, remove unrelated routines and rename variables. `MOGE-LICENSE.txt` preserves the full upstream license file, including its separate Apache notice for DINOv2. |

[Source snapshots and checksums](../third_party/sources.lock.json) identify the bundled files.

## Downloaded checkpoints

HiFiNVS checkpoints include fine-tuned depth heads. Download the matching backbone separately.

| Selected foundation model | Published weight terms |
|---|---|
| [DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | CC BY-NC 4.0 |
| [Pi3](https://huggingface.co/yyfz233/Pi3) | CC BY-NC 4.0, per the [upstream README](https://github.com/yyfz/Pi3#-license) |
| [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) | CC BY-NC 4.0 |

The [DL3DV benchmark](https://huggingface.co/datasets/hwjiang/DL3DV-benchmark-preprocessed) is distributed separately. The repository includes view indices only.
