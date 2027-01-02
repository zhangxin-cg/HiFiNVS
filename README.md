<h2 align="center">HiFiNVS: High-Fidelity Novel&nbsp;View&nbsp;Synthesis from&nbsp;Unposed&nbsp;Images</h2>

<p align="center">
  Xin&nbsp;Zhang<sup>1</sup> · Anpei&nbsp;Chen<sup>2</sup> · Jincheng&nbsp;Xiong<sup>1</sup> ·
  Pinxuan&nbsp;Dai<sup>1</sup> · Zhanhua&nbsp;Zhang<sup>3</sup> · Shuaiying&nbsp;Hou<sup>1</sup>&nbsp;·&nbsp;Weiwei&nbsp;Xu<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>&nbsp;State Key Laboratory Of CAD&amp;CG, Zhejiang&nbsp;University<br>
  <sup>2</sup>&nbsp;Westlake&nbsp;University &nbsp; <sup>3</sup>&nbsp;Geely
</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.44226">Paper</a> &nbsp;|&nbsp;
  <a href="https://zhangxin-cg.github.io/hifinvs/">Project&nbsp;Page</a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/ZZzhangxin/HiFiNVS">Models</a>
</h3>

HiFiNVS reconstructs a 3D Gaussian scene from unposed images and renders novel views. Its feed-forward pipeline refines the estimated cameras using rendering feedback.

[![HiFiNVS pipeline](assets/pipeline.png)](assets/pipeline.png)

## Installation

Run all commands from the repository root on Linux with an NVIDIA GPU and a CUDA 12.8-compatible driver.

Evaluation automatically downloads and caches the VGG weights for LPIPS and the XFeat weights for target-pose alignment on first use.

For π³ only, fetch its [camera head](licenses/PI3-NOTICE.md) before installing with Conda or building the Docker image.

```bash
head_file=third_party/pi3/models/layers/camera_head.py
curl -fsSL https://raw.githubusercontent.com/yyfz/Pi3/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/pi3/models/layers/camera_head.py -o "$head_file"
echo "ba56e66e2932b5d28dd072a1cec91b3d44360cfbb0c41762bb2cc77fbf8a23a3  $head_file" | sha256sum -c -
```

### Conda

Install a C++ compiler and the CUDA 12.8 Toolkit (`nvcc`) to build gsplat on the first run.

```bash
conda create -n hifinvs python=3.12 pip
conda activate hifinvs
python -m pip install -r requirements.txt
```

Set `CUDA_HOME` if the CUDA 12.8 Toolkit is installed in a non-default location.

### Docker

Requires Docker and NVIDIA Container Toolkit.

```bash
docker build -t hifinvs:cu128 .
docker run --rm -it --gpus all -u "$(id -u):$(id -g)" \
  -e HOME=/opt/hifinvs/results -v "$PWD:/opt/hifinvs" hifinvs:cu128
```

For external data, insert `-v /path/to/data:/data:ro` before the image name `hifinvs:cu128`. Use `/data` inside the container.

## Model weights

Download both checkpoints for one model from [Hugging Face](https://huggingface.co/ZZzhangxin/HiFiNVS/tree/main) and save them in `weights/`. Start with `da3_960p`.

| Model | Checkpoints |
|---|---|
| `da3_960p` | [NVS](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/da3_960p_nvs.safetensors?download=true) · [Camera Refiner](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/da3_960p_cam_refiner.pt?download=true) |
| `da3_480p` | [NVS](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/da3_480p_nvs.safetensors?download=true) · [Camera Refiner](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/da3_480p_cam_refiner.pt?download=true) |
| `pi3_480p` | [NVS](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/pi3_480p_nvs.safetensors?download=true) · [Camera Refiner](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/pi3_480p_cam_refiner.pt?download=true) |
| `vggt_480p` | [NVS](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/vggt_480p_nvs.safetensors?download=true) · [Camera Refiner](https://huggingface.co/ZZzhangxin/HiFiNVS/resolve/95f89e772a931ba34a4c2f837361b75b033f1185/vggt_480p_cam_refiner.pt?download=true) |

Download the corresponding backbone and ResNet-18.

- Save DA3's `config.json` and `model.safetensors` in `backbones/DA3NESTED-GIANT-LARGE-1.1/`. [DA3 files](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1/tree/b2359bdf726fb44ef62acca04d629dcf158053e7)
- Save the π³ (`pi3`) weights as `backbones/pi3/model.safetensors`. [π³ files](https://huggingface.co/yyfz233/Pi3/tree/b1a2678bfcdc34b4d3b4b199ea959629782106ff)
- Save the VGGT weights as `backbones/vggt/model.pt`. [VGGT files](https://huggingface.co/facebook/VGGT-1B/tree/d88e637d32a505f4a64de03f8588547b7f7d3ba6)
- Save ResNet-18 as `backbones/resnet18/resnet18-f37072fd.pth`. [ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth)

## Inference on your images

Pass a folder with at least two images.

```bash
bash infer.sh /path/to/images
```

The default is DA3 at 960 × 540 with camera refinement. Use `--resolution 480` for `da3_480p`, or select `--model_id pi3_480p` or `--model_id vggt_480p` with the matching weights.

Results go to `results/custom/<folder>/<model>/`. Use `--output <new_folder>` for another run.

- `trajectory.mp4` renders a smooth path through the refined cameras in filename order.
- `source_views/*.png` shows the input RGB, rendered RGB, and the model's refined depth, from left to right.

## DL3DV evaluation

```bash
bash eval.sh da3_960p --data_root /path/to/dl3dv_benchmark
```

See [data/README.md](data/README.md) for the dataset layout.

Evaluation covers 140 scenes with 8, 16, and 32 input views and three source camera settings — ground truth (`gt`), estimated (`before`), and refined (`after`).

For unposed evaluation (`before` and `after`), we apply evaluation-time pose alignment (EPA) to correct residual target pose errors after Sim(3) alignment, keeping the reconstructed scene fixed.

Each run writes its summary to `results/<preset>/overall.json`.

Use `--views 16 --modes after` for the 16-view refined setting. See the [evaluation protocol](docs/evaluation.md) for subsets, 448p presets, and metrics.

## Citation

```bibtex
@inproceedings{zhang2027hifinvs,
  title  = {{HiFiNVS}: High-Fidelity Novel View Synthesis from Unposed Images},
  author = {Zhang, Xin and Chen, Anpei and Xiong, Jincheng and Dai, Pinxuan and
            Zhang, Zhanhua and Hou, Shuaiying and Xu, Weiwei},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://arxiv.org/abs/2612.44226}
}
```

## License

The original HiFiNVS code is released under the [MIT License](LICENSE). HiFiNVS model weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Third-party components](licenses/README.md) retain their own licenses.

## Related Work

Thanks to the authors of these projects for sharing their work.

- [YoNoSplat: You Only Need One Model for Feedforward 3D Gaussian Splatting](https://botaoye.github.io/yonosplat/)
- [ReSplat: Learning Recurrent Gaussian Splatting](https://haofeixu.github.io/resplat/)
- [Multi-view Pyramid Transformer: Look Coarser to See Broader](https://gynjn.github.io/MVP/)
- [2Xplat: Decoupling Geometry and Appearance Modeling for Feed-Forward 3D Gaussian Splatting](https://hwasikjeong.github.io/2Xplat/)
- [Depth Anything 3: Recovering the Visual Space from Any Views](https://depth-anything-3.github.io/)
