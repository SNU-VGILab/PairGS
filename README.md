<div align="center">

# PairGS: Relation-Centric Open-Vocabulary 3D Gaussian Segmentation

### WACV 2027

[Eunsung Cha](https://www.linkedin.com/in/eunsung-cha-7a5b2329a/)<sup>\*</sup> &nbsp;&nbsp;
[Hyunjoon Lee](https://jjoonii.github.io/)<sup>\*</sup> &nbsp;&nbsp;
[Jaesik Park](https://jaesik.info/)<sup>†</sup>

Seoul National University, Republic of Korea

<sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2607.01140-b31b1b.svg)](https://arxiv.org/abs/2607.01140)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg)](https://eunsungcha.github.io/PairGS-web/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffc107.svg)](https://huggingface.co/collections/silca3553/pairgs)

<img src="assets/teaser.jpg" width="100%" alt="PairGS teaser">

</div>

This repository is the official PyTorch implementation of **PairGS**
(*Relation-Centric Open-Vocabulary 3D Gaussian Segmentation*, WACV 2027).

## News

- **[2026.12]** Code released with an optimized implementation. PairGS now runs
  **3–4× faster** than in the paper! See [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md) for details.

## Installation

Tested on Linux with CUDA 12.1 and an NVIDIA RTX 6000 Ada.

```bash
git clone https://github.com/SNU-VGILab/PairGS.git
cd PairGS

conda env create -f environment_pairgs.yml
conda activate PairGS

# Build the bundled gsplat and simple-knn
bash scripts/install_extensions.sh
```

PairGS needs the bundled `submodules/gsplat`, which adds per-Gaussian
rasterization outputs. Do not replace it with the PyPI package.

## Data Preparation

PairGS runs on a pretrained 3DGS. Each scene needs posed images, per-view SAM
masks with CLIP features, and the 3DGS model:

```text
<data>/<scene>/
├── images/ (LeRF) or color/ (ScanNet)
├── sparse/ (LeRF) or transforms_*.json (ScanNet)
└── language_features/          # <frame>_s.npy (SAM masks), <frame>_f.npy (CLIP features)

<model>/<scene>/
├── cfg_args
└── point_cloud/iteration_30000/point_cloud.ply
```

- **Images and language features.** We use the pre-processed
  [LeRF-OVS and ScanNet data](https://github.com/yanmin-wu/OpenGaussian#2-data-preparation)
  released by OpenGaussian. For other scenes, extract the features with
  [LangSplat](https://github.com/minghanqin/LangSplat)'s preprocessing.
  ScanNet requires permission to use. Apply through the
  [ScanNet instructions](https://github.com/ScanNet/ScanNet).
- **Pretrained 3DGS.** Any standard 3DGS output (`cfg_args` and
  `point_cloud.ply`) works. The paper's models are on Hugging Face:
  [LeRF-OVS](https://huggingface.co/datasets/silca3553/PairGS-LeRF) and
  [ScanNet](https://huggingface.co/datasets/silca3553/PairGS-ScanNet). To train one:

  ```bash
  python train.py -s <data>/<scene> -m <model>/<scene> -o <model>/<scene>
  ```

Set the dataset, model and ground-truth locations in `configs/paths.sh`. How
each dataset was prepared, the directory layout and all options are in
[docs/SETUP.md](docs/SETUP.md).

## Run & Eval

The first argument selects one of two variants, which differ only in how 2D
features are lifted to the Gaussians:

- **PairGS** (`std`, default): contribution-weighted lifting over every pixel a Gaussian covers.
- **PairGS-Fast** (`fast`): contribution-weighted lifting at each Gaussian's projected center only.

```bash
# LeRF-OVS
bash scripts/run_lerf.sh std
bash scripts/eval_lerf.sh std

# ScanNet
bash scripts/run_scannet.sh std
bash scripts/eval_scannet_semantic.sh std
```

Optionally, add `single` to cluster at a single level instead of the hierarchy.
ScanNet class-agnostic instance segmentation is evaluated on this single-level
result:

```bash
bash scripts/run_scannet.sh std single
bash scripts/eval_scannet_instance.sh std single
```

For visualization, `VISUAL_LEVEL=1` renders every tree level during a run, and
`VISUALIZE=1` exports colored point clouds during ScanNet evaluation, e.g.
`VISUAL_LEVEL=1 bash scripts/run_lerf.sh std`.

The outputs used in the paper are available on Hugging Face
([LeRF-OVS](https://huggingface.co/datasets/silca3553/PairGS-LeRF),
[ScanNet](https://huggingface.co/datasets/silca3553/PairGS-ScanNet)). To evaluate
them, set `LERF_OUTPUT_DIR` or `SCANNET_OUTPUT_DIR` to a downloaded output folder:

```bash
# configs/paths.sh: LERF_MODEL_ROOT={3dgs_dir}
LERF_OUTPUT_DIR={output_dir} bash scripts/eval_lerf.sh

# configs/paths.sh: SCANNET_MODEL_ROOT={3dgs_dir}
SCANNET_OUTPUT_DIR={output_dir} bash scripts/eval_scannet_semantic.sh
SCANNET_OUTPUT_DIR={output_dir} bash scripts/eval_scannet_instance.sh
```

## Acknowledgements

This code is built on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[gsplat](https://github.com/nerfstudio-project/gsplat),
[Occam's LGS](https://github.com/JoannaCCJH/occamlgs),
[OpenGaussian](https://github.com/yanmin-wu/OpenGaussian),
[InstanceGaussian](https://github.com/lhj-git/InstanceGasuusian_code) and
[LangSplat](https://github.com/minghanqin/LangSplat). We thank the authors for
releasing their code.

## Citation

```bibtex
@article{cha2026relation,
  title={Relation-Centric Open-Vocabulary 3D Gaussian Segmentation},
  author={Cha, Eunsung and Lee, Hyunjoon and Park, Jaesik},
  journal={arXiv preprint arXiv:2607.01140},
  year={2026}
}
```

## License

This project is derived from 3D Gaussian Splatting and is released under the
[Gaussian-Splatting License](LICENSE.md) for non-commercial research and
evaluation only. Bundled third-party code keeps its own license; see
[THIRD_PARTY.md](THIRD_PARTY.md).
