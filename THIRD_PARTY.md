# Third-party components

PairGS is built on the projects below. Their copyright and license notices are
kept in the source files.

| Component | Location in PairGS | License |
| --- | --- | --- |
| [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria, MPII) | `arguments/`, `gaussian_renderer/`, `scene/`, `utils/`, `train.py`, `render.py` | Gaussian-Splatting License, [`LICENSE.md`](LICENSE.md) |
| [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn) (Inria) | `submodules/simple-knn/` | Gaussian-Splatting License, [`submodules/simple-knn/LICENSE.md`](submodules/simple-knn/LICENSE.md) |
| [gsplat](https://github.com/nerfstudio-project/gsplat), as forked by [Occam's LGS](https://github.com/JoannaCCJH/occamlgs) | `submodules/gsplat/` | Apache-2.0, [`submodules/gsplat/LICENSE`](submodules/gsplat/LICENSE) |
| [Occam's LGS](https://github.com/JoannaCCJH/occamlgs) | center-based feature lifting (`gaussian_feature_extractor.py`) | Gaussian-Splatting License |
| [OpenGaussian](https://github.com/yanmin-wu/OpenGaussian), [InstanceGaussian](https://github.com/lhj-git/InstanceGasuusian_code) | evaluation scripts (`eval_*.py`) | Gaussian-Splatting License |
| [ScanNet](https://github.com/ScanNet/ScanNet) | ScanNet200 class IDs and names (`utils/scannet200_constraint.py`) | MIT (file header) |
| [GLM](https://github.com/g-truc/glm) | `submodules/gsplat/gsplat/cuda/csrc/third_party/glm/` | MIT, `copying.txt` |
| [PlenOctree](https://github.com/sxyu/plenoctree) | `utils/sh_utils.py` | BSD-2-Clause (file header) |
| [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim) | `utils/loss_utils.py` | MIT (see `LICENSE.md`, section 6) |

PairGS modifies these gsplat files to add per-Gaussian rasterization outputs
(`max_id_per_pixels`, `activated`, `significance`, `max2d`, `activated_max`,
`significance_max`) and to support more than 32 channels. Each modified file
carries a notice:

- `gsplat/rendering.py`
- `gsplat/cuda/_wrapper.py`
- `gsplat/cuda/include/bindings.h`
- `gsplat/cuda/csrc/rasterize_to_pixels_fwd.cu`
- `gsplat/cuda/csrc/rasterize_to_pixels_2dgs_fwd.cu`

Keep these copyright and attribution notices when redistributing PairGS.
