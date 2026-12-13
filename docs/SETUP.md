# PairGS: Setup and Options

## Environment

Requirements: Linux, an NVIDIA GPU with a CUDA 12 driver, a CUDA toolkit with
`nvcc`, and Conda or Mamba.

```bash
conda env create -f environment_pairgs.yml   # Python 3.10, PyTorch 2.5.1, RAPIDS 25.06
conda activate PairGS
MAX_JOBS=8 bash scripts/install_extensions.sh
```

`install_extensions.sh` compiles `submodules/gsplat` and `submodules/simple-knn`
against the active PyTorch and CUDA. The bundled gsplat adds the rasterization
outputs `max_id_per_pixels`, `activated`, `significance`, `max2d`,
`activated_max` and `significance_max`, so the PyPI package does not work.

Check the installation:

```bash
python -c "import torch, cudf, cugraph, cuml, cupy, gsplat, simple_knn; print('imports OK')"
python run.py --help
```

## Paths

The scripts read every location from `configs/paths.sh`. To keep your own copy
outside the repository:

```bash
cp configs/paths.sh /path/to/my_paths.sh
PAIRGS_PATHS_FILE=/path/to/my_paths.sh bash scripts/run_lerf.sh
```

| Variable | Contents |
| --- | --- |
| `LERF_DATA_ROOT` | LeRF-OVS scenes |
| `LERF_LABEL_MASK_ROOT` | LeRF-OVS label masks |
| `LERF_MODEL_ROOT` | Pretrained 3DGS of the LeRF-OVS scenes |
| `SCANNET_DATA_ROOT` | ScanNet scenes |
| `SCANNET_MODEL_ROOT` | Pretrained 3DGS of the ScanNet scenes |
| `SCANNET_INSTANCE_GT_ROOT` | ScanNet instance GT |
| `SCANNET_SEMANTIC_GT_ROOT` | ScanNet semantic GT |
| `SCANNET200_GT_ROOT` | ScanNet200 GT |
| `OUTPUT_ROOT` | Outputs (default `./output`) |

## Datasets

| Data | Source |
| --- | --- |
| LeRF-OVS (scenes, language features, label masks) | [OpenGaussian](https://github.com/yanmin-wu/OpenGaussian#2-data-preparation), [LangSplat](https://github.com/minghanqin/LangSplat) |
| ScanNet (scenes, language features, semantic GT) | [OpenGaussian](https://github.com/yanmin-wu/OpenGaussian#2-data-preparation) |
| ScanNet instance GT | [InstanceGaussian](https://github.com/lhj-git/InstanceGasuusian_code), [ScanNet](https://github.com/ScanNet/ScanNet) |
| ScanNet200 GT | [ScanNet200 preprocessing](https://github.com/ScanNet/ScanNet/tree/master/BenchmarkScripts/ScanNet200) |

ScanNet requires permission to use. Apply through the
[ScanNet instructions](https://github.com/ScanNet/ScanNet).

```text
LERF_DATA_ROOT/<scene>/            # figurines, ramen, teatime, waldo_kitchen
├── images/
├── sparse/
└── language_features/             # <frame>_s.npy [4, H, W], <frame>_f.npy [M, 512]

LERF_LABEL_MASK_ROOT/<scene>/<frame>/<query>.jpg

SCANNET_DATA_ROOT/<scene>/         # the ten scenes in scripts/common.sh
├── color/
├── transforms_train.json
├── transforms_test.json
└── language_features/

SCANNET_SEMANTIC_GT_ROOT/<scene>/<scene>_vh_clean_2.labels.ply

SCANNET_INSTANCE_GT_ROOT/<scene>/
├── <scene>_vh_clean_2.labels.ply
├── <scene>_vh_clean_2.0.010000.segs.json
└── <scene>_vh_clean.aggregation.json

SCANNET200_GT_ROOT/<scene>.ply
```

The language features use the LangSplat format: `<frame>_s.npy` holds SAM mask
indices for four levels and `<frame>_f.npy` the CLIP embedding of every mask.
PairGS uses level 3 (large).

### Pretrained 3DGS

```text
LERF_MODEL_ROOT/<scene>/ and SCANNET_MODEL_ROOT/<scene>/
├── cfg_args
└── point_cloud/iteration_30000/point_cloud.ply
```

- `cfg_args` is required. PairGS takes `sh_degree`, `resolution`,
  `white_background` and `eval` from it.
- `point_cloud.ply` may be any standard 3DGS PLY. Attributes are read by name,
  so normals, attribute order and extra attributes do not matter. The number of
  `f_rest_*` attributes must match `sh_degree`.
- The paper uses 30k-iteration models. The ScanNet models were trained at half
  resolution with the Gaussian positions fixed at the mesh vertices. Both sets
  are released on Hugging Face
  ([LeRF-OVS](https://huggingface.co/datasets/silca3553/PairGS-LeRF),
  [ScanNet](https://huggingface.co/datasets/silca3553/PairGS-ScanNet)) as
  standard 3DGS PLYs, together with the paper's PairGS outputs.
- `train.py` trains a standard 3DGS with the bundled gsplat. Give `-m` and `-o`
  the same folder: `cfg_args` is written to `-m` and the point cloud to `-o`.

## Options

All scripts take the variant (`std` or `fast`, default `std`) and, optionally,
the clustering (`tree` or `single`, default `tree`) as arguments, in any order.
`single` clusters at the one threshold `SINGLE_THR` (default `0.7`) instead of
the `START`..`END` tree; the paper uses it for ScanNet instance segmentation.
The settings below are read from `scripts/common.sh`. Any of them can be set inline.
Results go to `output/<dataset>_<variant>[_single]/` whatever the other
settings are, so give a run with other settings its own `OUTPUT_ROOT`, or set
the folder directly with `LERF_OUTPUT_DIR` or `SCANNET_OUTPUT_DIR`. Evaluate with
the same arguments and `OUTPUT_ROOT` as the run.

| Variable | Default | Description |
| --- | ---: | --- |
| `ITERATION` | `30000` | Iteration of the pretrained 3DGS |
| `FEATURE_LEVEL` | `3` | SAM mask level |
| `PCA_DIM` | `6` | Dimension of the semantic descriptor |
| `POS_RATE` | `1.5` | Weight of the position in the node descriptor |
| `KNN` | `10` | Edge candidates per Gaussian |
| `START`, `END` | `0.6`, `0.99` | Thresholds of the first and last tree level |
| `N_LVL` | `10` | Number of tree levels |
| `SINGLE_THR` | `0.7` | Threshold of `single` |
| `NOISE_THR` | `50` | Minimum cluster size |
| `EROSION_THR` | `0.5` | Erosion rate threshold between tree levels |
| `LERF_SCENES`, `SCANNET_SCENES` | all | Scenes to process |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU |
| `CUDA_BLOCK` | `0` | `1` prints the time and peak GPU memory of every stage |

Run options:

| Variable | Effect |
| --- | --- |
| `VISUAL_LEVEL=1` | Render every tree level |
| `VISUAL_MATCHING=1` | Save the cluster-to-mask association images |

Evaluation options:

| Variable | Default | Script | Effect |
| --- | --- | --- | --- |
| `TEXT_THRESHOLD` | `0.9` | `eval_lerf.sh` | Relative similarity threshold for selecting clusters |
| `ALPHA_THRESHOLD` | `0.7` | `eval_lerf.sh` | Rendered alpha threshold for the predicted mask |
| `SEMANTIC_EVAL_MODE` | `all` | `eval_scannet_semantic.sh` | `10`, `15`, `19`, `scannet200`, `nyu40`, or `all` (10, 15, 19 and ScanNet200) |
| `INSTANCE_TREE` | `0` | `eval_scannet_instance.sh` | `1` matches each GT instance to its best tree level instead of evaluating each level |
| `VISUALIZE` | `0` | `eval_scannet_semantic.sh`, `eval_scannet_instance.sh` | `1` exports colored point clouds |

`run.py` can also be called directly. Its defaults are those of the `std`
variant; add `--lifting center --prune_mode 1` for `fast`:

```bash
python run.py -s <data>/<scene> -m <model>/<scene> -o <output>/<scene>
```

## Outputs

```text
output/<dataset>_<variant>[_single]/     # e.g. lerf_std, scannet_fast_single
├── eval_summary.txt                         # LeRF-OVS
├── eval_semantic_*.txt, eval_instance.txt   # ScanNet
└── <scene>/
    ├── chkpnt30000_prunmask_3.pth           # Gaussians kept for clustering
    ├── chkpnt30000_clusterlabel_3.pth       # cluster label of every Gaussian, per level
    └── chkpnt30000_clusterfeat_3.pth        # CLIP feature of every cluster
```

Clustering uses non-deterministic GPU operations, so reruns can differ slightly.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Missing path configuration` | Create `configs/paths.sh` or set `PAIRGS_PATHS_FILE` |
| Missing rasterization outputs such as `max2d` | Reinstall the bundled gsplat with `bash scripts/install_extensions.sh` |
| Out of memory while compiling | Lower `MAX_JOBS`, e.g. `MAX_JOBS=2` |
| `FileNotFoundError: .../cfg_args` | The model folder needs the `cfg_args` written by 3DGS training |
| `AssertionError` in `load_ply` | The PLY's SH degree differs from `sh_degree` in `cfg_args` |
