# Replace every /path/to value. To keep a copy elsewhere, set PAIRGS_PATHS_FILE
# (see docs/SETUP.md).

LERF_DATA_ROOT="/path/to/LeRF/lerf_ovs"
LERF_LABEL_MASK_ROOT="${LERF_DATA_ROOT}/label_mask"
LERF_MODEL_ROOT="/path/to/pretrained/lerf/3dgs"

SCANNET_DATA_ROOT="/path/to/scannet"
SCANNET_MODEL_ROOT="/path/to/pretrained/scannet/3dgs"
SCANNET_INSTANCE_GT_ROOT="/path/to/scannet"
SCANNET_SEMANTIC_GT_ROOT="/path/to/scannet"
SCANNET200_GT_ROOT="/path/to/ScanNet200/train"

OUTPUT_ROOT="${OUTPUT_ROOT:-${PAIRGS_ROOT}/output}"
