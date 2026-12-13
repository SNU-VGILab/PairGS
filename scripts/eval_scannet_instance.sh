#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh" "$@"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
require_dir "${SCANNET_OUTPUT_DIR}"
require_dir "${SCANNET_INSTANCE_GT_ROOT}"
read -r -a scenes <<< "${SCANNET_SCENES}"

# Evaluation reads only Gaussian positions and opacities from the pretrained
# point cloud; both modes use it.
gaussian_root="${SCANNET_MODEL_ROOT}"

eval_args=(
    --output_path "${SCANNET_OUTPUT_DIR}"
    --gt_root "${SCANNET_INSTANCE_GT_ROOT}"
    --gaussian_root "${gaussian_root}"
    --scenes "${scenes[@]}"
    --iteration "${ITERATION}"
    --feature_level "${FEATURE_LEVEL}"
)
# Default: evaluate each level independently (--no_tree). INSTANCE_TREE=1 picks
# the best-matching tree level per GT instance instead.
if [[ "${INSTANCE_TREE:-0}" == "1" ]]; then
    eval_args+=(--is_tree)
else
    eval_args+=(--no_tree)
fi
[[ "${VISUALIZE:-0}" == "1" ]] && eval_args+=(--visualize)

echo "[PairGS] ScanNet instance eval: output=${SCANNET_OUTPUT_DIR}"
python -u eval_scannet_instance.py "${eval_args[@]}"
