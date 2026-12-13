#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh" "$@"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
require_dir "${SCANNET_OUTPUT_DIR}"
require_dir "${SCANNET_SEMANTIC_GT_ROOT}"
read -r -a scenes <<< "${SCANNET_SCENES}"

# Evaluation reads only Gaussian positions and opacities from the pretrained
# point cloud; both modes use it.
gaussian_root="${SCANNET_MODEL_ROOT}"

eval_args=(
    --output_path "${SCANNET_OUTPUT_DIR}"
    --model_path "${gaussian_root}"
    --gt_root "${SCANNET_SEMANTIC_GT_ROOT}"
    --scannet200_gt_root "${SCANNET200_GT_ROOT}"
    --scenes "${scenes[@]}"
    --iteration "${ITERATION}"
    --feature_level "${FEATURE_LEVEL}"
    --is_tree
)

case "${SEMANTIC_EVAL_MODE:-all}" in
    all) eval_args+=(--class_all) ;;
    10|15|19) eval_args+=(--class_count "${SEMANTIC_EVAL_MODE}") ;;
    scannet200) eval_args+=(--eval_scan200) ;;
    nyu40) ;;
    *)
        echo "Unknown SEMANTIC_EVAL_MODE. Use all, 10, 15, 19, scannet200, or nyu40." >&2
        exit 2
        ;;
esac
[[ "${VISUALIZE:-0}" == "1" ]] && eval_args+=(--visualize)

echo "[PairGS] ScanNet semantic eval: output=${SCANNET_OUTPUT_DIR}"
python -u eval_scannet_semantic.py "${eval_args[@]}"
