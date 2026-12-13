#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh" "$@"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_BLOCK="${CUDA_BLOCK:-0}"

require_dir "${SCANNET_DATA_ROOT}"
require_dir "${SCANNET_MODEL_ROOT}"
read -r -a scenes <<< "${SCANNET_SCENES}"

for scene_name in "${scenes[@]}"; do
    source_path="${SCANNET_DATA_ROOT}/${scene_name}"
    model_path="${SCANNET_MODEL_ROOT}/${scene_name}"
    scene_output="${SCANNET_OUTPUT_DIR}/${scene_name}"
    require_dir "${source_path}"
    require_dir "${model_path}"

    extra_args=(--lifting "${LIFTING}")
    [[ "${VISUAL_LEVEL}" == "1" ]] && extra_args+=(--visual_level)
    [[ "${VISUAL_MATCHING}" == "1" ]] && extra_args+=(--visual_matching)

    echo "[PairGS] ScanNet ${scene_name}: method=${PAIRGS_METHOD}, output=${scene_output}"
    run_args=(
        -s "${source_path}"
        -m "${model_path}"
        -o "${scene_output}"
        --seg_mode "${SEG_MODE}"
        --prune_mode "${PRUNE_MODE}"
        --pos_rate "${POS_RATE}"
        --start "${START}"
        --end "${END}"
        --knn "${KNN}"
        --n_lvl "${N_LVL}"
        --space_mode "${SPACE_MODE}"
        --erosion_thr "${EROSION_THR}"
        --noise_thr "${NOISE_THR}"
        --pca_dim "${PCA_DIM}"
        --iteration "${ITERATION}"
        --feature_level "${FEATURE_LEVEL}"
        --is_align "${IS_ALIGN}"
        --is_directed "${IS_DIRECTED}"
        --ignore_weight "${IGNORE_WEIGHT}"
        --is_tree
    )
    run_args+=("${extra_args[@]}")
    python -u run.py "${run_args[@]}"
done
