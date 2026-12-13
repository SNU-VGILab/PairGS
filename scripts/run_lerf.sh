#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh" "$@"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_BLOCK="${CUDA_BLOCK:-0}"

require_dir "${LERF_DATA_ROOT}"
require_dir "${LERF_MODEL_ROOT}"
read -r -a scenes <<< "${LERF_SCENES}"

for scene_name in "${scenes[@]}"; do
    source_path="${LERF_DATA_ROOT}/${scene_name}"
    model_path="${LERF_MODEL_ROOT}/${scene_name}"
    scene_output="${LERF_OUTPUT_DIR}/${scene_name}"
    require_dir "${source_path}"

    # Optional: train the base 3DGS when a pretrained model is unavailable.
    # Both paths must match because train.py writes checkpoints to model_path
    # and point clouds to output_path.
    # python -u train.py -s "${source_path}" -m "${model_path}" -o "${model_path}" \
    #     --iterations "${ITERATION}"

    require_dir "${model_path}"

    extra_args=(--lifting "${LIFTING}")
    [[ "${VISUAL_LEVEL}" == "1" ]] && extra_args+=(--visual_level)
    [[ "${VISUAL_MATCHING}" == "1" ]] && extra_args+=(--visual_matching)

    echo "[PairGS] LeRF ${scene_name}: method=${PAIRGS_METHOD}, output=${scene_output}"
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
