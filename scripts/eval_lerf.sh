#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh" "$@"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
require_dir "${LERF_OUTPUT_DIR}"
require_dir "${LERF_LABEL_MASK_ROOT}"
read -r -a scenes <<< "${LERF_SCENES}"

eval_args=(
    --model_root "${LERF_MODEL_ROOT}"
    --source_root "${LERF_DATA_ROOT}"
    --output_root "${LERF_OUTPUT_DIR}"
    --label_mask_root "${LERF_LABEL_MASK_ROOT}"
    --scenes "${scenes[@]}"
    --iteration "${ITERATION}"
    --feature_level "${FEATURE_LEVEL}"
    --text_threshold "${TEXT_THRESHOLD:-0.9}"
    --alpha_threshold "${ALPHA_THRESHOLD:-0.7}"
)
[[ "${WHITE_BACKGROUND:-1}" == "1" ]] && eval_args+=(--white_background)

echo "[PairGS] LeRF eval: output=${LERF_OUTPUT_DIR}"
python -u eval_lerf.py "${eval_args[@]}"
