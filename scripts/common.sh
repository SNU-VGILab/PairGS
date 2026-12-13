#!/usr/bin/env bash
# Shared configuration for PairGS run/evaluation scripts. This file is sourced.

PAIRGS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAIRGS_PATHS_FILE="${PAIRGS_PATHS_FILE:-${PAIRGS_ROOT}/configs/paths.sh}"

if [[ ! -f "${PAIRGS_PATHS_FILE}" ]]; then
    echo "Missing path configuration: ${PAIRGS_PATHS_FILE}" >&2
    echo "Restore configs/paths.sh or set PAIRGS_PATHS_FILE (see docs/SETUP.md)." >&2
    exit 1
fi

# shellcheck source=/dev/null
source "${PAIRGS_PATHS_FILE}"

# Arguments, in any order: the variant (std | fast) and the clustering (tree | single).
PAIRGS_METHOD=std
PAIRGS_LEVEL=tree
for arg in "$@"; do
    case "${arg}" in
        std|fast) PAIRGS_METHOD="${arg}" ;;
        tree|single) PAIRGS_LEVEL="${arg}" ;;
        *)
            echo "Unknown argument '${arg}'. Use std or fast, and tree or single." >&2
            exit 2
            ;;
    esac
done
case "${PAIRGS_METHOD}" in
    std)
        PRUNE_MODE=0
        LIFTING=full
        ;;
    fast)
        PRUNE_MODE=1
        LIFTING=center
        ;;
    *)
        echo "Unknown method '${PAIRGS_METHOD}'. Use std or fast." >&2
        exit 2
        ;;
esac

ITERATION="${ITERATION:-30000}"
FEATURE_LEVEL="${FEATURE_LEVEL:-3}"
PCA_DIM="${PCA_DIM:-6}"
KNN="${KNN:-10}"
# single clusters at one threshold (SINGLE_THR) instead of the START..END tree;
# the paper's ScanNet instance segmentation uses it.
if [[ "${PAIRGS_LEVEL}" == "single" ]]; then
    SINGLE_THR="${SINGLE_THR:-0.7}"
    START="${SINGLE_THR}"
    END="${SINGLE_THR}"
    N_LVL=1
else
    START="${START:-0.6}"
    END="${END:-0.99}"
    N_LVL="${N_LVL:-10}"
fi
NOISE_THR="${NOISE_THR:-50}"
POS_RATE="${POS_RATE:-1.5}"
SEG_MODE="${SEG_MODE:-0}"
SPACE_MODE="${SPACE_MODE:-lin}"
EROSION_THR="${EROSION_THR:-0.5}"
IS_ALIGN="${IS_ALIGN:-1}"
IS_DIRECTED="${IS_DIRECTED:-1}"
IGNORE_WEIGHT="${IGNORE_WEIGHT:-0}"
VISUAL_LEVEL="${VISUAL_LEVEL:-0}"
VISUAL_MATCHING="${VISUAL_MATCHING:-0}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${PAIRGS_ROOT}/output}"
# Grow PyTorch's CUDA memory segments instead of caching many fixed-size blocks:
# reserved GPU memory stays close to what is actually allocated.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Output name: <dataset>_<method>[_single]. Runs with other settings write to the same
# folder; give them their own OUTPUT_ROOT (or LERF_OUTPUT_DIR / SCANNET_OUTPUT_DIR).
RUN_NAME="${PAIRGS_METHOD}"
if [[ "${PAIRGS_LEVEL}" == "single" ]]; then
    RUN_NAME="${RUN_NAME}_single"
fi
LERF_OUTPUT_DIR="${LERF_OUTPUT_DIR:-${OUTPUT_ROOT}/lerf_${RUN_NAME}}"
SCANNET_OUTPUT_DIR="${SCANNET_OUTPUT_DIR:-${OUTPUT_ROOT}/scannet_${RUN_NAME}}"

LERF_SCENES="${LERF_SCENES:-figurines ramen teatime waldo_kitchen}"
SCANNET_SCENES="${SCANNET_SCENES:-scene0000_00 scene0062_00 scene0070_00 scene0097_00 scene0140_00 scene0200_00 scene0347_00 scene0400_00 scene0590_00 scene0645_00}"

require_dir() {
    if [[ ! -d "$1" ]]; then
        echo "Missing directory: $1" >&2
        exit 3
    fi
}

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Missing file: $1" >&2
        exit 3
    fi
}

cd "${PAIRGS_ROOT}"
