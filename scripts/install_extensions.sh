#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAIRGS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PAIRGS_ROOT}"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "Activate the PairGS conda environment first." >&2
    exit 1
fi

export MAX_JOBS="${MAX_JOBS:-8}"
python -m pip install --no-build-isolation ./submodules/gsplat
python -m pip install --no-build-isolation ./submodules/simple-knn

python - <<'PY'
import gsplat
import simple_knn
print("gsplat:", gsplat.__version__)
print("simple_knn: OK")
PY
