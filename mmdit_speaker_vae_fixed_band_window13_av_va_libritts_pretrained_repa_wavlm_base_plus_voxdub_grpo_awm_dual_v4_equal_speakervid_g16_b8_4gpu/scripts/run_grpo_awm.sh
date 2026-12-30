#!/usr/bin/env bash
# Two visible GPUs, policy on the first and frozen reward models on the second.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source env.sh
python_bin="${PYTHON_BIN:-${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python}"
export PATH="$(dirname "$python_bin"):$PATH"
libraries="$(dirname "$python_bin")/../lib/python3.10/site-packages/nvidia"
export LD_LIBRARY_PATH="$libraries/cublas/lib:$libraries/cudnn/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$project_root/src" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
if [[ "${1:-}" != "--help" && "${1:-}" != "-h" ]]; then
    bash scripts/start_voxdub_repa_tensorboard.sh --grpo-awm
fi
exec "$python_bin" -u -m aligndit.rl.train_awm "$@"
