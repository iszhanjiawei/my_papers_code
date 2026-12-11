#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH="$PWD/src"
export PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python" -u -m aligndit.rl_grid_loca.train \
    --output "$PWD/runs/grid_auk_loca_100k" "$@"
