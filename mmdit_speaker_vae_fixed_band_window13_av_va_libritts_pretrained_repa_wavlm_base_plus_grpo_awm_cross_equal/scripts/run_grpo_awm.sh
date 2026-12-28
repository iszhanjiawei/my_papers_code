#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_dir"
source env.sh
export PYTHONPATH="$project_dir/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export AWM_MOUTH_DEVICE="${AWM_MOUTH_DEVICE:-cuda:1}"
exec "${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python" -u -m aligndit.rl.train_awm "$@"
