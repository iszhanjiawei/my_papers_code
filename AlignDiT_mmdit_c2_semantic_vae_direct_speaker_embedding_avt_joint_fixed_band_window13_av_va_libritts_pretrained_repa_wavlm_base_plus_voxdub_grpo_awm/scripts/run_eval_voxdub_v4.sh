#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
source env.sh
prefix="${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit"
libraries="$prefix/lib/python3.10/site-packages/nvidia"
export PATH="$prefix/bin:$PATH" PYTHONPATH="$project/src"
export LD_LIBRARY_PATH="$libraries/cublas/lib:$libraries/cudnn/lib:${LD_LIBRARY_PATH:-}"
export VOXDUB_BENCHMARK=v4 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == summary ]]; then
    exec "$prefix/bin/python" -u -B scripts/eval_voxdub_v4.py summary
fi
arm="${1:?Expected cross_speaker_short or summary}"
case "$arm" in cross_speaker_short) ;; *) exit 2 ;; esac
export CUDA_VISIBLE_DEVICES="${2:?Supply the physical GPU index}"
mkdir -p logs
exec 9>"logs/eval_voxdub_v4_${arm}.lock"
flock -n 9
"$prefix/bin/python" -u -B scripts/eval_voxdub_v4.py infer "$arm"
for metric in sim wer emosim avsync; do
    "$prefix/bin/python" -u -B scripts/eval_voxdub_v4.py metric "$arm" "$metric"
done
