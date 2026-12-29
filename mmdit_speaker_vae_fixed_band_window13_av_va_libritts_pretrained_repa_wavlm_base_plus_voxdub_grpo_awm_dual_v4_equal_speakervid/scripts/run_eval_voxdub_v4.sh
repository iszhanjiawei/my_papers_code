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
arm="${1:?Expected cross_speaker_short, cross_speaker_short_hard, select or summary}"
case "${VOXDUB_AB_BEST:-0}:$arm" in
    0:summary|1:summary|1:select) exec "$prefix/bin/python" -u -B scripts/eval_voxdub_v4.py "$arm" ;;
    0:cross_speaker_short|1:cross_speaker_short|1:cross_speaker_short_hard) ;;
    *) echo "Unknown mode or arm. Set VOXDUB_AB_BEST=1 for A/B dev selection and hard evaluation." >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${2:?Supply the physical GPU index}"
mkdir -p logs
exec 9>"logs/eval_voxdub_v4_${arm}.lock"
flock -n 9
"$prefix/bin/python" -u -B scripts/eval_voxdub_v4.py infer "$arm"
for metric in sim wer emosim avsync; do
    "$prefix/bin/python" -u -B scripts/eval_voxdub_v4.py metric "$arm" "$metric"
done
