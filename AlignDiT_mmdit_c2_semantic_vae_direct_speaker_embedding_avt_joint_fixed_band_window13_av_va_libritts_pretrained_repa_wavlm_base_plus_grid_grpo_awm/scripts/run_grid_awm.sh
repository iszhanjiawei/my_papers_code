#!/usr/bin/env bash
# Run inside a detached session when starting a new long training job.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
source env.sh
export PYTHONPATH="$project_dir/src"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python_bin="${PYTHON_BIN:-${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python}"
export PATH="$(dirname "$python_bin"):$PATH"

stage=${1:?Usage: run_grid_awm.sh smoke|formal|cross OUTPUT_DIR [POLICY_GPU REWARD_GPU]}
output=${2:?Supply a distinct GRID run directory}
policy_gpu=${3:-0}
reward_gpu=${4:-1}
case "$stage" in
  smoke) schedule=(--steps 1 --batch-conditions 2 --same-conditions 1 --group 2 --eval-every 0 --dev-conditions 2) ;;
  formal|cross)
    same_conditions=2
    if [[ "$stage" == cross ]]; then
      same_conditions=0
    fi
    schedule=(--steps 1000 --batch-conditions 8 --same-conditions "$same_conditions" --group 4 --eval-every 250 --dev-conditions 256)
    ;;
  *) echo "Select smoke, formal or cross" >&2; exit 2 ;;
esac
mkdir -p "$output" runs/grpo_awm/cache
output="$(realpath "$output")"
cache="$(realpath runs/grpo_awm/cache)"
bash scripts/start_grid_tensorboard.sh
"$python_bin" -u -m aligndit.rl.train_awm --formal --output "$output" \
    --cache-root "$cache" --policy-device "cuda:$policy_gpu" --reward-device "cuda:$reward_gpu" \
    --pilot-conditions 0 --nfe 32 --mc 2 --normalization batch --objective signed \
    --lr 1e-6 --beta 0.1 --ema-decay 0.95 --seed 666 --save-every 250 --recovery-every 25 "${schedule[@]}"
if [[ "$stage" != smoke ]]; then
    "$python_bin" -u scripts/formal_awm_evaluation.py finalize --run "$output" --cache-root "$cache" \
        --policy-device "cuda:$policy_gpu" --reward-device "cuda:$reward_gpu" --formal-gpu "$policy_gpu"
fi
