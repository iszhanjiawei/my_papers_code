#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_dir"
source env.sh
experiment_dir=${1:?Supply an experiment directory}
arm=${2:?Supply mixed or cross}
policy_gpu=${3:?Supply the physical policy GPU index}
reward_gpu=${4:?Supply the physical reward GPU index}
case "$arm" in
  mixed) same_conditions=2 ;;
  cross) same_conditions=0 ;;
  *) exit 2 ;;
esac
mkdir -p "$experiment_dir/$arm"
run_dir=$(realpath "$experiment_dir/$arm")
cache_dir=$(realpath runs/grpo_awm/cache)
python_bin="${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python"
export PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$project_dir/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export AWM_MOUTH_DEVICE="cuda:$reward_gpu"
echo "Training arm=$arm, policy=$policy_gpu, rewards=$reward_gpu, output=$run_dir"
bash scripts/run_grpo_awm.sh --formal --output "$run_dir" --cache-root "$cache_dir" \
  --policy-device "cuda:$policy_gpu" --reward-device "cuda:$reward_gpu" \
  --batch-conditions 8 --group 4 --same-conditions "$same_conditions" --seed 666 \
  --steps 1000 --pilot-conditions 0 --dev-conditions 256 --eval-every 250 --save-every 250
"$python_bin" -u scripts/formal_awm_evaluation.py finalize --run "$run_dir" \
  --cache-root "$cache_dir" --policy-device "cuda:$policy_gpu" \
  --reward-device "cuda:$reward_gpu" --formal-gpu "$policy_gpu"
if [[ "$arm" == cross ]]; then
  "$python_bin" -u scripts/formal_awm_evaluation.py historical --run runs/grpo_awm/train_150k \
    --output "$experiment_dir/historical_dev" --baseline-report "$run_dir/dev/step_000000.json" \
    --cache-root "$cache_dir" --policy-device "cuda:$policy_gpu" --reward-device "cuda:$reward_gpu"
fi
