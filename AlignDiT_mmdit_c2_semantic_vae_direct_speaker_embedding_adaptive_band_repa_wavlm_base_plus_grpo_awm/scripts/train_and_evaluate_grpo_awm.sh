#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$project_dir"
source env.sh
run_dir=${1:?Supply the experiment output directory}
cache_dir=${2:?Supply the reward feature cache directory}
policy_gpu=${3:-0}
reward_gpu=${4:-1}
export AWM_MOUTH_DEVICE="cuda:$reward_gpu"
bash scripts/run_grpo_awm.sh --output "$run_dir" --cache-root "$cache_dir" \
  --policy-device "cuda:$policy_gpu" --reward-device "cuda:$reward_gpu" --pilot-conditions 0
exec "${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python" -u scripts/evaluate_selected_awm.py \
  --run "$run_dir" --gpu "$policy_gpu"
