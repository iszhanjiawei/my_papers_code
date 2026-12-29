#!/usr/bin/env bash
# Run in an independent session. The trainer uses its own exclusive lock and resumes model_last.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/dual_v4_env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
output="$project/runs/grpo_awm/voxdub_150k_cross_dual_v4_equal"
"$envroot/bin/python" -Bu -m aligndit.rl.train_awm --speakervid \
    --dual-v4 --cache-root "$project/runs/grpo_awm/cache_dual_v4" --output "$output" \
    --policy-device cuda:0 --reward-device cuda:1 --steps 1000 --eval-every 250 --keep-eval-weights \
    --batch-conditions 8 --same-conditions 0 --group 4 --nfe 32 --mc 2 --seed 666 \
    --weights 1 1 1 1 --ctc-weight 0 --lr 1e-6 --beta 0.1 --ema-decay 0.95
"$envroot/bin/python" -Bu scripts/select_dual_v4.py "$output"
