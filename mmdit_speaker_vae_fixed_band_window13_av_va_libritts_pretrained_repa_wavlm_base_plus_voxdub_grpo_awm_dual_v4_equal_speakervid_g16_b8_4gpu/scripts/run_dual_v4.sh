#!/usr/bin/env bash
# Same 8 conditions and initial weights as the G4 control. Only use this copy for G16.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/dual_v4_env.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3 GLOO_SOCKET_IFNAME=lo
export PYTHONFAULTHANDLER=1
output="$project/runs/grpo_awm/voxdub_150k_cross_dual_v4_equal"
mkdir -p "$output"
exec 9>>"$output/.launcher.lock"
flock -n 9 || { echo "This training copy is already running" >&2; exit 1; }
cache="$project/runs/grpo_awm/frozen_inputs"
if [[ ! -e "$cache" && ! -L "$cache" ]]; then
    ln -s "${project%_g16_b8_4gpu}/runs/grpo_awm/cache_dual_v4" "$cache"
fi
[[ -d "$cache" ]] || { echo "Missing VoxDub feature cache $cache" >&2; exit 1; }
echo "$$" >logs/g16_train.pid
date
"$envroot/bin/python" -Bu -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
    --module aligndit.rl.train_awm --speakervid \
    --dual-v4 --cache-root "$cache" --output "$output" \
    --policy-device cuda:0 --reward-device cuda:2 --steps 1000 --eval-every 250 --keep-eval-weights \
    --batch-conditions 8 --same-conditions 0 --group 16 --nfe 32 --mc 2 --seed 666 \
    --weights 1 1 1 1 --ctc-weight 0 --lr 1e-6 --beta 0.1 --ema-decay 0.95
"$envroot/bin/python" -Bu scripts/select_dual_v4.py "$output"
