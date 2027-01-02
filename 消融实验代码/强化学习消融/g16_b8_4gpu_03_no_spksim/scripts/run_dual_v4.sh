#!/usr/bin/env bash
# G16 ablation: no_spksim. Weight order: 1-WER, AVSync, SPKSIM, EMOSIM.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/dual_v4_env.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3 GLOO_SOCKET_IFNAME=lo
export PYTHONFAULTHANDLER=1
output="$project/runs/grpo_awm/voxdub_150k_cross_dual_v4_g16_no_spksim"
steps=1000
validation=(--eval-every 250 --keep-eval-weights)
if (( $# )); then
    if [[ $# != 2 || $1 != --steps || ${2:-} != 500 ]]; then
        echo "Usage: bash scripts/run_dual_v4.sh [--steps 500]" >&2
        exit 2
    fi
    steps=500
    output="${output}_500"
    validation=(--eval-every 0)
fi
mkdir -p "$output"
exec 9>>"$output/.launcher.lock"
flock -n 9 || { echo "This training copy is already running" >&2; exit 1; }
# The frozen short-reference manifest records absolute paths under the original feature cache.
cache="$workspace/my_papers_code/mmdit_speaker_vae_fixed_band_window13_av_va_libritts_pretrained_repa_wavlm_base_plus_voxdub_grpo_awm_dual_v4_equal_speakervid/runs/grpo_awm/cache_dual_v4"
[[ -d "$cache" ]] || { echo "Missing VoxDub feature cache $cache" >&2; exit 1; }
echo "$$" >"logs/g16_train_${steps}.pid"
if (( steps == 1000 )); then echo "$$" >logs/g16_train.pid; fi
date
"$envroot/bin/python" -Bu -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
    --module aligndit.rl.train_awm --speakervid \
    --dual-v4 --cache-root "$cache" --output "$output" \
    --policy-device cuda:0 --reward-device cuda:2 --steps "$steps" "${validation[@]}" \
    --batch-conditions 8 --same-conditions 0 --group 16 --nfe 32 --mc 2 --seed 666 \
    --weights 1 1 0 1 --normalization batch --ctc-weight 0 --lr 1e-6 --beta 0.1 --ema-decay 0.95
if (( steps == 500 )); then
    CUDA_VISIBLE_DEVICES="" "$envroot/bin/python" -Bu scripts/check_g16_step.py 500 --steps 500 --checkpoint
else
    "$envroot/bin/python" -Bu scripts/select_dual_v4.py "$output"
fi
