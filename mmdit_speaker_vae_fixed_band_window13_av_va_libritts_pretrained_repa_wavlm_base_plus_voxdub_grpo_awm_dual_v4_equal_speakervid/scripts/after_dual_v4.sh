#!/usr/bin/env bash
# Test the validation-selected EMA, or pass --final-ema to test the completed 151000 EMA.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/dual_v4_env.sh"
run="$project/runs/grpo_awm/voxdub_150k_cross_dual_v4_equal"
workspace="$(dirname "$(dirname "$project")")"
flags=()
log_tag=dual_v4
if [[ ${1:-} == --final-ema ]]; then
    flags=(--final-ema)
    log_tag=dual_v4_151000
    shift
    test "$#" -eq 0
    lock="$run/.heldout_151000.running"
    mkdir "$lock" || { echo "Check whether the final EMA evaluation is still running" >&2; exit 1; }
    trap 'rmdir "$lock"' EXIT
else
    exec 9>>"$run/.heldout.lock"
    flock -n 9 || { echo "A test job already holds the lock" >&2; exit 1; }
    trap 'flock -u 9' EXIT
fi
if [[ $# -gt 0 ]]; then
    pid="$1"
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || exit 2
    echo "Waiting for training and validation selection, session $pid"
    while kill -0 "$pid" 2>/dev/null && [[ ! -s "$run/dev_selection.json" ]]; do sleep 30; done
fi
if [[ "${flags[0]:-}" == --final-ema ]]; then
    test -s "$run/checkpoints/model_151000.pt"
elif [[ ! -s "$run/dev_selection.json" || ! -s "$run/dev/step_001000.json" ]]; then
    echo "Training or validation selection incomplete, skipping both tests" >&2
    exit 1
fi
export VOXDUB_BENCHMARK=v4 VOXDUB_AB_BEST=0 CROSSDUB_ASR_WORKERS=4
export NLTK_DATA="${ROOT_PREFIX}/zjw524/datasets/CrossDub-Bench/production/analysis/auto_v1/nltk_data"
CROSSDUB_RELEASE="$("$envroot/bin/python" -B "$workspace/crossdub_eval/paper_benchmark.py" --full)"
export CROSSDUB_RELEASE

evaluate() {
    export DUAL_V4_EVAL="$1" CUDA_VISIBLE_DEVICES="$2"
    local phase
    for phase in infer sim wer emosim avsync report; do
        echo "$(date -Is) $1 $phase"
        "$envroot/bin/python" -Bu scripts/eval_dual_v4.py "$phase" "${flags[@]}" || return 1
    done
}

evaluate crossdub "${CROSSDUB_GPU:-0}" >>logs/"${log_tag}_crossdub.log" 2>&1 &
a=$!
evaluate voxdub "${VOXDUB_GPU:-1}" >>logs/"${log_tag}_voxdub.log" 2>&1 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if [[ "$status" == 0 ]]; then
    echo "Completed both held-out tests in $run"
else
    echo "Check logs/${log_tag}_crossdub.log and logs/${log_tag}_voxdub.log" >&2
fi
exit "$status"
