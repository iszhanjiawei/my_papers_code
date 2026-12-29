#!/usr/bin/env bash
# Run only after a successful selection, the same EMA for both held-out domains.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/cross_equal_env.sh"
out="$project/runs/grpo_awm/celebvdub_150k_cross_equal"
exec 9>>"$out/.tests.lock"
flock -n 9 || { echo "Another evaluation is running" >&2; exit 1; }
trap 'flock -u 9' EXIT
if (( $# )); then
    [[ "$1" =~ ^[1-9][0-9]*$ ]] || exit 2
    echo "Waiting for trainer $1 and the validation decision"
    while kill -0 "$1" 2>/dev/null && [[ ! -s "$out/dev_selection.json" ]]; do sleep 30; done
fi
if [[ ! -s "$out/dev_selection.json" || ! -s "$out/dev/step_001000.json" ]]; then
    echo "Training or validation incomplete, no official test requested" >&2
    exit 1
fi
export CROSSDUB_ASR_WORKERS=4
CUDA_VISIBLE_DEVICES="${CROSSDUB_GPU:-2}" "$envroot/bin/python" -Bu scripts/eval_cross_equal.py all >>logs/crossdub_v4.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES="${CELEB_GPU:-3}" "$envroot/bin/python" -Bu scripts/eval_celeb_equal.py all >>logs/celebvdub_v4.log 2>&1 &
b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
echo "Evaluation status $status. See logs/crossdub_v4.log and logs/celebvdub_v4.log"
exit "$status"
