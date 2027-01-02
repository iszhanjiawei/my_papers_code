#!/usr/bin/env bash
# Run from this snapshot. Separately start TensorBoard, the training session, and the validation-gated tests.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/dual_v4_env.sh
run="$project/runs/grpo_awm/voxdub_150k_cross_dual_v4_g16_no_emosim"
pipeline=dual_v4
port="${TENSORBOARD_PORT:-6054}"
devices=0,1,2,3
mkdir -p "$run/events" logs
mkdir "$run/.sv_launching" || exit 1
trap 'rmdir "$run/.sv_launching"' EXIT

running() {
    [[ -s "logs/sv_$1.pid" ]] && kill -0 "$(cat "logs/sv_$1.pid")" 2>/dev/null
}
launch() {
    local name="$1"
    shift
    setsid "$@" </dev/null >>"logs/sv_$name.log" 2>&1 &
    local pid=$!
    echo "$pid" >"logs/sv_$name.pid"
    echo "$name pid $pid"
    sleep 0.5
    kill -0 "$pid"
    [[ $(ps -o sid= -p "$pid" | tr -d " ") == "$pid" ]]
}
if ! running tensorboard; then
    if ss -ltnH "sport = :$port" | grep -q .; then
        echo "TensorBoard port $port occupied" >&2
        exit 1
    fi
    launch tensorboard env CUDA_VISIBLE_DEVICES= "$envroot/bin/python" -Bu -m tensorboard.main \
        --logdir "$run/events" --host 127.0.0.1 --port "$port" --reload_interval 10
fi
if [[ ${1:-} == --tensorboard-only ]]; then exit 0; fi
if running train || running after; then
    echo "Training or evaluation already running" >&2
    exit 1
fi
test -s "${ROOT_PREFIX}/zjw524/datasets/speakervid_grpo_v1/manifests/pairs.verified.json"
launch train env CUDA_VISIBLE_DEVICES="$devices" bash "scripts/run_$pipeline.sh"
launch after bash "scripts/after_$pipeline.sh" "$(cat logs/sv_train.pid)"
