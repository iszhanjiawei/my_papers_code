#!/usr/bin/env bash
# Single-node LibriTTS training. The production recipe uses eight GPUs.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
if [[ ! ${ROOT_PREFIX+x} ]]; then
    for prefix in "" /home /s7home; do
        if [[ -x "${prefix}/zjw524/ENTER/envs/aligndit/bin/python" ]]; then
            export ROOT_PREFIX="$prefix"
            break
        fi
    done
fi
source "$project_root/env.sh"
cd "$project_root"
python_bin="${PYTHON_BIN:-${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python}"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

processes="${NUM_PROCESSES:-8}"
[[ "$processes" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_PROCESSES must be a positive integer" >&2; exit 2; }
config=pretrain_libritts_text_audio
entry=src/aligndit/script/train/pretrain_libritts_text_audio.py
overrides=("runtime.expected_world_size=$processes")
if [[ -n "${LIBRITTS_RUN_DIR:-}" ]]; then
    overrides+=("ckpts.save_dir=$LIBRITTS_RUN_DIR")
fi
overrides+=("$@")
# Hydra inspection works on CPU and displays the same overrides as training.
for flag in "$@"; do
    case "$flag" in
        --cfg|--cfg=*|--help|-h|--hydra-help|--info|--info=*)
            exec "$python_bin" "$entry" --config-name "$config" "${overrides[@]}" ;;
    esac
done
run_dir="$("$python_bin" - "$config" "$processes" "${overrides[@]}" <<'PY'
import sys
from pathlib import Path
import torch
from hydra import compose, initialize_config_dir

with initialize_config_dir(version_base="1.3", config_dir=str(Path("src/aligndit/config").resolve())):
    config = compose(config_name=sys.argv[1], overrides=sys.argv[3:])
processes = int(sys.argv[2])
if int(config.runtime.expected_world_size) != processes:
    raise SystemExit("runtime.expected_world_size must match NUM_PROCESSES")
if torch.cuda.device_count() < processes:
    raise SystemExit(f"Requested {processes} GPU workers; {torch.cuda.device_count()} devices are visible")
print(Path(config.ckpts.save_dir).resolve())
PY
)"
mkdir -p "$run_dir"
launch=("$python_bin" -u scripts/launch_libritts.py "$run_dir"
        --num_processes "$processes" --num_machines 1 --mixed_precision bf16
        --dynamo_backend no --main_process_port "${MAIN_PROCESS_PORT:-29674}")
if (( processes > 1 )); then
    launch+=(--multi_gpu)
fi
exec "${launch[@]}" "$entry" --config-name "$config" "${overrides[@]}"
