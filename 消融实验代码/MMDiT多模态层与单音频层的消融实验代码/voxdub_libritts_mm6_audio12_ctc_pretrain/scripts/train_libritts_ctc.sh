#!/usr/bin/env bash
# Run from this independent snapshot. See README for the detached launch command.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source "$project_root/env.sh"
python_bin="${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python"
export PYTHON_BIN="$python_bin" PYTHONPATH="$project_root/src" PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 HF_HUB_OFFLINE=1 HYDRA_FULL_ERROR=1
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}" no_proxy="localhost,127.0.0.1,${no_proxy:-}"

run=LibriTTS_mm6_audio12_ctc7_12_50k
output_dir="${ROOT_PREFIX}/zjw524/projects/data/ckpts/$run"
mkdir -p logs "$output_dir"
exec 9>"$output_dir/.train.lock"
flock -n 9 || { echo "Training already active in $output_dir" >&2; exit 1; }
echo "$$" > logs/train_libritts_ctc.pid
echo "Training $run on GPUs $CUDA_VISIBLE_DEVICES with PID $$ at $(date --iso-8601=seconds)"
args=()
if [[ -f "$output_dir/latest.json" ]]; then
    resume="$("$python_bin" - "$output_dir" <<'PY'
import json
import sys
from pathlib import Path
run = Path(sys.argv[1])
state = json.loads((run / 'latest.json').read_text())
path = run / f"model_{int(state['update']):08d}.pt"
if state["checkpoint"] != path.name or not path.is_file():
    raise SystemExit("Inconsistent latest.json. Inspect the checkpoint directory.")
print(path)
PY
)"
    echo "Resuming $resume"
    args+=("ckpts.resume=$resume")
fi
bash scripts/start_libritts_tensorboard.sh 9>&-
exec "$python_bin" -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 \
    src/aligndit/script/train/pretrain_libritts_text_audio.py \
    "model.name=$run" "ckpts.save_dir=$output_dir" "${args[@]}"
