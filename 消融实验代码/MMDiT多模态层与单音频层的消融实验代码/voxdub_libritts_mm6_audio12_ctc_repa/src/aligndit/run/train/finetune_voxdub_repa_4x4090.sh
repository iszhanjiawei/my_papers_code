#!/usr/bin/env bash
# Run from a persistent session when launching in the background.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source "$project_root/env.sh"
cd "$project_root"
python_bin="${PYTHON_BIN:-${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python}"
export PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1200}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}" no_proxy="localhost,127.0.0.1,${no_proxy:-}"

preflight_only=0
if [[ "${1:-}" == "--preflight-only" ]]; then
    preflight_only=1
    shift
else
    mkdir -p logs
    exec 9>logs/train_voxdub_150k.lock
    flock -n 9 || { echo "This snapshot already has an active trainer" >&2; exit 1; }
    echo "$$" > logs/train_voxdub_150k.pid
fi

"$python_bin" -u - "$@" <<'PREFLIGHT'
import sys
from pathlib import Path

import aligndit
import f5_tts
from hydra import compose, initialize_config_dir
from torch.utils.data import SequentialSampler
from f5_tts.model.dataset import DynamicBatchSampler
from accelerate.data_loader import BatchSamplerShard
for package in (aligndit, f5_tts):
    if Path(package.__file__).resolve().parent != Path("src", package.__name__).resolve():
        raise RuntimeError(f"Wrong experiment package: {package.__file__}")
from aligndit.model.fixed_temporal_band_contract import validate_fixed_band_training_config
from aligndit.model.libritts_pretrained_migration import validate_libritts_checkpoint_artifact
from aligndit.script.train.finetune_semantic_vae_c2_direct_speaker import (
    dataset_from_config,
    validate_repa_training_config,
    validate_voxdub_config_ready,
)

with initialize_config_dir(config_dir=str(Path("src/aligndit/config").resolve()), version_base="1.3"):
    cfg = compose(config_name="finetune_voxdub_repa", overrides=sys.argv[1:])
if cfg.datasets.name != "VoxDub80h" or cfg.ckpts.logger != "tensorboard":
    raise ValueError("This entry requires the VoxDub80h dataset and TensorBoard loss logging")
validate_voxdub_config_ready(cfg)
validate_fixed_band_training_config(cfg)
validate_repa_training_config(cfg)
dataset = dataset_from_config(cfg)
validate_libritts_checkpoint_artifact(cfg.ckpts.pretrained_path, cfg)
sampler = DynamicBatchSampler(SequentialSampler(dataset), cfg.datasets.batch_size_per_gpu,
                              max_samples=cfg.datasets.max_samples, random_seed=cfg.seed)
steps = [len(BatchSamplerShard(sampler, num_processes=4, process_index=rank, even_batches=False))
         for rank in range(4)]
if len(set(steps)) != 1 or steps[0] * cfg.optim.epochs < cfg.optim.run_until_update * cfg.optim.grad_accumulation_steps:
    raise RuntimeError(f"Check the four-rank training budget: {steps} batches per epoch")
print(f"VoxDub training in {Path.cwd()}, batches per rank {steps}, stop at {cfg.optim.run_until_update}")
print(f"CTC blocks {[i + 1 for i in cfg.model.arch.layer_indices_ctc]}, "
      f"REPA block {cfg.model.arch.repa_layer + 1}, teacher layer {cfg.datasets.repa_teacher_layer}, "
      f"only save model_{cfg.optim.run_until_update}.pt")
print(f"Training manifest {dataset.manifest_path}, checkpoints {cfg.ckpts.save_dir}")
batch = dataset.collate_fn([dataset[i] for i in (0, len(dataset) // 2, len(dataset) - 1)])
print(f"VoxDub preflight passed: {len(dataset)} rows, latent batch {tuple(batch['mel'].shape)}, "
      f"video batch {tuple(batch['video'].shape)}, teacher batch {tuple(batch['repa_features'].shape)}")
run_name = f"{cfg.model.name}_{cfg.model.audio_representation.name}_{cfg.datasets.name}_{cfg.model.tokenizer}"
print(f"TensorBoard event directory: {Path('runs', run_name).resolve()}")
PREFLIGHT

if [[ "$preflight_only" == 1 ]]; then
    exit 0
fi

# This experiment preserves the CelebV-Dub run's four-worker batch size.
"$python_bin" - <<'GPUS'
import os
import subprocess
import torch

selected = [gpu.strip() for gpu in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
if os.environ.get("NUM_PROCESSES", "4") != "4" or len(set(selected)) != 4 or len(selected) != 4:
    raise SystemExit("VoxDub four-GPU recipe requires four distinct visible GPUs")
if torch.cuda.device_count() != 4:
    raise SystemExit(f"Expected four visible CUDA devices, got {torch.cuda.device_count()}")
rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
used = {idx.strip(): int(mib) for idx, mib in (row.split(",") for row in rows.splitlines())}
if any(gpu not in used or used[gpu] > 500 for gpu in selected):
    raise SystemExit("Selected physical GPUs are invalid or already occupied")
GPUS

# This project-wide service reads all event subdirectories for the target snapshot.
bash scripts/start_voxdub_repa_tensorboard.sh 9>&-
exec "$python_bin" -u -m accelerate.commands.launch \
    --multi_gpu --mixed_precision bf16 --num_machines 1 --dynamo_backend no \
    --num_processes 4 --main_process_port "${TRAIN_PORT:-29649}" \
    src/aligndit/script/train/finetune_semantic_vae_c2_direct_speaker.py --config-name finetune_voxdub_repa "$@"
