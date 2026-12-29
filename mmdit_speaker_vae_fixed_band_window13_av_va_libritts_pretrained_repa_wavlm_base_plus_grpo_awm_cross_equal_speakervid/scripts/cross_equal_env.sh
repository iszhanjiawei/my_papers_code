#!/usr/bin/env bash
# Source from a new shell. All per-run files stay on the persistent volume.
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project" || return 1
source "$project/env.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
envroot="${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit"
lib="$envroot/lib/python3.10/site-packages/nvidia"
export PATH="$envroot/bin:$PATH" LD_LIBRARY_PATH="$lib/cublas/lib:$lib/cudnn/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$project/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="${ROOT_PREFIX}/zjw524/cache/huggingface" TORCH_HOME="${ROOT_PREFIX}/zjw524/cache/torch"
runtime="$project/runs/grpo_awm/cache/runtime"
export TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp" HOME="$runtime/home"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" NUMBA_CACHE_DIR="$runtime/numba"
export CUDA_CACHE_PATH="$runtime/cuda" TORCHINDUCTOR_CACHE_DIR="$runtime/inductor"
export TRITON_CACHE_DIR="$runtime/triton" MPLCONFIGDIR="$runtime/mpl" TORCH_EXTENSIONS_DIR="$runtime/ext"
export TZ=Asia/Shanghai
mkdir -p "$TMPDIR" "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" logs
export AWM_MOUTH_DEVICE="cuda:1"
export NLTK_DATA="${ROOT_PREFIX}/zjw524/datasets/CrossDub-Bench/production/analysis/auto_v1/nltk_data"
export OPENCV_FFMPEG_THREADS=1
