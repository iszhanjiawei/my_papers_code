#!/usr/bin/env bash
# Start just one replay in a detached session. Set WORKSPACE for a standalone copy.
set -eo pipefail
code=$(cd "$(dirname "$0")" && pwd)
root="$(cd "$code/../../../../.." && pwd)"
root=${WORKSPACE:-$root}
ev="$root/crossdub_eval"
run="$ev/results_v4_margin100_listening1000"
model=$1
gpu=$2
output=$(realpath -m "$3")
shift 3
if [[ -z "$output" || "$output/" == "$run/"* ]]; then
    echo "Use an independent, persistent output directory" >&2
    exit 2
fi
source "$run/scripts/env.sh"
export TMPDIR="$output/runtime/tmp" TMP="$output/runtime/tmp" TEMP="$output/runtime/tmp"
export XDG_CACHE_HOME="$output/runtime/cache" XDG_CONFIG_HOME="$output/runtime/config"
export CUDA_CACHE_PATH="$output/runtime/cuda" TORCHINDUCTOR_CACHE_DIR="$output/runtime/inductor"
export NUMBA_CACHE_DIR="$output/runtime/numba" MPLCONFIGDIR="$output/runtime/mpl"
export TRITON_CACHE_DIR="$output/runtime/triton" TORCH_EXTENSIONS_DIR="$output/runtime/torch_ext"
export DUAL_V4_EVAL=crossdub
case "$model" in
    align) name=baseline_100k ;;
    joint) name=mmdit_rl_cross_dual_v4_equal_speakervid_g16_150500 ;;
    *) echo "Expected align or joint" >&2; exit 2 ;;
esac
py="$align_env/bin/python"
dir=$("$py" -B -c 'import pathlib,json,sys; print(pathlib.Path(json.load(open(sys.argv[1]))["config"]).parents[3])' "$run/$name/setting2/run_config.json")
mkdir -p "$TMPDIR"
cd "$dir"
log="$output/$model-$(date +%Y%m%d-%H%M%S).log"
setsid env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$dir/src:$ev:$dir/scripts" \
    "$py" -Bu "$code/crossdub_replay.py" "$model" "$output" "$@" \
    </dev/null >"$log" 2>&1 &
pid=$!
echo "$pid" > "$output/$model.pid"
sleep .3
ps -o pid,ppid,sid,tty,stat,cmd -p "$pid"
echo "$log"
