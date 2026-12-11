#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$project_root"
source env.sh
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec "${PYTHON_BIN:-${ROOT_PREFIX}/zjw524/ENTER/envs/aligndit/bin/python}" -u -m torch.distributed.run \
    --standalone --nproc-per-node=2 --module aligndit.rl.train_rl_dubber \
    --device cuda:0,cuda:1 --reward-device cuda:2,cuda:3 "$@"
