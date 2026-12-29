#!/usr/bin/env bash
# Uses logical devices within the two visible GPUs. Leave the original formal A/B launchers unchanged.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/cross_equal_env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
cache="$project/runs/grpo_awm/cache"
out="$project/runs/grpo_awm/celebvdub_150k_cross_equal"
"$envroot/bin/python" -B - "$cache/cross_equal" <<'PY'
import hashlib, json, sys
from pathlib import Path
folder = Path(sys.argv[1])
audit = json.loads((folder / "input_audit.json").read_bytes())
if (audit["protocol_sha256"] != hashlib.sha256((folder / "summary.json").read_bytes()).hexdigest()
        or audit["verified_media_pairs"] != 8256 or audit["overlap"] != 0):
    raise ValueError("Run scripts/audit_cross_equal.py on the frozen pairs before training")
PY
"$envroot/bin/python" -Bu -m aligndit.rl.train_awm --speakervid --cross-equal --formal --output "$out" --cache-root "$cache" \
  --policy-device cuda:0 --reward-device cuda:1 --batch-conditions 8 --group 4 --same-conditions 0 \
  --weights 1 1 1 1 --steps 1000 --eval-every 250 --save-every 250 --recovery-every 25 \
  --seed 666 --dev-conditions 256 --pilot-conditions 0 --nfe 32 --mc 2 --lr 1e-6 --beta 0.1 --ema-decay 0.95
"$envroot/bin/python" -Bu scripts/select_cross_equal.py "$out"
