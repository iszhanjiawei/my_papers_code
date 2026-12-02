#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${TRAIN_CONFIG:-}" ]]; then
    export FOLEY_FINETUNE_CONFIG="$TRAIN_CONFIG"
fi
exec bash "$script_dir/finetune_celebvdub_svae_speaker_foley_fixed_band_av_va_4x4090.sh" "$@"
