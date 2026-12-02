#!/usr/bin/env bash
# Compatibility entry: use this snapshot's Foley fixed AV/VA band experiment.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/infer_celebvdub_s1_svae_speaker_foley_fixed_band_av_va.sh" "$@"
