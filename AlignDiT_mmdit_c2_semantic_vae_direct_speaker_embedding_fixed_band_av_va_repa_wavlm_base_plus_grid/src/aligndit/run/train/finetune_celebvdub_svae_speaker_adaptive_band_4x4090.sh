#!/usr/bin/env bash
# Compatibility entry for the fixed AV/VA copy.
exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_celebvdub_svae_speaker_fixed_band_av_va_4x4090.sh" "$@"
