#!/usr/bin/env bash
# Compatibility entry for the fixed AV/VA copy.
exec bash "$(dirname "${BASH_SOURCE[0]}")/infer_celebvdub_s1_svae_speaker_fixed_band_av_va_repa_wavlm_base_plus.sh" "$@"
