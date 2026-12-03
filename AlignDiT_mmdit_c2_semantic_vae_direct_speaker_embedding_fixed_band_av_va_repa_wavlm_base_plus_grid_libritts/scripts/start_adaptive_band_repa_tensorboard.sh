#!/usr/bin/env bash
# Compatibility entry for the fixed AV/VA copy.
exec bash "$(dirname "${BASH_SOURCE[0]}")/start_fixed_band_av_va_repa_tensorboard.sh" "$@"
