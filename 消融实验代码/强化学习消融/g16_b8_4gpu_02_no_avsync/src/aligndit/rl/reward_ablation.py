"""G16 × 8 reward protocol for this independent training snapshot."""

NAME = "no_avsync"
ARM = "cross_dual_v4_g16_no_avsync"
# In REWARDS order: 1 - WER, AVSync, SPKSIM, EMOSIM.
WEIGHTS = (1, 0, 1, 1)
NORMALIZATION = "batch"
