"""G16 × 8 reward protocol for this independent training snapshot."""

NAME = "no_emosim"
ARM = "cross_dual_v4_g16_no_emosim"
# In REWARDS order: 1 - WER, AVSync, SPKSIM, EMOSIM.
WEIGHTS = (1, 1, 1, 0)
NORMALIZATION = "batch"
