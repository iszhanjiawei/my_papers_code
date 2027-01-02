"""G16 × 8 reward protocol for this independent training snapshot."""

NAME = "raw_sum"
ARM = "cross_dual_v4_g16_raw_sum"
# In REWARDS order: 1 - WER, AVSync, SPKSIM, EMOSIM.
WEIGHTS = (1, 1, 1, 1)
NORMALIZATION = "raw"
