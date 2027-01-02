"""G16 × 8 reward protocol for this independent training snapshot."""

NAME = "no_wer"
ARM = "cross_dual_v4_g16_no_wer"
# In REWARDS order: 1 - WER, AVSync, SPKSIM, EMOSIM.
WEIGHTS = (0, 1, 1, 1)
NORMALIZATION = "batch"
