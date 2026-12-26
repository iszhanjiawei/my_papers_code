"""Pinned zero-based taps for this CelebV-Dub 6+12 snapshot."""

MM_LAYERS = 6
CTC_INDICES = (3, MM_LAYERS)
REPA_LAYER = 4
RUN_MARKER = "mm6_audio12"


def validate_depth_allocation(arch):
    """Check all stage boundaries, including taps invisible in the state dict."""
    expected = {
        "depth": 18,
        "n_mm_layers": MM_LAYERS,
        "n_text_layers": MM_LAYERS,
        "text_joint_attention": True,
        "speaker_condition_start_layer": MM_LAYERS,
        "repa_layer": REPA_LAYER,
        "layer_indices_ctc": list(CTC_INDICES),
        "ctc_sampling_ratios": [1, 1],
    }
    for key, value in expected.items():
        if arch.get(key) != value:
            raise ValueError(f"{RUN_MARKER} requires {key}={value}, got {arch.get(key)!r}")
