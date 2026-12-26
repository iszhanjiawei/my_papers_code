"""Identify full AVT attention even though a fixed Gaussian adds no checkpoint tensors."""

import json
from pathlib import Path

from aligndit.model.depth_allocation import RUN_MARKER, validate_depth_allocation


EXPERIMENT_MARKER = f"{RUN_MARKER}_avt_joint_no_window"


def validate_no_window_arch(arch):
    validate_depth_allocation(arch)
    if arch.get("temporal_band_enabled") is not False or arch.get("temporal_band_bidirectional") is not False:
        raise ValueError("The no-window ablation requires both temporal band switches to be false")
    if arch.get("audio_video_ratio") != 1 or arch.get("attn_mask_enabled") is not True:
        raise ValueError("Keep the shared A/V grid and the original padding mask policy")


def validate_no_window_config(config):
    validate_no_window_arch(config.model.arch)
    if config.model.audio_representation.frame_rate != 40:
        raise ValueError("The no-window experiment uses the original 40 Hz representation")
    for name in (config.model.name, Path(config.ckpts.save_dir).name):
        if EXPERIMENT_MARKER not in name or "fixed_band" in name:
            raise ValueError(f"Use a dedicated {EXPERIMENT_MARKER} model name and checkpoint directory")


def validate_no_window_checkpoint(config, checkpoint_path):
    """Check the recorded forward path before loading otherwise indistinguishable weights."""
    validate_no_window_config(config)
    path = Path(checkpoint_path).parent / "speaker_training_contract.json"
    contract = json.loads(path.read_text())
    if contract.get("temporal_band") != {"mode": "disabled"}:
        raise RuntimeError("Expected an explicit no-window training contract beside the checkpoint")
    model = contract["config"]["model"]
    validate_no_window_arch(model["arch"])
    if EXPERIMENT_MARKER not in model["name"] or model["audio_representation"]["frame_rate"] != 40:
        raise RuntimeError("Checkpoint does not match the VoxDub 6+12 no-window experiment")
