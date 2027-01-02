"""Identity checks for the parameter-free fixed AV/VA prior in AVT attention.

Weight tensors cannot distinguish this experiment from its no-band AVT parent.
Keep the actual geometry and topology in the training sidecar and require that
sidecar when loading fixed-band weights for inference.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path


FIXED_BAND_KEYS = (
    "temporal_band_enabled", "temporal_band_mode", "temporal_band_audio_fps",
    "temporal_band_video_fps", "temporal_band_fixed_offset_seconds",
    "temporal_band_fixed_sigma_seconds", "temporal_band_bidirectional",
)
HARD_BAND_KEYS = tuple(key for key in FIXED_BAND_KEYS if key != "temporal_band_fixed_sigma_seconds") + (
    "temporal_band_window_frames",
)
EXPERIMENT_MARKER = "avt_joint_fixed_band_window13_av_va"


def _validate_arch(arch) -> bool:
    enabled = arch.get("temporal_band_enabled", False)
    bidirectional = arch.get("temporal_band_bidirectional", False)
    if type(enabled) is not bool or type(bidirectional) is not bool:
        raise TypeError("temporal_band_enabled and temporal_band_bidirectional must be bools")
    if not enabled:
        if bidirectional:
            raise ValueError("temporal_band_bidirectional requires an enabled fixed temporal band")
        return False
    if arch.get("temporal_band_mode") == "hard":
        return validate_voxdub_window_arch(arch)
    if arch.get("temporal_band_mode") != "fixed" or not bidirectional:
        raise ValueError("This experiment requires enabled fixed AV+VA temporal bias")
    if arch.get("text_joint_attention") is not True:
        raise ValueError("Fixed AV+VA temporal bias in this snapshot requires text_joint_attention=True")
    for key in ("temporal_band_audio_fps", "temporal_band_video_fps",
                "temporal_band_fixed_offset_seconds", "temporal_band_fixed_sigma_seconds"):
        value = arch.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        if key != "temporal_band_fixed_offset_seconds" and value <= 0:
            raise ValueError(f"{key} must be positive")
    return True


VOXDUB_WINDOW_FRAMES = 17
VOXDUB_MARKER = f"VoxDub_mm12_audio6_avt_joint_hard_window{VOXDUB_WINDOW_FRAMES}_av_va"


def validate_voxdub_window_arch(arch):
    """Pin this ablation to one bidirectional hard window on the shared 40 Hz grid."""
    expected = {
        "depth": 18, "n_mm_layers": 12, "n_text_layers": 12,
        "audio_video_ratio": 1, "text_joint_attention": True, "attn_mask_enabled": True,
        "temporal_band_enabled": True, "temporal_band_bidirectional": True,
        "temporal_band_mode": "hard", "temporal_band_window_frames": VOXDUB_WINDOW_FRAMES,
        "temporal_band_audio_fps": 40.0, "temporal_band_video_fps": 40.0,
        "temporal_band_fixed_offset_seconds": 0.0,
    }
    for key, value in expected.items():
        if type(arch.get(key)) is not type(value) or arch[key] != value:
            raise ValueError(f"{VOXDUB_MARKER} requires {key}={value}")
    if "temporal_band_fixed_sigma_seconds" in arch:
        raise ValueError("Remove Gaussian sigma from the hard-window configuration")
    return True


def _validate_voxdub_window_config(config):
    enabled = validate_voxdub_window_arch(config.model.arch)
    if config.model.audio_representation.frame_rate != 40:
        raise ValueError("VoxDub requires the original 40 Hz audio grid")
    for name in (config.model.name, Path(config.ckpts.save_dir).name):
        if VOXDUB_MARKER not in name:
            raise ValueError(f"Use a dedicated {VOXDUB_MARKER} model name and checkpoint directory")
    return enabled


def validate_fixed_band_training_config(config) -> bool:
    """Reject incompatible or mislabeled runs before model/data allocation."""
    if config.get("datasets", {}).get("name") == "VoxDub80h":
        enabled = _validate_voxdub_window_config(config)
        save_dir = Path(config.ckpts.save_dir)
        if not (save_dir / "speaker_training_contract.json").is_file() and any(save_dir.glob("*.pt")):
            raise RuntimeError("Existing VoxDub weights lack their original training contract")
        return enabled
    arch = config.model.arch
    enabled = _validate_arch(arch)
    run_name, save_dir = str(config.model.name), Path(config.ckpts.save_dir)
    if not enabled:
        if any("fixed_band" in value for value in (run_name, str(save_dir))):
            raise ValueError("Fixed-band run names and checkpoint paths require an enabled fixed AV+VA bias")
        return False
    for key, expected in (("depth", 18), ("n_mm_layers", 12), ("n_text_layers", 12),
                          ("audio_video_ratio", 1)):
        if arch.get(key) != expected:
            raise ValueError(f"The fixed AVT experiment retains {key}={expected}")
    frame_rate = float(config.model.audio_representation.frame_rate)
    if frame_rate != 40.0 or any(float(arch[key]) != frame_rate for key in (
        "temporal_band_audio_fps", "temporal_band_video_fps"
    )):
        raise ValueError("Temporal-band rates must match the already-interpolated 40-Hz cache")
    if any(EXPERIMENT_MARKER not in value for value in (run_name, str(save_dir))):
        raise ValueError(f"{EXPERIMENT_MARKER} runs require dedicated model.name and ckpts.save_dir")
    if not (save_dir / "speaker_training_contract.json").is_file() and any(save_dir.glob("*.pt")):
        raise RuntimeError("Refusing to label existing weights as fixed-band without their original training contract")
    return True


def make_fixed_band_contract(arch, band) -> dict:
    """Describe geometry without modifying the inherited initialization policy."""
    if not _validate_arch(arch):
        raise ValueError("Cannot make a fixed-band contract for disabled temporal bias")
    from aligndit.model.fixed_temporal_band import FixedTemporalBand, HardTemporalBand

    if arch.temporal_band_mode == "hard":
        if not isinstance(band, HardTemporalBand) or band.window_frames != arch.temporal_band_window_frames:
            raise RuntimeError("Hard-window module and configured width differ")
        if list(band.parameters()) or band.state_dict():
            raise RuntimeError("The hard AV/VA mask must be parameter-free")
        return {
            "mode": "hard",
            "formula": "B_av[i,j] = 0 if abs(i-j) <= floor(width/2) else -inf, B_va = B_av.T",
            "scope": "AV and VA only, first 12 joint AVT blocks",
            "text_joint_attention": True,
            "parameters": {key: arch[key] for key in HARD_BAND_KEYS},
            "parameter_count": 0,
        }

    if not isinstance(band, FixedTemporalBand) or list(band.parameters()) or band.state_dict():
        raise RuntimeError("Fixed temporal band must have zero parameters and serialized state")
    return {
        "mode": "fixed",
        "formula": "B_av[i,j] = -(t_video[j] - t_audio[i] - offset)**2 / (2*sigma**2); B_va = B_av.T",
        "predictor_input": "none; fixed constants independent of content, CFG branch and diffusion time",
        "sharing": "shared over all samples, heads and first 12 AVT MM blocks",
        "scope": "AV and VA logits only (transposed prior); AA/VV/AT/VT/TA/TV/TT biases remain zero; "
                 "shared joint softmax over all audio/video/text keys retained",
        "text_joint_attention": True,
        "initialization": f"fixed offset={arch.temporal_band_fixed_offset_seconds} seconds and "
                          f"sigma={arch.temporal_band_fixed_sigma_seconds} seconds throughout training",
        "function_preserving_when_enabled": False,
        "extra_loss": False,
        "mass_preservation": False,
        "parameters": {key: arch[key] for key in FIXED_BAND_KEYS},
        "parameter_count": 0,
    }


def validate_fixed_band_contract(config, checkpoint_path: Path) -> None:
    """Validate both directions so fixed-band weights cannot silently lose bias."""
    arch = config.model.arch
    requested_fixed = _validate_arch(arch)
    contract_path = Path(checkpoint_path).parent / "speaker_training_contract.json"
    contract = json.loads(contract_path.read_text()) if contract_path.is_file() else {}
    if not isinstance(contract, Mapping):
        raise TypeError("Training contract must be a JSON object")
    recorded = contract.get("temporal_band", {})
    if not isinstance(recorded, Mapping):
        raise TypeError("Training temporal_band contract must be a JSON object")
    if config.get("datasets", {}).get("name") == "VoxDub80h":
        _validate_voxdub_window_config(config)
        model = contract.get("config", {}).get("model", {})
        if VOXDUB_MARKER not in model.get("name", "") or model.get("audio_representation", {}).get("frame_rate") != 40:
            raise RuntimeError(f"Expected the {VOXDUB_MARKER} training contract beside the checkpoint")
        validate_voxdub_window_arch(model.get("arch", {}))
    recorded_mode = recorded.get("mode")
    if not requested_fixed and recorded_mode not in ("fixed", "hard"):
        return
    if not requested_fixed or recorded_mode != arch.get("temporal_band_mode"):
        raise RuntimeError("Inference requires the matching temporal band training contract beside the checkpoint")
    keys = HARD_BAND_KEYS if recorded_mode == "hard" else FIXED_BAND_KEYS
    recorded_parameters = recorded.get("parameters", {})
    if not isinstance(recorded_parameters, Mapping):
        raise TypeError("Training temporal_band parameters must be a JSON object")
    for key in keys:
        requested, stored = arch.get(key), recorded_parameters.get(key)
        if key not in recorded_parameters or type(stored) is not type(requested) or stored != requested:
            raise RuntimeError(f"Fixed-band inference/training configuration mismatch: {key}")
    if type(recorded.get("parameter_count")) is not int or recorded["parameter_count"] != 0:
        raise RuntimeError("Fixed-band checkpoint contract must record zero temporal-band parameters")
    recorded_arch = contract.get("config", {}).get("model", {}).get("arch", {})
    if recorded_arch.get("text_joint_attention") is not True or recorded.get("text_joint_attention") is not True:
        raise RuntimeError("Fixed-band inference/training configuration mismatch: text_joint_attention")
    # Compare the nested resolved config as well, preventing contradictory
    # sidecars from identifying the same tensors as two attention experiments.
    for key in keys:
        if recorded_arch.get(key) != arch.get(key):
            raise RuntimeError(f"Fixed-band training config and sidecar disagree: {key}")
