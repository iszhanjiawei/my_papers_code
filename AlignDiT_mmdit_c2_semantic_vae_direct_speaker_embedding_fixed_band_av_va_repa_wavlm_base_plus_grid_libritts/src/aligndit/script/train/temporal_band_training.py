"""Validate the temporal attention mode and record it alongside the checkpoint."""

from pathlib import Path

from omegaconf import OmegaConf


def validate_temporal_band_run(model_cfg):
    model_arc = model_cfg.model.arch
    audio_cfg = model_cfg.model.audio_representation
    enabled = bool(model_arc.get("temporal_band_enabled", False))
    mode = str(model_arc.get("temporal_band_mode", "adaptive"))
    bidirectional = model_arc.get("temporal_band_bidirectional", False)
    if type(bidirectional) is not bool:
        raise TypeError("temporal_band_bidirectional must be a bool")
    if bidirectional and (not enabled or mode != "fixed"):
        raise ValueError("temporal_band_bidirectional requires an enabled fixed temporal band")
    if any("fixed_band_av_va" in str(value) for value in (model_cfg.model.name, model_cfg.ckpts.save_dir)):
        if not bidirectional:
            raise ValueError("fixed_band_av_va run names and checkpoint paths require bidirectional fixed bias")
    if enabled:
        if mode not in ("adaptive", "fixed"):
            raise ValueError(f"Unknown temporal-band mode: {mode}")
        if int(model_arc.n_mm_layers) != 12 or int(model_arc.audio_video_ratio) != 1:
            raise ValueError("This temporal-band experiment retains 12 MM layers and aligned input rates")
        if any(float(model_arc[key]) != float(audio_cfg.frame_rate) for key in (
            "temporal_band_audio_fps", "temporal_band_video_fps"
        )):
            raise ValueError("Temporal-band rates must match the already-interpolated 40-Hz cache")
        # Never allow an enabled experiment to write into an inherited baseline
        # checkpoint directory, even when a caller selects the wrong YAML.
        marker = f"{mode}_band"
        if bidirectional:
            marker = "fixed_band_av_va"
        if marker not in str(model_cfg.ckpts.save_dir) or marker not in str(model_cfg.model.name):
            raise ValueError(f"{marker} runs require dedicated model.name and ckpts.save_dir")
        save_dir = Path(model_cfg.ckpts.save_dir)
        if (
            mode == "fixed"
            and not (save_dir / "speaker_training_contract.json").is_file()
            and any(save_dir.glob("*.pt"))
        ):
            raise RuntimeError("Refusing to label existing weights as fixed-band without their original training contract")
    return enabled


def temporal_band_contract(arch, band):
    """Fixed attention has no state tensors, so record its constants and direction."""
    contract = {
        "formula": "B[i,j] = -(t_video[j] - t_audio[i] - delta[i])**2 / (2*sigma[i]**2)",
        "extra_loss": False,
        "mass_preservation": False,
        "parameters": {
            k: v for k, v in OmegaConf.to_container(arch, resolve=True).items()
            if k.startswith("temporal_band_")
        },
        "parameter_count": sum(p.numel() for p in band.parameters()),
    }
    if arch.get("temporal_band_mode", "adaptive") == "fixed":
        scope = (
            "audio queries to video keys and video queries to audio keys (transposed prior); "
            "AA/VV logits unchanged; shared joint softmax retained"
            if arch.get("temporal_band_bidirectional", False) else
            "audio queries to video keys only; shared joint softmax retained"
        )
        contract.update(
            mode="fixed",
            predictor_input="none; fixed constants independent of content, branch and diffusion time",
            sharing="shared over all samples, heads and first 12 MM blocks",
            scope=scope,
            initialization=(
                f"fixed offset={arch.temporal_band_fixed_offset_seconds} seconds and "
                f"sigma={arch.temporal_band_fixed_sigma_seconds} seconds throughout training"
            ),
            function_preserving_when_enabled=False,
        )
    else:
        contract.update(
            predictor_input="branch-specific video embedding before all joint audio/video attention",
            sharing="one predictor, shared over all heads and the first 12 MM blocks",
            scope="audio queries to video keys only; shared joint softmax retained",
            initialization=(
                f"zero offset and sigma={arch.temporal_band_init_sigma_seconds} seconds; "
                "not function-preserving when enabled"
            ),
        )
    return contract
