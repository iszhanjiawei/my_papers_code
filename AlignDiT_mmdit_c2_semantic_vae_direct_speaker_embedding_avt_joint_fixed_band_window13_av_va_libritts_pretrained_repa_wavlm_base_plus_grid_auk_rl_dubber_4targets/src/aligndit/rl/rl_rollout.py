"""Conditional Euler rollouts and differentiable velocities in paired AlignDiT's latent space."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RolloutConditions:
    """The backbone's fixed keyword arguments and the valid target-only frame mask."""

    fixed: dict
    mask: torch.Tensor

    def repeat_interleave(self, group_size: int):
        if group_size < 1:
            raise ValueError("group_size must be positive")
        return RolloutConditions(
            {key: value.repeat_interleave(group_size, dim=0) if isinstance(value, torch.Tensor) else value
             for key, value in self.fixed.items()},
            self.mask.repeat_interleave(group_size, dim=0),
        )

    def select(self, rows: slice | torch.Tensor):
        """Select candidate rows, keeping the original padded timeline and prefix width."""
        return RolloutConditions(
            {key: value[rows] if isinstance(value, torch.Tensor) else value for key, value in self.fixed.items()},
            self.mask[rows],
        )


def prepare_conditions(cfm, batch: dict) -> RolloutConditions:
    """Use the same paired A/B contract as CFM_VT.sample. B duration comes from the video."""
    parameter = next(cfm.parameters())
    device = parameter.device
    video = batch["video"].to(parameter)
    lengths = cfm._lengths(batch["video_lengths"], video.size(0), video.size(1), device, "video lengths")
    if cfm.audio_video_ratio != 1:
        raise ValueError("The paired Semantic-VAE model requires 40 Hz target and video timelines")
    if "mel_lengths" in batch and not torch.equal(batch["mel_lengths"].to(lengths), lengths):
        raise ValueError("The target latent and video lengths must agree")
    mask = torch.arange(video.size(1), device=device) < lengths[:, None]
    text = cfm._tokens(batch["text"], device)
    fixed = cfm._paired_condition(
        batch["reference_latent"].transpose(1, 2).to(parameter), batch["reference_lengths"],
        mask, text, (text != -1).sum(dim=1), video, lengths,
    )
    fixed["speaker_embedding"] = batch["speaker_embedding"].to(parameter)
    return RolloutConditions(fixed, mask)


def _velocity(cfm, conditions, state, time):
    valid = conditions.mask.unsqueeze(-1)
    x = F.pad(state.masked_fill(~valid, 0), (0, 0, conditions.fixed["prefix_width"], 0))
    # The scoped text cache bypasses CTC heads. No CFG or modality dropout.
    prediction, _ = cfm.transformer(x=x, time=time, cache=True, **conditions.fixed)
    return prediction.masked_fill(~valid, 0)


def predict_velocity(cfm, conditions: RolloutConditions, state: torch.Tensor, time: torch.Tensor):
    """Predict dX/dt, where t=0 is Gaussian noise and t=1 is normalized clean target B."""
    if state.shape != (*conditions.mask.shape, cfm.num_channels):
        raise ValueError("state must have shape [candidates, target frames, latent channels]")
    cfm.transformer.clear_cache()
    try:
        return _velocity(cfm, conditions, state, time)
    finally:
        cfm.transformer.clear_cache()


@torch.no_grad()
def sample_rollouts(cfm, conditions: RolloutConditions, steps: int = 16, generator=None):
    """Sample one independent trajectory per row with uniform Euler steps, storing only its endpoint."""
    if steps <= 0:
        raise ValueError("Euler steps must be positive")
    parameter = next(cfm.parameters())
    state = torch.randn(
        *conditions.mask.shape, cfm.num_channels, device=parameter.device, dtype=parameter.dtype,
        generator=generator,
    ).masked_fill_(~conditions.mask.unsqueeze(-1), 0)
    grid = torch.linspace(0, 1, steps + 1, device=state.device, dtype=state.dtype)
    cfm.transformer.clear_cache()
    try:
        for left, right in zip(grid[:-1], grid[1:]):
            state = state + (right - left) * _velocity(cfm, conditions, state, left)
    finally:
        cfm.transformer.clear_cache()
    return state


@torch.no_grad()
def decode_waveforms(decoder, latents: torch.Tensor, mask: torch.Tensor, mean, std, original_num_samples=None):
    """Denormalize and decode true-length sequences to individual mono 16-kHz CPU tensors.

    Semantic-VAE's convolutional decoder must see the real end of each latent sequence.
    Only candidates with equal unpadded frame counts can share a decoder forward pass.
    """
    if latents.ndim != 3 or mask.shape != latents.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("Expected latents [N,T,C] and boolean target mask [N,T]")
    if not bool(torch.isfinite(latents.masked_fill(~mask.unsqueeze(-1), 0)).all()):
        raise FloatingPointError("Rollout produced a non-finite latent on a valid frame")
    lengths = mask.sum(1).tolist()
    if original_num_samples is None:
        original_num_samples = [frames * 400 for frames in lengths]
    samples = [int(count) for count in original_num_samples]
    if len(samples) != len(lengths) or any(not 0 < count <= frames * 400 for count, frames in zip(samples, lengths)):
        raise ValueError("original_num_samples must fit the decoder output for each candidate")
    try:
        parameter = next(decoder.parameters())
        device = parameter.device
    except StopIteration:
        device = latents.device
    mean = torch.as_tensor(mean, dtype=torch.float32, device=device).reshape(latents.size(-1))
    std = torch.as_tensor(std, dtype=torch.float32, device=device).reshape(latents.size(-1))
    waves = [None] * len(lengths)
    rows_by_length = {}
    for row, length in enumerate(lengths):
        rows_by_length.setdefault(length, []).append(row)
    with torch.autocast(device_type=device.type, enabled=False):
        for frames, rows in rows_by_length.items():
            raw = latents[rows, :frames].to(device=device, dtype=torch.float32) * std + mean
            wave = decoder(raw.transpose(1, 2)).float().cpu()
            if wave.shape != (len(rows), 1, frames * 400) or not bool(torch.isfinite(wave).all()):
                raise RuntimeError(f"Invalid Semantic-VAE waveform for {frames} frames: {tuple(wave.shape)}")
            for local, row in enumerate(rows):
                waves[row] = wave[local, 0, :samples[row]]
    return waves
