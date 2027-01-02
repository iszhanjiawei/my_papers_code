"""One ODE solve for all independently seeded candidates of a dubbing condition."""

from collections.abc import Sequence

import torch


@torch.no_grad()
def rollout_group(source, condition, seeds: Sequence[int], nfe: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return CPU endpoints [1, L, D] and 16 kHz mono waveforms in seed order."""
    count = len(seeds)
    if not count or any(type(s) is not int for s in seeds) or len(set(seeds)) != count:
        raise ValueError("Expected distinct integer candidate seeds")
    if nfe < 1:
        raise ValueError("nfe must be positive")

    length = condition.video.shape[1]
    _, trajectory = source.model.sample(
        cond=condition.prompt.expand(count, -1, -1).contiguous(),
        text=condition.tokens.expand(count, -1).contiguous(),
        duration=length,
        video=condition.video.expand(count, -1, -1).contiguous(),
        speaker_embedding=condition.speaker.expand(count, -1).contiguous(),
        seeds=seeds,
        steps=nfe,
        cfg_strength=5.0,
        cfg_strength_v=2.0,
        sway_sampling_coef=-1.0,
        use_epss=True,
    )
    # As in AWMSource.rollout, match the endpoint before prompt replacement.
    expected = (count, length, condition.prompt.shape[-1])
    if trajectory.ndim != 4 or trajectory.shape[0] < 2 or trajectory.shape[1:] != expected:
        raise ValueError(f"Invalid ODE trajectory for {condition.target_key}: {tuple(trajectory.shape)}")
    for label, state in (("initial noise", trajectory[0]), ("endpoint", trajectory[-1])):
        if not torch.isfinite(state).all():
            raise FloatingPointError(f"Nonfinite {label} for {condition.target_key}")
        if count > 1 and not (torch.pdist(state.float().flatten(1)) > 0).all():
            raise RuntimeError(f"Identical {label} for distinct seeds at {condition.target_key}")
    endpoints = trajectory[-1].detach().float().clone()
    del trajectory, state

    # Keep the single-item decoder and exact target cut used by serial training.
    waves = [source.decode(row, condition) for row in endpoints.split(1)]
    for i, wave in enumerate(waves):
        if wave.shape != (condition.target_samples,) or not torch.isfinite(wave).all():
            raise FloatingPointError(f"Invalid waveform for {condition.target_key}, seed={seeds[i]}")
    return list(endpoints.cpu().split(1)), waves
