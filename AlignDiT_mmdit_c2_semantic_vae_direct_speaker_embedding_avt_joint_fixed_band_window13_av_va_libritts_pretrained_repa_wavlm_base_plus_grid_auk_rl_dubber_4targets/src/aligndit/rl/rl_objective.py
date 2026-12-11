"""RL-Dubber equations 9–15, in AlignDiT's noise-to-data time convention."""

import math
from typing import Sequence

import torch
from torch import Tensor


@torch.no_grad()
def gdpo_weights(
    rewards: Tensor,
    objective_weights: Sequence[float] | Tensor,
    reward_scale: float = 5.0,
    eps: float = 1e-4,
) -> tuple[Tensor, Tensor]:
    """Return advantage and NFT weight [condition, candidate] for a full rollout batch.

    Each column of rewards [condition, candidate, objective] is maximized.
    The raw WER must therefore be converted to 1 - min(WER, 1) before stacking.
    Both normalization stages use the sample std convention of the GDPO code.
    """
    if rewards.ndim != 3 or rewards.shape[0] == 0 or rewards.shape[1] < 2:
        raise ValueError("Expected complete rollout groups [conditions, at least 2 candidates, objectives]")
    if not math.isfinite(reward_scale) or reward_scale <= 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("reward_scale and eps must be finite and positive")
    rewards = rewards.float()
    weights = torch.as_tensor(objective_weights, dtype=rewards.dtype, device=rewards.device)
    if weights.shape != (rewards.shape[-1],) or not torch.isfinite(weights).all() or not weights.any():
        raise ValueError("Expected one finite weight per objective, with at least one nonzero weight")
    if not torch.isfinite(rewards).all():
        raise ValueError("Non-finite reward in rollout group")

    # Subtracting a member first makes exactly tied groups contribute exactly zero.
    shifted = rewards - rewards[:, :1, :]
    normalized = (shifted - shifted.mean(dim=1, keepdim=True)) / (shifted.std(dim=1, keepdim=True) + eps)
    fused = (normalized * weights).sum(dim=-1)
    advantage = (fused - fused.mean()) / (fused.std() + eps)
    reward_weight = 0.5 + 0.5 * (advantage / reward_scale).clamp(-1, 1)
    return advantage, reward_weight


@torch.no_grad()
def risk_mask(wer: Tensor, avsync: Tensor, wer_threshold: float, avsync_threshold: float) -> Tensor:
    """Eq. 13 on raw WER (fraction) and raw AVSync cosine similarity."""
    if wer.shape != avsync.shape:
        raise ValueError("WER and AVSync must refer to the same candidates")
    if not torch.isfinite(wer).all() or not torch.isfinite(avsync).all():
        raise ValueError("Non-finite candidate WER or AVSync")
    if not math.isfinite(wer_threshold) or not math.isfinite(avsync_threshold):
        raise ValueError("Risk thresholds must be finite")
    return (wer > wer_threshold) | (avsync < avsync_threshold)


def nft_loss_terms(
    current: Tensor,
    old: Tensor,
    reference: Tensor,
    target: Tensor,
    weights: Tensor,
    valid_mask: Tensor,
    beta: float,
) -> tuple[Tensor, Tensor]:
    """Return per-candidate NFT and reference velocity MSE for masked KL reduction.

    Four velocity fields [candidates, frames, channels] refer to the same fresh
    noised state and time. target = generated_endpoint - independent_noise.
    valid_mask marks generated frames only. Average the NFT term over all
    candidates and the KL term over just the Eq. 13 risk set in the full batch.
    """
    if current.ndim != 3 or any(t.shape != current.shape for t in (old, reference, target)):
        raise ValueError("Velocity fields must share shape [candidates, frames, channels]")
    if valid_mask.dtype != torch.bool or valid_mask.shape != current.shape[:2]:
        raise ValueError("Expected a boolean mask [candidates, frames]")
    if weights.shape != (current.shape[0],) or not ((weights >= 0) & (weights <= 1)).all():
        raise ValueError("Expected one bounded NFT weight [0, 1] per candidate")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("NFT guidance beta must be finite and positive")
    counts = valid_mask.sum(dim=1) * current.shape[-1]
    if (counts == 0).any():
        raise ValueError("Each candidate needs at least one valid frame and channel")

    current = current.float()
    old = old.detach().float()
    weights = weights.detach().float()
    old_error = old - target.detach().float()
    perturbation = beta * (current - old)

    def masked_mse(error: Tensor) -> Tensor:
        return error.masked_fill(~valid_mask[..., None], 0).square().sum(dim=(1, 2)) / counts

    positive = masked_mse(old_error + perturbation)
    negative = masked_mse(old_error - perturbation)
    policy_loss = weights * positive + (1 - weights) * negative
    reference_loss = masked_mse(current - reference.detach().float())
    return policy_loss, reference_loss
